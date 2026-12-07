"""Run all-node A8W8/A4W4 evaluations serially on one GPU and refresh CSVs."""
import argparse
import csv
from datetime import datetime
import fcntl
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import traceback
from zoneinfo import ZoneInfo


HERE = Path(__file__).resolve().parent
LAB = HERE.parent
ROOT = LAB.parents[2]
SUITE = LAB / 'all_a8w8'
RUNS = SUITE / 'runs'
LATEST = SUITE / 'latest.json'
WORKER = SUITE / 'code/experiment.py'
PYTHON = '/data1/xxr_data/new_conda/ofa/bin/python'
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv')
BACKENDS = ('rgcn', 'rgat')
PRECISIONS = ('a8w8', 'a4w4')
QUERY_COUNTS = dict(zip(TASKS, (2068, 1056, 19157, 8866, 3134, 48603)))


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def result_root(precision, backend):
    directory = LAB / ('all_' + precision)
    return directory / ('results' if backend == 'rgcn' else 'rgat/results')


def task_row(precision, backend, task):
    path = result_root(precision, backend) / task / 'results.csv'
    with path.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 1:
        raise ValueError(f'{path}: expected exactly one measured condition')
    row = rows[0]
    if (row['task'] != task or row['backend'].lower() != backend
            or row['condition'] != precision or row['quantizer'] != 'balanced_token_dynamic'
            or int(row['query_count']) != QUERY_COUNTS[task]):
        raise ValueError(f'{path}: task, precision, method or query count differs')
    baseline = float(row['baseline_accuracy'])
    measured = float(row['condition_accuracy'])
    if not (0 <= baseline <= 1 and 0 <= measured <= 1
            and math.isclose(baseline, int(row['baseline_correct']) / QUERY_COUNTS[task], abs_tol=1e-12)
            and math.isclose(measured, int(row['condition_correct']) / QUERY_COUNTS[task], abs_tol=1e-12)
            and math.isclose(float(row['acc_drop_pp']), 100 * (baseline - measured), abs_tol=1e-10)
            and math.isclose(float(row['delta_loss']), float(row['condition_loss']) - float(row['baseline_loss']), abs_tol=1e-10)):
        raise ValueError(f'{path}: accuracy/loss arithmetic differs')
    if not row.get('cache_sha256') or not row.get('fingerprint'):
        raise ValueError(f'{path}: missing current cache/run identity')
    row.update(fp32_accuracy_pct=100 * baseline,
               **{precision + '_accuracy_pct': 100 * measured},
               accuracy_drop_pp=100 * (baseline - measured))
    return row


def aggregate(completed_tasks):
    """Only aggregate tasks verified by this suite; retain the worker's columns."""
    completed = set(completed_tasks)
    combined = []
    for precision in PRECISIONS:
        for backend in BACKENDS:
            rows = [task_row(precision, backend, task) for task in TASKS if task in completed]
            if rows:
                atomic_csv(result_root(precision, backend) / 'summary.csv', rows)
                combined.extend(rows)
    if combined:
        atomic_csv(SUITE / 'comparison.csv', combined)
    keys = {(row['task'], row['backend'].lower(), row['condition']) for row in combined}
    expected = {(task, backend, precision) for task in completed
                for backend in BACKENDS for precision in PRECISIONS}
    if len(combined) != len(expected) or keys != expected:
        raise ValueError('Incomplete or duplicate all-node result matrix')
    return len(combined)


def worker_command(task, run_dir, threads):
    return [PYTHON, '-B', '-u', str(WORKER), '--task', task,
            '--device', 'cuda:0', '--threads', str(threads),
            '--work-dir', str(run_dir / 'tasks' / task)]


def run(run_dir, gpu, threads):
    run_dir.mkdir(parents=True, exist_ok=True)
    with (SUITE / '.all_node_queue.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = run_dir / 'status.json'
        previous = read_json(status_path) if status_path.exists() else {}
        if previous and any(previous.get(key) != value for key, value in (
                ('gpu', gpu), ('threads', threads), ('tasks', list(TASKS)),
                ('backends', list(BACKENDS)), ('precisions', list(PRECISIONS)))):
            raise ValueError('Resume suite configuration differs')
        status = {'stage': 'running', 'started_at': previous.get('started_at', now()),
                  'resumed_at': now() if previous else None, 'pid': os.getpid(),
                  'gpu': gpu, 'threads': threads, 'tasks': list(TASKS),
                  'backends': list(BACKENDS), 'precisions': list(PRECISIONS),
                  'expected_rows': 24, 'completed_tasks': [], 'rows': 0,
                  'current_task': None, 'worker_pid': None}

        def save():
            status['updated_at'] = now()
            atomic_json(status_path, status)

        save()
        try:
            for task in TASKS:
                logfile = run_dir / 'logs' / (task + '.log')
                logfile.parent.mkdir(parents=True, exist_ok=True)
                environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu),
                               'OMP_NUM_THREADS': str(threads), 'MKL_NUM_THREADS': str(threads),
                               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                               'WANDB_MODE': 'disabled', 'TOKENIZERS_PARALLELISM': 'false',
                               'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                               'TRITON_CACHE_DIR': str(run_dir / 'runtime_cache/triton'),
                               'XDG_CACHE_HOME': str(run_dir / 'runtime_cache/xdg'),
                               'MPLCONFIGDIR': str(run_dir / 'runtime_cache/matplotlib')}
                command = worker_command(task, run_dir, threads)
                status.update(current_task=task, log=str(logfile), command=command, worker_pid=None)
                save()
                # Invoke even previously completed tasks so the worker revalidates
                # cache/model fingerprints before resuming its measured conditions.
                with logfile.open('a') as stream:
                    child = subprocess.Popen(command, cwd=ROOT, env=environment,
                                             stdout=stream, stderr=subprocess.STDOUT)
                    status['worker_pid'] = child.pid
                    save()
                    exit_code = child.wait()
                if exit_code:
                    raise RuntimeError(f'{task}: worker exited {exit_code}; see {logfile}')
                task_status = read_json(run_dir / 'tasks' / task / 'status.json')
                if task_status.get('stage') != 'completed':
                    raise ValueError(task + ': worker did not report completion')
                status['completed_tasks'].append(task)
                status.update(rows=aggregate(status['completed_tasks']), worker_pid=None)
                save()
            if status['rows'] != 24 or status['completed_tasks'] != list(TASKS):
                raise ValueError('Suite did not produce all 24 current-cache results')
            status.update(stage='completed', finished_at=now(), current_task=None, worker_pid=None)
            save()
        except BaseException as error:
            status.update(stage='failed', finished_at=now(), worker_pid=None,
                          error=str(error), traceback=traceback.format_exc())
            save()
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--run-dir', type=Path)
    args = parser.parse_args()
    if args.gpu < 0 or args.threads < 1:
        parser.error('GPU ID must be nonnegative and threads must be positive')
    run_dir = args.run_dir.resolve() if args.run_dir else None
    if run_dir is not None and run_dir.parent != RUNS.resolve():
        parser.error('Run directory must be directly under ' + str(RUNS))
    if args.status:
        record = ({'run_dir': str(run_dir), 'status': str(run_dir / 'status.json')}
                  if run_dir else read_json(LATEST) if LATEST.exists() else {'stage': 'idle'})
        if record.get('status') and Path(record['status']).exists():
            record['progress'] = read_json(record['status'])
            task = record['progress'].get('current_task')
            if task:
                task_status = Path(record['run_dir']) / 'tasks' / task / 'status.json'
                if task_status.exists():
                    record['worker_progress'] = read_json(task_status)
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return
    run_dir = run_dir or RUNS / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')
    if args.dry_run:
        print(json.dumps({'gpu': args.gpu, 'run_dir': str(run_dir), 'expected_rows': 24,
                          'tasks': list(TASKS), 'backends': list(BACKENDS),
                          'precisions': list(PRECISIONS), 'execution': 'serial',
                          'commands': [worker_command(task, run_dir, args.threads) for task in TASKS]},
                         ensure_ascii=False, indent=2))
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    record = {'run_dir': str(run_dir), 'status': str(run_dir / 'status.json'),
              'queue_log': str(run_dir / 'queue.log'), 'gpu': args.gpu,
              'comparison_csv': str(SUITE / 'comparison.csv')}
    if args.launch:
        session = 'all-node-' + run_dir.name
        command = [PYTHON, '-B', '-u', str(Path(__file__).resolve()), '--gpu', str(args.gpu),
                   '--threads', str(args.threads), '--run-dir', str(run_dir)]
        shell_command = ('exec ' + shlex.join(command) + ' > '
                         + shlex.quote(str(run_dir / 'queue.log')) + ' 2>&1')
        subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(ROOT), shell_command], check=True)
        record.update(session=session, launched_at=now())
        atomic_json(LATEST, record)
        print(json.dumps(record, ensure_ascii=False, indent=2))
    else:
        atomic_json(LATEST, record)
        run(run_dir, args.gpu, args.threads)


if __name__ == '__main__':
    main()
