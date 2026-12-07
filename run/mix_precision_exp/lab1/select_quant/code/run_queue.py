"""Launch both GPU lanes in tmux and automatically finish CSVs and figures."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tempfile
from threading import Lock
import traceback
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
SELECT = HERE.parent
ROOT = SELECT.parents[3]
PYTHON = '/data1/xxr_data/new_conda/ofa/bin/python'
sys.path.insert(0, str(HERE))
from experiment import TASKS, BACKENDS, PRECISIONS, atomic_json, atomic_csv, read_json, now


def aggregate(output):
    rows, baselines = [], []
    for backend in BACKENDS:
        backend_rows = []
        for task in TASKS:
            directory = output / backend / task
            path = directory / 'results.csv'
            if path.exists():
                with path.open() as stream:
                    backend_rows.extend(csv.DictReader(stream))
            path = directory / 'baseline.json'
            if path.exists():
                baseline = read_json(path)['baseline']
                baselines.append({'task': task, 'backend': backend, **baseline,
                                  'accuracy_pct': 100 * baseline['accuracy']})
        if backend_rows:
            atomic_csv(output / backend / 'summary.csv', backend_rows)
            rows.extend(backend_rows)
    if rows:
        atomic_csv(output / 'summary.csv', rows)
    if baselines:
        atomic_csv(output / 'baselines.csv', baselines)
    return len(rows), len(baselines)


def publish_results(source, target):
    """Publish only measured CSVs and figures; temporary records stay outside the project."""
    with (source / 'summary.csv').open() as stream:
        rows = list(csv.DictReader(stream))
    keys = {(r['backend'], r['task'], int(r['bin_id']), r['condition']) for r in rows}
    expected = {(b, t, g, p) for b in BACKENDS for t in TASKS for g in range(1, 11) for p in PRECISIONS}
    if len(rows) != 360 or keys != expected:
        raise ValueError('Cannot publish an incomplete result matrix')
    staging = target.with_name('.' + target.name + '.publishing')
    if staging.exists():
        raise FileExistsError(staging)
    staging.mkdir(parents=True)
    for path in source.rglob('*'):
        relative = path.relative_to(source)
        if path.is_file() and path.suffix in ('.csv', '.png', '.pdf') and (
                relative.parts[0] in (*BACKENDS, 'figures') or len(relative.parts) == 1):
            destination = staging / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
    if target.exists():
        if target.is_symlink() or any(f.is_file() and f.suffix not in ('.csv', '.png', '.pdf') for f in target.rglob('*')):
            raise ValueError('Results directory contains files other than CSVs and figures')
        shutil.rmtree(target)
    staging.replace(target)


def run(output, gpus, final_output):
    output.mkdir(parents=True, exist_ok=True)
    with Path('/tmp/select-quant.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        status_path = output / 'queue_status.json'
        status = {'stage': 'running', 'started_at': now(), 'pid': os.getpid(),
                  'precisions': list(PRECISIONS), 'backends': list(BACKENDS),
                  'expected_rows': 360, 'expected_baselines': 12,
                  'completed_tasks': [], 'failed_tasks': [], 'workers': {}, 'gpus': gpus}
        mutex = Lock()

        def save():
            status['updated_at'] = now()
            atomic_json(status_path, status)

        def lane(gpu, tasks):
            for task in tasks:
                try:
                    task_status = output / 'tasks' / task / 'status.json'
                    if task_status.exists() and read_json(task_status).get('stage') == 'completed':
                        with mutex:
                            status['completed_tasks'].append(task)
                            status['rows'], status['baselines'] = aggregate(output)
                            save()
                        continue
                    logfile = output / 'logs' / (task + '.log')
                    logfile.parent.mkdir(parents=True, exist_ok=True)
                    env = {**os.environ, 'CUDA_VISIBLE_DEVICES': str(gpu), 'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
                           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'WANDB_MODE': 'disabled',
                           'TOKENIZERS_PARALLELISM': 'false', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                           'MPLCONFIGDIR': str(output / 'runtime_cache' / task / 'matplotlib'),
                           'TRITON_CACHE_DIR': str(output / 'runtime_cache' / task / 'triton'),
                           'XDG_CACHE_HOME': str(output / 'runtime_cache' / task / 'xdg')}
                    command = [PYTHON, '-B', '-u', str(HERE / 'experiment.py'), '--task', task,
                               '--output', str(output), '--device', 'cuda:0']
                    with logfile.open('a') as stream:
                        child = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
                        with mutex:
                            status['workers'][str(gpu)] = {'task': task, 'pid': child.pid, 'log': str(logfile)}
                            save()
                        code = child.wait()
                    if code:
                        raise RuntimeError(f'{task}: worker exit code {code}; see {logfile}')
                    if read_json(task_status).get('stage') != 'completed':
                        raise ValueError(task + ': worker did not report completion')
                    for backend in BACKENDS:
                        record = read_json(output / backend / task / 'status.json')
                        if record.get('stage') != 'completed' or record.get('rows') != 30 or not record.get('figures_completed'):
                            raise ValueError(task + ': incomplete result/plot for ' + backend)
                    with mutex:
                        status['completed_tasks'].append(task)
                        status['rows'], status['baselines'] = aggregate(output)
                        status['workers'].pop(str(gpu), None)
                        save()
                except BaseException as error:
                    with mutex:
                        status['failed_tasks'].append({'task': task, 'error': str(error), 'traceback': traceback.format_exc()})
                        status['workers'].pop(str(gpu), None)
                        save()
            return True

        save()
        if len(gpus) == 1:
            lanes = [(gpus[0], TASKS)]
        else:
            lanes = [(gpus[0], tuple(t for t in TASKS if t != 'arxiv')), (gpus[1], ('arxiv',))]
        with ThreadPoolExecutor(max_workers=len(lanes)) as pool:
            futures = [pool.submit(lane, gpu, tasks) for gpu, tasks in lanes]
            for future in futures:
                future.result()
        status['rows'], status['baselines'] = aggregate(output)
        if status['failed_tasks']:
            status.update(stage='failed', finished_at=now())
            save()
            raise RuntimeError('Background task failures: ' + str(status['failed_tasks']))
        if status['rows'] != 360 or status['baselines'] != 12:
            status.update(stage='failed', error='Incomplete aggregate results')
            save()
            raise ValueError(status['error'])
        status['stage'] = 'plotting'
        save()
        try:
            from plot import plot_all
            plot_all(output)
            publish_results(output, final_output)
            status.update(stage='completed', figures_completed=True, finished_at=now())
            atomic_json(Path('/tmp/select-quant-latest.json'), {
                'stage': 'completed', 'results': str(final_output), 'rows': 360,
                'baselines': 12, 'finished_at': status['finished_at']})
        except BaseException as error:
            status.update(stage='failed', error=str(error), traceback=traceback.format_exc())
            raise
        finally:
            save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--gpus', type=int, nargs='+', default=[0, 1])
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--work-dir', type=Path)
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if args.status:
        path = Path('/tmp/select-quant-latest.json')
        record = read_json(path) if path.exists() else {'stage': 'idle', 'results': str(SELECT / 'results')}
        if not path.exists() and (SELECT / 'results/summary.csv').exists():
            with (SELECT / 'results/summary.csv').open() as stream:
                record.update(stage='completed', rows=len(list(csv.DictReader(stream))))
        if record.get('status') and Path(record['status']).exists():
            record['progress'] = read_json(record['status'])
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return
    if not 1 <= len(args.gpus) <= 2 or len(set(args.gpus)) != len(args.gpus):
        parser.error('Specify one or two different GPU IDs')
    final_output = (args.output or SELECT / 'results').resolve()
    if final_output in (SELECT, HERE, SELECT / 'inputs') or HERE in final_output.parents or SELECT / 'inputs' in final_output.parents:
        parser.error('Results must not overwrite code or fixed inputs')
    if args.dry_run:
        print(json.dumps({'results': str(final_output), 'gpus': args.gpus,
                          'tasks': list(TASKS), 'precisions': list(PRECISIONS),
                          'expected_rows': 360, 'temporary_records': '/tmp/select-quant-*'}, indent=2))
        return
    output = args.work_dir.resolve() if args.work_dir else Path(tempfile.mkdtemp(prefix='select-quant-'))
    if output.parent != Path('/tmp') or not output.name.startswith('select-quant-'):
        parser.error('Work directory must be /tmp/select-quant-*')
    if args.launch:
        output.mkdir(parents=True, exist_ok=True)
        session = output.name
        command = [PYTHON, '-B', '-u', str(__file__), '--output', str(final_output), '--work-dir', str(output),
                   '--gpus', *(str(g) for g in args.gpus)]
        shell_command = 'exec ' + shlex.join(command) + ' > ' + shlex.quote(str(output / 'queue.log')) + ' 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(ROOT), shell_command], check=True)
        record = {'session': session, 'stage': 'running', 'results': str(final_output), 'gpus': args.gpus,
                  'status': str(output / 'queue_status.json'), 'queue_log': str(output / 'queue.log')}
        atomic_json(Path('/tmp/select-quant-latest.json'), record)
        print(json.dumps(record, indent=2))
    else:
        run(output, args.gpus, final_output)
        shutil.rmtree(output)


if __name__ == '__main__':
    main()
