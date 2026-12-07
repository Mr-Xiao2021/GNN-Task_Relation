"""Evaluate the published three-tier node features for the selected TopoTask tasks."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import threading
import time
import traceback

HERE = Path(__file__).resolve().parent
PTQ = HERE.parent
ROOT = PTQ.parents[4]
sys.path.insert(0, str(HERE))
from summarize import TASKS, BACKENDS, ALPHAS, summarize, validate_completed_task
from artifacts import atomic_json, now

SESSION = 'topotask-mixed'
PYTHON = '/data1/xxr_data/new_conda/ofa/bin/python'


def worker_command(args, task):
    return [args.python, '-B', '-u', str(HERE/'worker.py'), '--task', task]


def worker_environment(gpu):
    environment = os.environ.copy()
    environment.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='2', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
                       WANDB_MODE='disabled', TOKENIZERS_PARALLELISM='false',
                       PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1',
                       CUBLAS_WORKSPACE_CONFIG=':4096:8',
                       TRITON_CACHE_DIR=str(HERE/'runtime_cache/triton'),
                       XDG_CACHE_HOME=str(HERE/'runtime_cache/xdg'),
                       MPLCONFIGDIR=str(HERE/'runtime_cache/matplotlib'))
    return environment


def terminate_child(child, grace_seconds=15):
    if child is None or child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        child.wait(timeout=grace_seconds)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.wait(timeout=5)


def run_queue(args):
    logs = HERE/'logs'
    logs.mkdir(parents=True, exist_ok=True)
    with (HERE/'.queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stopped = threading.Event()
        stop_signal = {}
        def handle_stop(signum, frame):
            stop_signal['signal'] = signum
            stopped.set()
        for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, handle_stop)
        state = dict(state='running', session=SESSION, pid=os.getpid(), gpu=args.gpu,
                     started_at=now(), updated_at=now(), task_order=args.tasks,
                     backend_order=list(BACKENDS), alpha_percent=list(ALPHAS),
                     completed_tasks=[], failed_tasks=[], current_task=None, worker_pid=None,
                     expected_mixed_rows=len(args.tasks)*len(BACKENDS)*len(ALPHAS),
                     expected_baseline_rows=len(args.tasks)*len(BACKENDS)*2,
                     quantization_method='balanced_token_dynamic')
        child = None
        def refresh():
            snapshot = summarize()
            selected = [row for row in snapshot['tasks'] if row['task'] in args.tasks]
            state.update(updated_at=now(), mixed_rows=sum(r['mixed_rows'] for r in selected),
                         baseline_rows=sum(r['baseline_rows'] for r in selected))
            atomic_json(HERE/'queue_status.json', state)
        try:
            refresh()
            environment = worker_environment(args.gpu)
            for task in args.tasks:
                if stopped.is_set():
                    break
                command = worker_command(args, task)
                state.update(current_task=task, command=command, worker_pid=None)
                refresh()
                with (logs/f'{task}.log').open('a') as log:
                    log.write(f'\n{now()} Starting {shlex.join(command)}\n')
                    log.flush()
                    child = subprocess.Popen(command, cwd=ROOT, env=environment,
                                             stdout=log, stderr=subprocess.STDOUT,
                                             start_new_session=True)
                    state['worker_pid'] = child.pid
                    refresh()
                    refreshed_at = time.monotonic()
                    while child.poll() is None:
                        if stopped.wait(1):
                            terminate_child(child)
                            break
                        if time.monotonic() - refreshed_at >= 10:
                            refresh()
                            refreshed_at = time.monotonic()
                    code = child.returncode
                    child = None
                state.update(worker_pid=None, last_exit_code=code)
                if stopped.is_set():
                    break
                error = None
                if code == 0:
                    try:
                        completion = validate_completed_task(HERE/'results'/task)
                    except Exception as exc:
                        error = f'Worker exited 0 but output verification failed: {exc}'
                else:
                    error = f'Worker exited {code}'
                if error is None:
                    state['completed_tasks'].append(task)
                else:
                    state['failed_tasks'].append(task)
                    completion = {'error': error}
                atomic_json(logs/f'{task}_exit.json', dict(task=task, exit_code=code,
                            finished_at=now(), **completion))
                refresh()
                print(f'{now()} {task}: exit={code}, {completion}', flush=True)
            if stopped.is_set():
                state.update(state='stopped_by_user', stop_signal=stop_signal.get('signal'), stopped_at=now())
            else:
                state.update(state='failed' if state['failed_tasks'] else 'completed',
                             current_task=None, finished_at=now())
            refresh()
            return 130 if stopped.is_set() else int(bool(state['failed_tasks']))
        except BaseException:
            terminate_child(child)
            state.update(state='failed', worker_pid=None, updated_at=now(), error=traceback.format_exc())
            atomic_json(HERE/'queue_status.json', state)
            raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=list(TASKS))
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--python', default=PYTHON)
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--stop', action='store_true')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args()
    if len(args.tasks) != len(set(args.tasks)):
        parser.error('Duplicate tasks are not supported')
    if args.gpu < 0:
        parser.error('GPU must be nonnegative')
    if args.dry_run:
        print(json.dumps(dict(session=SESSION, gpu=args.gpu,
                              tasks=args.tasks, alpha_percent=list(ALPHAS),
                              commands=[worker_command(args, task) for task in args.tasks]), indent=2))
        return 0
    if args.stop:
        subprocess.run(['tmux', 'send-keys', '-t', SESSION, 'C-c'], check=True)
        return 0
    if args.launch:
        for path in (HERE/'worker.py', Path(args.python)):
            if not path.is_file():
                raise FileNotFoundError(path)
        if subprocess.run(['tmux', 'has-session', '-t', SESSION], capture_output=True).returncode == 0:
            raise RuntimeError(f'tmux session {SESSION} already exists')
        (HERE/'logs').mkdir(parents=True, exist_ok=True)
        command = [sys.executable, '-B', str(Path(__file__).resolve()), '--gpu', str(args.gpu), '--python', args.python, '--tasks', *args.tasks]
        shell = shlex.join(command)+' >> '+shlex.quote(str(HERE/'logs/queue.log'))+' 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', SESSION, '-c', str(ROOT), shell], check=True)
        print(f'Started {SESSION}, GPU {args.gpu}; status: {HERE/"queue_status.json"}')
        return 0
    return run_queue(args)


if __name__ == '__main__':
    raise SystemExit(main())
