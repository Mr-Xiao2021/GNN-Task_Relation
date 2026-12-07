"""Encode and validate replacement balanced PTQ caches in a background queue."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import traceback
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
MIX = HERE.parent
PYTHON = '/data1/xxr_data/new_conda/ofa/bin/python'
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv')
PRECISIONS = {'a8w8': (8, 8), 'a8w4': (8, 4), 'a4w4': (4, 4)}


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def validate_cache(cache_path, state_path, fp32_path, task, precision):
    """Validate complete payload/state pairs and unmodified FP32 auxiliary groups."""
    import torch
    # 将暂存特征表与正式目录中的冻结状态和 FP32 基准配对，发布记录保存特征表、状态文件各自的 SHA-256。
    payload = torch.load(cache_path, map_location='cpu', weights_only=False)
    state = torch.load(state_path, map_location='cpu', weights_only=False)
    fp32 = torch.load(fp32_path, map_location='cpu', weights_only=False)
    meta = payload['metadata']
    bits = PRECISIONS[precision]
    if payload.get('task') != task or payload.get('fields') != fp32['fields']:
        raise ValueError(f'{task}/{precision}: wrong task or text groups')
    if (meta.get('abits'), meta.get('wbits')) != bits or meta.get('precision') != precision:
        raise ValueError(f'{task}/{precision}: wrong bit widths')
    if meta.get('auxiliary_precision') != 'fp32':
        raise ValueError('Auxiliary groups must remain FP32')
    if meta.get('node_precision_scope') != 'all_original_nodes':
        raise ValueError('Every original node must use the named cache precision')
    if meta.get('quant_state_sha256') != sha256(state_path):
        raise ValueError('Cache and quantizer state do not match')
    if not torch.equal(payload['node_ids'], fp32['node_ids']):
        raise ValueError('Native node IDs changed')
    groups = payload['features']
    if len(groups) != len(fp32['features']):
        raise ValueError('Feature groups missing')
    for i, (values, reference) in enumerate(zip(groups, fp32['features'])):
        if (values.dtype != torch.float32 or values.shape != reference.shape
                or not bool(torch.isfinite(values).all())):
            raise ValueError(f'Invalid feature group {i}')
        if i and not torch.equal(values, reference):
            raise ValueError(f'Auxiliary feature group {i} changed')
    effective = state['effective_state']
    if (effective.get('abits'), effective.get('wbits')) != bits:
        raise ValueError('Effective quantizer has incorrect bit widths')
    if (effective.get('variant') != 'balanced_token_dynamic'
            or not effective.get('dynamic_linear') or effective.get('dynamic_probability')
            or not effective.get('input_scales')):
        raise ValueError('Missing balanced token quantization configuration')
    for key, expected_bits in (('activations', bits[0]), ('weights', bits[1])):
        if not effective.get(key) or any(s['bits'] != expected_bits for s in effective[key].values()):
            raise ValueError(f'Incorrect {key} quantizer sites')
    return {'task': task, 'precision': precision, 'node_count': len(groups[0]),
            'embedding_dim': groups[0].shape[1], 'cache_sha256': sha256(cache_path),
            'state_sha256': sha256(state_path), 'cache_bytes': cache_path.stat().st_size,
            'state_bytes': state_path.stat().st_size, 'auxiliaries_match_fp32': True,
            'uniform_node_precision': True}


def run(run_dir, device):
    run_dir.mkdir(parents=True, exist_ok=True)
    # 所有批次共用这把锁。持锁队列独占公共特征表和 latest.json 的发布操作。
    with (HERE / 'run' / 'queue.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_locked(run_dir.resolve(), device)


def run_locked(run_dir, device):
    status_path = run_dir / 'status.json'
    latest = {'run_dir': str(run_dir), 'status': str(status_path)}
    if os.environ.get('NODE_QUANT_QUEUE_SESSION'):
        latest.update(session=os.environ['NODE_QUANT_QUEUE_SESSION'],
                      gpu=int(os.environ['CUDA_VISIBLE_DEVICES']), queue_log=str(run_dir / 'queue.log'))
    status = json.loads(status_path.read_text()) if status_path.exists() else {
        'started_at': now(), 'completed_tasks': [], 'published': [], 'failed_tasks': [],
        'task_order': list(TASKS), 'precisions': list(PRECISIONS),
        'expected_cache_count': len(TASKS) * len(PRECISIONS),
        'method': 'balanced_token_dynamic', 'balance_alpha': 0.5,
        'auxiliary_precision': 'fp32'}
    if status.get('precisions') != list(PRECISIONS):
        raise ValueError('Queue precision configuration changed; use a new run directory')

    def progress(stage, **fields):
        status.update(stage=stage, pid=os.getpid(), updated_at=now(), **fields)
        save_json(status_path, status)
        print(json.dumps({'time': now(), 'stage': stage, **fields}, ensure_ascii=False), flush=True)

    try:
        status.pop('error', None)
        progress('running', device=device)
        for task in TASKS:
            dataset = task.split('_', 1)[0]
            if task in status['completed_tasks']:
                # 续跑时复核该任务各档特征表和冻结状态的文件哈希，全部相符才跳过编码。
                for precision in PRECISIONS:
                    target = MIX / precision / dataset / f'{task}.pt'
                    record = next(r for r in status['published'] if r['task'] == task and r['precision'] == precision)
                    if sha256(target) != record['cache_sha256'] or sha256(target.with_name(f'{task}_quant_state.pt')) != record['state_sha256']:
                        raise ValueError(f'Published cache changed: {task}/{precision}')
                continue
            progress('encoding', current_task=task)
            log_path = run_dir / 'logs' / f'{task}.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            command = [PYTHON, '-B', '-u', str(HERE / 'run' / 'worker.py'), '--run-dir', str(run_dir),
                       '--task', task, '--device', device]
            with log_path.open('a') as log:
                process = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
                progress('encoding', current_task=task, worker_pid=process.pid, log=str(log_path))
                exit_code = process.wait()
            if exit_code:
                raise RuntimeError(f'{task}: worker exited {exit_code}; see {log_path}')
            progress('validating', current_task=task, worker_pid=None)
            # 先检查该任务所有精度的暂存表，全部通过后再替换第一张正式表。
            records = []
            for precision in PRECISIONS:
                staged = run_dir / 'staging' / precision / dataset / f'{task}.pt'
                target = MIX / precision / dataset / f'{task}.pt'
                target_state = target.with_name(f'{task}_quant_state.pt')
                fp32 = MIX / 'fp32' / dataset / f'{task}.pt'
                record = validate_cache(staged, target_state, fp32, task, precision)
                records.append((record, staged, target, target_state))
            progress('publishing', current_task=task)
            # 先把 latest.json 指向处于 publishing 阶段的状态文件，读取器只接受 completed 批次。
            save_json(HERE / 'latest.json', latest)
            for record, staged, target, target_state in records:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(staged, target)
                record['path'] = str(target)
                record['state_path'] = str(target_state)
                record['published_at'] = now()
                status['published'] = [r for r in status['published']
                                       if (r['task'], r['precision']) != (task, record['precision'])]
                status['published'].append(record)
                save_json(status_path, status)
            # 最后一档发布成功后才标记任务完成。中途退出时，续跑会重新编码并替换该任务的全部档位。
            status['completed_tasks'].append(task)
            progress('task_completed', current_task=None, completed_cache_count=len(status['published']))
        progress('completed', current_task=None, worker_pid=None, finished_at=now())
        save_json(HERE / 'latest.json', latest)
    except BaseException as error:
        progress('failed', error=str(error), worker_pid=None)
        traceback.print_exc()
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    # 默认在 log/<时间戳>/ 中保存状态、日志与暂存表，传入同一目录即可续跑。
    log_dir = HERE / 'log'
    run_dir = (args.run_dir or log_dir / datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S')).resolve()
    if log_dir not in run_dir.parents:
        raise ValueError(f'Run directory must be under {log_dir}')
    if args.launch:
        if not (HERE / 'run' / 'worker.py').is_file():
            raise FileNotFoundError('Encoding worker is not installed')
        import shlex
        run_dir.mkdir(parents=True, exist_ok=True)
        session = 'balanced-cache-' + run_dir.name
        env = {'NODE_QUANT_QUEUE_SESSION': session, 'CUDA_VISIBLE_DEVICES': str(args.gpu),
               'OMP_NUM_THREADS': '4', 'MKL_NUM_THREADS': '4',
               'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'WANDB_MODE': 'disabled',
               'TOKENIZERS_PARALLELISM': 'false', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
               'TRITON_CACHE_DIR': str(run_dir / 'runtime_cache' / 'triton'),
               'XDG_CACHE_HOME': str(run_dir / 'runtime_cache' / 'xdg'),
               'MPLCONFIGDIR': str(run_dir / 'runtime_cache' / 'matplotlib'), 'PYTHONUNBUFFERED': '1'}
        command = ['env', *(f'{key}={value}' for key, value in env.items()), PYTHON, '-B', '-u',
                   str(__file__), '--run-dir', str(run_dir), '--device', 'cuda:0']
        shell_command = 'exec ' + shlex.join(command) + ' >> ' + shlex.quote(str(run_dir / 'queue.log')) + ' 2>&1'
        subprocess.run(['tmux', 'new-session', '-d', '-s', session, '-c', str(ROOT), shell_command], check=True)
        latest = {'session': session, 'run_dir': str(run_dir), 'gpu': args.gpu,
                  'status': str(run_dir / 'status.json'), 'queue_log': str(run_dir / 'queue.log')}
        print(json.dumps(latest, indent=2))
    else:
        run(run_dir, args.device)


if __name__ == '__main__':
    main()
