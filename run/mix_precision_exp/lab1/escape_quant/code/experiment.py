"""Evaluate the three published precision tiers on the fixed select_quant test graphs."""
import argparse
import datetime as dt
import csv
import fcntl
import json
import os
from pathlib import Path
import sys
import traceback

for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                   'WANDB_MODE': 'disabled', 'TOKENIZERS_PARALLELISM': 'false',
                   'CUBLAS_WORKSPACE_CONFIG': ':4096:8'}.items():
    os.environ.setdefault(key, value)

TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'wn18rr')


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def atomic_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def reference_baseline(lab, task_name, expected):
    """The fixed-input config pins the prediction counts and the published FP32 row supplies BCE."""
    path = lab / 'select_quant/results/baselines.csv'
    with path.open(newline='') as stream:
        row, = (r for r in csv.DictReader(stream) if r['backend'] == 'rgcn' and r['task'] == task_name)
    metrics = {name: float(row[name]) for name in ('accuracy', 'loss', 'loss_sum')}
    metrics.update({name: int(row[name]) for name in ('correct', 'total', 'loss_count')})
    if row.get('auc'):
        metrics['auc'] = float(row['auc'])
    if any(metrics.get(key) != value for key, value in expected.items()):
        raise ValueError(f'FP32 results differ from fixed-input reference for {task_name}')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--project-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--gpu-memory-gb', type=float, default=12)
    args = parser.parse_args()
    if args.threads < 1 or args.gpu_memory_gb <= 0:
        parser.error('Thread count and memory limit must be positive')
    root = (args.project_root or Path(__file__).resolve().parents[5]).resolve()
    lab = root / 'run/mix_precision_exp/lab1'
    sys.path[:0] = [str(root), str(lab / 'select_quant/code/multitask')]
    os.chdir(root)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    lock = (output / '.run.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    status = {'task': args.task, 'strategy': 'escape_quant', 'state': 'running',
              'pid': os.getpid(), 'started_at': now(), 'conditions_total': 30}

    def progress(event):
        status.update(event)
        status['updated_at'] = now()
        atomic_json(output / 'pipeline_status.json', status)
        print(json.dumps({'time': now(), **event}, ensure_ascii=False, default=str), flush=True)

    try:
        progress({'stage': 'loading_reference'})
        import torch
        from run.mix_precision_exp.lab1.select_quant.code.experiment import prepare
        from run.mix_precision_exp.lab1.escape_quant.code import tasks
        from escape_eval import run_escape

        device = torch.device(args.device)
        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('Requested CUDA device is unavailable')
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1, args.gpu_memory_gb * 1024**3 / total), device)
        context = prepare(args.task, device, lambda stage: progress({'stage': stage}), task_module=tasks)
        baseline = reference_baseline(lab, args.task, context['historical_rgcn'])
        run_escape(context, baseline, output, progress_callback=progress)
        progress({'state': 'completed', 'stage': 'complete', 'finished_at': now()})
    except BaseException as error:
        progress({'state': 'failed', 'error': str(error), 'traceback': traceback.format_exc()})
        raise
    finally:
        lock.close()


if __name__ == '__main__':
    main()
