"""Evaluate full ordinary-node A8W8 encoding on a completed Lab 1 test sample."""
import argparse
import datetime as dt
import hashlib
import importlib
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--project-root', type=Path)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--cache-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--gpu-memory-gb', type=float, default=12)
    args = parser.parse_args()
    if args.threads < 1 or args.gpu_memory_gb <= 0:
        parser.error('Thread count and memory limit must be positive')
    root = (args.project_root or Path(__file__).resolve().parents[4]).resolve()
    lab = root / 'run/mix_precision_exp/lab1'
    sys.path[:0] = [str(root), str(lab / 'multitask'), str(lab / 'escape_quant')]
    os.chdir(root)
    source = (args.source or lab / 'results' / (
        'cora_node_rank_20261113' if args.task == 'cora_node'
        else 'five_tasks_20261113/' + args.task)).resolve()
    cache_root = (args.cache_root or root / 'run/mix_precision_exp').resolve()
    output = args.output.resolve()
    if output == source:
        raise ValueError('uniform_quant requires a separate output directory')
    output.mkdir(parents=True, exist_ok=True)
    status = {'task': args.task, 'strategy': 'uniform_quant', 'condition': 'a8w8',
              'state': 'running', 'pid': os.getpid(), 'started_at': now(), 'conditions_total': 1}

    def progress(event):
        status.update(event)
        status['updated_at'] = now()
        atomic_json(output / 'pipeline_status.json', status)
        print(json.dumps({'time': now(), **event}, ensure_ascii=False, default=str), flush=True)

    try:
        progress({'stage': 'loading_reference'})
        import torch
        from gp.utils.utils import set_random_seed
        from run.eval.eval_utils import parse_eval_params
        from run_task import restore_task
        from uniform_eval import run_uniform

        launch = json.loads((source / 'launch_manifest.json').read_text())
        if launch['task'] != args.task:
            raise ValueError('Source task does not match requested task')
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
        entry = importlib.import_module(f'run.eval.{args.task}_eval')
        argv = ['--checkpoint', launch['checkpoint'], '--vertices', launch['vertices'],
                '--device', str(device), '--batch_size', str(launch['eval_batch_size']),
                '--llm_b_size', str(launch['encode_batch_size']), '--num_workers', '0',
                '--test_rep', str(launch['repeats'])]
        params = parse_eval_params(args.task, entry.DEFAULT_CHECKPOINT, argv)
        params.sampling_shard_size = launch.get('sampling_shard_size', 1024)
        set_random_seed(params.seed)
        task = restore_task(params, root)
        atomic_json(output / 'launch_manifest.json', {
            'task': args.task, 'strategy': 'uniform_quant', 'condition': 'a8w8',
            'source': str(source), 'cache_root': str(cache_root), 'started_at': status['started_at'],
            'pid': os.getpid(), 'device': str(device),
            'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'threads': args.threads, 'gpu_memory_limit_gb': args.gpu_memory_gb,
            'eval_batch_size': params.eval_batch_size, 'encode_batch_size': params.llm_b_size,
            'repeats': params.test_rep, 'nodes': int(task.graph.num_nodes),
            'classes': int(params.num_classes), 'query_counts': task.counts,
            'ordinary_node_precision': 'a8w8', 'auxiliary_precision': 'fp32', 'gnn_precision': 'fp32',
            'delta_acc': '100 * (all-FP32 accuracy - intervention accuracy), percentage points',
            'delta_loss': 'intervention mean BCE - all-FP32 mean BCE',
            'source_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                              for p in (Path(__file__), Path(__file__).with_name('uniform_eval.py'))},
        })
        run_uniform(params, task, cache_root, source, output, progress_callback=progress)
        progress({'state': 'completed', 'stage': 'complete', 'finished_at': now()})
    except BaseException as error:
        progress({'state': 'failed', 'error': str(error), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
