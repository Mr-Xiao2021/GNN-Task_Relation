"""Run a frozen-GNN degree-group observation for one task; device is supplied by the caller."""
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

TASK_NAMES = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'wn18rr')


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def restore_task(params, root):
    """Reuse original graph builders, exact saved supervision and local Arxiv text."""
    import numpy as np
    import torch
    from run.qat.tasks import TaskData
    source = None
    if params.task == 'arxiv':
        text_path = root / 'cache_data/arxiv/ST/processed/texts.pkl'
        if not text_path.is_file():
            raise FileNotFoundError(f'Original offline Arxiv text cache is required: {text_path}')
        stored = torch.load(text_path, map_location='cpu', weights_only=False)
        if not isinstance(stored, (list, tuple)) or len(stored) != 5:
            raise ValueError('Invalid original Arxiv text groups')
        module = importlib.import_module('data.single_graph.arxiv.gen_data')
        original = module.get_node_feature
        # get_data still constructs the original graph, labels, prompts and text ordering.
        # Replace only its unconditional HTTP read with the saved original node strings.
        module.get_node_feature = lambda path: np.asarray(stored[0], dtype=object)
        try:
            task = TaskData(params.task, root, params.seed)
        finally:
            module.get_node_feature = original
        if len(task.texts) != len(stored) or any(list(a) != list(b) for a, b in zip(task.texts, stored)):
            raise ValueError('Reconstructed Arxiv texts differ from the saved original texts')
        source = {'path': str(text_path), 'sha256': file_hash(text_path),
                  'validation': 'all five generated text groups match saved original text exactly'}
    else:
        task = TaskData(params.task, root, params.seed)

    if task.metric == 'auc':
        if params.saved_negative_edges is None:
            raise ValueError('Link task requires checkpoint metadata with fixed negative edges')
        task.split = params.saved_split
        task.negative_edges = params.saved_negative_edges
        for split, indices in task.split.items():
            if torch.as_tensor(task.negative_edges[split]).shape != (len(indices), 2):
                raise ValueError(f'Invalid fixed negative edges for {split}')
        task.topology = task.graph.edge_index[:, torch.as_tensor(task.split['train']).long()]
        task.degree = torch.bincount(task.topology.flatten(), minlength=task.graph.num_nodes)
    else:
        for split, indices in task.split.items():
            if not torch.equal(torch.as_tensor(indices).reshape(-1),
                               torch.as_tensor(params.saved_split[split]).reshape(-1)):
                raise ValueError(f'{params.task}: {split} differs from checkpoint supervision')
    task.offline_text_source = source
    return task


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASK_NAMES, required=True)
    parser.add_argument('--project-root', type=Path)
    parser.add_argument('--cache-root', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--vertices', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--stage', choices=('all', 'encode', 'evaluate', 'verify'), default='all')
    parser.add_argument('--encode-batch-size', type=int, default=8)
    parser.add_argument('--eval-batch-size', type=int, default=8)
    parser.add_argument('--sampling-shard-size', type=int, default=1024)
    parser.add_argument('--repeats', type=int, default=1)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--gpu-memory-gb', type=float, default=12)
    args = parser.parse_args()
    if min(args.encode_batch_size, args.eval_batch_size, args.sampling_shard_size,
           args.repeats, args.threads, args.gpu_memory_gb) <= 0:
        parser.error('Batch sizes, shard size, repeats, threads and memory limit must be positive')
    return args


def main():
    args = parse_args()
    root = (args.project_root or Path(__file__).resolve().parents[4]).resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache_root = (args.cache_root or root / 'run/mix_precision_exp').resolve()
    state = {'state': 'running', 'task': args.task, 'pid': os.getpid(), 'started_at': now()}

    def progress(event):
        state.update(event)
        state['updated_at'] = now()
        atomic_json(output / 'pipeline_status.json', state)
        print(json.dumps({'time': now(), **event}, ensure_ascii=False, default=str), flush=True)

    try:
        progress({'stage': 'loading'})
        import torch
        from gp.utils.utils import set_random_seed
        from run.eval.eval_utils import parse_eval_params
        from encode import DEFAULT_PRECISIONS, encode_all
        from evaluate import run_observation, verify_id_adapter

        torch.set_num_threads(args.threads)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        device = torch.device(args.device)
        if device.type == 'cuda':
            if not torch.cuda.is_available():
                raise RuntimeError('The requested CUDA device is unavailable')
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1, args.gpu_memory_gb * 1024**3 / total), device)
        entry = importlib.import_module(f'run.eval.{args.task}_eval')
        argv = ['--checkpoint', str(args.checkpoint or entry.DEFAULT_CHECKPOINT),
                '--device', str(device), '--batch_size', str(args.eval_batch_size),
                '--llm_b_size', str(args.encode_batch_size), '--num_workers', '0',
                '--test_rep', str(args.repeats)]
        if args.vertices:
            argv += ['--vertices', str(args.vertices)]
        params = parse_eval_params(args.task, entry.DEFAULT_CHECKPOINT, argv)
        params.sampling_shard_size = args.sampling_shard_size
        set_random_seed(params.seed)
        task = restore_task(params, root)
        if int(params.hop) != 2:
            raise ValueError('This observation requires the original two-hop inference')
        manifest = {
            'task': args.task, 'stage': args.stage, 'started_at': state['started_at'],
            'pid': os.getpid(), 'project_root': str(root), 'cache_root': str(cache_root),
            'checkpoint': str(params.checkpoint), 'vertices': str(params.vertices),
            'device': str(device), 'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'),
            'encode_batch_size': args.encode_batch_size, 'eval_batch_size': args.eval_batch_size,
            'sampling_shard_size': args.sampling_shard_size, 'repeats': args.repeats,
            'gpu_memory_limit_gb': args.gpu_memory_gb,
            'nodes': int(task.graph.num_nodes), 'classes': int(params.num_classes),
            'query_counts': task.counts, 'text_group_sizes': [len(x) for x in task.texts],
            'offline_text_source': task.offline_text_source,
            'precision_caches': list(DEFAULT_PRECISIONS), 'conditions': ['a8w8', 'a4w4', 'zero'],
            'grouping': 'descending original degree, original ID tie-break, ten balanced groups',
            'degree_topology': 'training edges' if task.metric == 'auc' or args.task == 'wn18rr' else 'full transductive graph',
            'delta_accuracy': '100 * (FP32 accuracy - intervention accuracy), percentage points',
            'delta_loss': 'intervention mean BCE - FP32 mean BCE',
            'source_sha256': {p.name: file_hash(p) for p in Path(__file__).parent.glob('*.py')},
        }
        atomic_json(output / 'launch_manifest.json', manifest)
        progress({'stage': 'setup', 'nodes': manifest['nodes'], 'queries': task.counts['test']})
        if args.stage in ('all', 'encode'):
            encode_all(params, task, cache_root, progress_callback=progress)
        if args.stage == 'verify':
            result = verify_id_adapter(params, task, cache_root, device=device, samples=4)
            atomic_json(output / 'preflight_adapter_verification.json', result)
        if args.stage in ('all', 'evaluate'):
            progress({'stage': 'degree_interventions'})
            run_observation(params, task, cache_root, output, binning='rank',
                            repeats=args.repeats, progress_callback=progress)
        progress({'state': 'completed', 'stage': args.stage, 'finished_at': now()})
    except BaseException as error:
        progress({'state': 'failed', 'error': str(error), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__':
    main()
