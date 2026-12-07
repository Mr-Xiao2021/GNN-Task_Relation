"""Evaluate all native vertices with current A8W8/A4W4 text caches and FP32 GNNs."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import fcntl
import gc
import json
from importlib import import_module
import math
import os
from pathlib import Path
import sys
import time
import traceback
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[1]
ROOT = LAB.parents[2]
MIX = ROOT / 'run/mix_precision_exp'
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
for key, value in {
    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'WANDB_MODE': 'disabled',
    'TOKENIZERS_PARALLELISM': 'false', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
    'TRITON_CACHE_DIR': '/tmp/all-node-triton', 'XDG_CACHE_HOME': '/tmp/all-node-xdg',
}.items():
    os.environ.setdefault(key, value)

PRECISIONS = ('a8w8', 'a4w4')
BACKENDS = ('rgcn', 'rgat')
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv')


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def require(value, message):
    if not value:
        raise ValueError(message)


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_csv(path, row):
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(row))
        writer.writeheader()
        writer.writerow(row)
    temporary.replace(path)


def result_dir(precision, backend, task):
    directory = LAB / ('all_' + precision)
    return directory / ('results' if backend == 'rgcn' else 'rgat/results') / task


def load_caches(bundle):
    import torch
    from run.mix_precision_exp.lab3.data import _json_fingerprint, file_sha256
    publisher = import_module('run.mix_precision_exp.node-llm-quant.run.worker')

    task = bundle['params'].task
    fp32_info = bundle['provenance']['features']
    fp32 = torch.load(fp32_info['path'], map_location='cpu', weights_only=False)
    require(torch.equal(torch.cat(fp32['features']), bundle['features']), 'FP32 table differs')
    refresh_path = MIX / 'node-llm-quant/latest.json'
    status_path = Path(read_json(refresh_path)['status'])
    status = read_json(status_path)
    require(status['stage'] == 'completed' and status['completed_cache_count'] == 18
            and status['method'] == 'balanced_token_dynamic', 'Cache refresh is incomplete')
    records = {(r['task'], r['precision']): r for r in status['published']}
    require(len(records) == 18, 'Cache publication records are incomplete or duplicated')
    nodes = {}
    files = {'fp32': fp32_info}
    for precision in PRECISIONS:
        path = MIX / precision / task.split('_', 1)[0] / (task + '.pt')
        state_path = path.with_name(task + '_quant_state.pt')
        record = records[task, precision]
        require(path.resolve() == Path(record['path']).resolve()
                and state_path.resolve() == Path(record['state_path']).resolve(), 'Cache path differs')
        require(file_sha256(path) == record['cache_sha256']
                and file_sha256(state_path) == record['state_sha256'], 'Published cache/state changed')
        payload = torch.load(path, map_location='cpu', weights_only=False)
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        metadata = payload['metadata']
        publisher.validate_cache(payload, state, fp32, precision, task,
                                 metadata['identity_sha256'], record['state_sha256'])
        spec = metadata['identity']['balanced_ptq_refresh']
        require(spec['fp32_identity_sha256'] == fp32_info['identity_sha256']
                and spec['fp32_file_sha256'] == fp32_info['sha256'], 'Different FP32 encoder source')
        require(spec['method'] == 'balanced_token_dynamic' and spec['balance_alpha'] == 0.5
                and spec['node_precision_scope'] == 'all_original_nodes', 'Unexpected cache method/scope')
        require(publisher.matches_calibration_source(spec['implementation_sha256']['quantization']),
                'Unexpected calibration source for published cache')
        require(metadata['identity_sha256'] == _json_fingerprint(metadata['identity']),
                'Cache identity is inconsistent')
        nodes[precision] = payload['features'][0]
        files[precision] = {
            'path': str(path), 'sha256': record['cache_sha256'], 'bytes': path.stat().st_size,
            'identity_sha256': metadata['identity_sha256'],
            'quant_state_sha256': record['state_sha256'],
            'effective_state_sha256': metadata['effective_state_sha256'],
            'method': metadata['variant'], 'node_precision_scope': metadata['node_precision_scope'],
        }
        del payload, state
    return nodes, files, {'path': str(status_path), 'sha256': file_sha256(status_path)}


def validate_baseline(measured, reference):
    require(measured['total'] == reference['total'] and measured['correct'] == reference['correct'],
            'Fresh FP32 prediction counts do not match the fixed test baseline')
    if reference.get('auc') is not None:
        require(math.isclose(measured['auc'], reference['auc'], abs_tol=1e-6, rel_tol=0),
                'Fresh FP32 AUC differs from the fixed test baseline')


def measure(bundle, model, table, device, progress, backend, condition):
    import torch
    import torch.nn.functional as F
    from torchmetrics.functional.classification import binary_auroc
    from run.mix_precision_exp.lab3.data import iter_batches

    expected = bundle['config']['query_count']
    correct = total = loss_count = 0
    loss_sum = 0.0
    probabilities, targets = [], []
    started = last_progress = time.monotonic()
    fp32 = bundle['features']
    bundle['features'] = table
    progress('inference', backend=backend, condition=condition, queries_done=0, queries_total=expected)
    try:
        with torch.inference_mode():
            for repeat, index, batch in iter_batches(bundle):
                require(repeat == 0, 'Expected a single full-test repeat')
                batch = batch.to(device)
                classes = bundle['params'].num_classes
                logits = model(batch).reshape(-1, classes)
                truth = batch.y.reshape(-1).long()
                binary = batch.bin_labels[batch.true_nodes_mask].reshape(-1).to(logits.dtype)
                require(logits.shape[0] == truth.numel() == batch.num_graphs
                        and binary.numel() == logits.numel(), 'Incomplete query/class predictions')
                require(bool(torch.isfinite(logits).all()), 'Non-finite model logits')
                require(torch.equal(binary.reshape_as(logits), F.one_hot(truth, classes).to(logits.dtype)),
                        'Stored BCE labels differ from class labels')
                correct += int((logits.argmax(-1) == truth).sum())
                total += truth.numel()
                loss_sum += F.binary_cross_entropy_with_logits(
                    logits.reshape(-1), binary, reduction='none').double().sum().item()
                loss_count += binary.numel()
                if bundle['params'].metric_name == 'auc':
                    probabilities.append(logits.softmax(-1)[:, 1].cpu())
                    targets.append(truth.cpu())
                if time.monotonic() - last_progress >= 15 or total == expected:
                    progress('inference', backend=backend, condition=condition, queries_done=total,
                             queries_total=expected, batch=index + 1, elapsed_seconds=time.monotonic() - started)
                    last_progress = time.monotonic()
    finally:
        bundle['features'] = fp32
    require(total == expected and loss_count == total * bundle['params'].num_classes,
            'Evaluation does not cover the complete test set')
    result = {'accuracy': correct / total, 'loss': loss_sum / loss_count,
              'correct': correct, 'total': total, 'loss_sum': loss_sum,
              'loss_count': loss_count, 'seconds': time.monotonic() - started}
    if probabilities:
        result['auc'] = float(binary_auroc(torch.cat(probabilities), torch.cat(targets)))
    return result


def run(args, progress):
    import torch
    from run.mix_precision_exp.lab3 import data, rgat_data
    from run.cora_node_train import build_model as build_rgcn
    from run.rgat_train.model import build_model as build_rgat

    device = torch.device(args.device)
    for backend in BACKENDS:
        progress('loading_fixed_inputs', backend=backend)
        bundle = (data if backend == 'rgcn' else rgat_data).load_task(args.task)
        require(len(bundle['graph_repeats']) == 1, 'Expected exactly one fixed test repeat')
        progress('validating_current_caches', backend=backend)
        nodes, files, refresh = load_caches(bundle)
        if args.check_inputs:
            progress('inputs_verified', backend=backend, cache_files=files)
            del bundle, nodes
            continue
        node_count = bundle['provenance']['features']['group_sizes'][0]
        dependencies = [Path(__file__), LAB / 'common/all_node_queue.py',
                        MIX / 'lab3/data.py', MIX / 'lab3/rgat_data.py',
                        ROOT / 'run/cora_node_train.py', ROOT / 'run/rgat_train/model.py',
                        ROOT / 'models/model.py', ROOT / 'gp/nn/layer/pyg.py',
                        ROOT / 'gp/nn/models/GNN.py', ROOT / 'gp/nn/models/util_model.py',
                        MIX / 'node-llm-quant/run/worker.py', LAB / 'select_quant/code/multitask/encode.py']
        identity = {'schema': 2, 'task': args.task, 'backend': backend,
                    'precisions': list(PRECISIONS), 'features': files, 'refresh': refresh,
                    'fixed_inputs': bundle['provenance'], 'sampling_sha256': bundle['config']['sampling_sha256'],
                    'quantizer': 'balanced_token_dynamic', 'node_precision_scope': 'all_original_nodes',
                    'auxiliary_precision': 'fp32', 'gnn_precision': 'fp32', 'tf32_enabled': False,
                    'transformer_instantiated': False, 'device': str(device),
                    'visible_devices': os.environ.get('CUDA_VISIBLE_DEVICES'), 'threads': args.threads,
                    'code_sha256': {str(p.relative_to(ROOT)): data.file_sha256(p) for p in dependencies}}
        fingerprint = data._json_fingerprint(identity)
        state_path = args.work_dir / (backend + '.json')
        state = read_json(state_path) if state_path.is_file() else {}
        if state.get('fingerprint') != fingerprint:
            state = {'fingerprint': fingerprint, 'baseline': None, 'rows': {}}
            atomic_json(state_path, state)
        require(set(state['rows']).issubset(PRECISIONS), 'Unexpected saved precision')
        model = (build_rgcn if backend == 'rgcn' else build_rgat)(bundle['params'], device)
        model.load_state_dict(bundle['state'], strict=True)
        model.float().eval().requires_grad_(False)
        require(all(p.dtype == torch.float32 for p in model.parameters()), 'GNN must remain FP32')
        if backend == 'rgat':
            require(model.architecture_config == bundle['provenance']['architecture'], 'RGAT architecture changed')
        del bundle['state']
        if state['baseline'] is None:
            state['baseline'] = measure(bundle, model, bundle['features'], device, progress, backend, 'fp32')
            validate_baseline(state['baseline'], bundle['reference'])
            atomic_json(state_path, state)
        baseline = state['baseline']
        validate_baseline(baseline, bundle['reference'])
        for precision in PRECISIONS:
            output = result_dir(precision, backend, args.task)
            output.mkdir(parents=True, exist_ok=True)
            condition_fingerprint = data._json_fingerprint({'inputs': fingerprint, 'condition': precision})
            manifest = {**identity, 'condition': precision, 'fingerprint': condition_fingerprint}
            if precision not in state['rows']:
                table = bundle['features'].clone()
                require(nodes[precision].shape == table[:node_count].shape, 'Native cache shape differs')
                table[:node_count] = nodes[precision]
                require(torch.equal(table[node_count:], bundle['features'][node_count:]),
                        'Auxiliary and edge features changed')
                measured = measure(bundle, model, table, device, progress, backend, precision)
                del table
                state['rows'][precision] = {
                    'task': args.task, 'backend': backend, 'strategy': 'all_' + precision,
                    'condition': precision, 'repeat': 0, 'sampling_seed': bundle['params'].seed + 10000,
                    'node_count': node_count, 'quantized_node_count': node_count,
                    'baseline_accuracy': baseline['accuracy'], 'condition_accuracy': measured['accuracy'],
                    'baseline_accuracy_pct': 100 * baseline['accuracy'], 'accuracy_pct': 100 * measured['accuracy'],
                    'acc_drop_pp': 100 * (baseline['accuracy'] - measured['accuracy']),
                    'delta_acc': 100 * (baseline['accuracy'] - measured['accuracy']),
                    'baseline_loss': baseline['loss'], 'condition_loss': measured['loss'],
                    'delta_loss': measured['loss'] - baseline['loss'],
                    'baseline_correct': baseline['correct'], 'condition_correct': measured['correct'],
                    'query_count': measured['total'], 'loss_count': measured['loss_count'],
                    'baseline_loss_sum': baseline['loss_sum'], 'condition_loss_sum': measured['loss_sum'],
                    'baseline_auc': baseline.get('auc'), 'condition_auc': measured.get('auc'),
                    'auc_drop_pp': None if measured.get('auc') is None else 100 * (baseline['auc'] - measured['auc']),
                    'seconds': measured['seconds'], 'quantizer': 'balanced_token_dynamic',
                    'auxiliary_precision': 'fp32', 'gnn_precision': 'fp32',
                    'cache_path': files[precision]['path'], 'cache_sha256': files[precision]['sha256'],
                    'quant_state_sha256': files[precision]['quant_state_sha256'],
                    'sampling_sha256': bundle['config']['sampling_sha256'],
                    'checkpoint_sha256': bundle['provenance']['checkpoint']['sha256'],
                    'historical_fp32_matches': True, 'fingerprint': condition_fingerprint}
                atomic_json(state_path, state)
            row = state['rows'][precision]
            require(row['fingerprint'] == condition_fingerprint and row['query_count'] == baseline['total']
                    and row['cache_sha256'] == files[precision]['sha256'], 'Saved condition identity differs')
            atomic_json(output / 'baseline.json', {'baseline': baseline, 'reference': bundle['reference'],
                        'fresh_inference': True, 'historical_fp32_matches': True})
            atomic_csv(output / 'results.csv', row)
            atomic_json(output / 'manifest.json', manifest)
            atomic_json(output / 'status.json', {'stage': 'completed', 'rows': 1,
                        'fingerprint': condition_fingerprint, 'updated_at': now()})
            progress('condition_completed', backend=backend, condition=precision,
                     accuracy_pct=row['accuracy_pct'], acc_drop_pp=row['acc_drop_pp'])
        del model, bundle, nodes
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()
    progress('completed', completed_rows=0 if args.check_inputs else 4, finished_at=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--work-dir', type=Path, required=True)
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    require(args.threads > 0, 'Threads must be positive')
    args.work_dir = args.work_dir.resolve()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    os.chdir(ROOT)
    import torch
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.device(args.device).type == 'cuda':
        require(torch.cuda.is_available(), 'CUDA is unavailable')
        torch.cuda.set_device(torch.device(args.device))
    torch.manual_seed(1)
    status = {'task': args.task, 'pid': os.getpid(), 'started_at': now()}

    def progress(stage, **fields):
        status.update(stage=stage, updated_at=now(), **fields)
        atomic_json(args.work_dir / 'status.json', status)
        print(json.dumps({'time': now(), 'stage': stage, **fields}, ensure_ascii=False), flush=True)

    with (args.work_dir / 'worker.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args, progress)
        except BaseException as error:
            progress('failed', error=str(error), traceback=traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
