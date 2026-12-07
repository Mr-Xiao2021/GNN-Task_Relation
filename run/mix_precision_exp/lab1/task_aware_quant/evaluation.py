"""Replay fixed test graphs through frozen GNNs with a global static precision table."""
import argparse
import copy
import csv
import gc
import json
from importlib import import_module
import os
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
ROOT = LAB.parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('TRITON_CACHE_DIR', '/tmp/task-aware-triton')
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')

import numpy as np
import torch
from run.mix_precision_exp.lab3 import data, rgat_data
from run.mix_precision_exp.lab1.common.all_node_queue import atomic_csv, task_row
validate_cache = import_module('run.mix_precision_exp.node-llm-quant.run.worker').validate_cache

ALPHAS = (10, 20, 30, 40, 50)
TIERS = ('a8w8', 'a8w4', 'a4w4')


def load_tiers(bundle):
    task = bundle['params'].task
    fp_info = bundle['provenance']['features']
    fp32 = data._load(fp_info['path'])
    latest = json.loads((data.MIX / 'node-llm-quant/latest.json').read_text())
    publication = json.loads(Path(latest['status']).read_text())
    if publication['stage'] != 'completed' or publication['method'] != 'balanced_token_dynamic':
        raise ValueError('Incomplete balanced PTQ feature publication')
    records = {r['precision']: r for r in publication['published'] if r['task'] == task}
    nodes = []
    for tier in TIERS:
        record = records[tier]
        path = data.MIX / tier / data.DATASETS[task] / f'{task}.pt'
        state_path = path.with_name(f'{task}_quant_state.pt')
        for file, field in ((path, 'cache_sha256'), (state_path, 'state_sha256')):
            if data.file_sha256(file) != record[field]:
                raise ValueError(f'Published bytes differ for {file}')
        payload, state = data._load(path), data._load(state_path)
        meta = payload['metadata']
        validate_cache(payload, state, fp32, tier, task, meta['identity_sha256'], record['state_sha256'])
        source = meta['identity']['balanced_ptq_refresh']
        if source['fp32_identity_sha256'] != fp_info['identity_sha256'] or source['fp32_file_sha256'] != fp_info['sha256']:
            raise ValueError(f'{tier} belongs to a different FP32 encoder')
        nodes.append(payload['features'][0])
    return nodes, {tier: records[tier]['cache_sha256'] for tier in TIERS}


def load_codes(path, n):
    with np.load(path, allow_pickle=False) as source:
        codes = [source[f'alpha{alpha}'] for alpha in ALPHAS]
    for table in codes:
        if (table.dtype.kind not in 'iu' or table.shape != (n,) or
                not np.isin(table, (-1, 0, 1, 2)).all() or
                not np.array_equal(table >= 0, codes[0] >= 0)):
            raise ValueError('Invalid static precision table or inconsistent active set')
    return [torch.from_numpy(table) for table in codes]


@torch.inference_mode()
def measure(bundle, model, tiers, codes, device):
    """All conditions share the historical ID batches. Copy each selected tier row once."""
    from torchmetrics.functional.classification import binary_auroc

    n = len(tiers[0])
    fp32 = bundle['features']
    auxiliary = fp32[n:].to(device)
    embeddings = [torch.empty_like(tiers[0], device=device) for _ in codes]
    # The first-touch set depends only on query order, so the five independent
    # conditions share this bitset. Each condition has its own embedding store.
    seen = torch.zeros(n, dtype=torch.bool)
    test_hits = native_accesses = total = 0
    correct = [0] * len(codes)
    elapsed = [0.] * len(codes)
    probabilities = [[] for _ in codes]
    truth = []
    classes = bundle['params'].num_classes
    with_auc = bundle['params'].metric_name == 'auc'
    # iter_batches validates and collates stable IDs. Use an identity lookup to
    # keep the original IDs until the five feature tables are consulted.
    id_bundle = {**bundle, 'features': torch.arange(len(fp32)).reshape(-1, 1)}
    report_at = time.monotonic() + 30
    for repeat, _, batch in data.iter_batches(id_bundle):
        if repeat != 0:
            raise ValueError('Expected a single fixed test repeat')
        ids = batch.x.flatten()
        native = ids < n
        ordinary = ids[native]
        fresh = torch.unique(ordinary[~seen[ordinary]])
        if bool((codes[0][fresh] < 0).any()):
            raise ValueError('Fixed test contains a native ID absent from the global ranking')
        seen[fresh] = True
        native_accesses += len(ordinary)
        test_hits += len(ordinary) - len(fresh)
        edge_ids = batch.edge_attr.flatten()
        if bool((edge_ids < n).any()):
            raise ValueError('Unexpected original vertex ID in an edge text field')
        batch = batch.to(device)
        native = native.to(device)
        ordinary = ordinary.to(device)
        targets = batch.y.flatten().long()
        total += len(targets)
        if len(targets) != batch.num_graphs:
            raise ValueError('Graph count and target count differ')
        if with_auc:
            truth.append(targets.cpu())
        base = torch.empty((len(ids), fp32.shape[1]), dtype=fp32.dtype, device=device)
        base[~native] = auxiliary[(ids[ids >= n] - n).to(device)]
        edges = auxiliary[(edge_ids - n).to(device)]
        for i, (code, store) in enumerate(zip(codes, embeddings)):
            started = time.monotonic()
            if len(fresh):
                selected = code[fresh]
                for tier, source in enumerate(tiers):
                    rows = fresh[selected == tier]
                    if len(rows):
                        store[rows.to(device)] = source[rows].to(device)
            batch_view = copy.copy(batch)
            base[native] = store[ordinary]
            batch_view.x = base
            batch_view.edge_attr = edges
            logits = model(batch_view).reshape(-1, classes)
            if len(logits) != len(targets) or not bool(torch.isfinite(logits).all()):
                raise ValueError('Invalid logits from frozen GNN')
            correct[i] += int((logits.argmax(-1) == targets).sum())
            if with_auc:
                probabilities[i].append(logits.softmax(-1)[:, 1].cpu())
            elapsed[i] += time.monotonic() - started
        if time.monotonic() >= report_at:
            print(f"Evaluated {total}/{bundle['config']['query_count']} queries at all five alphas", flush=True)
            report_at = time.monotonic() + 30
    misses = int(seen.sum())
    if total != bundle['config']['query_count'] or native_accesses != test_hits + misses:
        raise ValueError('Incomplete fixed test inference')
    return [dict(alpha_percent=alpha, accuracy_pct=100 * score / total, correct=score,
                 query_count=total, seconds=elapsed[i],
                 auc=float(binary_auroc(torch.cat(probabilities[i]), torch.cat(truth))) if with_auc else None,
                 native_row_accesses=native_accesses, unique_test_vertices=misses,
                 cached_feature_hits=test_hits)
            for i, (alpha, score) in enumerate(zip(ALPHAS, correct))]


def evaluate(task, output, device):
    from run.cora_node_train import build_model as build_rgcn
    from run.rgat_train.model import build_model as build_rgat

    rows = []
    ranking = output / 'ranking.npz'
    ranking_hash = data.file_sha256(ranking)
    tiers = codes = None
    for backend, reader, builder in (('rgcn', data, build_rgcn), ('rgat', rgat_data, build_rgat)):
        print(f'Loading {task} {backend} frozen checkpoint and fixed test graphs', flush=True)
        bundle = reader.load_task(task)
        if tiers is None:
            tiers, hashes = load_tiers(bundle)
            codes = load_codes(ranking, len(tiers[0]))
        ref = task_row('a8w8', backend, task)
        provenance = bundle['provenance']
        if (ref['cache_sha256'] != hashes['a8w8'] or
                ref['sampling_sha256'] != bundle['config']['sampling_sha256'] or
                ref['checkpoint_sha256'] != provenance['checkpoint']['sha256'] or
                int(ref['query_count']) != bundle['config']['query_count'] or
                int(ref['baseline_correct']) != bundle['reference']['correct']):
            raise ValueError('Uniform reference differs in frontend, checkpoint or test queries')
        model = builder(bundle['params'], device)
        model.load_state_dict(bundle.pop('state'), strict=True)
        model.float().eval().requires_grad_(False)
        if backend == 'rgat' and model.architecture_config != provenance['architecture']:
            raise ValueError('RGAT architecture mismatch')
        for row in measure(bundle, model, tiers, codes, device):
            rows.append(dict(task=task, backend=backend, **row,
                             fp32_accuracy_pct=ref['fp32_accuracy_pct'],
                             all_a8w8_accuracy_pct=ref['a8w8_accuracy_pct'],
                             fp32_auc=ref['baseline_auc'], all_a8w8_auc=ref['condition_auc'],
                             sampling_sha256=ref['sampling_sha256'], checkpoint_sha256=ref['checkpoint_sha256'],
                             ranking_sha256=ranking_hash,
                             **{f'{tier}_sha256': digest for tier, digest in hashes.items()}))
        print(f'Completed {task} {backend} five conditions', flush=True)
        del bundle, model
        gc.collect()
    atomic_csv(output / 'test.csv', rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=data.TASKS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=2)
    args = parser.parse_args()
    output = args.output.resolve()
    os.chdir(ROOT)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    evaluate(args.task, output, device)


if __name__ == '__main__':
    main()
