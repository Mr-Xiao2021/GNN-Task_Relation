"""Cora Node low-tier ablation at alpha=10%, with shared high nodes and exact length matching."""
import argparse
import csv
import gzip
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))

from run.mix_precision_exp.lab1.hope_quant import policy
from run.mix_precision_exp.lab1.task_aware_quant import evaluation as ev


def load_lengths(n):
    path = ROOT / 'outputs/vertex_text_lengths_20261112/cora_vertex_lengths.csv.gz'
    with gzip.open(path, 'rt') as stream:
        rows = list(csv.DictReader(stream))
    if [int(row['node_id']) for row in rows] != list(range(n)):
        raise ValueError('Cora token-length rows do not match native graph IDs')
    return np.array([int(row['effective_tokens_max500']) for row in rows]), path


def make_tables(ranking):
    with np.load(ranking, allow_pickle=False) as saved:
        gain = saved['G_up']
        risk = saved['D_down']
        degree = saved['degree']
    n = len(degree)
    lengths, length_path = load_lengths(n)
    nodes = np.arange(n)
    high = np.zeros(n, dtype=bool)
    high[np.lexsort((nodes, -gain))[:(n+9)//10]] = True
    eligible = nodes[~high]
    low_count = n//10
    low_order = eligible[np.lexsort((eligible, risk[eligible]))]
    hope_low, strict_count = policy.select_low(policy.load_graph('cora_node'), degree, low_order, low_count)
    degree_order = eligible[np.lexsort((eligible, degree[eligible]))]
    matched_low = np.zeros(n, dtype=bool)
    for length, count in zip(*np.unique(lengths[hope_low], return_counts=True)):
        candidates = degree_order[lengths[degree_order] == length]
        matched_low[candidates[:count]] = True
    if not np.array_equal(np.sort(lengths[matched_low]), np.sort(lengths[hope_low])):
        raise ValueError('Exact low-tier token-length histograms differ')
    raw_low = np.zeros(n, dtype=bool)
    raw_low[degree_order[:low_count]] = True
    masks = {'hope_guard': hope_low, 'degree_length_matched': matched_low, 'degree_unmatched': raw_low}
    tables = {}
    details = []
    for name, low in masks.items():
        if np.any(high & low) or int(low.sum()) != low_count:
            raise ValueError(f'Incorrect low-tier quota or overlapping high tier in {name}')
        tiers = np.ones(n, dtype=np.int8)
        tiers[high] = 0
        tiers[low] = 2
        tables[name] = tiers
        details.append(dict(policy=name, high=int(high.sum()), medium=int((tiers == 1).sum()),
                            low=int(low.sum()), low_token_sum=int(lengths[low].sum()),
                            low_token_squared_sum=int(np.square(lengths[low]).sum()),
                            low_distinct_lengths=len(np.unique(lengths[low])),
                            low_overlap_with_hope=int((low & hope_low).sum()),
                            guard_strict_count=strict_count if name == 'hope_guard' else ''))
    return tables, details, length_path


def run(results, threads):
    import torch
    from run.cora_node_train import build_model as build_rgcn
    from run.rgat_train.model import build_model as build_rgat

    torch.set_num_threads(threads)
    torch.set_float32_matmul_precision('highest')
    ranking = results / 'cora_node' / 'ranking.npz'
    tables, details, length_path = make_tables(ranking)
    codes = [torch.from_numpy(table) for table in tables.values()]
    tables_path = results / 'ablation_cora_node_alpha10.npz'
    temporary = tables_path.with_suffix('.npz.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, **tables)
    temporary.replace(tables_path)
    ev.atomic_csv(results / 'ablation_assignments.csv', details)
    tiers = None
    rows = []
    for backend, reader, builder in [('rgcn', ev.data, build_rgcn), ('rgat', ev.rgat_data, build_rgat)]:
        task = 'cora_node'
        bundle = reader.load_task(task)
        if tiers is None:
            tiers, cache_hashes = ev.load_tiers(bundle)
        ref = ev.task_row('a8w8', backend, task)
        sampling = bundle['config']['sampling_sha256']
        checkpoint = bundle['provenance']['checkpoint']['sha256']
        if (sampling != ref['sampling_sha256'] or checkpoint != ref['checkpoint_sha256']
                or cache_hashes['a8w8'] != ref['cache_sha256']):
            raise ValueError('Published reference does not match the evaluation inputs')
        model = builder(bundle['params'], torch.device('cpu'))
        model.load_state_dict(bundle.pop('state'), strict=True)
        model.float().eval().requires_grad_(False)
        scores = ev.measure(bundle, model, tiers, codes, torch.device('cpu'))
        for name, score in zip(tables, scores):
            if score['query_count'] != int(ref['query_count']):
                raise ValueError('Fixed test was not fully evaluated')
            rows.append(dict(task=task, backend=backend, alpha_percent=10, policy=name,
                             accuracy_pct=score['accuracy_pct'], correct=score['correct'],
                             query_count=score['query_count'], fp32_accuracy_pct=ref['fp32_accuracy_pct'],
                             sampling_sha256=sampling, checkpoint_sha256=checkpoint,
                             ranking_sha256=ev.data.file_sha256(ranking),
                             lengths_sha256=ev.data.file_sha256(length_path),
                             tables_sha256=ev.data.file_sha256(tables_path),
                             **{f'{tier}_sha256': value for tier, value in cache_hashes.items()}))
            print(backend, name, score['correct'], score['accuracy_pct'], flush=True)
    ev.atomic_csv(results / 'ablation_test.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', default=HERE / 'results', type=Path)
    parser.add_argument('--threads', default=3, type=int)
    args = parser.parse_args()
    run(args.results, args.threads)
