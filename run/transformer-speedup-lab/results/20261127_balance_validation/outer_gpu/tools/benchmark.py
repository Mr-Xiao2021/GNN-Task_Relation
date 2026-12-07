"""Time the original OFA encoder on the same sampled graphs in two groupings."""
import argparse
import copy
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

HERE = Path(__file__).resolve().parents[1]
ONLINE = HERE.parent / 'online'
sys.path.insert(0, str(ONLINE))
import benchmark_online as online
import numpy as np
import torch
from ofa_datasets import OFA_collater

REPEATS = 4
MODES = ('original', 'balanced')
GRAPH_BATCH = 8
TEXT_BATCH = 100


def save(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def recover_graphs(source, collate):
    # OFA_collater concatenates each per-graph NumPy text array after normal
    # PyG collation. Recreate those lists before PyG separates the tensors.
    temp = copy.copy(source)
    temp.x = np.split(source.x, source.ptr.tolist()[1:-1])
    temp.edge_attr = np.split(source.edge_attr, source._slice_dict['edge_index'].tolist()[1:-1])
    graphs = temp.to_data_list()
    rebuilt = collate(graphs)
    assert set(rebuilt.keys()) == set(source.keys())
    for key, value in source:
        if isinstance(value, torch.Tensor):
            assert torch.equal(rebuilt[key], value), key
        else:
            assert np.array_equal(rebuilt[key], value), key
    return graphs


def groups_by_vertices(graphs):
    groups = [[] for _ in range(len(graphs) // GRAPH_BATCH)]
    totals = [0] * len(groups)
    for pos in sorted(range(len(graphs)), key=lambda i: -graphs[i].num_nodes):
        eligible = (i for i, group in enumerate(groups) if len(group) < GRAPH_BATCH)
        dest = min(eligible, key=lambda i: (totals[i], i))
        groups[dest].append(pos)
        totals[dest] += graphs[pos].num_nodes
    return [sorted(group) for group in groups]


def build_model(task):
    opts = ['task_names', task, 'batch_size', '8', 'llm_name', 'ST', 'llm_b_size', '100',
            'llm_max_length', '500', 'emb_dim', '768', 'num_layers', '6', 'JK', 'last', 'dropout', '0.0']
    params = online.utils.load_params(SimpleNamespace(opts=opts, override=None, batch_num=-1, warmup_batches=1), True)
    model = online.utils.build_eager_model(params)
    with (online.ROOT / 'exp/encode/tf_profile/results/offline_tf_profile_260923005943/run_status.csv').open() as handle:
        checkpoint = next(row['checkpoint'] for row in csv.DictReader(handle) if row['task'] == task)
    assert online.utils.load_model_checkpoint(model, checkpoint)
    return model.to('cuda:0').eval(), checkpoint


def batch_info(model, batch):
    texts, _, _ = model._prepare_graph_texts(batch)
    real = padded = 0
    shapes = []
    for tokens in online.token_batches(model.llm_model.tokenizer, texts, 'original_pt', TEXT_BATCH):
        real += int(tokens['attention_mask'].sum())
        padded += tokens['input_ids'].numel()
        shapes.append(list(tokens['input_ids'].shape))
    return dict(vertices=batch.num_nodes, edges=batch.num_edges, unique_texts=len(texts),
                real_tokens=real, padded_tokens=padded, shapes=shapes)


def execute(model, batch_cpu):
    batch = copy.deepcopy(batch_cpu).to('cuda:0')
    online.sync()
    started = time.perf_counter()
    texts, mapping, n_nodes = model._prepare_graph_texts(batch)
    features = model._encode_texts(texts)
    batch = model._restore_graph_text_features(batch, features, mapping, n_nodes)
    online.sync()
    encoded = time.perf_counter()
    logits = online.BinGraphModel.forward(model, batch)
    online.sync()
    finished = time.perf_counter()
    return encoded - started, finished - encoded, logits.reshape(GRAPH_BATCH, -1).cpu()


def run(task):
    source = ONLINE / f'{task}_fixed_inputs.pt'
    fixed = online.load(source)
    original = fixed['batches']
    collate = OFA_collater()
    graphs = [g for batch in original for g in recover_graphs(batch, collate)]
    indices = fixed['dataset_indices']
    assert len(original) == 4 and len(indices) == len(set(indices)) == len(graphs) == 32
    groups = dict(original=[list(range(i, i + GRAPH_BATCH)) for i in range(0, len(graphs), GRAPH_BATCH)],
                  balanced=groups_by_vertices(graphs))
    batches = dict(original=original, balanced=[collate([graphs[i] for i in group]) for group in groups['balanced']])
    for mode in MODES:
        assert sorted(i for group in groups[mode] for i in group) == list(range(32))
        for group, batch in zip(groups[mode], batches[mode]):
            assert len(group) == batch.num_graphs == GRAPH_BATCH
            assert torch.equal(batch.y.flatten(), torch.cat([graphs[i].y.flatten() for i in group]))
    manifest = dict(task=task, source=str(source.relative_to(online.ROOT)),
                    sha256=hashlib.sha256(source.read_bytes()).hexdigest(), dataset_indices=indices,
                    vertices=[g.num_nodes for g in graphs], edges=[g.num_edges for g in graphs],
                    native_vertices=[int(g.feat_node_mask.sum()) for g in graphs],
                    labels=[int(g.y.item()) for g in graphs], groups=groups, original_recollate_exact=True)
    save(HERE / 'inputs' / f'{task}.json', manifest)
    model, checkpoint = build_model(task)
    info = {mode: [batch_info(model, batch) for batch in batches[mode]] for mode in MODES}
    rows = []
    logit_runs = []
    with torch.inference_mode():
        for mode in MODES:
            for batch in batches[mode]:
                execute(model, batch)
        # Alternate all four graph batches of A and B over four AB/BA rounds.
        for rep in range(REPEATS):
            logits = {}
            for mode in MODES[::(1 if rep % 2 == 0 else -1)]:
                preds = []
                for i, batch in enumerate(batches[mode]):
                    elapsed, gnn, out = execute(model, batch)
                    rows.append(dict(repeat=rep, mode=mode, batch=i, encode_s=elapsed, gnn_s=gnn))
                    preds.append(out)
                positions = [i for group in groups[mode] for i in group]
                logits[mode] = torch.cat(preds)[np.argsort(positions)]
            logit_runs.append(logits)
            print(f'{task} repeat {rep + 1}/{REPEATS}', flush=True)
    torch.save(logit_runs, HERE / 'raw' / f'{task}_reordered_logits.pt')
    comparisons = []
    labels = torch.tensor(manifest['labels'])
    for logits in logit_runs:
        base, cand = (logits[m] for m in MODES)
        cmp = online.compare(base, cand)
        cmp.update(agreement_count=int((base.argmax(1) == cand.argmax(1)).sum()),
                   original_correct=int((base.argmax(1) == labels).sum()),
                   balanced_correct=int((cand.argmax(1) == labels).sum()),
                   num_queries=len(labels), num_classes=base.shape[1])
        comparisons.append(cmp)
    totals = {}
    for mode in MODES:
        runs = []
        for rep in range(REPEATS):
            batch_ms = [row['encode_s'] * 1000 for row in rows if row['mode'] == mode and row['repeat'] == rep]
            runs.append(dict(total_ms=sum(batch_ms), max_ms=max(batch_ms), median_ms=statistics.median(batch_ms),
                             max_over_median=max(batch_ms)/statistics.median(batch_ms),
                             cv=statistics.pstdev(batch_ms)/statistics.mean(batch_ms)))
        totals[mode] = dict(runs=runs, median={key: statistics.median(r[key] for r in runs) for key in runs[0]})
    report = dict(task=task, checkpoint=checkpoint, device=torch.cuda.get_device_name(),
                  affinity=sorted(os.sched_getaffinity(0)), rayon=os.environ.get('RAYON_NUM_THREADS'),
                  matmul_precision=torch.get_float32_matmul_precision(),
                  dtype=str(next(model.parameters()).dtype), tokenizer=type(model.llm_model.tokenizer).__name__,
                  repeats=REPEATS, graph_batch=GRAPH_BATCH, text_batch=TEXT_BATCH,
                  input_statistics=info, repetitions=rows, totals=totals, comparisons=comparisons)
    save(HERE / 'raw' / f'{task}.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=['cora_node', 'arxiv'])
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    task = parser.parse_args().task
    # A retry can finish producing both input files before its remaining tasks.
    import subprocess
    while (ONLINE / 'runner.state').read_text().strip() != 'complete failures=0':
        time.sleep(10)
    command = ['nvidia-smi', '-i', '0', '--query-compute-apps=pid', '--format=csv,noheader,nounits']
    while set(subprocess.check_output(command, text=True).split()) - {str(os.getpid())}:
        time.sleep(5)
    run(task)
