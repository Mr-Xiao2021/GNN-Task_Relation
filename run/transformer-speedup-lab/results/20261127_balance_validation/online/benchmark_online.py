"""Fixed real OFA test mini-batches: length balancing and CPU tokenizer paths.

No run/encode code is imported. The repository dataset, sampler, collater,
text deduplication, text encoder, restoration, GNN, and checkpoint are reused.
Only raw dataset construction is adapted to read the existing ST cache rather
than re-downloading Arxiv texts. No dataset, graph, or text template is invented.
"""
import argparse
import copy
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
from types import SimpleNamespace

ROOT = Path('/data1/xxr_data/GNN/GNN-Task_Relation')
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'exp/time_pipe/encode-gnn'))
os.chdir(ROOT)

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
import timing_utils as utils
from data.single_graph.gen_data import SingleGraphOFADataset
from data.KG.gen_data import KGOFADataset
from models.model import BinGraphModel

MODES = ('original_pt', 'char_sorted_pt', 'original_np', 'char_sorted_bulk_np')


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def cached_gen_data(dataset):
    directory = ROOT / 'cache_data' / dataset.name / 'ST/processed'
    data, _ = load(directory / 'geometric_data_processed.pt')
    return [data], load(directory / 'texts.pkl'), load(directory / 'data.pt')


def sync():
    torch.cuda.synchronize()


def token_batches(tokenizer, texts, mode, batch_size):
    kwargs = dict(padding='longest', truncation=True, max_length=500)
    if mode.endswith('bulk_np'):
        raw = tokenizer(texts, padding=False, truncation=True, max_length=500)
        for start in range(0, len(texts), batch_size):
            subset = {key: value[start:start + batch_size] for key, value in raw.items()}
            arrays = tokenizer.pad(subset, padding='longest', return_tensors='np')
            yield {key: torch.from_numpy(value) for key, value in arrays.items()}
    else:
        for start in range(0, len(texts), batch_size):
            values = tokenizer(texts[start:start + batch_size],
                               return_tensors='np' if mode == 'original_np' else 'pt', **kwargs)
            if mode == 'original_np':
                values = {key: torch.from_numpy(value) for key, value in values.items()}
            yield values


def run_once(model, source_batch, mode, batch_size):
    batch = copy.deepcopy(source_batch).to('cuda:0')
    sync()
    started = time.perf_counter()
    t0 = time.perf_counter()
    texts, mapping, num_nodes = model._prepare_graph_texts(batch)
    prepare = time.perf_counter() - t0
    t0 = time.perf_counter()
    if mode.startswith('char_sorted'):
        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        inverse = [0] * len(order)
        for position, original in enumerate(order):
            inverse[original] = position
        arranged = [texts[index] for index in order]
    else:
        inverse = None
        arranged = texts
    plan = time.perf_counter() - t0
    tokenize = transfer = gpu = 0.0
    real_tokens = padded_tokens = attention_slots = real_attention_slots = 0
    shapes = []
    outputs = []
    iterator = token_batches(model.llm_model.tokenizer, arranged, mode, batch_size)
    while True:
        t0 = time.perf_counter()
        try:
            tokens = next(iterator)
        except StopIteration:
            break
        tokenize += time.perf_counter() - t0
        # Shape/token statistics use CPU data and are outside the component
        # intervals but deliberately remain included in the instrumented wall.
        lengths = tokens['attention_mask'].sum(1).tolist()
        b, length = tokens['input_ids'].shape
        real_tokens += sum(lengths)
        padded_tokens += b * length
        attention_slots += b * length * length
        real_attention_slots += sum(value * value for value in lengths)
        shapes.append([b, length])
        t0 = time.perf_counter()
        tokens = {key: value.to('cuda:0') for key, value in tokens.items()}
        sync()
        transfer += time.perf_counter() - t0
        start_event, end_event = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start_event.record()
        features, _ = model.llm_model.encode(tokens, pooling=True)
        end_event.record()
        sync()
        gpu += start_event.elapsed_time(end_event) / 1000.0
        outputs.append(features)
    t0 = time.perf_counter()
    features = torch.cat(outputs, 0)
    if inverse is not None:
        features = features[torch.tensor(inverse, dtype=torch.long, device='cuda:0')]
    sync()
    assembly_inverse = time.perf_counter() - t0
    t0 = time.perf_counter()
    batch = model._restore_graph_text_features(batch, features, mapping, num_nodes)
    sync()
    restore = time.perf_counter() - t0
    encode_wall = time.perf_counter() - started
    t0 = time.perf_counter()
    logits = BinGraphModel.forward(model, batch)
    sync()
    gnn_wall = time.perf_counter() - t0
    stats = dict(prepare_seconds=prepare, plan_seconds=plan, tokenize_seconds=tokenize,
                 token_h2d_seconds=transfer, transformer_gpu_seconds=gpu,
                 assembly_inverse_seconds=assembly_inverse, restore_seconds=restore,
                 encode_wall_seconds=encode_wall, gnn_wall_seconds=gnn_wall,
                 pipeline_forward_seconds=encode_wall + gnn_wall,
                 unique_texts=len(texts), real_tokens=real_tokens, padded_tokens=padded_tokens,
                 padding_fraction=1 - real_tokens / padded_tokens,
                 attention_padding_fraction=1 - real_attention_slots / attention_slots,
                 shapes=shapes, texts_sha256=hashlib.sha256(json.dumps(texts).encode()).hexdigest())
    return stats, features.detach().cpu(), logits.detach().cpu()


def median(items):
    result = {}
    for key, value in items[0].items():
        if isinstance(value, (float, int)):
            result[key] = statistics.median(row[key] for row in items)
    return result


def compare(reference, candidate):
    diff = (reference - candidate).abs()
    return dict(allclose=bool(torch.allclose(reference, candidate, rtol=1e-3, atol=3e-4)),
                max_abs_diff=diff.max().item() if diff.numel() else 0.0,
                mean_abs_diff=diff.mean().item() if diff.numel() else 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', required=True)
    parser.add_argument('--graph-batch', type=int, default=8)
    parser.add_argument('--batches', type=int, default=4)
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--text-batch', type=int, default=100)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    SingleGraphOFADataset.gen_data = cached_gen_data
    KGOFADataset.gen_data = cached_gen_data
    config = SimpleNamespace(override=None, opts=['task_names', args.task, 'batch_size', str(args.graph_batch),
                             'llm_name', 'ST', 'llm_b_size', str(args.text_batch), 'llm_max_length', '500',
                             'num_workers', '0', 'train_sample_size', '-1', 'emb_dim', '768',
                             'num_layers', '6', 'JK', 'last', 'dropout', '0.0'],
                             batch_num=-1, warmup_batches=1)
    params = utils.load_params(config, load_texts=True)
    params.train_sample_size = -1
    tasks, data_module = utils.build_task_data(params, encoder=None)
    real_loader = utils.select_loader(data_module, 'test', 0)
    # Match the existing timing guide's 2-hop override on the REAL datasets.
    dataset = real_loader.dataset
    dataset.hop = 2
    starts = np.linspace(0, max(0, len(dataset) - args.graph_batch), args.batches).astype(int).tolist()
    selected_indices = [i for start in starts for i in range(start, min(start + args.graph_batch, len(dataset)))]
    selected_loader = DataLoader(Subset(dataset, selected_indices), batch_size=args.graph_batch,
                                 shuffle=False, num_workers=0, collate_fn=real_loader.collate_fn)
    utils.set_random_seed(1)
    batches = list(selected_loader)
    torch.save(dict(dataset_indices=selected_indices, starts=starts, batches=batches),
               args.output / f'{args.task}_fixed_inputs.pt')
    print(f'INPUTS task={args.task} samples={len(selected_indices)} batches={len(batches)}', flush=True)
    model = utils.build_eager_model(params)
    with (ROOT / 'exp/encode/tf_profile/results/offline_tf_profile_260923005943/run_status.csv').open() as handle:
        checkpoints = {row['task']: row['checkpoint'] for row in csv.DictReader(handle)}
    checkpoint = checkpoints[args.task]
    loaded = utils.load_model_checkpoint(model, checkpoint)
    model.to('cuda:0').eval()
    metadata = dict(task=args.task, checkpoint=checkpoint, checkpoint_loaded=loaded,
                    graph_batch=args.graph_batch, text_batch=args.text_batch, max_length=500,
                    repeats=args.repeats, requested_batches=args.batches, dataset_size=len(dataset),
                    dataset_indices=selected_indices, batch_starts=starts,
                    dataset_class=type(dataset).__name__, collate_class=type(real_loader.collate_fn).__name__,
                    sampling_hops=2, max_nodes_per_hop=dataset.max_nodes_per_hop,
                    cpu_affinity=sorted(os.sched_getaffinity(0)), rayon_threads=os.environ.get('RAYON_NUM_THREADS'),
                    torch_threads=torch.get_num_threads(), device=torch.cuda.get_device_name(),
                    model_dtype=str(next(model.parameters()).dtype),
                    tokenizer_class=type(model.llm_model.tokenizer).__name__,
                    is_fast=model.llm_model.tokenizer.is_fast,
                    cache_adapter='Original graph/text/side data loaded from existing ST processed cache; original task constructors, sampling, collater retained.',
                    scope='Encode wall includes actual dedup, scheduling, CPU tokenize/tensor construction, H2D, GPU encoder/pooling, concatenation/inverse, graph feature restoration; CPU shape statistics and synchronization included. Graph sampling/collate and batch device migration excluded; no embedding D2H in online encode.',
                    validation_tolerance=dict(rtol=1e-3, atol=3e-4),
                    subset_metric_note='Only the selected 32 test examples, not full-test accuracy; no parameter tuning.')
    report = dict(metadata=metadata, batches=[], status='running')
    refs = {}
    predictions = {mode: [] for mode in MODES}
    with torch.inference_mode():
        # All paths are warmed on the same first selected batch.
        for mode in MODES:
            run_once(model, batches[0], mode, args.text_batch)
        for batch_index, batch in enumerate(batches):
            data = dict(batch_index=batch_index, graph_count=int(batch.num_graphs),
                        node_count=int(batch.num_nodes), edge_count=int(batch.num_edges),
                        labels=batch.y.tolist(), modes={mode: [] for mode in MODES}, comparisons={})
            for repeat in range(args.repeats):
                order = MODES[repeat % len(MODES):] + MODES[:repeat % len(MODES)]
                for mode in order:
                    stats, emb, logits = run_once(model, batch, mode, args.text_batch)
                    stats['repeat'] = repeat
                    data['modes'][mode].append(stats)
                    if mode == 'original_pt' and repeat == 0:
                        refs[batch_index] = (emb, logits)
                    if repeat == 0:
                        predictions[mode].append(logits)
                    if batch_index in refs:
                        data['comparisons'][f'{mode}_repeat{repeat}'] = dict(
                            embeddings=compare(refs[batch_index][0], emb),
                            logits=compare(refs[batch_index][1], logits),
                            prediction_agreement=float((refs[batch_index][1].reshape(args.graph_batch, -1).argmax(1)
                                                        == logits.reshape(args.graph_batch, -1).argmax(1)).float().mean()))
                    print(f'RUN task={args.task} batch={batch_index} repeat={repeat} mode={mode} '
                          f'encode={stats["encode_wall_seconds"]:.6f} tok={stats["tokenize_seconds"]:.6f} '
                          f'gpu={stats["transformer_gpu_seconds"]:.6f} padding={stats["padding_fraction"]:.3f}', flush=True)
            data['summary'] = {mode: median(rows) for mode, rows in data['modes'].items()}
            report['batches'].append(data)
            (args.output / f'{args.task}.json').write_text(json.dumps(report, indent=2))
    torch.save(dict(reference_embeddings={i: pair[0] for i, pair in refs.items()},
                    mode_logits=predictions), args.output / f'{args.task}_outputs.pt')
    mode_metrics = {}
    for mode in MODES:
        metric = utils.build_eval_metric(data_module, 'test', 0, torch.device('cpu'))
        for batch, logits in zip(batches, predictions[mode]):
            utils.update_eval_metric(metric, logits, batch)
        all_logits = torch.cat(predictions[mode])
        # Accuracy is also recorded for Link tasks whose configured metric is AUC.
        labels = torch.cat([batch.y for batch in batches])
        if args.task.endswith('_link'):
            labels = labels[:, -1].long()
        else:
            labels = labels.reshape(-1).long()
        predicted = all_logits.reshape(len(selected_indices), -1).argmax(1)
        mode_metrics[mode] = dict(**utils.eval_metric_report(metric),
                                  subset_accuracy=float((predicted == labels).float().mean()))
    report['subset_metrics'] = mode_metrics
    report['aggregate'] = {}
    for mode in MODES:
        totals = []
        for repeat in range(args.repeats):
            rows = [batch['modes'][mode][repeat] for batch in report['batches']]
            totals.append({key: sum(row[key] for row in rows)
                           for key, value in rows[0].items() if isinstance(value, (int, float))})
        report['aggregate'][mode] = dict(median=median(totals), repeat_totals=totals)
    report['status'] = 'complete'
    (args.output / f'{args.task}.json').write_text(json.dumps(report, indent=2))
    print('COMPLETE ' + args.task, flush=True)


if __name__ == '__main__':
    main()
