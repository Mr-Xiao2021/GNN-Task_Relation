"""Fixed-query degree-bin interventions for the six frozen FP32 prompt GNNs.

Cache layout: <cache_root>/<precision>/<dataset>/<task>.pt. All ordinary
nodes outside the selected bin and all auxiliary/edge texts retain FP32
features. This module does not train or modify the graph topology.
"""
from __future__ import annotations

import bisect
import csv
import hashlib
import json
import math
import os
import random
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

SCHEMA_VERSION = 2
CONDITIONS = ("a8w8", "a4w4", "zero")


def _load(path):
    # Local caches and sampled PyG graphs are trusted experiment artifacts.
    return torch.load(path, map_location="cpu", weights_only=False)


def _file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_sha256(value):
    value = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _json_fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _atomic_write(path, writer, binary=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "wb" if binary else "w"
    kwargs = {} if binary else {"encoding": "utf-8", "newline": ""}
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode=mode, dir=path.parent,
                                         prefix=f".{path.name}.", delete=False,
                                         **kwargs) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def _atomic_json(path, value):
    _atomic_write(path, lambda stream: json.dump(value, stream, ensure_ascii=False,
                                                indent=2, allow_nan=False))


def _atomic_torch(path, value):
    _atomic_write(path, lambda stream: torch.save(value, stream), binary=True)


def _atomic_csv(path, rows, fieldnames):
    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    _atomic_write(path, write)


def _emit(callback, **event):
    if callback is not None:
        callback(event)


def degree_bins(degree, binning="rank", count=10):
    """Return node->bin (0 is highest), and inclusive integer intervals.

    degree_width partitions the real [min,max] range into equal widths;
    boundaries are assigned using exact integer arithmetic. All intervals
    except the highest exclude their upper real boundary. Empty bins remain.
    rank is the default: balanced groups, descending degree, original-ID tie break.
    Equal-degree nodes may occur in different rank groups.
    """
    degree = torch.as_tensor(degree, dtype=torch.long).cpu().reshape(-1)
    if degree.numel() == 0 or count < 1 or bool((degree < 0).any()):
        raise ValueError("degree must be nonempty and nonnegative; count must be positive")
    binning = {"numeric": "degree_width", "equal_width": "degree_width"}.get(binning, binning)
    node_to_bin = torch.empty_like(degree)
    low, high = int(degree.min()), int(degree.max())
    intervals = []
    if binning == "degree_width":
        span = high - low
        ascending = (((degree - low) * count) // span).clamp(max=count - 1) if span else torch.full_like(degree, count - 1)
        node_to_bin = count - 1 - ascending
        for group in range(count):
            ascending_group = count - 1 - group
            lower = low + (ascending_group * span + count - 1) // count
            upper = high if ascending_group == count - 1 else low + ((ascending_group + 1) * span + count - 1) // count - 1
            intervals.append((lower, upper))
    elif binning == "rank":
        ordered = torch.argsort(degree, descending=True, stable=True)
        for group, nodes in enumerate(torch.tensor_split(ordered, count)):
            node_to_bin[nodes] = group
            intervals.append((int(degree[nodes].min()), int(degree[nodes].max())) if len(nodes) else (None, None))
    else:
        raise ValueError("binning must be rank (default) or degree_width")
    groups = []
    for group in range(count):
        nodes = (node_to_bin == group).nonzero(as_tuple=True)[0]
        groups.append({
            "bin_id": group + 1, "node_ids": nodes,
            "group_size": len(nodes), "empty": not bool(len(nodes)),
            "degree_interval_min": intervals[group][0],
            "degree_interval_max": intervals[group][1],
            "degree_min": int(degree[nodes].min()) if len(nodes) else None,
            "degree_max": int(degree[nodes].max()) if len(nodes) else None,
        })
    return node_to_bin, groups


def _read_caches(task, cache_root, params):
    # Reuse the writer's validation contract even when the CLI skips encoding.
    # The neighboring encode module has no model-loading side effects.
    from encode import _check_features, _json_hash, PRECISIONS
    cache_root = Path(cache_root)
    dataset_name = task.task.split("_", 1)[0]
    fields = list(task.fields)
    if not fields or fields[0] != "node_text_feat":
        raise ValueError("Ordinary node text must be the first stable-ID group")
    files = {}
    # The calibration directory also contains a dataset/task .pt file; only
    # explicit precision directories contain feature caches.
    for name in sorted(PRECISIONS):
        path = cache_root / name / dataset_name / f"{task.task}.pt"
        if path.is_file():
            files[name] = path.resolve()
    required = ("fp32", "a8w8", "a4w4")
    missing = [name for name in required if name not in files]
    if missing:
        raise FileNotFoundError(f"Missing feature caches in {cache_root}: {missing}")
    fp32_payload = _load(files["fp32"])
    metadata = fp32_payload.get("metadata", {}) if isinstance(fp32_payload, dict) else {}
    identity = metadata.get("identity")
    fingerprint = metadata.get("identity_sha256")
    if not isinstance(identity, dict) or not isinstance(fingerprint, str):
        raise ValueError("FP32 cache has no validated encoder identity")
    texts = [[str(text) for text in group] for group in task.texts]
    expected = {"task": task.task, "fields": fields,
                "group_sizes": [len(group) for group in texts],
                "text_sha256": _json_hash(texts), "embedding_dim": int(params.emb_dim)}
    max_length = getattr(params, "llm_max_length", getattr(params, "max_length", None))
    if max_length is not None:
        expected["max_length"] = int(max_length)
    encode_batch_size = getattr(params, "llm_b_size", getattr(params, "encode_batch_size", None))
    if encode_batch_size is not None:
        expected["encode_batch_size"] = int(encode_batch_size)
    for key, value in expected.items():
        if identity.get(key) != value:
            raise ValueError(f"Cache identity differs from current task/settings: {key}")
    caches, file_info = {}, {}
    for name, path in files.items():
        if name not in PRECISIONS:
            raise ValueError(f"Unknown cache precision directory: {name}")
        payload = fp32_payload if name == "fp32" else _load(path)
        _check_features(payload, path, task, params, name, fingerprint)
        file_info[name] = {"path": str(path), "bytes": path.stat().st_size,
                           "sha256": _file_sha256(path), "identity_sha256": fingerprint}
        if name != "fp32":
            state_path = path.parent / f"{task.task}_quant_state.pt"
            file_info[name]["quant_state_sha256"] = _file_sha256(state_path)
        if name in required:
            caches[name] = {"features": [values.detach().cpu().contiguous()
                                         for values in payload["features"]],
                            "metadata": payload["metadata"]}
    if len(caches["fp32"]["features"][0]) != int(task.graph.num_nodes):
        raise ValueError("Ordinary feature rows do not match graph nodes")
    return caches, file_info


def build_id_datasets(params, task, fp32_groups):
    """Reuse all original task construction with globally unique text IDs."""
    offset, id_groups = 0, []
    for values in fp32_groups:
        id_groups.append(np.arange(offset, offset + len(values), dtype=np.int64).reshape(-1, 1))
        offset += len(values)
    return task.build(params, task.prepare(id_groups))


def _identity_collate(items):
    return items


def _materialize(dataset, params, seed, limit=None, indices=None):
    from gp.utils.utils import set_random_seed
    # DataLoader creates its usual iterator seed, even with zero workers. This
    # matches the existing test loader's random-number consumption.
    if indices is not None:
        dataset = Subset(dataset, indices)
    if limit is not None:
        dataset = Subset(dataset, range(min(limit, len(dataset))))
    loader = DataLoader(dataset, batch_size=int(params.eval_batch_size), shuffle=False,
                        drop_last=False, num_workers=0, collate_fn=_identity_collate)
    set_random_seed(seed)
    graphs = []
    for items in loader:
        for graph in items:
            graphs.append(graph)
            if limit is not None and len(graphs) >= limit:
                return graphs
    return graphs


class GraphShards:
    """A sequential map-style dataset holding at most one sampled-graph shard."""
    def __init__(self, directory, records):
        self.directory = Path(directory)
        self.records = records
        self.ends = np.cumsum([int(row['count']) for row in records]).tolist()
        self.cached_index = None
        self.cached_graphs = None

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if index < 0 or index >= len(self):
            raise IndexError(index)
        shard = bisect.bisect_right(self.ends, index)
        if self.cached_index != shard:
            payload = _load(self.directory / self.records[shard]['file'])
            self.cached_graphs = payload['graphs']
            if len(self.cached_graphs) != self.records[shard]['count']:
                raise ValueError('Sampled shard count mismatch')
            self.cached_index = shard
        offset = self.ends[shard - 1] if shard else 0
        return self.cached_graphs[index - offset]

    def release(self):
        self.cached_index, self.cached_graphs = None, None


def _rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state()}


def _restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'])


def _materialize_sharded(dataset, params, seed, directory, fingerprint, callback=None):
    """Save every query once, checkpointing RNG at batch-aligned shard boundaries."""
    from gp.utils.utils import set_random_seed
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    batch_size = int(params.eval_batch_size)
    requested = int(getattr(params, 'sampling_shard_size', 1024))
    if requested < 1:
        raise ValueError('sampling_shard_size must be positive')
    shard_size = max(batch_size, (requested // batch_size) * batch_size)
    identity = {'input_fingerprint': fingerprint, 'seed': seed, 'queries': len(dataset),
                'batch_size': batch_size, 'shard_size': shard_size}
    index_path = directory / 'index.json'
    if index_path.exists():
        index = json.loads(index_path.read_text())
        if index['identity'] != identity:
            raise ValueError('Sampled graph index belongs to different settings')
    else:
        index = {'identity': identity, 'shards': [], 'complete': False}
        _atomic_json(index_path, index)
    completed = 0
    for record in index['shards']:
        if _file_sha256(directory / record['file']) != record['sha256']:
            raise ValueError('Sampled graph shard changed')
        completed += record['count']
    if completed > len(dataset):
        raise ValueError('Sampling has more queries than the test split')
    if index['complete']:
        if completed != len(dataset):
            raise ValueError('Incomplete completed sampling index')
        return GraphShards(directory, index['shards']), _file_sha256(index_path)
    set_random_seed(seed)
    subset = Subset(dataset, range(completed, len(dataset)))
    loader = DataLoader(subset, batch_size=batch_size, shuffle=False, drop_last=False,
                        num_workers=0, collate_fn=_identity_collate)
    iterator = iter(loader)  # Consume the original iterator's seed once.
    if completed:
        previous = _load(directory / index['shards'][-1]['file'])
        _restore_rng(previous['rng_after'])
        del previous
    graphs = []
    for items in iterator:
        graphs.extend(items)
        if len(graphs) >= shard_size or completed + len(graphs) == len(dataset):
            filename = f'shard_{len(index["shards"]):06d}.pt'
            path = directory / filename
            _atomic_torch(path, {'graphs': graphs, 'rng_after': _rng_state()})
            record = {'file': filename, 'count': len(graphs), 'sha256': _file_sha256(path)}
            completed += len(graphs)
            index['shards'].append(record)
            index['complete'] = completed == len(dataset)
            _atomic_json(index_path, index)
            _emit(callback, stage='sampling', queries_done=completed, queries_total=len(dataset),
                  shards=len(index['shards']), sampling_seed=seed)
            graphs = []
    if completed != len(dataset):
        raise ValueError('Sampling did not cover the whole test set')
    index['complete'] = True
    _atomic_json(index_path, index)
    return GraphShards(directory, index['shards']), _file_sha256(index_path)


def _text_ids(values, total_texts):
    values = torch.as_tensor(values)
    if values.ndim != 2 or values.shape[1] != 1:
        raise ValueError(f"Expected a one-column stable text-ID matrix, got {tuple(values.shape)}")
    ids = values.reshape(-1).long()
    if values.is_floating_point() and not torch.equal(values.reshape(-1), ids.to(values.dtype)):
        raise ValueError("Noninteger text ID")
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= total_texts):
        raise ValueError("Text ID outside feature table")
    return ids


def hydrate_batch(id_batch, feature_table, device):
    """Never let the model's in-place projection mutate the stored ID batch."""
    batch = id_batch.clone().to(device)
    node_ids = _text_ids(batch.x, len(feature_table)).to(device)
    edge_ids = _text_ids(batch.edge_attr, len(feature_table)).to(device)
    batch.x = feature_table[node_ids]
    batch.edge_attr = feature_table[edge_ids]
    return batch


def condition_table(fp32_table, ordinary_alternative, node_ids, condition):
    table = fp32_table.clone()
    node_ids = torch.as_tensor(node_ids, dtype=torch.long, device=table.device)
    if condition == "zero":
        table[node_ids] = 0
    elif condition in ("a8w8", "a4w4"):
        if ordinary_alternative is None:
            raise ValueError("A quantized condition requires ordinary-node features")
        alternative = ordinary_alternative.to(table.device)
        table[node_ids] = alternative[node_ids]
    else:
        raise ValueError(f"Unknown intervention {condition}")
    return table


def _batch_metrics(logits, batch, classes):
    logits = logits.reshape(-1, classes)
    targets = batch.y.reshape(-1).long()
    binary_targets = batch.bin_labels[batch.true_nodes_mask].reshape(-1).to(logits.dtype)
    if len(targets) != len(logits) or len(targets) != int(batch.num_graphs):
        raise ValueError("Query/logit counts differ")
    if binary_targets.numel() != logits.numel() or not bool(torch.isfinite(binary_targets).all()):
        raise ValueError("Each query must provide one finite BCE target per class")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Nonfinite model logits")
    loss_sum = F.binary_cross_entropy_with_logits(logits.reshape(-1), binary_targets,
                                                  reduction="none").double().sum().item()
    return {"correct": int((logits.argmax(-1) == targets).sum().item()),
            "total": len(targets), "loss_sum": loss_sum,
            "loss_count": binary_targets.numel()}


def _evaluate_graphs(model, graphs, collate_fn, feature_table, params, device,
                     progress_callback=None, context=None):
    loader = DataLoader(graphs, batch_size=int(params.eval_batch_size), shuffle=False,
                        drop_last=False, num_workers=0, collate_fn=collate_fn)
    correct = total = loss_count = 0
    loss_sum = 0.0
    started = time.monotonic()
    context = context or {}
    with_auc = getattr(params, "metric_name", None) == "auc"
    probabilities, targets = [], []
    model.eval()
    with torch.no_grad():
        for batch_index, id_batch in enumerate(loader):
            batch = hydrate_batch(id_batch, feature_table, device)
            logits = model(batch)
            metrics = _batch_metrics(logits, batch, int(params.num_classes))
            if with_auc:
                if int(params.num_classes) != 2:
                    raise ValueError("Binary AUROC requires two class logits")
                probabilities.append(logits.reshape(-1, 2).softmax(-1)[:, 1].cpu())
                targets.append(batch.y.reshape(-1).long().cpu())
            correct += metrics["correct"]
            total += metrics["total"]
            loss_sum += metrics["loss_sum"]
            loss_count += metrics["loss_count"]
            if batch_index % max(1, len(loader) // 20) == 0 or batch_index + 1 == len(loader):
                _emit(progress_callback, stage="evaluate", batch=batch_index + 1,
                      batches=len(loader), queries_done=total, queries_total=len(graphs), **context)
    if total != len(graphs) or loss_count != total * int(params.num_classes) or not total:
        raise ValueError("Incomplete full-test evaluation or incorrect BCE denominator")
    result = {"accuracy": correct / total, "loss": loss_sum / loss_count,
              "correct": correct, "total": total, "loss_sum": loss_sum,
              "loss_count": loss_count, "seconds": time.monotonic() - started}
    if with_auc:
        from torchmetrics.functional.classification import binary_auroc
        result["auc"] = float(binary_auroc(torch.cat(probabilities), torch.cat(targets)))
    if isinstance(graphs, GraphShards):
        graphs.release()
    return result


def _graph_statistics(graphs, node_to_bin, total_texts, bin_count=10):
    node_count = len(node_to_bin)
    occurrences = torch.zeros(node_count, dtype=torch.long)
    target_occurrences = torch.zeros(node_count, dtype=torch.long)
    touched_queries = [0] * bin_count
    touched_targets = [set() for _ in range(bin_count)]
    for graph in graphs:
        ids = _text_ids(graph.x, total_texts).cpu()
        ordinary = ids[ids < node_count]
        occurrences.index_add_(0, ordinary, torch.ones_like(ordinary))
        target_ids = ids[torch.as_tensor(graph.target_node_mask, dtype=torch.bool)]
        target_ids = target_ids[target_ids < node_count]
        target_occurrences.index_add_(0, target_ids, torch.ones_like(target_ids))
        for group in torch.unique(node_to_bin[ordinary]).tolist():
            touched_queries[group] += 1
            touched_targets[group].update(target_ids.tolist())
    rows = []
    for group in range(bin_count):
        selected = node_to_bin == group
        rows.append({
            "sampled_node_occurrences": int(occurrences[selected].sum()),
            "sampled_unique_nodes": int((occurrences[selected] > 0).sum()),
            "target_occurrences": int(target_occurrences[selected].sum()),
            "distinct_target_nodes_in_bin": int((target_occurrences[selected] > 0).sum()),
            "touched_query_count": touched_queries[group],
            "distinct_touched_targets": len(touched_targets[group]),
        })
    return rows, occurrences, target_occurrences


def _assert_graph_equal(first, second):
    if set(first.keys()) != set(second.keys()):
        raise AssertionError("ID and numeric graph fields differ")
    for key in first.keys():
        if key in ("x", "edge_attr"):
            continue
        left, right = first[key], second[key]
        if isinstance(left, (torch.Tensor, np.ndarray)):
            if not torch.equal(torch.as_tensor(left), torch.as_tensor(right)):
                raise AssertionError(f"ID and numeric graph field differs: {key}")
        elif left != right:
            raise AssertionError(f"ID and numeric graph field differs: {key}")


def verify_id_adapter(params, task, cache_root, model=None, device=None, samples=4,
                      output_path=None):
    """Oracle: identical sampling, feature rows, FP32 logits and BCE loss.

    If no device/model are supplied this explicitly uses CPU; it never
    automatically selects a GPU. A caller may pass its already-loaded model.
    """
    from run.eval.eval_utils import load_fp32_model
    if samples < 1:
        raise ValueError("samples must be positive")
    device = torch.device("cpu" if device is None else device)
    caches, _ = _read_caches(task, cache_root, params)
    fp32_groups = caches["fp32"]["features"]
    id_datasets = build_id_datasets(params, task, fp32_groups)
    numeric = task.build(params, task.prepare([group.numpy() for group in fp32_groups]))
    seed = int(params.seed) + 10000
    py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    try:
        indices = list(range(min(samples, len(id_datasets["test"]))))
        if getattr(task, "metric", None) == "auc":
            positives = int(id_datasets["test"].pos_index)
            negatives = len(id_datasets["test"]) - positives
            if positives and negatives:
                count = max(2, samples)
                indices = (list(range(min(positives, (count + 1) // 2))) +
                           list(range(positives, positives + min(negatives, count // 2))))
        id_graphs = _materialize(id_datasets["test"], params, seed, indices=indices)
        numeric_graphs = _materialize(numeric["test"], params, seed, indices=indices)
    finally:
        random.setstate(py_rng)
        np.random.set_state(np_rng)
        torch.set_rng_state(torch_rng)
        if cuda_rng is not None:
            torch.cuda.set_rng_state_all(cuda_rng)
    for first, second in zip(id_graphs, numeric_graphs):
        _assert_graph_equal(first, second)
    collate = id_datasets["test"].get_collate_fn()
    numeric_batch = numeric["test"].get_collate_fn()(numeric_graphs).to(device)
    feature_table = torch.cat(fp32_groups).to(device)
    adapted_batch = hydrate_batch(collate(id_graphs), feature_table, device)
    if not torch.equal(adapted_batch.x, numeric_batch.x):
        raise AssertionError("ID adapter node features differ from original numeric dataset")
    if not torch.equal(adapted_batch.edge_attr, numeric_batch.edge_attr):
        raise AssertionError("ID adapter edge features differ from original numeric dataset")
    if model is None:
        model = load_fp32_model(params, device)
    model.float().eval()
    with torch.no_grad():
        adapted_logits = model(adapted_batch).detach()
        numeric_logits = model(numeric_batch).detach()
        # GPU scatter reductions may differ slightly across identical forwards;
        # graph structure and input features above still require exact equality.
        torch.testing.assert_close(adapted_logits, numeric_logits, rtol=1e-5, atol=1e-5)
        adapted_metrics = _batch_metrics(adapted_logits, adapted_batch, int(params.num_classes))
        numeric_metrics = _batch_metrics(numeric_logits, numeric_batch, int(params.num_classes))
    result = {
        "passed": True, "queries": len(id_graphs), "query_indices": indices,
        "query_labels": [int(torch.as_tensor(g.y).reshape(-1)[0]) for g in id_graphs], "sampling_seed": seed,
        "device": str(device), "structure_equal": True, "node_features_exact": True,
        "edge_features_exact": True,
        "logit_comparison_rtol": 1e-5, "logit_comparison_atol": 1e-5,
        "max_abs_logit_difference": float((adapted_logits - numeric_logits).abs().max()),
        "adapted_loss": adapted_metrics["loss_sum"] / adapted_metrics["loss_count"],
        "numeric_loss": numeric_metrics["loss_sum"] / numeric_metrics["loss_count"],
        "adapted_correct": adapted_metrics["correct"], "numeric_correct": numeric_metrics["correct"],
        "adapted_logits": adapted_logits.reshape(-1, int(params.num_classes)).cpu().tolist(),
        "numeric_logits": numeric_logits.reshape(-1, int(params.num_classes)).cpu().tolist(),
    }
    if output_path is not None:
        _atomic_json(output_path, result)
    return result


def _input_manifest(params, task, files, binning, repeats):
    checkpoint = Path(params.checkpoint).expanduser().resolve()
    architecture = {}
    for name in ("seed", "hop", "max_nodes_per_hop", "eval_batch_size", "num_classes",
                 "emb_dim", "num_layers", "rwpe", "dropout", "JK", "llm_name"):
        value = getattr(params, name, None)
        architecture[name] = value.item() if isinstance(value, np.generic) else value
    split_hashes = {key: _tensor_sha256(indices) for key, indices in task.split.items()}
    negative_edges = getattr(task, "negative_edges", None)
    negative_hashes = {key: _tensor_sha256(edges) for key, edges in negative_edges.items()} if negative_edges is not None else None
    kg_queries = None
    if task.task == "wn18rr":
        kg_queries = {name: {"edges": _tensor_sha256(value[0]), "relations": _tensor_sha256(value[1])}
                      for name, value in task.raw.get_idx_split().items()}
    result = {
        "schema": SCHEMA_VERSION, "task": task.task, "binning": binning,
        "bins": 10, "repeats": repeats, "architecture_sampling": architecture,
        "group_assignment": ("stable descending degree; original node ID breaks ties; tensor_split into 10 balanced groups; same degree may cross bins"
                             if binning == "rank" else "10 equal degree-value intervals; same degree never crosses bins"),
        "device": str(params.device), "workers": 0,
        "checkpoint": {"path": str(checkpoint), "sha256": _file_sha256(checkpoint)},
        "features": files, "splits": split_hashes, "negative_edges": negative_hashes,
        "knowledge_graph_queries": kg_queries,
        "sampling_shard_size": int(getattr(params, "sampling_shard_size", 1024)),
        "split_protocol": getattr(task, "split_protocol", None),
        "offline_text_source": getattr(task, "offline_text_source", None),
        "graph_edges_sha256": _tensor_sha256(task.graph.edge_index),
        "graph_labels_sha256": _tensor_sha256(task.graph.y) if getattr(task.graph, "y", None) is not None else None,
        "sampling_topology_sha256": _tensor_sha256(task.topology) if hasattr(task, "topology") else None,
        "degree_sha256": _tensor_sha256(task.degree),
        "source_sha256": _file_sha256(__file__),
        "reference": "all ordinary and auxiliary texts FP32",
        "interventions": list(CONDITIONS),
        "degree_definition": "torch.bincount(task.topology.flatten()): edge endpoint appearances, HEAT convention",
        "delta_acc_definition": "100 * (FP32 accuracy - condition accuracy), percentage points",
        "delta_loss_definition": "condition mean BCE - FP32 mean BCE",
    }
    dependencies = {"cache_validation": _file_sha256(Path(__file__).with_name("encode.py"))}
    entrypoint = Path(__file__).with_name("run_task.py")
    if entrypoint.is_file():
        dependencies["run_task.py"] = _file_sha256(entrypoint)
    task_module_path = getattr(getattr(task, "module", None), "__file__", None)
    if task_module_path is not None:
        project_root = Path(task_module_path).resolve().parents[1]
        for relative in (f"run/{task.task}_train.py", "run/cora_node_train.py", "run/qat/tasks.py", "run/eval/eval_utils.py",
                         "models/model.py", "ofa_datasets.py", "data/ofa_data.py",
                         "gp/nn/layer/pyg.py", "gp/nn/models/GNN.py", "gp/nn/models/util_model.py",
                         "gp/utils/graph.py", "gp/utils/utils.py"):
            path = project_root / relative
            dependencies[relative] = _file_sha256(path)
    result["dependency_sha256"] = dependencies
    vertices = getattr(params, "vertices", None)
    if vertices is not None and Path(vertices).is_file():
        result["vertices"] = {"path": str(Path(vertices).resolve()), "sha256": _file_sha256(vertices)}
    return result


RESULT_COLUMNS = [
    "task", "repeat", "sampling_seed", "binning", "bin_id", "condition", "group_size", "empty",
    "degree_interval_min", "degree_interval_max", "degree_min", "degree_max",
    "sampled_node_occurrences", "sampled_unique_nodes", "target_occurrences",
    "distinct_target_nodes_in_bin", "touched_query_count", "distinct_touched_targets",
    "baseline_accuracy", "condition_accuracy", "baseline_loss", "condition_loss",
    "delta_acc", "acc_drop_pp", "delta_acc_condition_minus_baseline_pp",
    "delta_accuracy_fraction", "delta_loss", "delta_loss_baseline_minus_condition",
    "baseline_correct", "condition_correct", "query_count", "loss_count",
    "baseline_loss_sum", "condition_loss_sum", "seconds", "reused_baseline",
    "baseline_auc", "condition_auc", "delta_auc",
]


def _save_state(output_dir, state, total_conditions, stage="running", error=None):
    _atomic_json(output_dir / "results_state.json", state)
    _atomic_csv(output_dir / "results.csv", state["rows"], RESULT_COLUMNS)
    _atomic_json(output_dir / "baseline.json", {
        "run_fingerprint": state["run_fingerprint"], "baselines": state["baselines"],
    })
    status = {"stage": stage, "run_fingerprint": state["run_fingerprint"],
              "conditions_completed": len(state["rows"]), "conditions_total": total_conditions,
              "baselines_completed": len(state["baselines"])}
    if error is not None:
        status["error"] = error
    _atomic_json(output_dir / "status.json", status)


def run_observation(params, task, cache_root: Path, output_dir: Path,
                    binning="rank", repeats=1, progress_callback=None):
    """Evaluate the entire fixed test split: FP32 baseline + 10 bins x 3 conditions.

    A resumed run must match checkpoint, every cache, sampling settings, graph,
    source code, device, and binning. Completed conditions are never rerun.
    """
    from run.eval.eval_utils import load_fp32_model
    from run.qat.tasks import TASKS
    if task.task not in TASKS or int(params.num_classes) != TASKS[task.task][1]:
        raise ValueError("Task/class configuration mismatch")
    if repeats < 1 or int(params.eval_batch_size) < 1:
        raise ValueError("repeats and eval_batch_size must be positive")
    if int(getattr(params, "hop", 2)) != 2:
        raise ValueError("Observation requires the original two-hop sampling")
    binning = {"numeric": "degree_width", "equal_width": "degree_width"}.get(binning, binning)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    caches, files = _read_caches(task, cache_root, params)
    fp32_groups = caches["fp32"]["features"]
    fp32_table = torch.cat(fp32_groups)
    if fp32_table.shape[1] != int(params.emb_dim):
        raise ValueError("Cache embedding dimension differs from checkpoint parameters")
    if hasattr(params, "saved_split"):
        for key, indices in task.split.items():
            if not torch.equal(torch.as_tensor(indices).reshape(-1),
                               torch.as_tensor(params.saved_split[key]).reshape(-1)):
                raise ValueError(f"Task {key} split differs from checkpoint metadata")
    node_to_bin, groups = degree_bins(task.degree, binning)
    inputs = _input_manifest(params, task, files, binning, repeats)
    input_fingerprint = _json_fingerprint(inputs)
    manifest_path = output_dir / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("input_fingerprint") != input_fingerprint:
            raise ValueError("Resume fingerprint mismatch; use a new output directory")
    else:
        if any((output_dir / name).exists() for name in ("sampling.pt", "results.csv", "results_state.json", "baseline.json")):
            raise ValueError("Existing observation artifacts have no manifest; refusing to mix runs")
        manifest = {"input_fingerprint": input_fingerprint, "inputs": inputs, "sampling_sha256": None}
        _atomic_json(manifest_path, manifest)
    id_datasets = build_id_datasets(params, task, fp32_groups)
    dataset = id_datasets["test"]
    if not len(dataset):
        raise ValueError("The full test dataset is empty")
    graph_repeats, sampling_hashes = [], []
    for repeat in range(repeats):
        graphs, checksum = _materialize_sharded(
            dataset, params, int(params.seed) + 10000 + repeat,
            output_dir / "sampling" / f"repeat_{repeat:03d}", input_fingerprint,
            progress_callback)
        graph_repeats.append(graphs)
        sampling_hashes.append(checksum)
    sampling_hash = _json_fingerprint(sampling_hashes)
    if manifest.get("sampling_sha256") not in (None, sampling_hash):
        raise ValueError("Saved sampling index changed; refusing to resume")
    manifest["sampling_sha256"] = sampling_hash
    manifest["sampling_index_sha256"] = sampling_hashes
    manifest["test_queries_per_repeat"] = len(dataset)
    run_fingerprint = _json_fingerprint({"input": input_fingerprint, "sampling": sampling_hash})
    manifest["run_fingerprint"] = run_fingerprint
    _atomic_json(manifest_path, manifest)
    statistics, node_rows = [], []
    for repeat, graphs in enumerate(graph_repeats):
        stats, appearances, targets = _graph_statistics(graphs, node_to_bin, len(fp32_table))
        statistics.append(stats)
        for node in range(len(node_to_bin)):
            node_rows.append({"repeat": repeat, "node_id": node,
                              "degree": int(task.degree[node]), "bin_id": int(node_to_bin[node]) + 1,
                              "sampled_occurrences": int(appearances[node]),
                              "target_occurrences": int(targets[node])})
    _atomic_csv(output_dir / "node_bins.csv", node_rows,
                ["repeat", "node_id", "degree", "bin_id", "sampled_occurrences", "target_occurrences"])
    state_path = output_dir / "results_state.json"
    if state_path.exists():
        state = json.loads(state_path.read_text())
        if state.get("run_fingerprint") != run_fingerprint:
            raise ValueError("Completed metrics belong to different sampling/checkpoint/features")
    else:
        state = {"run_fingerprint": run_fingerprint, "baselines": {}, "rows": []}
    completed = {(int(row["repeat"]), int(row["bin_id"]), row["condition"]) for row in state["rows"]}
    if len(completed) != len(state["rows"]):
        raise ValueError("Duplicate completed conditions in results_state.json")
    total_conditions = repeats * 10 * len(CONDITIONS)
    if len(completed) == total_conditions and len(state["baselines"]) == repeats:
        _save_state(output_dir, state, total_conditions, stage="complete")
        _emit(progress_callback, stage="complete", conditions_completed=total_conditions,
              conditions_total=total_conditions, resumed=True)
        return state
    device = torch.device(params.device)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Expected an explicit cpu/cuda device")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_fp32_model(params, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    fp32_table = fp32_table.to(device)
    alternatives = {name: caches[name]["features"][0].to(device) for name in ("a8w8", "a4w4")}
    collate_fn = dataset.get_collate_fn()
    _save_state(output_dir, state, total_conditions)
    try:
        verification_path = output_dir / "adapter_verification.json"
        if verification_path.exists():
            verification = json.loads(verification_path.read_text())
            if verification.get("run_fingerprint") != run_fingerprint or not verification.get("passed"):
                raise ValueError("Adapter verification belongs to a different run or failed")
        else:
            _emit(progress_callback, stage="adapter_verification")
            verification = verify_id_adapter(params, task, cache_root, model=model, device=device,
                                              samples=min(4, len(dataset)))
            verification["run_fingerprint"] = run_fingerprint
            _atomic_json(verification_path, verification)
        for repeat, graphs in enumerate(graph_repeats):
            baseline_key = str(repeat)
            if baseline_key not in state["baselines"]:
                baseline = _evaluate_graphs(model, graphs, collate_fn, fp32_table, params, device,
                                            progress_callback, {"repeat": repeat, "condition": "fp32", "bin_id": 0})
                state["baselines"][baseline_key] = baseline
                _save_state(output_dir, state, total_conditions)
            baseline = state["baselines"][baseline_key]
            for group in groups:
                for condition in CONDITIONS:
                    key = (repeat, group["bin_id"], condition)
                    if key in completed:
                        continue
                    stats = statistics[repeat][group["bin_id"] - 1]
                    reused = stats["touched_query_count"] == 0
                    if reused:
                        metrics = dict(baseline)
                        metrics["seconds"] = 0.0
                    else:
                        table = condition_table(fp32_table, alternatives.get(condition), group["node_ids"], condition)
                        metrics = _evaluate_graphs(model, graphs, collate_fn, table, params, device,
                                                   progress_callback,
                                                   {"repeat": repeat, "condition": condition, "bin_id": group["bin_id"]})
                        del table
                    drop = (baseline["accuracy"] - metrics["accuracy"]) * 100.0
                    delta_loss = metrics["loss"] - baseline["loss"]
                    row = {"task": task.task, "repeat": repeat, "sampling_seed": int(params.seed) + 10000 + repeat,
                           "binning": binning, "condition": condition,
                           **{key: value for key, value in group.items() if key != "node_ids"}, **stats,
                           "baseline_accuracy": baseline["accuracy"], "condition_accuracy": metrics["accuracy"],
                           "baseline_loss": baseline["loss"], "condition_loss": metrics["loss"],
                           "delta_acc": drop, "acc_drop_pp": drop,
                           "delta_acc_condition_minus_baseline_pp": -drop,
                           "delta_accuracy_fraction": metrics["accuracy"] - baseline["accuracy"],
                           "delta_loss": delta_loss, "delta_loss_baseline_minus_condition": -delta_loss,
                           "baseline_correct": baseline["correct"], "condition_correct": metrics["correct"],
                           "query_count": metrics["total"], "loss_count": metrics["loss_count"],
                           "baseline_loss_sum": baseline["loss_sum"], "condition_loss_sum": metrics["loss_sum"],
                           "seconds": metrics["seconds"], "reused_baseline": reused,
                           "baseline_auc": baseline.get("auc"), "condition_auc": metrics.get("auc"),
                           "delta_auc": (baseline["auc"] - metrics["auc"]) if "auc" in baseline else None}
                    state["rows"].append(row)
                    completed.add(key)
                    _save_state(output_dir, state, total_conditions)
                    _emit(progress_callback, stage="condition_complete", repeat=repeat,
                          bin_id=group["bin_id"], condition=condition,
                          conditions_completed=len(completed), conditions_total=total_conditions,
                          delta_acc=drop, delta_loss=delta_loss)
        _save_state(output_dir, state, total_conditions, stage="complete")
        _emit(progress_callback, stage="complete", conditions_completed=len(completed),
              conditions_total=total_conditions, resumed=False)
        return state
    except BaseException as error:
        _save_state(output_dir, state, total_conditions, stage="failed", error=f"{type(error).__name__}: {error}")
        raise
