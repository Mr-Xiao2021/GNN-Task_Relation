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
CONDITIONS = ("a8w8", "a8w4", "a4w4")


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


# The saved input configs include the source hashes used to create the fixed graphs.
# Pin the exact replay helpers that preserve fixed task inputs and cache identity checks.
_REPLAY_SOURCE_UPDATES = {
    "cache_validation": (
        "51d85b46e81426ef8dc08b0201e0f1af9b23e88dfea86dda38f8f938269e5126",
        "4330bdb030da0cb49ccde7283ff81385f47553e6c043c50bd654145c0b4c97f6",
    ),
    "run/eval/eval_utils.py": (
        "bb6e6244cfe23bd3d3205bc086d01ab3154debbc031eb9bca02e0ef5798864e0",
        "7e281fb2769a84af4dd926ddc75d8908e9420ce5c49c5546141f722c4a19912d",
    ),
    "run_task.py": (
        "8006bcd5084cc627e9ec49866ec5abca3d9bccc7844e020c33576a18a2bafa8c",
        "7cdea4ddcbf804e4d048575b7c47f6f56ce36578b4cb790633832e8a277edf46",
    ),
}


def check_fixed_dependencies(original, current, root, task_source):
    """Validate current source bytes against the saved graph-generation manifest."""
    local_tasks = Path(task_source).resolve().relative_to(root).as_posix()
    for name, expected in original.get("dependency_sha256", {}).items():
        if not (name.startswith(("run/", "models/", "data/", "gp/"))
                or name == "ofa_datasets.py" or original.get("schema", 1) >= 2):
            continue
        key = local_tasks if name == "run/qat/tasks.py" else name
        actual = current["dependency_sha256"].get(key)
        if actual != expected and _REPLAY_SOURCE_UPDATES.get(name) != (expected, actual):
            raise ValueError("Original inference dependency changed: " + key)


def _input_manifest(params, task, files, binning, repeats, *, task_source=None):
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
            if relative == "run/qat/tasks.py" and task_source is not None:
                relative = Path(task_source).resolve().relative_to(project_root).as_posix()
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
