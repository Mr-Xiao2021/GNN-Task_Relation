"""Replay the six existing fixed test sets with their FP32 text embeddings.

This adapter reads local artifacts only. It neither loads a Transformer nor
imports the historical training/evaluation adapters or resamples any graphs.
"""
from __future__ import annotations

import bisect
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from torch_geometric.data import Batch


ROOT = Path(__file__).resolve().parents[3]
MIX = ROOT / "run/mix_precision_exp"
INPUTS = MIX / "lab1/select_quant/inputs"
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr")
DATASETS = {
    "cora_node": "cora", "cora_link": "cora",
    "pubmed_node": "pubmed", "pubmed_link": "pubmed",
    "arxiv": "arxiv", "wn18rr": "wn18rr",
}
FIELDS = ("node_text_feat", "edge_text_feat", "noi_node_text_feat",
          "class_node_text_feat", "prompt_edge_text_feat")
KG_FIELDS = (FIELDS[0], FIELDS[1], FIELDS[3], FIELDS[4], FIELDS[2])


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _load(path):
    # These are trusted repository-generated checkpoints, embeddings and PyG
    # graphs; PyG and NumPy objects require the complete local artifact loader.
    return torch.load(path, map_location="cpu", weights_only=False)


def _json_fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode()).hexdigest()


def _record(path, expected_sha256=None):
    path = Path(path).resolve()
    _require(path.is_file(), f"Missing local input: {path}")
    digest = file_sha256(path)
    _require(expected_sha256 is None or digest == expected_sha256,
             f"Input SHA256 differs from the fixed test configuration: {path}")
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


class GraphShards:
    """Ordered read-only graph sequence retaining at most one shard in memory."""

    def __init__(self, directory, records):
        self.directory = Path(directory)
        self.records = records
        self.ends = []
        for record in records:
            _require(int(record["count"]) > 0, "Empty fixed graph shard")
            self.ends.append((self.ends[-1] if self.ends else 0) + int(record["count"]))
        self.cached_index = None
        self.cached_graphs = None

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect.bisect_right(self.ends, index)
        if shard != self.cached_index:
            self.cached_graphs = _load(self.directory / self.records[shard]["file"])["graphs"]
            _require(len(self.cached_graphs) == int(self.records[shard]["count"]),
                     "Fixed graph shard count differs from its manifest")
            self.cached_index = shard
        offset = self.ends[shard - 1] if shard else 0
        return self.cached_graphs[index - offset]

    def release(self):
        self.cached_index = self.cached_graphs = None


def _fixed_graphs(directory, config, params):
    sampling = config["sampling"]
    records = []
    if sampling["format"] == "monolithic":
        path = directory / sampling["file"]
        records.append(_record(path, sampling["sha256"]))
        payload = _load(path)
        _require(payload["input_fingerprint"] == sampling["input_fingerprint"],
                 "Fixed graph input identity differs from configuration")
        repeats = payload["graphs"]
        _require(payload["seeds"] == [int(params.seed) + 10000 + i for i in range(len(repeats))],
                 "Fixed graph sampling seeds differ from metadata")
    elif sampling["format"] == "sharded":
        _require(int(config["launch"]["repeats"]) == 1,
                 "Sharded input format currently describes exactly one fixed repeat")
        graph_dir = directory / sampling["directory"]
        for entry in sampling["shards"]:
            path = graph_dir / entry["file"]
            _require(path.resolve().parent == graph_dir.resolve(), "Invalid fixed shard path")
            records.append(_record(path, entry["sha256"]))
        repeats = [GraphShards(graph_dir, sampling["shards"])]
    else:
        raise ValueError(f"Unsupported fixed graph format: {sampling['format']}")
    _require(len(repeats) == int(config["launch"]["repeats"]), "Fixed repeat count mismatch")
    _require(all(len(graphs) == int(config["query_count"]) for graphs in repeats),
             "Fixed graphs do not cover the configured test set")
    return repeats, records


def load_task(task_name):
    """Load one local RGCN checkpoint, FP32 text table and fixed test sequence.

    The returned dictionary contains ``params``, ``state``, ``config``,
    ``features`` (CPU FP32), ``graph_repeats``, ``reference`` and ``provenance``.
    All stored file checksums are verified before any inference takes place.
    """
    _require(task_name in TASKS, f"Unknown task: {task_name}")
    directory = INPUTS / task_name
    config_path = directory / "config.json"
    config = json.loads(config_path.read_text())
    _require(config["task"] == config["launch"]["task"] == task_name, "Fixed input task mismatch")
    launch, original = config["launch"], config["original"]
    checkpoint_path, vertices_path = Path(launch["checkpoint"]), Path(launch["vertices"])
    checkpoint_record = _record(checkpoint_path, original["checkpoint"]["sha256"])
    vertices_record = _record(vertices_path, original["vertices"]["sha256"])
    saved = _load(vertices_path)
    values = dict(saved["params"])
    _require(values["task"] == task_name and values["llm_name"] == "ST", "Checkpoint metadata task/frontend mismatch")
    architecture = original["architecture_sampling"]
    for name, value in architecture.items():
        if name != "eval_batch_size" and name in values:
            _require(values[name] == value, f"Checkpoint/fixed graph setting differs: {name}")
    values.update(architecture)
    values.update(task=task_name, eval_batch_size=int(launch["eval_batch_size"]),
                  test_rep=int(launch["repeats"]), num_workers=0,
                  metric_name="auc" if task_name.endswith("_link") else "accuracy",
                  checkpoint=checkpoint_path, vertices=vertices_path)
    params = SimpleNamespace(**values)
    _require(params.eval_batch_size > 0 and params.test_rep > 0, "Invalid fixed evaluation settings")
    checkpoint = _load(checkpoint_path)
    _require("model" in checkpoint, "Checkpoint has no model state")

    # Cora's original manifest predates the dataset subdirectories. The exact
    # feature bytes/identity remain the authority after the cache was moved.
    feature_path = MIX / "fp32" / DATASETS[task_name] / f"{task_name}.pt"
    expected_features = original["features"]["fp32"]
    feature_record = _record(feature_path, expected_features["sha256"])
    payload = _load(feature_path)
    metadata = payload["metadata"]
    fields = KG_FIELDS if task_name == "wn18rr" else FIELDS
    _require(payload["task"] == task_name and tuple(payload["fields"]) == fields,
             "FP32 feature task or text-field order mismatch")
    _require(metadata["precision"] == "fp32" and metadata["abits"] == metadata["wbits"] == 32,
             "Expected unquantized FP32 Transformer features")
    _require(metadata["identity_sha256"] == expected_features["identity_sha256"] ==
             _json_fingerprint(metadata["identity"]), "FP32 text encoder identity mismatch")
    groups = payload["features"]
    _require(len(groups) == len(fields), "Missing FP32 text feature groups")
    for field, group in zip(fields, groups):
        _require(group.dtype == torch.float32 and group.ndim == 2 and
                 group.shape[1] == params.emb_dim and bool(torch.isfinite(group).all()),
                 f"Invalid FP32 text feature group: {field}")
    _require(torch.equal(payload["node_ids"], torch.arange(len(groups[0]))), "Native vertex ID order mismatch")
    features = torch.cat(groups, dim=0).contiguous()
    graph_repeats, graph_records = _fixed_graphs(directory, config, params)
    provenance = {
        "task": task_name, "config": _record(config_path),
        "checkpoint": {**checkpoint_record, "epoch": checkpoint.get("epoch")},
        "vertices": vertices_record,
        "features": {**feature_record, "identity_sha256": metadata["identity_sha256"],
                     "fields": list(fields), "group_sizes": [len(group) for group in groups],
                     "dtype": "float32", "precision": "fp32"},
        "sampling": {"format": config["sampling"]["format"], "files": graph_records,
                     "query_count_per_repeat": config["query_count"],
                     "repeats": len(graph_repeats), "eval_batch_size": params.eval_batch_size},
        "transformer_instantiated": False,
    }
    return dict(params=params, state=checkpoint["model"], config=config, features=features,
                graph_repeats=graph_repeats, reference=config["baseline_reference"]["rgcn"],
                provenance=provenance)


def _text_ids(values, table_size):
    values = torch.as_tensor(values)
    _require(values.ndim == 2 and values.shape[1] == 1, "Expected one-column stable text IDs")
    ids = values.reshape(-1).long()
    _require(not values.is_floating_point() or torch.equal(values.reshape(-1), ids.to(values.dtype)),
             "Noninteger stable text ID")
    _require(not ids.numel() or (int(ids.min()) >= 0 and int(ids.max()) < table_size),
             "Stable text ID outside FP32 feature table")
    return ids


def iter_batches(bundle, batch_size=None, max_batches=0):
    """Yield ``(repeat_index, batch_index, PyG Batch)`` in saved query order.

    ``max_batches=0`` replays all graphs; a positive value limits each repeat.
    Stored graph objects and their IDs are never mutated by hydration/forward.
    """
    size = bundle["params"].eval_batch_size if batch_size is None else int(batch_size)
    _require(size > 0 and max_batches >= 0, "Invalid batch size or max_batches")
    features = bundle["features"]
    for repeat, graphs in enumerate(bundle["graph_repeats"]):
        try:
            for batch_index, start in enumerate(range(0, len(graphs), size)):
                if max_batches and batch_index >= max_batches:
                    break
                items = []
                for index in range(start, min(start + size, len(graphs))):
                    item = graphs[index].clone()
                    # Original graph artifacts store NumPy arrays. Convert just
                    # the ID columns before PyG collates graph offsets/masks.
                    item.x = torch.as_tensor(item.x)
                    item.edge_attr = torch.as_tensor(item.edge_attr)
                    items.append(item)
                batch = Batch.from_data_list(items)
                batch.x = features[_text_ids(batch.x, len(features))]
                batch.edge_attr = features[_text_ids(batch.edge_attr, len(features))]
                yield repeat, batch_index, batch
        finally:
            if isinstance(graphs, GraphShards):
                graphs.release()
