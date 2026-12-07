"""Collect exact FP32 GNN inference shapes without sampling or model execution.

Reads the previously verified full-test graph sources from sampling_sources.csv.
Preserves item order and repeated original IDs, including batches across shard
boundaries. Outputs memory_batch_shapes.csv and memory_model_audit.json only.

Run from the project root using the OFA Python environment:
    python -B run/mix_precision_exp/lab2/collect_memory_shapes.py
"""
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from ofa_datasets import OFA_collater

TASKS = ["cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr"]
BUFFER_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")
COUNT_FIELDS = ["real_nodes", "auxiliary_nodes", "total_nodes", "total_edges",
                *(f"relation_{i}_edges" for i in range(5)), "class_nodes", "target_nodes"]
METADATA_FIELDS = {"edge_index", "edge_type", "true_nodes_mask", "noi_node_mask",
                   "target_node_mask", "feat_node_mask", "bin_labels", "y", "batch",
                   "ptr", "sample_num_nodes", "num_classes"}


def metadata_bytes(row):
    # int64 edge_index/edge_type: 24E; 4 bool masks + FP32 bin_labels +
    # int64 batch: 16N; int64 y/sample_num_nodes/num_classes/ptr: 32B+8.
    return 24 * row["total_edges"] + 16 * row["total_nodes"] + 32 * row["items"] + 8


def verify_metadata(graphs, row):
    batch = OFA_collater()(graphs)
    fields = {key: value for key, value in batch.items() if key not in {"x", "edge_attr"}}
    if set(fields) != METADATA_FIELDS:
        raise ValueError(f"Unexpected collated metadata: {set(fields)}")
    storage_sizes = {}
    for value in fields.values():
        storage = value.untyped_storage()
        storage_sizes[storage._cdata] = storage.nbytes()
    actual = sum(storage_sizes.values())
    if actual != row["static_metadata_bytes"]:
        raise ValueError(f"Metadata storage formula mismatch: {actual} vs {row['static_metadata_bytes']}")
    return dict(batch_index=row["batch_index"], static_metadata_bytes=actual,
                fields=[tensor_record(name, value) for name, value in fields.items()])


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def resolve(path):
    path = Path(path)
    return path if path.is_absolute() else ROOT / path


def checked_path(path, expected):
    path = resolve(path)
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch: {path}: {actual} != {expected}")
    return path


def tensor_record(name, value):
    return dict(name=name, shape=list(value.shape), dtype=str(value.dtype),
                numel=value.numel(), element_bytes=value.element_size(),
                bytes=value.numel() * value.element_size())


def audit_model(inputs):
    record = inputs["checkpoint"]
    path = checked_path(record["path"], record["sha256"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    state = checkpoint["model"]
    tensors = []
    for name, value in state.items():
        row = tensor_record(name, value)
        row["kind"] = "buffer" if name.endswith(BUFFER_SUFFIXES) else "parameter"
        tensors.append(row)
    # These checkpoints contain only the model's parameters and BatchNorm buffers.
    parameter_bytes = sum(row["bytes"] for row in tensors if row["kind"] == "parameter")
    buffer_bytes = sum(row["bytes"] for row in tensors if row["kind"] == "buffer")
    result = dict(path=str(path.relative_to(ROOT)), sha256=record["sha256"],
                  parameter_bytes=parameter_bytes, buffer_bytes=buffer_bytes,
                  total_bytes=parameter_bytes + buffer_bytes,
                  parameter_count=sum(row["numel"] for row in tensors if row["kind"] == "parameter"),
                  state_tensors=tensors)
    del checkpoint, state
    return result


def audit_features(inputs):
    record = inputs["features"]["fp32"]
    path = resolve(record["path"])
    if not path.exists():
        # Cora's earlier manifest predates the cache's dataset-directory move.
        task = inputs["task"]
        dataset = "cora" if task.startswith("cora_") else "pubmed" if task.startswith("pubmed_") else task
        path = ROOT / "run/mix_precision_exp/fp32" / dataset / f"{task}.pt"
    path = checked_path(path, record["sha256"])
    cache = torch.load(path, map_location="cpu", weights_only=False)
    fields = cache.get("fields", [])
    groups = []
    for index, value in enumerate(cache["features"]):
        name = fields[index] if isinstance(fields, (list, tuple)) and index < len(fields) else str(index)
        row = tensor_record(name, value)
        row["group_index"] = index
        row["ordinary_nodes"] = index == 0
        groups.append(row)
    return dict(path=str(path.relative_to(ROOT)), manifest_path=record["path"],
                sha256=record["sha256"], groups=groups,
                total_bytes=sum(row["bytes"] for row in groups),
                total_rows=sum(row["shape"][0] for row in groups))


def graph_counts(graph):
    real = torch.as_tensor(graph.feat_node_mask, dtype=torch.bool)
    noi = torch.as_tensor(graph.noi_node_mask, dtype=torch.bool)
    classes = torch.as_tensor(graph.true_nodes_mask, dtype=torch.bool)
    targets = torch.as_tensor(graph.target_node_mask, dtype=torch.bool)
    auxiliary = noi | classes
    if not torch.equal(auxiliary, ~real) or bool((targets & ~real).any()):
        raise ValueError("Inconsistent ordinary/auxiliary/target masks")
    n = len(real)
    if tuple(graph.x.shape) != (n, 1):
        raise ValueError("Expected an ID-only node matrix")
    edge_types = torch.as_tensor(graph.edge_type, dtype=torch.long)
    e = len(edge_types)
    if tuple(graph.edge_index.shape) != (2, e) or tuple(graph.edge_attr.shape) != (e, 1):
        raise ValueError("Inconsistent edge shapes")
    relations = torch.bincount(edge_types, minlength=5)
    if relations.numel() != 5:
        raise ValueError("Expected relation types 0 through 4")
    counts = dict(real_nodes=int(real.sum()), auxiliary_nodes=int(auxiliary.sum()),
                  total_nodes=n, total_edges=e, class_nodes=int(classes.sum()),
                  target_nodes=int(targets.sum()))
    counts.update({f"relation_{i}_edges": int(relations[i]) for i in range(5)})
    return counts


def collect_task(task, summary, sources):
    manifest_path = checked_path(summary["source_manifest"], summary["source_manifest_sha256"])
    manifest = json.loads(manifest_path.read_text())
    inputs = manifest["inputs"]
    settings = inputs["architecture_sampling"]
    batch_size = int(summary["eval_batch_size"])
    seed = int(summary["sampling_seed"])
    if int(settings["eval_batch_size"]) != batch_size or settings["emb_dim"] != 768:
        raise ValueError("Manifest/summary architecture mismatch")
    batches = []
    current = None
    current_graphs = []
    first_graphs = None
    last_graphs = None
    item = 0
    source_records = []
    for source_index, source in enumerate(sources):
        if source["source_id"] != f"{task}:{source_index:03d}":
            raise ValueError("Unexpected graph source order")
        if int(source["batch_size"]) != batch_size or int(source["sampling_seed"]) != seed:
            raise ValueError("Inconsistent sampling settings")
        if int(source["repeat"]) != 0:
            raise ValueError("Expected exactly the existing repeat 0")
        path = checked_path(source["path"], source["sha256"])
        payload = torch.load(path, map_location="cpu", weights_only=False)
        graphs = payload["graphs"][0] if task == "cora_node" else payload["graphs"]
        if len(graphs) != int(source["subgraphs"]):
            raise ValueError("Graph source count mismatch")
        for graph in graphs:
            if current is None:
                current = dict(task=task, repeat=0, batch_index=len(batches), sampling_seed=seed,
                               configured_batch_size=batch_size, items=0,
                               first_item_index=item, last_item_index=item,
                               **{field: 0 for field in COUNT_FIELDS})
            current_graphs.append(graph)
            counts = graph_counts(graph)
            if counts["class_nodes"] != int(settings["num_classes"]):
                raise ValueError("Unexpected ClassNode count")
            for field in COUNT_FIELDS:
                current[field] += counts[field]
            current["items"] += 1
            current["last_item_index"] = item
            item += 1
            if current["items"] == batch_size:
                current["static_metadata_bytes"] = metadata_bytes(current)
                batches.append(current)
                if first_graphs is None:
                    first_graphs = current_graphs
                last_graphs = current_graphs
                current_graphs = []
                current = None
        source_records.append(dict(source_id=source["source_id"], path=source["path"],
                                   sha256=source["sha256"], graphs=len(graphs)))
        del graphs, payload
    if current is not None:
        current["static_metadata_bytes"] = metadata_bytes(current)
        batches.append(current)
        last_graphs = current_graphs
        if first_graphs is None:
            first_graphs = current_graphs
    total_real = sum(row["real_nodes"] for row in batches)
    if item != int(summary["test_items"]) or total_real != int(summary["total_real_node_rows"]):
        raise ValueError("Collected counts disagree with task_summary.csv")
    if sum(row["items"] for row in batches) != item:
        raise ValueError("Incomplete batch assembly")
    metadata_checks = [verify_metadata(first_graphs, batches[0]),
                       verify_metadata(last_graphs, batches[-1])]
    audit = dict(architecture_sampling=settings,
                 source_manifest=str(manifest_path.relative_to(ROOT)),
                 source_manifest_sha256=summary["source_manifest_sha256"],
                 sampling_sources=source_records,
                 checkpoint=audit_model(inputs), feature_cache=audit_features(inputs),
                 validation=dict(test_items=item, batches=len(batches),
                                 total_real_node_rows=total_real,
                                 total_nodes=sum(row["total_nodes"] for row in batches),
                                 total_edges=sum(row["total_edges"] for row in batches),
                                 matches_task_summary=True, all_source_hashes_verified=True,
                                 metadata_bytes_formula="24*total_edges + 16*total_nodes + 32*items + 8",
                                 metadata_batch_checks=metadata_checks))
    print(f"{task}: {item:,} items, {len(batches):,} batches, {total_real:,} ordinary rows; verified", flush=True)
    return batches, audit


def main():
    with (HERE / "task_summary.csv").open(newline="") as handle:
        summaries = {row["task"]: row for row in csv.DictReader(handle)}
    sources = defaultdict(list)
    with (HERE / "sampling_sources.csv").open(newline="") as handle:
        for row in csv.DictReader(handle):
            sources[row["task"]].append(row)
    rows = []
    audit = dict(schema=1,
                 description="Exact saved inference batch shapes and FP32 tensor capacities; no model execution or peak-memory measurement.",
                 input_hashes={name: sha256(HERE / name) for name in ("sampling_sources.csv", "task_summary.csv")},
                 counting="Ordinary node occurrences are retained; no within- or across-item ID deduplication. Batches preserve saved item order across source shards.",
                 tasks={})
    for task in TASKS:
        task_rows, task_audit = collect_task(task, summaries[task], sources[task])
        rows.extend(task_rows)
        audit["tasks"][task] = task_audit
    with (HERE / "memory_batch_shapes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (HERE / "memory_model_audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
