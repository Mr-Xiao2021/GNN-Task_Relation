"""Estimate the FP32 GNN's per-batch live tensor footprint, not CUDA usage.

Run collect_memory_shapes.py first, then run this script in the OFA environment.
The real model executes on meta floating-point tensors with real CPU topology.
No Transformer, training, feature-cache loading, or numerical GEMMs are needed.

ATen-visible storages are counted once across aliases, and removed when their
last observed Tensor dies. Actual layer/relationship loops and Python lifetimes
are preserved, including the six retained outputs in h_list. Each operation's
live bytes are affine in N, E_0..E_4, C. Finite differences derive those exact
integer formulas; independent shape traces validate them before applying their
maximum to every saved test batch. Two CPU numerical forwards also check peaks.

This is a tensor-storage estimate. CUDA allocator granularity/reserved memory,
library-internal workspaces, global text caches, Transformer, Python objects,
and metric accumulation are outside the boundary. GPU kernel choices can
change actual peaks. Input g.x is replaced by an equal-size projection; the
node-input numerator counts one such buffer, not both or all layers' outputs.
"""

import csv
import json
import os
import sys
import weakref
from pathlib import Path

os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/lab2-memory-triton")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from torch_geometric.data import Data

from models.model import BinGraphModel, PyGRGCNEdge

TASKS = ["cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr"]
DIM = 768
ROW_BYTES = DIM * 4
MIB = 1024 ** 2


class LiveStorage(TorchDispatchMode):
    """Tensor weakrefs preserve no additional tensor lifetimes or allocations."""

    def __init__(self):
        super().__init__()
        self.refs = {}
        self.storages = {}
        self.total = 0
        self.peak = 0
        self.timeline = []
        self.ops = []

    def add(self, tensor):
        if not isinstance(tensor, torch.Tensor) or id(tensor) in self.refs:
            return
        tid = id(tensor)
        storage = tensor.untyped_storage()
        sid = storage._cdata
        if sid not in self.storages:
            size = storage.nbytes()
            self.storages[sid] = [size, 0]
            self.total += size
        self.storages[sid][1] += 1

        def gone(_):
            self.refs.pop(tid, None)
            record = self.storages[sid]
            record[1] -= 1
            if not record[1]:
                self.total -= record[0]
                del self.storages[sid]

        self.refs[tid] = weakref.ref(tensor, gone)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        for tensor in tree_flatten((args, kwargs))[0]:
            self.add(tensor)
        result = func(*args, **(kwargs or {}))
        for tensor in tree_flatten(result)[0]:
            self.add(tensor)
        self.peak = max(self.peak, self.total)
        self.timeline.append(self.total)
        self.ops.append(str(func))
        return result


def model_on(device):
    with torch.device(device):
        model = BinGraphModel(
            PyGRGCNEdge(6, 5, DIM, DIM, drop_ratio=0, JK="last"),
            "ST", DIM, 1, dropout=0,
        ).eval()
    return model


def trace(model, shape, device="meta"):
    n, *relations, classes = map(int, shape)
    edges = sum(relations)
    assert 0 < classes <= n and min(relations) >= 0
    # Numeric edge endpoints affect values but not these operators' storage
    # dimensions. Edge-type counts do affect index/gather/message dimensions.
    indices = torch.arange(edges) % n
    graph = Data(
        x=torch.zeros((n, DIM), device=device),
        edge_attr=torch.zeros((edges, DIM), device=device),
        edge_index=torch.stack((indices, indices)),
        edge_type=torch.repeat_interleave(torch.arange(5), torch.tensor(relations)),
        true_nodes_mask=torch.arange(n) < classes,
    )
    tracker = LiveStorage()
    for tensor in list(model.parameters()) + list(model.buffers()):
        tracker.add(tensor)
    for _, tensor in graph:
        tracker.add(tensor)
    with tracker, torch.no_grad():
        output = model(graph)
    assert output.shape == (classes, 1)
    return tracker


def derive_formulas(model):
    base = np.array([100, 150, 20, 30, 20, 30, 30], dtype=np.int64)
    cases = [base] + [base + row for row in np.eye(7, dtype=np.int64)]
    traces = [trace(model, case) for case in cases]
    assert all(t.ops == traces[0].ops for t in traces)
    timelines = np.array([t.timeline for t in traces], dtype=np.int64)
    slopes = (timelines[1:] - timelines[0]).T
    intercepts = timelines[0] - slopes @ base
    formulas = np.column_stack((intercepts, slopes))
    return formulas, traces[0].ops


def row_shape(row):
    return np.array([int(row["total_nodes"]),
                     *[int(row[f"relation_{i}_edges"]) for i in range(5)],
                     int(row["class_nodes"])], dtype=np.int64)


def validate(model, formulas, ops, rows):
    rng = np.random.default_rng(20261115)
    cases = [np.array([16, 30, 2, 7, 2, 7, 7]),
             np.array([100, 0, 4, 20, 4, 20, 20])]
    for task in TASKS:
        chosen = [r for r in rows if r["task"] == task]
        indices = set([0, len(chosen) - 1,
                       min(range(len(chosen)), key=lambda i: int(chosen[i]["total_nodes"])),
                       max(range(len(chosen)), key=lambda i: int(chosen[i]["total_edges"]))])
        indices.update(rng.choice(len(chosen), size=min(4, len(chosen)), replace=False).tolist())
        cases.extend(row_shape(chosen[i]) for i in sorted(indices))
    records = []
    for shape in cases:
        actual = trace(model, shape)
        expected = formulas @ np.array([1, *shape], dtype=np.int64)
        assert actual.ops == ops
        assert np.array_equal(actual.timeline, expected), shape
        assert actual.peak == int(expected.max())
        records.append(dict(device="meta", shape=shape.tolist(), peak_bytes=actual.peak,
                            all_operator_live_bytes_match=True))
    cpu_model = model_on("cpu")
    for shape in cases[:2]:
        actual = trace(cpu_model, shape, "cpu")
        predicted = int((formulas @ np.array([1, *shape], dtype=np.int64)).max())
        assert actual.peak == predicted, (actual.peak, predicted)
        records.append(dict(device="cpu", shape=shape.tolist(), peak_bytes=actual.peak,
                            peak_matches=True))
    return records


def write_csv(filename, rows):
    with (HERE / filename).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (HERE / "memory_batch_shapes.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    audit = json.loads((HERE / "memory_model_audit.json").read_text())
    model = model_on("meta")
    parameter_bytes = sum(t.numel() * t.element_size() for t in model.parameters())
    buffer_bytes = sum(t.numel() * t.element_size() for t in model.buffers())
    assert (parameter_bytes, buffer_bytes) == (96820228, 55360)
    expected_settings = dict(emb_dim=768, num_layers=6, rwpe=None,
                             dropout=0.0, JK="last", llm_name="ST")
    state = model.state_dict()
    for task in TASKS:
        record = audit["tasks"][task]
        assert all(record["architecture_sampling"][key] == value
                   for key, value in expected_settings.items())
        checkpoint = record["checkpoint"]
        assert checkpoint["parameter_bytes"] == parameter_bytes
        assert checkpoint["buffer_bytes"] == buffer_bytes
        assert {t["name"] for t in checkpoint["state_tensors"]} == set(state)
        for tensor in checkpoint["state_tensors"]:
            actual = state[tensor["name"]]
            assert list(actual.shape) == tensor["shape"]
            assert str(actual.dtype) == tensor["dtype"]
    formulas, ops = derive_formulas(model)
    validation = validate(model, formulas, ops, rows)
    unique_formulas = np.unique(formulas, axis=0)
    batches = []
    for row in rows:
        shape = row_shape(row)
        n, *relations, classes = shape
        e = sum(relations)
        # Trace already contains edge_index (16E), edge_type (8E), one mask (N).
        # Add other collated graph tensors, retained throughout forward.
        missing_metadata = int(row["static_metadata_bytes"]) - (24 * e + n)
        assert missing_metadata >= 0
        peaks = unique_formulas @ np.array([1, *shape], dtype=np.int64)
        winner = int(np.argmax(peaks))
        peak = int(peaks[winner]) + int(missing_metadata)
        ordinary = int(row["real_nodes"]) * ROW_BYTES
        all_nodes = int(n) * ROW_BYTES
        batches.append(dict(
            task=row["task"], batch_index=int(row["batch_index"]), items=int(row["items"]),
            real_nodes=int(row["real_nodes"]), auxiliary_nodes=int(row["auxiliary_nodes"]),
            total_edges=int(e), model_bytes=parameter_bytes + buffer_bytes,
            ordinary_input_bytes=ordinary, auxiliary_input_bytes=all_nodes - ordinary,
            all_node_input_bytes=all_nodes, edge_input_bytes=int(e) * ROW_BYTES,
            static_metadata_bytes=int(row["static_metadata_bytes"]),
            estimated_tensor_peak_bytes=peak,
            ordinary_input_percent=100 * ordinary / peak,
            all_node_input_percent=100 * all_nodes / peak,
            peak_formula_index=winner,
        ))
    summaries = []
    for task in TASKS:
        selected = [row for row in batches if row["task"] == task]
        count = len(selected)
        total_peak = sum(row["estimated_tensor_peak_bytes"] for row in selected)
        ordinary = sum(row["ordinary_input_bytes"] for row in selected)
        all_nodes = sum(row["all_node_input_bytes"] for row in selected)
        summary = dict(
            task=task, test_items=sum(row["items"] for row in selected), batches=count,
            batch_size=max(row["items"] for row in selected),
            model_mib=(parameter_bytes + buffer_bytes) / MIB,
            mean_ordinary_input_mib=ordinary / count / MIB,
            mean_all_node_input_mib=all_nodes / count / MIB,
            mean_edge_input_mib=sum(row["edge_input_bytes"] for row in selected) / count / MIB,
            mean_estimated_tensor_peak_mib=total_peak / count / MIB,
            max_estimated_tensor_peak_mib=max(row["estimated_tensor_peak_bytes"] for row in selected) / MIB,
            ordinary_input_percent=100 * ordinary / total_peak,
            all_node_input_percent=100 * all_nodes / total_peak,
            mean_of_batch_ordinary_percent=float(np.mean([row["ordinary_input_percent"] for row in selected])),
            mean_of_batch_all_node_percent=float(np.mean([row["all_node_input_percent"] for row in selected])),
            ordinary_percent_upper_bound=100 * ordinary / (ordinary + count * (parameter_bytes + buffer_bytes)),
        )
        assert summary["ordinary_input_percent"] <= summary["ordinary_percent_upper_bound"]
        summaries.append(summary)
        print(json.dumps(summary), flush=True)
    write_csv("memory_batch_breakdown.csv", batches)
    write_csv("memory_task_summary.csv", summaries)
    (HERE / "memory_estimator_validation.json").write_text(json.dumps(dict(
        scope="FP32 GNN per-batch ATen-visible storage peak estimate; not CUDA peak",
        aggregation="sum(batch input bytes) / sum(batch estimated peak bytes)",
        dimensions=["constant", "N", "E0", "E1", "E2", "E3", "E4", "C"],
        parameter_bytes=parameter_bytes, buffer_bytes=buffer_bytes,
        traced_operations=len(ops), formulas=unique_formulas.tolist(),
        metadata_correction="static_metadata_bytes - (24*E + N)",
        validation=validation, torch_version=torch.__version__,
    ), indent=2) + "\n")


if __name__ == "__main__":
    main()
