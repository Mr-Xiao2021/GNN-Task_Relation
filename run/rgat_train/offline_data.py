"""Read-only numeric data for the six RGAT training tasks (load_texts=False).

Uses the same prompt-graph builders and positive/negative splits as the current
RGCN experiments. The Transformer is never constructed or invoked. Existing
FP32 embeddings replace the legacy cache's embedding arrays in memory only.
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault("TRITON_CACHE_DIR", str(ROOT / "run/rgat_train/.cache/triton"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from torch_geometric.utils import to_networkx

from data.KG.gen_data import KGOFADataset
from data.single_graph.gen_data import SingleGraphOFADataset
from run.qat.tasks import FIELDS, KG_FIELDS, TASKS, fixed_link_split


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(value):
    value = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class CacheOnlyEncoder:
    """Supply the cache namespace; fail if any encoding is attempted."""
    llm_name = "ST"
    model = None

    def encode(self, *args, **kwargs):
        raise RuntimeError("RGAT training requires existing numeric caches; text encoding is disabled")

    get_model = encode


class ReadOnlyCache:
    def _process(self):
        missing = [str(path) for path in self.processed_paths if not Path(path).is_file()]
        if missing:
            raise FileNotFoundError("Missing offline cache files (will not regenerate): " + ", ".join(missing))

    def process(self):
        raise RuntimeError("RGAT data loading must not regenerate the shared cache")


class NumericSingleGraphDataset(ReadOnlyCache, SingleGraphOFADataset):
    pass


class NumericKGDataset(ReadOnlyCache, KGOFADataset):
    pass


def _manifest(task):
    base = ROOT / "run/mix_precision_exp/lab1/select_quant/runs"
    path = (base / "cora_node_rank_20261113/manifest.json" if task == "cora_node"
            else base / "five_tasks_20261113" / task / "manifest.json")
    return path, json.loads(path.read_text())["inputs"]


def _check_graph_source(task, dataset, inputs):
    """Compare cached topology/labels with canonical local graph sources."""
    graph = dataset.data
    expected = inputs["graph_edges_sha256"]
    if tensor_hash(graph.edge_index) != expected:
        raise ValueError(f"{task}: numeric cache topology differs from the original task graph")
    if task.startswith(("cora_", "pubmed_")):
        name = "Cora" if task.startswith("cora_") else "Pubmed"
        path = ROOT / "data/single_graph" / name / f"{name.lower()}.pt"
        original = torch.load(path, map_location="cpu", weights_only=False)
        canonical = torch.tensor(list(to_networkx(original, to_undirected=True).edges()), dtype=torch.long).T
        if not torch.equal(canonical, graph.edge_index) or not torch.equal(original.y, graph.y):
            raise ValueError(f"{task}: cached graph is inconsistent with the canonical original graph")
        for key in ("train_masks", "val_masks", "test_masks"):
            left, right = getattr(original, key), getattr(graph, key)
            left = torch.stack([torch.as_tensor(v) for v in left]) if isinstance(left, (list, tuple)) else torch.as_tensor(left)
            right = torch.stack([torch.as_tensor(v) for v in right]) if isinstance(right, (list, tuple)) else torch.as_tensor(right)
            if not torch.equal(left, right):
                raise ValueError(f"{task}: cached {key} differs from original")
        return [path]
    if task == "arxiv":
        path = ROOT / "cache_data/arxiv/raw/ogbn_arxiv/processed/geometric_data_processed.pt"
        original = torch.load(path, map_location="cpu", weights_only=False)[0]
        if not torch.equal(original.edge_index, graph.edge_index) or not torch.equal(original.y, graph.y):
            raise ValueError("Arxiv numeric graph differs from the original OGB graph")
        return [path]
    # Knowledge-graph relation and entity IDs must use the original file order.
    kg_root = ROOT / "data/KG/WN18RR"
    paths = [kg_root / "entity2text.txt"] + [kg_root / f"{s}.txt" for s in ("train", "valid", "test")]
    entity_ids = {line.split("\t")[0]: i for i, line in enumerate(paths[0].read_text().splitlines())}
    relations = {}
    converted = dataset.get_idx_split()
    for split, path in zip(("train", "valid", "test"), paths[1:]):
        edges, types = [], []
        for line in path.read_text().splitlines():
            head, relation, tail = line.split()
            for entity in (head, tail):
                if entity not in entity_ids:
                    entity_ids[entity] = len(entity_ids)
            if relation not in relations:
                relations[relation] = len(relations)
            edges.append([entity_ids[head], entity_ids[tail]])
            types.append(relations[relation])
        if not torch.equal(torch.tensor(edges), torch.as_tensor(converted[split][0])):
            raise ValueError(f"WN18RR {split} cached entity IDs differ from source")
        if not torch.equal(torch.tensor(types), torch.as_tensor(converted[split][1])):
            raise ValueError(f"WN18RR {split} cached relation IDs differ from source")
    if len(entity_ids) != graph.num_nodes:
        raise ValueError("WN18RR cached entity count differs from source")
    if not torch.equal(graph.edge_index, torch.as_tensor(converted["train"][0]).T):
        raise ValueError("WN18RR message-passing graph must contain training triples only")
    return paths


def load_data(task, params):
    """Return numeric train/val/test datasets and checkpoint-ready metadata.

    metadata['split'], ['negative_edges'], and ['degree'] are tensors and can be
    saved with torch.save; metadata['summary'] is JSON serializable.
    """
    if task not in TASKS:
        raise ValueError(f"Unsupported task: {task}")
    if getattr(params, "llm_name", "ST") != "ST":
        raise ValueError("These existing offline feature caches use the ST encoder")
    params.load_texts = False
    params.load_text = False
    name, classes, metric = TASKS[task]
    klass = NumericKGDataset if task == "wn18rr" else NumericSingleGraphDataset
    dataset = klass(name, load_texts=False, root=str(ROOT / "cache_data"), encoder=CacheOnlyEncoder())
    manifest_path, inputs = _manifest(task)
    original_paths = _check_graph_source(task, dataset, inputs)
    feature_root = Path(getattr(params, "feature_root", None) or ROOT / "run/mix_precision_exp/fp32")
    if not feature_root.is_absolute():
        feature_root = ROOT / feature_root
    feature_path = feature_root / task.split("_")[0] / f"{task}.pt"
    if not feature_path.is_file():
        raise FileNotFoundError(f"Existing FP32 features required: {feature_path}")
    checksum = file_hash(feature_path)
    if checksum != inputs["features"]["fp32"]["sha256"]:
        raise ValueError(f"{task}: FP32 cache checksum does not match the verified original experiment")
    cache = torch.load(feature_path, map_location="cpu", weights_only=False)
    fields = list(KG_FIELDS if task == "wn18rr" else FIELDS)
    identity = cache["metadata"]["identity"]
    if cache["task"] != task or list(cache["fields"]) != fields or identity["task"] != task:
        raise ValueError(f"{task}: incompatible feature-cache task/field ordering")
    graph = dataset.data
    if not torch.equal(torch.as_tensor(cache["node_ids"]), torch.arange(graph.num_nodes)):
        raise ValueError(f"{task}: feature rows do not cover original node IDs in order")
    group_shapes = {}
    for field, values in zip(fields, cache["features"]):
        if values.dtype != torch.float32 or values.ndim != 2 or values.shape[1] != 768:
            raise ValueError(f"{task}/{field}: expected [N,768] FP32 features")
        if not bool(torch.isfinite(values).all()):
            raise ValueError(f"{task}/{field}: non-finite cached features")
        # Original builders expect numpy arrays (repeat(..., axis=0)). This is a
        # zero-copy view; raw text is never passed into a prompt graph.
        setattr(graph, field, values.detach().cpu().contiguous().numpy())
        group_shapes[field] = list(values.shape)
    if len(graph.node_text_feat) != graph.num_nodes:
        raise ValueError("Ordinary feature count does not match graph nodes")

    negative_edges = None
    if metric == "auc":
        split, negative_edges = fixed_link_split(graph.edge_index, graph.num_nodes, params.seed)
        topology = graph.edge_index[:, split["train"]]
        protocol = "85/5/10 undirected-pair split; fixed disjoint negatives; training edges only for topology"
    elif task == "wn18rr":
        converted = dataset.get_idx_split()
        counts = [len(converted[s][0]) for s in ("train", "valid", "test")]
        boundaries = np.cumsum([0] + counts)
        split = {s: torch.arange(int(boundaries[i]), int(boundaries[i+1]))
                 for i, s in enumerate(("train", "valid", "test"))}
        topology = graph.edge_index
        protocol = "official relation-prediction triples; training triples only for topology"
    else:
        split = (graph.split if task == "arxiv" else {
            s: getattr(graph, attr)[0].nonzero().flatten()
            for s, attr in (("train", "train_masks"), ("valid", "val_masks"), ("test", "test_masks"))})
        topology = graph.edge_index
        protocol = "official node splits; full transductive graph topology; held-out labels excluded from training"
    if params.seed == inputs["architecture_sampling"]["seed"] or metric != "auc":
        for split_name, ids in split.items():
            if tensor_hash(ids) != inputs["splits"][split_name]:
                raise ValueError(f"{task}/{split_name}: split differs from the reference experiment")
        if "sampling_topology_sha256" in inputs and tensor_hash(topology) != inputs["sampling_topology_sha256"]:
            raise ValueError(f"{task}: sampling topology differs from reference experiment")
    module = importlib.import_module(f"run.{task}_train")
    kwargs = dict(dataset=dataset)
    if negative_edges is not None:
        kwargs.update(split=split, negative_edges=negative_edges)
    datasets = module.build_data(params, **kwargs)
    degree = torch.bincount(topology.flatten(), minlength=graph.num_nodes)
    counts = {split_name: len(part) for split_name, part in datasets.items()}
    expected = {"train": len(split["train"]), "val": len(split["valid"]), "test": len(split["test"])}
    if metric == "auc":
        expected = {key: 2 * value for key, value in expected.items()}
    if counts != expected:
        raise ValueError(f"{task}: dataset sample counts {counts} differ from split counts {expected}")
    numeric_cache = Path(dataset.processed_paths[0])
    summary = dict(task=task, dataset=name, num_classes=classes, metric=metric,
                   load_texts=False, load_text=False, online_text_encoding=False,
                   node_count=int(graph.num_nodes), counts=counts, split_protocol=protocol,
                   feature_path=str(feature_path), feature_sha256=checksum,
                   feature_identity_sha256=cache["metadata"]["identity_sha256"],
                   feature_group_shapes=group_shapes, numeric_dataset_cache=str(numeric_cache),
                   original_source_files=[dict(path=str(p), sha256=file_hash(p)) for p in original_paths],
                   manifest_path=str(manifest_path), manifest_sha256=file_hash(manifest_path),
                   graph_edges_sha256=tensor_hash(graph.edge_index),
                   sampling_topology_sha256=tensor_hash(topology),
                   split_sha256={k: tensor_hash(v) for k, v in split.items()},
                   negative_edges_sha256={k: tensor_hash(v) for k, v in (negative_edges or {}).items()},
                   degree_sha256=tensor_hash(degree),
                   hop=int(params.hop), max_nodes_per_hop=int(params.max_nodes_per_hop), seed=int(params.seed))
    metadata = dict(**summary, split=split, negative_edges=negative_edges, degree=degree, summary=summary)
    return datasets, metadata
