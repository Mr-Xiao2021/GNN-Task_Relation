"""Preserve completed FP32 scores and load the matching frozen GNN backends.

The quantized frontend caches may change. The FP32 frontend, model weights,
fixed test queries and sampling must match the completed baseline being reused.
This module never evaluates a baseline or instantiates a Transformer.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace


TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr")
BACKENDS = ("rgcn", "rgat")


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(Path(path).read_text())


def _heat(root):
    return Path(root).resolve() / "run/mix_precision_exp/lab1/heat_quant"


def baseline_path(root):
    return _heat(root) / "provenance/fp32_baselines.json"


def load_preserved_baselines(root, path=None):
    """Read the twelve retained backend/task baselines, including provenance."""
    saved = _json(path or baseline_path(root))
    _require(saved.get("schema") == 2, "Unsupported preserved baseline schema")
    _require(set(saved["backends"]) == set(BACKENDS), "Missing baseline backend")
    for backend in BACKENDS:
        _require(set(saved["backends"][backend]) == set(TASKS),
                 f"Missing preserved {backend} task baselines")
    return saved


def load_backend(backend, task, params, ev, source, root, device):
    """Load frozen weights and ID-data collator matched to retained FP32 scores.

    ``task`` is the restored TaskData object; ``source`` supplies the FP32 cache,
    feature-file checksums and original fixed-sampling metadata. Return a dict
    containing ``model``, ``collate_fn`` and ``checkpoint_info``.
    """
    import torch

    backend = backend.lower()
    _require(backend in BACKENDS and task.task in TASKS, "Unknown backend/task")
    root = Path(root).resolve()
    saved = load_preserved_baselines(root)["backends"][backend][task.task]
    metadata = source["source_metadata"]
    fp32 = source["files"]["fp32"]
    for key in ("run_fingerprint", "sampling_sha256", "repeats", "test_queries_per_repeat"):
        _require(metadata[key] == saved["source"][key],
                 f"Reused FP32 baseline has different fixed inputs: {key}")
    _require(fp32["sha256"] == saved["fp32_feature"]["sha256"] and
             fp32["identity_sha256"] == saved["fp32_feature"]["identity_sha256"],
             "Reused FP32 baseline has a different frontend cache")
    _require(int(params.eval_batch_size) == saved["eval_batch_size"],
             "Reused FP32 baseline has a different inference batch size")
    device = torch.device(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint_path = Path(saved["checkpoint"]["path"])
    checkpoint_hash = ev._file_sha256(checkpoint_path)
    _require(checkpoint_hash == saved["checkpoint"]["sha256"],
             "Checkpoint changed since reused FP32 evaluation")
    checkpoint = ev._load(checkpoint_path)
    info = {"backend": backend, "path": str(checkpoint_path), "sha256": checkpoint_hash,
            "epoch": checkpoint.get("epoch"), "gnn_precision": "fp32", "tf32": False}
    if backend == "rgcn":
        from run.cora_node_train import build_model

        _require(Path(params.checkpoint).resolve() == checkpoint_path.resolve(),
                 "RGCN params and retained baseline checkpoint differ")
        model = build_model(params, device).float().eval()
    else:
        from run.rgat_train.model import build_model

        folder = root / "run/rgat_train/runs/rgat-six-20261119-234941"
        metadata_path = folder / task.task / "data_metadata.pt"
        training = ev._load(metadata_path)
        _require(checkpoint["backend"] == "RGAT" and checkpoint["task"] == task.task and
                 training["task"] == task.task and training["num_classes"] == task.classes,
                 "RGAT checkpoint/training task or class count differs")
        _require(checkpoint["feature_sha256"] == training["feature_sha256"] == fp32["sha256"] and
                 training["feature_identity_sha256"] == fp32["identity_sha256"],
                 "RGAT was trained with different FP32 embeddings")
        for key, value in (("graph_edges_sha256", task.graph.edge_index),
                           ("sampling_topology_sha256", task.topology), ("degree_sha256", task.degree)):
            _require(training[key] == ev._tensor_sha256(value), f"RGAT/reference mismatch: {key}")
        _require(set(training["split"]) == set(task.split), "RGAT/reference split names differ")
        for split, indices in task.split.items():
            _require(torch.equal(torch.as_tensor(training["split"][split]), torch.as_tensor(indices)),
                     f"RGAT/reference {split} sample IDs differ")
        negatives = training["negative_edges"] or {}
        _require(set(negatives) == set(task.negative_edges or {}), "RGAT/reference negative splits differ")
        for split, edges in (task.negative_edges or {}).items():
            _require(torch.equal(torch.as_tensor(negatives[split]), torch.as_tensor(edges)),
                     f"RGAT/reference {split} negative edges differ")
        for name in ("seed", "hop", "max_nodes_per_hop", "emb_dim", "num_classes", "llm_name"):
            _require(checkpoint["params"][name] == getattr(params, name), f"RGAT/reference setting differs: {name}")
        inventory = {r["task"]: r for r in _json(folder / "weights_manifest.json")["tasks"]}
        _require(inventory[task.task]["best_checkpoint_sha256"] == checkpoint_hash,
                 "RGAT checkpoint differs from registered weights")
        model = build_model(SimpleNamespace(**checkpoint["params"]), device).float().eval()
        _require(model.architecture_config == checkpoint["architecture"], "RGAT architecture mismatch")
        info.update(architecture=checkpoint["architecture"],
                    training_data_metadata_path=str(metadata_path),
                    training_data_metadata_sha256=ev._file_sha256(metadata_path))
    model.load_state_dict(checkpoint["model"], strict=True)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    _require(all(p.dtype == torch.float32 for p in model.parameters()), "GNN parameters must remain FP32")
    dataset = ev.build_id_datasets(params, task, source["caches"]["fp32"]["features"])["test"]
    _require(len(dataset) == int(saved["source"]["test_queries_per_repeat"]),
             "Data adapter test count differs from reused FP32 baseline")
    return {"model": model, "collate_fn": dataset.get_collate_fn(), "checkpoint_info": info}
