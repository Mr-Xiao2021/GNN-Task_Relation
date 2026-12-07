"""Load registered RGAT weights on the unchanged local fixed FP32 test inputs.

The fixed test graphs, FP32 Transformer outputs, query order and batch sizes
come from ``data.py``. RGAT training metadata is checked against those input
identities and the original saved splits without rebuilding any raw dataset.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from run.mix_precision_exp.lab3 import data as fixed_data

ROOT = fixed_data.ROOT
CHECKPOINT_ROOT = ROOT / "run/rgat_train/runs/rgat-six-20261119-234941"
TASKS = fixed_data.TASKS
iter_batches = fixed_data.iter_batches
file_sha256 = fixed_data.file_sha256


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def _tensor_sha256(value):
    value = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def _record(path, expected=None):
    path = Path(path).resolve()
    _require(path.is_file(), f"Missing local RGAT input: {path}")
    digest = file_sha256(path)
    _require(expected is None or digest == expected,
             f"Registered RGAT checkpoint SHA256 mismatch: {path}")
    return {"path": str(path), "sha256": digest, "bytes": path.stat().st_size}


def _check_mapping(actual, saved, stored_hashes, original_hashes, label):
    actual, saved = actual or {}, saved or {}
    _require(set(actual) == set(saved), f"RGAT/fixed input {label} names differ")
    actual_hashes = {}
    for name, values in actual.items():
        values, expected = torch.as_tensor(values), torch.as_tensor(saved[name])
        _require(torch.equal(values, expected), f"RGAT/fixed input {label}/{name} differs")
        actual_hashes[name] = _tensor_sha256(values)
    _require(actual_hashes == (stored_hashes or {}), f"RGAT metadata {label} hashes differ")
    if original_hashes is not None:
        _require(actual_hashes == original_hashes, f"Fixed manifest {label} hashes differ")
    return actual_hashes


def load_task(task_name):
    """Return the same bundle API as ``data.load_task``, with RGAT weights.

    ``reference`` uses the paired fixed-graph RGAT baseline in select_quant's
    configuration. The training registry's test score used a different test
    sampling/batch configuration and is retained solely as provenance.
    """
    bundle = fixed_data.load_task(task_name)
    # The old RGCN state is unnecessary once its fixed inputs are verified.
    del bundle["state"]
    config, sampling_params = bundle["config"], bundle["params"]
    original = config["original"]
    registry_path = CHECKPOINT_ROOT / "weights_manifest.json"
    inventory = json.loads(registry_path.read_text())
    matches = [entry for entry in inventory["tasks"] if entry["task"] == task_name]
    _require(len(matches) == 1, f"Expected one registered RGAT task: {task_name}")
    registered = matches[0]
    _require(registered["backend"] == "RGAT", "Checkpoint registry backend differs")
    folder = CHECKPOINT_ROOT / task_name
    checkpoint_path, metadata_path = folder / "best_model.pt", folder / "data_metadata.pt"
    checkpoint_record = _record(checkpoint_path, registered["best_checkpoint_sha256"])
    _require(checkpoint_record["bytes"] == registered["best_checkpoint_bytes"],
             "Registered RGAT checkpoint size differs")
    _require(Path(registered["best_checkpoint_path"]).resolve() == checkpoint_path.resolve(),
             "Registered RGAT checkpoint path differs")
    metadata_record = _record(metadata_path)
    checkpoint, training = _load(checkpoint_path), _load(metadata_path)
    _require(checkpoint["backend"] == "RGAT" and checkpoint["task"] == task_name,
             "RGAT checkpoint task/backend mismatch")
    _require(training["task"] == task_name, "RGAT training metadata task mismatch")
    _require(checkpoint["epoch"] == registered["best_epoch"], "Registered RGAT epoch differs")
    _require(checkpoint["best_score"] == registered["best_validation_score"],
             "Registered RGAT validation score differs")
    _require(checkpoint["params"] == training["params"], "RGAT checkpoint/training parameters differ")
    _require(not training["online_text_encoding"] and not training["load_texts"] and
             not training["load_text"], "RGAT training requires different frontend handling")

    features = bundle["provenance"]["features"]
    _require(checkpoint["feature_sha256"] == training["feature_sha256"] == features["sha256"],
             "RGAT checkpoint was trained with different FP32 text features")
    _require(training["feature_identity_sha256"] == features["identity_sha256"],
             "RGAT training text encoder identity differs")
    _require(training["node_count"] == features["group_sizes"][0], "RGAT native vertex count differs")
    expected_shapes = {name: [count, sampling_params.emb_dim]
                       for name, count in zip(features["fields"], features["group_sizes"])}
    _require(training["feature_group_shapes"] == expected_shapes, "RGAT text-field shapes differ")
    _require(training["num_classes"] == sampling_params.num_classes and
             training["metric"] == sampling_params.metric_name,
             "RGAT class count or task metric differs")

    for name in ("seed", "hop", "max_nodes_per_hop", "emb_dim", "num_classes", "llm_name",
                 "num_layers", "rwpe", "JK", "dropout"):
        _require(checkpoint["params"][name] == getattr(sampling_params, name),
                 f"RGAT/fixed input setting differs: {name}")
    for name in ("seed", "hop", "max_nodes_per_hop"):
        _require(training[name] == getattr(sampling_params, name),
                 f"RGAT training data setting differs: {name}")
    _require(training["graph_edges_sha256"] == original["graph_edges_sha256"],
             "RGAT/fixed raw graph identity differs")
    # The Cora Node schema predates the separate topology field. Node-task
    # topology is the full graph, so the original edge hash is authoritative.
    topology_hash = original.get("sampling_topology_sha256", original["graph_edges_sha256"])
    _require(training["sampling_topology_sha256"] == topology_hash,
             "RGAT/fixed sampling topology differs")
    saved = _load(config["launch"]["vertices"])
    _require(torch.equal(torch.as_tensor(training["degree"]), torch.as_tensor(saved["degree"])),
             "RGAT/fixed vertex degrees differ")
    _require(training["degree_sha256"] == original["degree_sha256"] == _tensor_sha256(training["degree"]),
             "RGAT/fixed vertex degree hash differs")
    splits = _check_mapping(training["split"], saved["split"], training["split_sha256"],
                            original["splits"], "split")
    negatives = _check_mapping(training["negative_edges"], saved["negative_edges"],
                               training["negative_edges_sha256"], original.get("negative_edges"),
                               "negative_edges")
    multiplier = 2 if training["negative_edges"] is not None else 1
    expected_counts = {"train": multiplier * len(saved["split"]["train"]),
                       "val": multiplier * len(saved["split"]["valid"]),
                       "test": multiplier * len(saved["split"]["test"])}
    _require(training["counts"] == expected_counts and
             expected_counts["test"] == config["query_count"], "RGAT/fixed sample counts differ")

    architecture = checkpoint["architecture"]
    for name in ("heads", "share_att", "add_self_loops", "num_layers", "emb_dim", "JK", "dropout", "rwpe", "llm_name"):
        _require(architecture[name] == checkpoint["params"][name], f"RGAT architecture setting differs: {name}")
    _require(architecture["backend"] == "RGAT" and architecture["convolution"] == "RGATEdgeConv" and
             architecture["num_relations"] == 5 and architecture["batch_norm"] is True and
             architecture["head_dim"] * architecture["heads"] == architecture["emb_dim"] and
             architecture["parameter_count"] == registered["parameter_count"],
             "RGAT architecture/registry mismatch")
    _require(all(not value.is_floating_point() or value.dtype == torch.float32
                 for value in checkpoint["model"].values()), "RGAT checkpoint state is not FP32")

    values = dict(checkpoint["params"])
    values.update(eval_batch_size=sampling_params.eval_batch_size, test_rep=sampling_params.test_rep,
                  num_workers=0, metric_name=sampling_params.metric_name,
                  checkpoint=checkpoint_path, vertices=Path(config["launch"]["vertices"]),
                  data_metadata=metadata_path)
    provenance = dict(bundle["provenance"])
    provenance.update({
        "backend": "RGAT", "fixed_input_rgcn_checkpoint": provenance["checkpoint"],
        "checkpoint": {**checkpoint_record, "epoch": checkpoint["epoch"],
                       "registered_sha256": registered["best_checkpoint_sha256"],
                       "best_validation_score": checkpoint["best_score"]},
        "data_metadata": metadata_record, "weights_registry": _record(registry_path),
        "architecture": architecture,
        "verified_training_identity": {"graph_edges_sha256": training["graph_edges_sha256"],
                                       "sampling_topology_sha256": topology_hash,
                                       "degree_sha256": training["degree_sha256"],
                                       "split_sha256": splits, "negative_edges_sha256": negatives},
        "reference": {"source": provenance["config"]["path"],
                      "field": "baseline_reference.rgat", "values": config["baseline_reference"]["rgat"],
                      "registry_training_test_score": registered.get("test_score"),
                      "note": "Fixed graph/order/batch baseline; registry training test score uses different sampling."},
    })
    bundle.update(params=SimpleNamespace(**values), state=checkpoint["model"],
                  reference=config["baseline_reference"]["rgat"], provenance=provenance)
    return bundle
