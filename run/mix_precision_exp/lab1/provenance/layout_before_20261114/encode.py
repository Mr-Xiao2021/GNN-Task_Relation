"""Create validated, reusable full-Cora text caches for the lab1 intervention.

All text groups are encoded at each cache's precision. The intervention runner
must independently retain FP32 auxiliaries when replacing ordinary node rows.
"""
from datetime import datetime, timezone
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import tempfile
import time

import torch


SCHEMA_VERSION = 1
PRECISIONS = {"fp32": (32, 32), "a8w8": (8, 8), "a4w4": (4, 4), "a10w8": (10, 8)}


def _json_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_save(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(value, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _load(path):
    # These are our own local tensor/primitive payloads, not external artifacts.
    return torch.load(path, map_location="cpu", weights_only=True)


def _emit(callback, **event):
    print("ENCODE " + json.dumps(event, ensure_ascii=False, default=str), flush=True)
    if callback is not None:
        callback(event)


def _model_hash(model):
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        tensor = value.detach().cpu().contiguous()
        digest.update(json.dumps([name, str(tensor.dtype), list(tensor.shape)]).encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def _identity(params, task, encoder, setup_inference, calibrate, quantizer_class):
    texts = [[str(text) for text in group] for group in task.texts]
    if len(task.fields) != len(texts):
        raise ValueError("Task fields and text groups have different lengths")
    if len(texts[0]) != int(task.graph.num_nodes):
        raise ValueError("Ordinary texts must retain one row per original node")
    wrapper = encoder.model
    tokenizer = wrapper.tokenizer
    tokenizer_data = {
        "class": type(tokenizer).__qualname__, "vocabulary": tokenizer.get_vocab(),
        "special_tokens": tokenizer.special_tokens_map,
        "padding_side": tokenizer.padding_side, "truncation_side": tokenizer.truncation_side,
        "model_max_length": tokenizer.model_max_length,
    }
    backend = getattr(tokenizer, "backend_tokenizer", None)
    if backend is not None:
        tokenizer_data["backend"] = backend.to_str()
    versions = {}
    for package in ("torch", "transformers", "tokenizers", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "unavailable"
    sources = {
        "encoder": inspect.getfile(type(encoder)),
        "model": inspect.getfile(type(wrapper)),
        "quantizer": inspect.getfile(quantizer_class),
        "calibration": inspect.getfile(calibrate),
        "inference_setup": inspect.getfile(setup_inference),
        "cache_writer": __file__,
    }
    device = torch.device(params.device)
    return {
        "schema_version": SCHEMA_VERSION, "task": task.task,
        "fields": list(task.fields), "group_sizes": [len(group) for group in texts],
        "text_sha256": _json_hash(texts),
        "model_name": str(wrapper.model.config._name_or_path),
        "model_config_sha256": _json_hash(wrapper.model.config.to_dict()),
        "model_weights_sha256": _model_hash(wrapper),
        "tokenizer_sha256": _json_hash(tokenizer_data),
        "max_length": int(encoder.max_length), "encode_batch_size": int(encoder.batch_size),
        "embedding_dim": int(params.emb_dim), "seed": int(params.seed),
        "device_type": device.type,
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "versions": versions,
        "source_sha256": {name: _file_hash(path) for name, path in sources.items()},
        "calibration": "all_ordinary_and_auxiliary_texts;range_then_histogram",
        "auxiliary_precision": "same_as_cache_precision",
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": False,
    }


def _check_header(payload, path, fingerprint):
    if not isinstance(payload, dict) or payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(f"Cache schema mismatch: {path}; use a new cache directory")
    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict) or metadata.get("identity_sha256") != fingerprint:
        raise ValueError(f"Cache identity mismatch: {path}; use a new cache directory")
    if _json_hash(metadata.get("identity")) != fingerprint:
        raise ValueError(f"Corrupt cache identity: {path}")


def _check_features(payload, path, task, params, precision, fingerprint):
    _check_header(payload, path, fingerprint)
    if payload.get("task") != task.task or payload.get("fields") != list(task.fields):
        raise ValueError(f"Cache task/field mismatch: {path}")
    if payload["metadata"].get("precision") != precision:
        raise ValueError(f"Cache precision mismatch: {path}")
    expected_bits = PRECISIONS[precision]
    metadata = payload["metadata"]
    if (metadata.get("abits"), metadata.get("wbits")) != expected_bits:
        raise ValueError(f"Cache A/W bit-width mismatch: {path}")
    if metadata.get("auxiliary_precision") != precision:
        raise ValueError(f"Cache auxiliary precision mismatch: {path}")
    node_ids = payload.get("node_ids")
    if not torch.is_tensor(node_ids) or node_ids.dtype != torch.long or not torch.equal(
            node_ids, torch.arange(int(task.graph.num_nodes))):
        raise ValueError(f"Cache node ordering mismatch: {path}")
    features = payload.get("features")
    if not isinstance(features, list) or len(features) != len(task.fields):
        raise ValueError(f"Cache feature groups missing: {path}")
    for field, values, texts in zip(task.fields, features, task.texts):
        if not torch.is_tensor(values) or values.dtype != torch.float32 or values.device.type != "cpu":
            raise ValueError(f"Cache feature dtype/device mismatch for {field}: {path}")
        if values.shape != (len(texts), int(params.emb_dim)) or not torch.isfinite(values).all():
            raise ValueError(f"Invalid cache feature shape/value for {field}: {path}")
    if precision != "fp32":
        state_path = path.parent / f"{task.task}_quant_state.pt"
        if not state_path.is_file() or _file_hash(state_path) != payload["metadata"].get("quant_state_sha256"):
            raise ValueError(f"Missing/mismatched frozen quantization state: {state_path}")
        state = _load(state_path)
        _check_header(state, state_path, fingerprint)
        if state.get("precision") != precision:
            raise ValueError(f"Quantization state precision mismatch: {state_path}")
        frozen = state.get("state", {})
        if (frozen.get("abits"), frozen.get("wbits")) != expected_bits:
            raise ValueError(f"Frozen quantizer A/W bit-width mismatch: {state_path}")


def _encode_group(encoder, texts, dim):
    if not len(texts):
        return torch.empty((0, dim), dtype=torch.float32)
    return encoder.encode(texts).detach().cpu().float().contiguous()


def encode_all(params, task, cache_root: Path, progress_callback=None):
    """Return ``{precision: cache_payload}``; create missing validated caches.

    ``params`` uses the fields restored by ``run.eval.eval_utils``. Existing
    caches must match the loaded model, text, tokenizer, source and execution
    identity exactly. Mismatches raise, rather than silently overwriting data.
    All text groups use their cache precision; downstream interventions should
    take auxiliary features from the FP32 payload, as specified for lab1.
    """
    from models.heat_quant import STQuantizer
    from run.eval.eval_utils import setup_inference
    from run.qat.experiment import calibrate

    if task.task != "cora_node" or params.task != "cora_node":
        raise ValueError("lab1 encode_all supports cora_node only")
    if params.llm_name != "ST":
        raise ValueError("lab1 requires the original ST frontend")
    cache_root = Path(cache_root)
    dataset_name = task.task.split("_", 1)[0]
    encoder = None
    quantizer = None
    outputs = {}
    try:
        _emit(progress_callback, phase="encoder_loading", status="started")
        _, encoder = setup_inference(params)
        identity = _identity(params, task, encoder, setup_inference, calibrate, STQuantizer)
        fingerprint = _json_hash(identity)

        # Validate every existing cache before writing any new precision.
        for precision in PRECISIONS:
            path = cache_root / precision / dataset_name / f"{task.task}.pt"
            if path.exists():
                payload = _load(path)
                _check_features(payload, path, task, params, precision, fingerprint)
                outputs[precision] = payload
                _emit(progress_callback, phase="cache_reuse", precision=precision, path=str(path))

        def save_features(precision, features, seconds, state_hash=None, cost=None):
            abits, wbits = PRECISIONS[precision]
            payload = {
                "schema_version": SCHEMA_VERSION, "task": task.task,
                "fields": list(task.fields), "features": features,
                "node_ids": torch.arange(int(task.graph.num_nodes), dtype=torch.long),
                "metadata": {
                    "identity": identity, "identity_sha256": fingerprint,
                    "precision": precision, "abits": abits, "wbits": wbits,
                    "auxiliary_precision": precision, "feature_dtype": "float32",
                    "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "encoding_seconds": seconds, "quant_state_sha256": state_hash,
                    "encoding_cost": cost,
                },
            }
            path = cache_root / precision / dataset_name / f"{task.task}.pt"
            _check_features(payload, path, task, params, precision, fingerprint)
            _atomic_save(payload, path)
            outputs[precision] = payload
            _emit(progress_callback, phase="encoding", precision=precision,
                  status="completed", seconds=seconds, path=str(path))

        # Do not install QuantLinear/attention wrappers before the FP32 cache.
        if "fp32" not in outputs:
            start = time.perf_counter()
            features = []
            for field, texts in zip(task.fields, task.texts):
                _emit(progress_callback, phase="encoding", precision="fp32", field=field,
                      texts=len(texts), status="started")
                features.append(_encode_group(encoder, texts, int(params.emb_dim)))
            save_features("fp32", features, time.perf_counter() - start)

        missing = [key for key in PRECISIONS if key not in outputs]
        if not missing:
            return outputs

        quantizer = STQuantizer(encoder.model.model)
        statistics_path = cache_root / "calibration" / dataset_name / f"{task.task}.pt"
        if statistics_path.exists():
            saved_statistics = _load(statistics_path)
            _check_header(saved_statistics, statistics_path, fingerprint)
            statistics = saved_statistics["statistics"]
            _emit(progress_callback, phase="calibration", status="reused", path=str(statistics_path))
        else:
            _emit(progress_callback, phase="calibration", status="started",
                  ordinary_texts=int(task.graph.num_nodes),
                  auxiliary_texts=sum(len(group) for group in task.texts[1:]))
            start = time.perf_counter()
            statistics = calibrate(encoder, quantizer, task.texts,
                                   torch.arange(int(task.graph.num_nodes)))
            _atomic_save({
                "schema_version": SCHEMA_VERSION, "task": task.task,
                "metadata": {"identity": identity, "identity_sha256": fingerprint},
                "statistics": statistics,
            }, statistics_path)
            _emit(progress_callback, phase="calibration", status="completed",
                  seconds=time.perf_counter() - start)

        for precision in missing:
            abits, wbits = PRECISIONS[precision]
            _emit(progress_callback, phase="quantizer_preparation", precision=precision, status="started")
            state = quantizer.make_state(statistics, abits, wbits)
            state_path = cache_root / precision / dataset_name / f"{task.task}_quant_state.pt"
            _atomic_save({
                "schema_version": SCHEMA_VERSION, "task": task.task, "precision": precision,
                "metadata": {"identity": identity, "identity_sha256": fingerprint},
                "state": state,
            }, state_path)
            quantizer.configure(state)
            quantizer.cost.clear()
            quantizer.record_cost = True
            start = time.perf_counter()
            features = []
            try:
                for field, texts in zip(task.fields, task.texts):
                    _emit(progress_callback, phase="encoding", precision=precision,
                          field=field, texts=len(texts), status="started")
                    features.append(_encode_group(encoder, texts, int(params.emb_dim)))
            finally:
                quantizer.record_cost = False
            save_features(precision, features, time.perf_counter() - start,
                          state_hash=_file_hash(state_path), cost=dict(quantizer.cost))
        return outputs
    finally:
        # The controller also owns references into the wrapped encoder.
        quantizer = None
        if encoder is not None:
            encoder.flush_model()
        encoder = None
        gc.collect()
