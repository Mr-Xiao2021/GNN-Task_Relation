"""Verify published caches or encode each task from its frozen balanced PTQ states."""
import argparse
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time

# HERE 指向 node-llm-quant。原始文本在仓库的 cache_data 下，各精度的特征表在 MIX 下。
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[2]
MIX = HERE.parent
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "wn18rr", "arxiv")
PRECISIONS = {"a8w8": (8, 8), "a8w4": (8, 4), "a4w4": (4, 4)}
DATASETS = {"cora": "Cora", "pubmed": "Pubmed", "wn18rr": "WN18RR", "arxiv": "arxiv"}
MODE = "balanced_token_dynamic"
# 已发布的 18 份状态都记录了生成它们时的量化源码哈希，读取器用它识别这批状态。
PUBLISHED_CALIBRATION_SOURCE_SHA256 = "7b96c6458b412fa2a0bff8ac713fa6bc19b65c10dd1d456d3115cbfab784b721"


def json_hash(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def sha256(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def matches_calibration_source(digest):
    """Recognize the published calibration source and states built with the current code."""
    return digest == PUBLISHED_CALIBRATION_SOURCE_SHA256 or digest == sha256(HERE / "quantization.py")


def check_state(state, bits):
    if (state.get("abits"), state.get("wbits")) != tuple(bits):
        raise ValueError("Quantizer global bit widths differ")
    activations, weights = state.get("activations", {}), state.get("weights", {})
    if not activations or not weights:
        raise ValueError("Quantizer state is missing activation or weight sites")
    if any(int(v["bits"]) != bits[0] for v in activations.values()):
        raise ValueError("An activation quantization site has wrong bit width")
    if any(int(v["bits"]) != bits[1] for v in weights.values()):
        raise ValueError("A weight quantization site has wrong bit width")
    for suffix in (".q", ".k", ".v", ".probability"):
        if not any(name.endswith(suffix) for name in activations):
            raise ValueError(f"Missing attention quantizer: {suffix}")


def check_values(values, shape):
    import torch
    if (not torch.is_tensor(values) or tuple(values.shape) != tuple(shape)
            or values.dtype != torch.float32 or values.device.type != "cpu"
            or not bool(torch.isfinite(values).all())):
        raise ValueError(f"Invalid node feature tensor, expected {shape}")


def validate_cache(payload, state_payload, fp32, precision, task, fingerprint, state_hash):
    """Validate publication format and preserve every nonordinary FP32 group."""
    import torch
    bits = PRECISIONS[precision]
    metadata = payload.get("metadata", {})
    if (payload.get("schema_version") != 1 or payload.get("task") != task
            or payload.get("fields") != fp32["fields"]
            or metadata.get("identity_sha256") != fingerprint
            or metadata.get("precision") != precision
            or (metadata.get("abits"), metadata.get("wbits")) != bits
            or metadata.get("variant") != MODE
            or metadata.get("auxiliary_precision") != "fp32"
            or metadata.get("node_precision_scope") != "all_original_nodes"
            or metadata.get("quant_state_sha256") != state_hash):
        raise ValueError("New cache header does not match the refresh specification")
    if json_hash(metadata["identity"]) != fingerprint:
        raise ValueError("New cache identity digest differs")
    if not torch.equal(payload["node_ids"], fp32["node_ids"]):
        raise ValueError("Original node-ID order changed")
    # 第 0 组保存按节点 ID 排列的原生节点向量。其余辅助节点和边沿用 FP32 表，要求逐元素相等。
    features = payload.get("features", [])
    if len(features) != len(fp32["features"]):
        raise ValueError("New cache is missing feature groups")
    for index, (values, reference) in enumerate(zip(features, fp32["features"])):
        check_values(values, reference.shape)
        if index and not torch.equal(values, reference):
            raise ValueError(f"FP32 auxiliary/edge feature group {index} changed")
    if (state_payload.get("precision") != precision or state_payload.get("task") != task
            or state_payload["metadata"].get("identity_sha256") != fingerprint
            or state_payload.get("variant") != MODE
            or not state_payload.get("channel_absmax")):
        raise ValueError("New frozen quantizer metadata differs")
    check_state(state_payload["state"], bits)
    check_state(state_payload["effective_state"], bits)


def tree_sha256(value):
    """Deterministic content hash including tensor values, shape and dtype."""
    import torch
    result = hashlib.sha256()
    def visit(item):
        if torch.is_tensor(item):
            tensor = item.detach().cpu().contiguous()
            result.update(b'tensor:')
            result.update(str((str(tensor.dtype), tuple(tensor.shape))).encode())
            result.update(tensor.numpy().tobytes())
        elif isinstance(item, dict):
            result.update(b'dict:')
            for key in sorted(item):
                visit(key)
                visit(item[key])
        elif isinstance(item, (list, tuple)):
            result.update(str((type(item).__name__, len(item))).encode())
            for child in item:
                visit(child)
        else:
            result.update(str((type(item).__name__, item)).encode())
        result.update(b'\0')
    visit(value)
    return result.hexdigest()


def load_inputs(task):
    import torch

    dataset = task.split("_", 1)[0]
    path = MIX / "fp32" / dataset / f"{task}.pt"
    fp32 = torch.load(path, map_location="cpu", weights_only=False)
    reference = fp32["metadata"]["identity"]
    # FP32 表记录了所有文本组的哈希。按原顺序核对全文后，取第 0 组交给 Transformer。
    texts = torch.load(ROOT / "cache_data" / DATASETS[dataset] / "ST/processed/texts.pkl",
                       map_location="cpu", weights_only=False)
    if (fp32["task"] != task or reference["task"] != task or reference["fields"] != fp32["fields"]
            or len(texts) != len(fp32["features"]) or len(texts) != len(fp32["fields"])
            or json_hash(reference) != fp32["metadata"]["identity_sha256"]
            or json_hash(texts) != reference["text_sha256"]
            or not torch.equal(fp32["node_ids"], torch.arange(len(texts[0])))):
        raise ValueError(f"{task}: FP32 cache does not match the task texts and node IDs")
    for group, values in zip(texts, fp32["features"]):
        check_values(values, (len(group), reference["embedding_dim"]))
    return fp32, texts[0], sha256(path)


def load_frozen(path, task, precision, fp32, baseline_hash):
    import torch

    frozen = torch.load(path, map_location="cpu", weights_only=False)
    identity = frozen["metadata"]["identity"]
    spec = identity["balanced_ptq_refresh"]
    # state 保存校准结果，effective_state 保存均衡后实际用于编码的尺度与位宽。
    # 校验基准文件和配置的哈希，再按张量的形状、dtype 和数值核对 effective_state。
    effective = frozen["effective_state"]
    if (frozen["task"] != task or frozen["precision"] != precision or frozen["variant"] != MODE
            or frozen["balance_alpha"] != 0.5 or effective["variant"] != MODE
            or not effective["dynamic_linear"] or effective["dynamic_probability"]
            or not effective["input_scales"] or spec["fp32_file_sha256"] != baseline_hash
            or spec["fp32_identity_sha256"] != fp32["metadata"]["identity_sha256"]
            or json_hash(identity) != frozen["metadata"]["identity_sha256"]
            or tree_sha256(effective) != frozen["effective_state_sha256"]):
        raise ValueError(f"{task}/{precision}: invalid frozen quantization state or FP32 input")
    check_state(frozen["state"], PRECISIONS[precision])
    check_state(effective, PRECISIONS[precision])
    return frozen


def encode_nodes(encoder, quantizer, texts, frozen, shape):
    import torch
    from encoder_runtime import install_effective_state

    install_effective_state(quantizer, frozen["effective_state"])
    values = torch.empty(shape, dtype=torch.float32)
    chunk = encoder.batch_size * 50
    for start in range(0, len(texts), chunk):
        stop = min(len(texts), start + chunk)
        # encode 对每条节点文本的有效 token 求均值，再做 L2 归一化。
        # 按原区间写回，使表的第 v 行始终对应原生节点 ID v。
        values[start:stop] = encoder.encode(texts[start:stop]).detach().cpu()
    return values


def process(task, device, run_dir=None):
    import torch

    fp32, texts, baseline_hash = load_inputs(task)
    dataset = task.split("_", 1)[0]
    encoder = quantizer = None
    if run_dir is not None:
        from encoding_cost import measure_encoding_cost
        from encoder_runtime import setup_inference
        from quantization import PTQQuantizer

        encoder = setup_inference(fp32["metadata"]["identity"], device)
        # 安装量化器前先编码首个批次，核对当前浮点模型能否重现基准节点向量。
        sample = encoder.encode(texts[:encoder.batch_size]).detach().cpu()
        torch.testing.assert_close(sample, fp32["features"][0][:len(sample)], rtol=1e-4, atol=2e-6)
        quantizer = PTQQuantizer(encoder.model.model)

    for precision, (abits, wbits) in PRECISIONS.items():
        source = MIX / precision / dataset / f"{task}.pt"
        state_path = source.with_name(f"{task}_quant_state.pt")
        frozen = load_frozen(state_path, task, precision, fp32, baseline_hash)
        state_hash = sha256(state_path)
        fingerprint = frozen["metadata"]["identity_sha256"]
        if run_dir is None:
            # --verify 直接检查磁盘上的特征表和配套状态，全程可在 CPU 完成。
            payload = torch.load(source, map_location="cpu", weights_only=False)
        else:
            start = time.monotonic()
            with measure_encoding_cost(quantizer) as cost:
                values = encode_nodes(encoder, quantizer, texts, frozen, fp32["features"][0].shape)
            metadata = dict(frozen["metadata"], precision=precision, abits=abits, wbits=wbits,
                            variant=MODE, auxiliary_precision="fp32", feature_dtype="float32",
                            encoding_device=str(device), created_at_utc=datetime.now(timezone.utc).isoformat(),
                            encoding_seconds=time.monotonic() - start, encoding_reused=False,
                            encoding_cost=dict(cost), quant_state_sha256=state_hash,
                            effective_state_sha256=frozen["effective_state_sha256"],
                            source_fingerprint=frozen["source_fingerprint"], ordinary_features_only=True,
                            node_precision_scope="all_original_nodes",
                            quantization_simulation="quantize/dequantize then FP32 GEMM")
            payload = dict(schema_version=1, task=task, fields=fp32["fields"], node_ids=fp32["node_ids"],
                           features=[values, *fp32["features"][1:]], metadata=metadata)
        validate_cache(payload, frozen, fp32, precision, task, fingerprint, state_hash)
        if payload["metadata"]["effective_state_sha256"] != frozen["effective_state_sha256"]:
            raise ValueError(f"{task}/{precision}: effective state differs from cache")
        if run_dir is not None:
            # 完整写入临时文件再改名，队列随后从 staging 读取这张表并发布。
            target = run_dir / "staging" / precision / dataset / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".tmp")
            torch.save(payload, temporary)
            temporary.replace(target)
        print(f"{task}/{precision}: {len(texts)} nodes, {payload['features'][0].shape[1]} dimensions", flush=True)
        del payload
    if encoder is not None:
        quantizer.configure(None)
        encoder.flush_model()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--run-dir", type=Path, help="Write new node caches under this directory's staging/")
    mode.add_argument("--verify", action="store_true", help="Read and verify current published caches")
    parser.add_argument("--task", choices=TASKS, help="Default: all tasks")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    sys.path[:0] = [str(ROOT), str(HERE)]
    for key, value in {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                       "TOKENIZERS_PARALLELISM": "false", "CUBLAS_WORKSPACE_CONFIG": ":4096:8"}.items():
        os.environ.setdefault(key, value)
    import torch
    torch.set_num_threads(args.threads)
    for task in (args.task,) if args.task else TASKS:
        if args.verify:
            process(task, args.device)
        else:
            directory = args.run_dir.resolve() / "tasks" / task
            directory.mkdir(parents=True, exist_ok=True)
            # 锁定本次运行中的单个任务，防止两个 worker 同时写入它的暂存文件。
            with (directory / "worker.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                process(task, args.device, args.run_dir.resolve())


if __name__ == "__main__":
    main()
