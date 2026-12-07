"""Lab 1: reusable Cora encodings and fixed-subgraph degree-bin interventions."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def now():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def atomic_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path)
    parser.add_argument("--cache-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--vertices", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--encode-batch-size", type=int, default=8)
    parser.add_argument("--eval-batch-size", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--gpu-memory-gb", type=float, default=8.0)
    parser.add_argument("--stage", choices=("all", "encode", "verify", "evaluate"), default="all")
    parser.add_argument("--binning", choices=("rank", "degree_width"), default="rank")
    parser.add_argument("--verify-samples", type=int, default=4)
    args = parser.parse_args()
    if min(args.encode_batch_size, args.eval_batch_size, args.repeats, args.threads, args.verify_samples) < 1:
        parser.error("Batch sizes, repeats, threads and verification samples must be positive")
    if args.gpu_memory_gb <= 0:
        parser.error("--gpu-memory-gb must be positive")
    return args


def main():
    args = parse_args()
    root = (args.project_root or Path(__file__).resolve().parents[3]).resolve()
    sys.path.insert(0, str(root))
    os.chdir(root)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    cache_root = (args.cache_root or root / "run/mix_precision_exp").resolve()
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""

    import torch
    from gp.utils.utils import set_random_seed
    from run.eval.cora_node_eval import DEFAULT_CHECKPOINT
    from run.eval.eval_utils import parse_eval_params
    from run.qat.tasks import TaskData
    from encode import encode_all
    from evaluate import run_observation, verify_id_adapter

    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available; use a GPU-enabled launch or --device cpu")
        device = torch.device(args.device)
        total = torch.cuda.get_device_properties(device).total_memory
        fraction = min(1.0, args.gpu_memory_gb * 1024**3 / total)
        torch.cuda.set_per_process_memory_fraction(fraction, device=device)

    eval_argv = ["--checkpoint", str(args.checkpoint or DEFAULT_CHECKPOINT),
                 "--device", args.device, "--batch_size", str(args.eval_batch_size),
                 "--llm_b_size", str(args.encode_batch_size), "--num_workers", "0",
                 "--test_rep", str(args.repeats)]
    if args.vertices:
        eval_argv += ["--vertices", str(args.vertices)]
    params = parse_eval_params("cora_node", DEFAULT_CHECKPOINT, eval_argv)
    set_random_seed(params.seed)
    task = TaskData("cora_node", root, params.seed)
    for split, ids in task.split.items():
        if not torch.equal(torch.as_tensor(ids).reshape(-1),
                           torch.as_tensor(params.saved_split[split]).reshape(-1)):
            raise ValueError(f"{split} differs from the checkpoint split")
    if int(params.hop) != 2:
        raise ValueError("Lab1 requires the checkpoint's original 2-hop sampling")

    manifest = {
        "started_at": now(), "pid": os.getpid(), "stage": args.stage,
        "task": "cora_node", "project_root": str(root), "cache_root": str(cache_root),
        "output": str(args.output), "checkpoint": str(params.checkpoint),
        "vertices": str(params.vertices), "device": args.device,
        "physical_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "binning": args.binning, "repeats": args.repeats,
        "encode_batch_size": args.encode_batch_size, "eval_batch_size": args.eval_batch_size,
        "gpu_memory_limit_gb": args.gpu_memory_gb,
        "split_counts": {key: len(ids) for key, ids in task.split.items()},
        "precision_caches": ["fp32", "a8w8", "a4w4", "a10w8"],
        "interventions": ["a8w8", "a4w4", "zero"],
        "auxiliary_features": "fp32 in every evaluation condition",
        "delta_accuracy": "100 * (FP32 accuracy - intervention accuracy), percentage points",
        "delta_loss": "intervention BCE - FP32 BCE",
        "loss": "BCEWithLogits averaged over all test queries and class labels",
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in Path(__file__).parent.glob("*.py")},
    }
    atomic_json(args.output / "launch_manifest.json", manifest)
    progress_state = {"started_at": manifest["started_at"], "pid": os.getpid()}

    def progress(event):
        progress_state.update(event)
        progress_state["updated_at"] = now()
        atomic_json(args.output / "pipeline_status.json", progress_state)
        print(json.dumps({"time": now(), **event}, ensure_ascii=False, default=str), flush=True)

    try:
        progress({"state": "running", "stage": "setup", "nodes": task.graph.num_nodes})
        if args.stage in ("all", "encode"):
            encode_all(params, task, cache_root, progress_callback=progress)
        if args.stage == "verify":
            progress({"state": "running", "stage": "verify_original_pipeline"})
            verification = verify_id_adapter(params, task, cache_root,
                                              device=torch.device(args.device),
                                              samples=args.verify_samples)
            atomic_json(args.output / "preflight_adapter_verification.json", verification)
        if args.stage in ("all", "evaluate"):
            progress({"state": "running", "stage": "degree_interventions"})
            run_observation(params, task, cache_root, args.output, binning=args.binning,
                            repeats=args.repeats, progress_callback=progress)
        progress({"state": "completed", "stage": args.stage, "finished_at": now()})
    except BaseException as error:
        progress({"state": "failed", "error": str(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
