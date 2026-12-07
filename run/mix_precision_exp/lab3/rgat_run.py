"""Paired full-test RGAT FP32 versus A8W8, reusing FP32 ST embeddings."""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import os
import subprocess
from pathlib import Path
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
sys.dont_write_bytecode = True
for key, value in {
    "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "WANDB_MODE": "disabled",
    "TRITON_CACHE_DIR": str(HERE / "runtime/triton"),
    "XDG_CACHE_HOME": str(HERE / "runtime/xdg"),
    "MPLCONFIGDIR": str(HERE / "runtime/matplotlib"),
}.items():
    os.environ[key] = value

import torch
import torch.nn.functional as F
from torchmetrics.functional.classification import binary_auroc

from run.mix_precision_exp.lab3.rgat_data import TASKS, file_sha256, iter_batches, load_task
from run.mix_precision_exp.lab3.rgat_model import MODES, build_model


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def metrics(logits, labels, link):
    if logits.shape[0] != labels.numel() or not labels.numel():
        raise ValueError("Prediction/label count mismatch or empty evaluation")
    if not bool(torch.isfinite(logits).all()):
        raise ValueError("Non-finite model logits")
    correct = int((logits.argmax(-1) == labels).sum())
    result = {"correct": correct, "total": labels.numel(),
              "accuracy": correct / labels.numel(),
              "bce": F.binary_cross_entropy_with_logits(
                  logits, F.one_hot(labels, logits.shape[1]).float()).item()}
    if link:
        # A prefix smoke test can contain positives only. Its AUC is undefined.
        result["auc"] = binary_auroc(logits.softmax(-1)[:, 1], labels).item() if labels.unique().numel() == 2 else None
    return result


def compare(fp32, quantized, labels):
    a, b = fp32.argmax(-1), quantized.argmax(-1)
    return {"agreement": (a == b).double().mean().item(),
            "fp32_correct_to_wrong": int(((a == labels) & (b != labels)).sum()),
            "fp32_wrong_to_correct": int(((a != labels) & (b == labels)).sum()),
            "logit_rmse": (fp32 - quantized).double().square().mean().sqrt().item(),
            "logit_max_abs_error": (fp32 - quantized).abs().max().item()}


def save_summary(output, selected_tasks):
    rows = []
    for task in selected_tasks:
        path = output / "tasks" / task / "results.json"
        if path.is_file():
            rows.extend(json.loads(path.read_text())["rows"])
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = output / "summary.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output / "summary.csv")
    lines = ["# FP32 Transformer + RGAT A8W8", "",
             "Accuracy 为百分比，drop 为 FP32 减 A8W8 的百分点；正值表示退化。", "",
             "| Task | Mode | N | Accuracy (%) | Drop (pp) | Agreement (%) | AUC (%) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        auc = "—" if row.get("auc") is None else f"{100 * row['auc']:.4f}"
        lines.append(f"| {row['task']} | {row['mode']} | {row['total']} | "
                     f"{row['accuracy_pct']:.4f} | {row['accuracy_drop_pp']:+.4f} | "
                     f"{100 * row['agreement']:.4f} | {auc} |")
    lines.extend(["", "主实验 a8w8_row：X 每个顶点/边向量一尺度；数学 W 每个输出列一尺度。",
                  "QDQ 精度模拟；BN、softmax、attention scores/probabilities、bias、累加和最终 logits 保留 FP32。未测 INT8 内核速度。",
                  "测试集未用于调参；全部模式共用原有 FP32 ST 输出、固定查询和原权重。", ""])
    (output / "comparison.md").write_text("\n".join(lines))


def run_task(task, args, device):
    output = args.output / "tasks" / task
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    atomic_json(output / "status.json", {"stage": "loading", "task": task, "time": now(), "pid": os.getpid()})
    bundle = load_task(task)
    modes = ["fp32"] + [m for m in args.modes if m != "fp32"]
    manifest = {"schema": 1, "task": task, "backend": "RGAT", "provenance": bundle["provenance"],
                "code": {name: file_sha256(HERE / name) for name in ("rgat_run.py", "rgat_model.py", "rgat_data.py", "model.py", "data.py")},
                "modes": modes, "max_batches_per_repeat": args.max_batches,
                "device": str(device), "torch": str(torch.__version__), "tf32": False,
                "threads": args.threads, "near_lossless_threshold_pp": args.max_drop_pp,
                "feature_precision": "FP32 Transformer outputs, reused without re-encoding",
                "quantization": {"range": [-127, 127], "weight": "symmetric absmax per mathematical output column",
                                 "activation": "dynamic absmax per row (or optional per tensor)",
                                 "scope": "input/edge projections, learned attention vectors, weighted messages, sum aggregation, 6 RGAT layers, class-node MLP",
                                 "fp32_operations": "BN, softmax, attention scores/probabilities, bias, accumulations, final logits",
                                 "execution": "FP32 quantize/dequantize simulation", "training": False}}
    manifest_path = output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text()) != manifest:
        raise ValueError(f"Run inputs/configuration changed; choose a new --output: {output}")
    atomic_json(manifest_path, manifest)
    result_path = output / "results.json"
    if result_path.exists():
        existing = json.loads(result_path.read_text())
        if file_sha256(output / "predictions.pt") != existing["prediction_sha256"]:
            raise ValueError("Saved predictions changed")
        atomic_json(output / "status.json", {"stage": "completed", "task": task, "time": now(), "resumed": True})
        print(f"{task}: complete result already exists", flush=True)
        return
    models = {mode: build_model(bundle["params"], bundle["state"], mode, device) for mode in modes}
    del bundle["state"]
    repeats = len(bundle["graph_repeats"])
    predictions = [{mode: [] for mode in modes} for _ in range(repeats)]
    labels = [[] for _ in range(repeats)]
    expected_per_repeat = int(bundle["config"]["query_count"])
    processed = 0
    last_progress = time.monotonic()
    print(f"{task}: {repeats} repeat(s), {expected_per_repeat} queries/repeat, modes={modes}", flush=True)
    with torch.no_grad():
        for repeat, index, graph in iter_batches(bundle, max_batches=args.max_batches):
            graph = graph.to(device)
            targets = graph.y.reshape(-1).long().cpu()
            labels[repeat].append(targets)
            for mode, model in models.items():
                logits = model(graph).reshape(-1, bundle["params"].num_classes).cpu()
                if logits.shape[0] != targets.numel():
                    raise ValueError("Class-node readout shape mismatch")
                predictions[repeat][mode].append(logits)
            processed += targets.numel()
            if time.monotonic() - last_progress > 20:
                event = {"stage": "inference", "task": task, "queries_done": processed,
                         "queries_total": expected_per_repeat * repeats, "repeat": repeat, "batch": index,
                         "elapsed_seconds": time.perf_counter() - started, "time": now(), "pid": os.getpid()}
                atomic_json(output / "status.json", event)
                print(json.dumps(event), flush=True)
                last_progress = time.monotonic()
    labels = [torch.cat(group) for group in labels]
    predictions = [{mode: torch.cat(group[mode]) for mode in modes} for group in predictions]
    rows = []
    for repeat, (truth, by_mode) in enumerate(zip(labels, predictions)):
        baseline = metrics(by_mode["fp32"], truth, task.endswith("_link"))
        complete = truth.numel() == expected_per_repeat
        reference = bundle["reference"]
        baseline_matches = complete and baseline["correct"] == reference["correct"] and baseline["total"] == reference["total"]
        if reference.get("auc") is not None:
            baseline_matches = baseline_matches and abs(baseline["auc"] - reference["auc"]) <= 1e-6
        if complete and not baseline_matches:
            raise ValueError(f"FP32 historical baseline mismatch for {task}: {baseline} vs {reference}")
        for mode in modes:
            measured = metrics(by_mode[mode], truth, task.endswith("_link"))
            drop = 100 * (baseline["accuracy"] - measured["accuracy"])
            row = {"task": task, "backend": "rgat", "mode": mode, "repeat": repeat,
                   **measured, "accuracy_pct": 100 * measured["accuracy"],
                   "fp32_accuracy_pct": 100 * baseline["accuracy"], "accuracy_drop_pp": drop,
                   "auc_drop_pp": None if measured.get("auc") is None or baseline.get("auc") is None else 100 * (baseline["auc"] - measured["auc"]),
                   **compare(by_mode["fp32"], by_mode[mode], truth),
                   "full_test": complete, "historical_fp32_matches": baseline_matches,
                   "within_threshold": complete and baseline_matches and drop <= args.max_drop_pp,
                   "threshold_pp": args.max_drop_pp, "seconds_all_modes": time.perf_counter() - started}
            rows.append(row)
            print(f"{task} {mode}: accuracy={row['accuracy_pct']:.4f}% drop={drop:+.4f} pp "
                  f"agreement={100 * row['agreement']:.4f}%", flush=True)
    prediction_path = output / "predictions.pt"
    temporary = output / "predictions.pt.tmp"
    torch.save({"task": task, "labels": labels, "logits": predictions,
                "order": "fixed graph order within each repeat", "modes": modes}, temporary)
    temporary.replace(prediction_path)
    atomic_json(result_path, {"task": task, "rows": rows, "prediction_sha256": file_sha256(prediction_path),
                              "completed_at": now(), "full_test": all(row["full_test"] for row in rows)})
    atomic_json(output / "status.json", {"stage": "completed", "task": task, "time": now(),
                                         "queries": processed, "seconds": time.perf_counter() - started})
    del models, bundle, predictions
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", choices=TASKS, nargs="+", default=list(TASKS))
    parser.add_argument("--modes", choices=MODES, nargs="+", default=["a8w8_row"])
    parser.add_argument("--device", default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--output", type=Path, default=HERE / "results/rgat_main")
    parser.add_argument("--max-batches", type=int, default=0, help="Smoke test only; 0 evaluates every test query")
    parser.add_argument("--max-drop-pp", type=float, default=0.5, help="Report threshold in accuracy percentage points")
    parser.add_argument("--launch", action="store_true", help="Start a detached worker, retaining console.log and PID")
    args = parser.parse_args()
    if args.max_batches < 0 or args.threads < 1 or not 0 <= args.max_drop_pp < float("inf"):
        parser.error("Invalid max-batches, threads, or accuracy threshold")
    args.tasks, args.modes = list(dict.fromkeys(args.tasks)), list(dict.fromkeys(args.modes))
    args.output = args.output.expanduser().resolve()
    if HERE not in args.output.parents:
        parser.error("Outputs must be a subdirectory of lab3")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.launch:
        launch_path = args.output / "launch.json"
        if launch_path.exists():
            previous = json.loads(launch_path.read_text())
            try:
                os.kill(int(previous["pid"]), 0)
            except ProcessLookupError:
                pass
            else:
                parser.error(f"Worker PID {previous['pid']} is still running")
        # Canonical arguments keep relative output paths tied to the caller's
        # resolved location even though the worker runs from the project root.
        command = [sys.executable, "-B", str(Path(__file__).resolve()),
                   "--tasks", *args.tasks, "--modes", *args.modes,
                   "--device", args.device, "--threads", str(args.threads),
                   "--output", str(args.output), "--max-batches", str(args.max_batches),
                   "--max-drop-pp", str(args.max_drop_pp)]
        with (args.output / "console.log").open("a", buffering=1) as stream:
            process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
                                       start_new_session=True)
        record = {"pid": process.pid, "command": command, "time": now(),
                  "log": str(args.output / "console.log"), "output": str(args.output)}
        atomic_json(launch_path, record)
        print(json.dumps(record, ensure_ascii=False, indent=2), flush=True)
        return
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("Only CPU/CUDA supported")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            parser.error("CUDA unavailable")
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(1)
    atomic_json(args.output / "status.json", {"stage": "running", "tasks": args.tasks, "time": now(), "pid": os.getpid()})
    try:
        for task in args.tasks:
            run_task(task, args, device)
            save_summary(args.output, args.tasks)
    except BaseException as error:
        atomic_json(args.output / "status.json", {"stage": "failed", "task": task, "error": str(error), "time": now()})
        raise
    atomic_json(args.output / "status.json", {"stage": "completed", "tasks": args.tasks, "time": now(), "pid": os.getpid()})


if __name__ == "__main__":
    main()
