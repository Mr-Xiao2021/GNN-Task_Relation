"""Replay cached offline texts, timing CPU tokenization and embedding D2H only.

No graph datasets, GNN models, or task checkpoints are constructed. Encoder
configuration and text groups come from the historical offline timing report.
"""

import argparse
import csv
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import sys
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace


PROJECT_ROOT = Path(__file__).resolve().parents[3]
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "WN18RR")
REFERENCE_DIR = PROJECT_ROOT / "exp/encode/tf_profile/results/offline_tf_profile_260923005943"


def timestamp():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def progress(task, message):
    print(f"[{timestamp()}] {task}: {message}", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--task", choices=TASKS)
    action.add_argument("--summarize", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-dir", type=Path, default=REFERENCE_DIR)
    parser.add_argument("--compare-dir", type=Path, help="Previous serial CPU timing reports")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--baseline-repeats", type=int, default=1)
    parser.add_argument("--warmup-batches", type=int, default=1)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--max-drift-percent", type=float, default=10.0)
    args = parser.parse_args()
    if min(args.repeats, args.baseline_repeats, args.warmup_batches) < 1:
        parser.error("repeats, baseline-repeats, and warmup-batches must be positive")
    if args.max_drift_percent < 0:
        parser.error("max-drift-percent must be non-negative")
    args.output_dir = args.output_dir.resolve()
    args.reference_dir = args.reference_dir.resolve()
    if args.compare_dir is not None:
        args.compare_dir = args.compare_dir.resolve()
    return args


def read_reference(path):
    content = path.read_text()
    match = re.search(r"^\{\s*$", content, re.MULTILINE)
    if match is None:
        raise ValueError(f"No JSON report in {path}")
    return json.loads(content[match.start():])


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def write_comparison(output_dir, baseline_dir):
    rows = []
    for task in TASKS:
        path = output_dir / f"{task}.json"
        if not path.exists():
            continue
        current = json.loads(path.read_text())
        baseline = json.loads((baseline_dir / f"{task}.json").read_text())
        new, old = current["summary"], baseline["summary"]
        rows.append({
            "task": task,
            "serial_encode_seconds": old["encode_total_seconds"],
            "parallel_encode_seconds": new["encode_total_seconds"],
            "encode_speedup": old["encode_total_seconds"] / new["encode_total_seconds"],
            "encode_reduction_percent": 100 * (1 - new["encode_total_seconds"] / old["encode_total_seconds"]),
            "serial_tokenize_seconds": old["tokenize_seconds"],
            "parallel_tokenize_seconds": new["tokenize_seconds"],
            "tokenize_speedup": old["tokenize_seconds"] / new["tokenize_seconds"],
            "tokenize_reduction_percent": 100 * (1 - new["tokenize_seconds"] / old["tokenize_seconds"]),
            "serial_d2h_seconds": old["embedding_d2h_seconds"],
            "parallel_d2h_seconds": new["embedding_d2h_seconds"],
            "serial_remaining_seconds": old["encode_remaining_seconds"],
            "parallel_remaining_seconds": new["encode_remaining_seconds"],
            "parallel_tokenize_percent": new["tokenize_percent"],
            "parallel_d2h_percent": new["embedding_d2h_percent"],
            "tokenizer_outputs_match_serial": current["tokenizer_output_check"]["outputs_match_serial"],
        })
    if not rows:
        return
    with (output_dir / "comparison_vs_serial.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Parallel tokenizer vs serial baseline", "",
        f"Serial baseline: {baseline_dir}",
        "All times are seconds, using five-repeat medians. Encode includes CPU tokenize and embedding D2H.",
        "The same FP32 encoder, text files, grouping, batch size, and max length are used; no token cache is added.",
        "Representative token IDs and masks are checked for equality before timing.", "",
        "| Task | Serial Encode | Parallel Encode | Encode speedup | Serial tokenize | Parallel tokenize | Tokenize speedup | Serial D2H | Parallel D2H |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['task']} | {row['serial_encode_seconds']:.6f} | {row['parallel_encode_seconds']:.6f} | "
            f"{row['encode_speedup']:.2f}x | {row['serial_tokenize_seconds']:.6f} | "
            f"{row['parallel_tokenize_seconds']:.6f} | {row['tokenize_speedup']:.2f}x | "
            f"{row['serial_d2h_seconds']:.6f} | {row['parallel_d2h_seconds']:.6f} |"
        )
    lines += ["", f"Completed comparisons: {len(rows)}/{len(TASKS)}. Updated {timestamp()}.", ""]
    (output_dir / "comparison_vs_serial.md").write_text("\n".join(lines))


def summarize_results(output_dir, compare_dir=None):
    columns = [
        "task", "encode_total_seconds", "tokenize_seconds", "tokenize_percent",
        "embedding_d2h_seconds", "embedding_d2h_percent", "encode_remaining_seconds",
        "legacy_uninstrumented_seconds", "historical_encode_seconds",
        "total_vs_history_percent", "uninstrumented_vs_history_percent",
        "instrumented_vs_uninstrumented_percent", "within_history_tolerance",
    ]
    rows = []
    for task in TASKS:
        path = output_dir / f"{task}.json"
        if path.exists():
            report = json.loads(path.read_text())
            rows.append({"task": task, **report["summary"]})
    temporary = output_dir / "summary.csv.tmp"
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(output_dir / "summary.csv")
    lines = [
        "# Encode CPU timing", "",
        "All times are seconds. Total includes embedding GPU-to-CPU transfer, matching the historical Encode scope.",
        "Tokenize and D2H are medians of five repeats by default; percentages divide these medians by the median total.",
        "Remaining = total - tokenize - D2H; it includes Transformer, token H2D, pooling, CPU concatenation, and scheduling.",
        "Legacy is an additional uninstrumented replay. It helps distinguish environment drift from timing instrumentation.",
        "", "| Task | Encode total | CPU tokenize | Tokenize % | Embedding D2H | D2H % | Legacy | Historical | Total vs history |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['task']} | {row['encode_total_seconds']:.6f} | "
            f"{row['tokenize_seconds']:.6f} | {row['tokenize_percent']:.2f}% | "
            f"{row['embedding_d2h_seconds']:.6f} | {row['embedding_d2h_percent']:.2f}% | "
            f"{row['legacy_uninstrumented_seconds']:.6f} | {row['historical_encode_seconds']:.6f} | "
            f"{row['total_vs_history_percent']:+.2f}% |"
        )
    lines += ["", f"Completed reports: {len(rows)}/{len(TASKS)}. Updated {timestamp()}.", ""]
    (output_dir / "summary.md").write_text("\n".join(lines))
    if compare_dir is not None:
        write_comparison(output_dir, compare_dir)


def load_offline_helpers():
    path = PROJECT_ROOT / "exp/time_pipe/encode-gnn/offline_encode_gnn_time.py"
    spec = importlib.util.spec_from_file_location("offline_encode_cpu_helpers", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def legacy_encode(jobs, device, offline):
    """Original uninstrumented v4 wall-clock boundary, with disk I/O excluded."""
    import torch

    elapsed = 0.0
    with torch.inference_mode():
        for _, dataset, path in jobs:
            texts = offline.load_cached_texts(path)
            offline.utils.synchronize(device)
            started = time.perf_counter()
            embeddings = dataset.text2feature(texts)
            offline.utils.synchronize(device)
            elapsed += time.perf_counter() - started
            del embeddings, texts
            gc.collect()
    return elapsed


def check_tokenizer_outputs(encoder, jobs, offline):
    """Compare representative real-text batches outside all timed regions."""
    import torch

    configured = os.environ["TOKENIZERS_PARALLELISM"]
    digest = hashlib.sha256()
    groups_checked = 0
    texts_checked = 0
    try:
        for _, _, path in jobs:
            texts = offline.load_cached_texts(path)
            for group in offline.iter_text_groups(texts):
                indices = sorted(set(range(min(4, len(group)))) | set(range(max(0, len(group) - 4), len(group))))
                sample = [str(group[index]) for index in indices]
                if not sample:
                    continue
                kwargs = dict(return_tensors="pt", padding="longest", truncation=True, max_length=encoder.max_length)
                os.environ["TOKENIZERS_PARALLELISM"] = "false"
                serial = encoder.model.tokenizer(sample, **kwargs)
                os.environ["TOKENIZERS_PARALLELISM"] = configured
                parallel = encoder.model.tokenizer(sample, **kwargs)
                if serial.keys() != parallel.keys() or any(not torch.equal(serial[key], parallel[key]) for key in serial):
                    raise RuntimeError("Parallel tokenization changed input IDs or masks")
                for key in sorted(serial):
                    digest.update(key.encode())
                    digest.update(str(tuple(serial[key].shape)).encode())
                    digest.update(serial[key].numpy().tobytes())
                groups_checked += 1
                texts_checked += len(sample)
            del texts
            gc.collect()
    finally:
        os.environ["TOKENIZERS_PARALLELISM"] = configured
    return {"outputs_match_serial": True, "groups_checked": groups_checked,
            "texts_checked": texts_checked, "token_tensor_sha256": digest.hexdigest()}


def profile_task(args):
    # Keep --help and summary generation independent of the CUDA environment.
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(PROJECT_ROOT))
    import numpy as np
    import torch
    import transformers
    import utils as project_utils
    from data.ofa_data import OFAPygDataset

    reference_path = args.reference_dir / f"{args.task}.log"
    reference = read_reference(reference_path)
    serial_report = None
    if args.compare_dir is not None:
        serial_report = json.loads((args.compare_dir / f"{args.task}.json").read_text())
    if reference["task_names"] != [args.task] or reference["report_version"] != 4:
        raise ValueError("Expected a single-task v4 historical report with D2H included")
    if reference["model_dtype"] != "torch.float32":
        raise ValueError("This replay currently supports the historical FP32 encoder")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Embedding D2H timing requires a CUDA device")
    torch.cuda.set_device(device)
    seed = reference["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")

    def synchronize(target):
        torch.cuda.synchronize(target)

    offline = load_offline_helpers()
    offline.utils = SimpleNamespace(synchronize=synchronize, project_utils=project_utils)
    offline.disable_encoder_progress_bar()

    progress(args.task, "loading cached encoder (excluded from timing)")
    encoder = project_utils.SentenceEncoder(
        reference["llm_name"], batch_size=reference["text_batch_size"],
        max_length=reference["max_text_length"],
    )
    encoder.device = device
    encoder.model.to(device).eval()
    synchronize(device)
    parallelism = os.environ["TOKENIZERS_PARALLELISM"]
    progress(args.task, f"tokenizer={type(encoder.model.tokenizer).__name__}, "
             f"parallelism={parallelism}, RAYON_NUM_THREADS={os.environ.get('RAYON_NUM_THREADS')}")

    class CachedTextReplay:
        # Use the actual dataset methods without constructing graph data/loaders.
        data2vec = OFAPygDataset.data2vec
        text2feature = OFAPygDataset.text2feature

        def __init__(self, text_path):
            self.encoder = encoder
            self.processed_paths = [None, text_path]

    datasets = {}
    text_files = []
    for item in reference["text_manifest"]:
        path = Path(item["text_path"])
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path = path.resolve(strict=True)
        datasets[item["dataset"]] = CachedTextReplay(path)
        text_files.append({"path": str(path), "sha256": sha256_file(path)})
    jobs, manifest, warmup_texts = offline.build_encode_jobs(
        SimpleNamespace(dataset=datasets), reference["text_batch_size"], args.warmup_batches,
    )
    entries = sum(item["text_entries"] for item in manifest)
    micro_batches = sum(item["text_encoder_micro_batches"] for item in manifest)
    if entries != reference["encoded_text_entries"] or micro_batches != reference["text_encoder_micro_batches"]:
        raise RuntimeError("Cached text workload does not match the historical report")
    for current, historical in zip(manifest, reference["text_manifest"]):
        for key in ("dataset", "text_entries", "text_leaf_groups", "text_encoder_micro_batches"):
            if current[key] != historical[key]:
                raise RuntimeError(f"Historical text grouping changed: {key}")
    progress(args.task, f"workload verified: {entries} texts, {micro_batches} micro-batches")
    if serial_report is not None:
        matching = {
            "llm_name": reference["llm_name"], "text_batch_size": reference["text_batch_size"],
            "max_text_length": reference["max_text_length"], "encoded_text_entries": entries,
            "text_encoder_micro_batches": micro_batches, "text_files": text_files,
            "device_name": torch.cuda.get_device_name(device), "torch_version": torch.__version__,
            "transformers_version": transformers.__version__,
            "model_dtype": str(next(encoder.model.parameters()).dtype),
            "model_commit": getattr(encoder.model.model.config, "_commit_hash", None),
            "float32_matmul_precision": torch.get_float32_matmul_precision(),
            "repeats": args.repeats,
        }
        for key, value in matching.items():
            if serial_report[key] != value:
                raise RuntimeError(f"Serial baseline configuration/workload differs: {key}")
    output_check = check_tokenizer_outputs(encoder, jobs, offline) if serial_report is not None else None
    if output_check is not None:
        progress(args.task, f"serial/parallel tokens match: {output_check['texts_checked']} texts across {output_check['groups_checked']} groups")
    offline.warmup_encoder(encoder, warmup_texts)

    legacy_samples = []
    for index in range(args.baseline_repeats):
        seconds = legacy_encode(jobs, device, offline)
        legacy_samples.append(seconds)
        progress(args.task, f"legacy {index + 1}/{args.baseline_repeats}: {seconds:.6f}s")

    runs = []
    expected_bytes = entries * encoder.model.indim * next(encoder.model.parameters()).element_size()
    for index in range(args.repeats):
        run = offline.time_global_offline_encode(jobs, device, include_embedding_transfer=False)
        if run["tokenize_batches_measured"] != micro_batches or run["embedding_d2h_batches_measured"] != micro_batches:
            raise RuntimeError("Missing tokenizer or embedding-copy measurements")
        if run["embedding_d2h_bytes_measured"] != expected_bytes:
            raise RuntimeError("Measured embedding-copy volume does not match the workload")
        total = run["encode_wall_seconds_including_transfer"]
        run["encode_remaining_seconds"] = total - run["tokenize_seconds"] - run["embedding_d2h_seconds_excluded"]
        if min(run["tokenize_seconds"], run["embedding_d2h_seconds_excluded"], run["encode_remaining_seconds"]) < 0:
            raise RuntimeError("Inconsistent Encode timing partition")
        run["repeat"] = index + 1
        runs.append(run)
        progress(args.task, f"detail {index + 1}/{args.repeats}: total={total:.6f}s, "
                 f"tokenize={run['tokenize_seconds']:.6f}s, D2H={run['embedding_d2h_seconds_excluded']:.6f}s")
        # Preserve finished repeats even if a later one fails or is interrupted.
        write_json(args.output_dir / f"{args.task}.partial.json", {"task": args.task, "runs": runs})

    fields = ("encode_wall_seconds_including_transfer", "tokenize_seconds", "embedding_d2h_seconds_excluded", "encode_seconds", "encode_remaining_seconds")
    stats = {key: offline.summarize(run[key] for run in runs) for key in fields}
    stats["legacy_uninstrumented_seconds"] = offline.summarize(legacy_samples)
    total = stats["encode_wall_seconds_including_transfer"]["median"]
    tokenize = stats["tokenize_seconds"]["median"]
    d2h = stats["embedding_d2h_seconds_excluded"]["median"]
    legacy = stats["legacy_uninstrumented_seconds"]["median"]
    historical = reference["encode_seconds"]
    summary = {
        "encode_total_seconds": total,
        "tokenize_seconds": tokenize,
        "tokenize_percent": 100 * tokenize / total,
        "embedding_d2h_seconds": d2h,
        "embedding_d2h_percent": 100 * d2h / total,
        "encode_remaining_seconds": total - tokenize - d2h,
        "legacy_uninstrumented_seconds": legacy,
        "historical_encode_seconds": historical,
        "total_vs_history_percent": 100 * (total / historical - 1),
        "uninstrumented_vs_history_percent": 100 * (legacy / historical - 1),
        "instrumented_vs_uninstrumented_percent": 100 * (total / legacy - 1),
        "within_history_tolerance": abs(100 * (total / historical - 1)) <= args.max_drift_percent,
    }
    warnings = []
    if not summary["within_history_tolerance"] and (args.compare_dir is None or total > historical):
        warnings.append(f"Encode total differs from historical Encode by more than {args.max_drift_percent}%")
    if torch.__version__ != reference["torch_version"]:
        warnings.append("PyTorch version differs from the historical report")
    report = {
        "task": args.task, "completed_at": timestamp(), "mode": "offline_encode_cpu_only",
        "reference_log": str(reference_path), "reference_log_sha256": sha256_file(reference_path),
        "device": str(device), "device_name": torch.cuda.get_device_name(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "tokenizer_parallelism": parallelism, "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS"),
        "tokenizer_class": type(encoder.model.tokenizer).__name__, "tokenizer_is_fast": encoder.model.tokenizer.is_fast,
        "tokenizer_output_check": output_check,
        "comparison_baseline_dir": str(args.compare_dir) if args.compare_dir is not None else None,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "model_dtype": str(next(encoder.model.parameters()).dtype),
        "llm_name": reference["llm_name"], "model_name": encoder.model.model.config._name_or_path,
        "model_commit": getattr(encoder.model.model.config, "_commit_hash", None),
        "text_batch_size": reference["text_batch_size"], "max_text_length": reference["max_text_length"],
        "torch_num_threads": torch.get_num_threads(), "torch_num_interop_threads": torch.get_num_interop_threads(),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "repeats": args.repeats, "baseline_repeats": args.baseline_repeats,
        "warmup_batches": args.warmup_batches, "seed": seed,
        "encoded_text_entries": entries, "text_encoder_micro_batches": micro_batches,
        "embedding_d2h_bytes_per_repeat": expected_bytes,
        "text_manifest": manifest, "text_files": text_files, "workload_matches_history": True,
        "history_tolerance_percent": args.max_drift_percent,
        "summary": summary, "timing_stats": stats, "runs": runs,
        "timing_scope": {
            "total": "Synchronized dataset.text2feature wall time including embedding D2H; disk reads, model load, warmup, and cleanup excluded.",
            "tokenize": "CPU tokenizer call including padding, truncation, and token tensor construction; token H2D excluded.",
            "embedding_d2h": "Blocking embeddings.cpu() after CUDA synchronization; includes CPU target allocation; pending Transformer/pooling compute excluded.",
            "remaining": "Total minus tokenize and D2H. Includes Transformer, token H2D, pooling, CPU output concatenation, and scheduling.",
            "baseline": "One additional uninstrumented replay by default, using the original v4 Encode boundary.",
        },
        "warnings": warnings,
    }
    write_json(args.output_dir / f"{args.task}.json", report)
    summarize_results(args.output_dir, args.compare_dir)
    progress(args.task, f"complete: total vs history={summary['total_vs_history_percent']:+.2f}%, "
             f"detail vs legacy={summary['instrumented_vs_uninstrumented_percent']:+.2f}%")
    for warning in warnings:
        progress(args.task, f"WARNING: {warning}")
    encoder.flush_model()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize_results(args.output_dir, args.compare_dir)
    else:
        if (args.output_dir / f"{args.task}.json").exists():
            raise FileExistsError("Task report already exists; use a new output directory")
        profile_task(args)


if __name__ == "__main__":
    main()
