"""Parallel-tokenizer Encode replay with transfer and Transformer breakdowns."""

import argparse
from collections import Counter
import gc
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace

LAB = Path(__file__).resolve().parent
ROOT = LAB.parents[1]
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "WN18RR")
REFERENCE = ROOT / "exp/encode/tf_profile/results/offline_tf_profile_260923005943"
PREVIOUS = ROOT / "exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500"


def load_copy(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


base = load_copy("encode_lab_original", LAB / "provenance/profile_encode_cpu.py")
base.PROJECT_ROOT = ROOT


class DetailedPass:
    """Use the original micro-batch sequence; collect all phases in one replay."""

    def __init__(self, encoder, profiler):
        self.encoder = encoder
        self.profiler = profiler
        self.tokenize = self.h2d = self.d2h = 0.0
        self.h2d_bytes = self.d2h_bytes = 0
        self.shapes = Counter()
        self.actual_tokens = 0
        self.batches = 0

    def encode(self, texts, to_tensor=True):
        import torch

        enc = self.encoder
        all_embeddings = []
        with torch.no_grad():
            for start in range(0, len(texts), enc.batch_size):
                batch = texts[start:start + enc.batch_size]
                started = time.perf_counter()
                tokens = enc.model.tokenizer(
                    batch, return_tensors="pt", padding="longest", truncation=True,
                    max_length=enc.max_length,
                )
                self.tokenize += time.perf_counter() - started
                shape = tuple(tokens["input_ids"].shape)
                self.shapes[shape] += 1
                self.actual_tokens += int(tokens["attention_mask"].numpy().sum())
                self.h2d_bytes += sum(t.numel() * t.element_size() for t in tokens.values())
                started = time.perf_counter()
                tokens = tokens.to(enc.device)
                self.h2d += time.perf_counter() - started
                embeddings, _ = enc.model.encode(tokens, pooling=True)
                # Attribute unfinished Transformer/pooling work to compute, not D2H.
                torch.cuda.synchronize(enc.device)
                started = time.perf_counter()
                embeddings = embeddings.cpu()
                self.d2h += time.perf_counter() - started
                self.d2h_bytes += embeddings.numel() * embeddings.element_size()
                self.profiler.flush_completed()
                self.batches += 1
                all_embeddings.append(embeddings)
        all_embeddings = torch.cat(all_embeddings, dim=0)
        return all_embeddings if to_tensor else all_embeddings.numpy()


def summarize(directory):
    import csv
    rows = []
    for task in TASKS:
        path = directory / f"{task}.json"
        if path.exists():
            rows.append({"task": task, **json.loads(path.read_text())["summary"]})
    if not rows:
        return
    with (directory / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stages = ["tokenize", "qkv", "attention", "ffn", "token_h2d", "embedding_d2h", "other"]
    lines = [
        "# Parallel-8 Encode breakdown", "",
        "Each cell is seconds / (percent of Encode total). All phases come from the same instrumented full replay; the table uses five-repeat medians.", "",
        "| Task | CPU tokenize | QKV | Attention incl. O | FFN | Token H2D | Embedding D2H | Other | Encode total | Uninstrumented total |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        cells = [f"{row[s + '_seconds']:.6f} / ({row[s + '_percent']:.2f}%)" for s in stages]
        lines.append("| " + " | ".join([row["task"], *cells,
            f"{row['encode_total_seconds']:.6f}", f"{row['uninstrumented_seconds']:.6f}"]) + " |")
    lines.extend(["", "Other = total minus the six explicitly measured phases; includes backbone embeddings/norms/residuals, pooling, CPU concatenation and dispatch/synchronization.",
                  "Attention is the complete attention module minus Q/K/V Linear time. H2D and D2H are synchronized host wall times, including allocation and dispatch.",
                  "Model load, disk reads, warmup, validation, output destruction and report writing are outside total.",
                  f"Completed: {len(rows)}/6. Updated {base.timestamp()}."])
    (directory / "summary.md").write_text("\n".join(lines) + "\n")


def profile(args):
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    import numpy as np
    import torch
    import transformers
    import tokenizers
    import utils
    from data.ofa_data import OFAPygDataset
    from transformer_profiler import AggregateTransformerProfiler

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    reference_path = REFERENCE / f"{args.task}.log"
    reference = base.read_reference(reference_path)
    previous = json.loads((PREVIOUS / f"{args.task}.json").read_text())
    seed = reference["seed"]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_float32_matmul_precision("high")
    offline = load_copy("encode_lab_offline", LAB / "provenance/offline_encode_gnn_time.py")
    offline.utils = SimpleNamespace(synchronize=torch.cuda.synchronize, project_utils=utils)
    offline.disable_encoder_progress_bar()
    base.progress(args.task, "loading ST encoder; excluded from timing")
    encoder = utils.SentenceEncoder("ST", batch_size=reference["text_batch_size"],
                                    max_length=reference["max_text_length"])
    encoder.device = device
    encoder.model.to(device).eval()
    torch.cuda.synchronize(device)
    config = encoder.model.model.config

    class Replay:
        data2vec = OFAPygDataset.data2vec
        text2feature = OFAPygDataset.text2feature

        def __init__(self, path):
            self.encoder = encoder
            self.processed_paths = [None, path]

    datasets, files = {}, []
    for item in reference["text_manifest"]:
        path = Path(item["text_path"])
        if not path.is_absolute():
            path = ROOT / path
        path = path.resolve(strict=True)
        datasets[item["dataset"]] = Replay(path)
        files.append({"path": str(path), "sha256": base.sha256_file(path)})
    jobs, manifest, warmup = offline.build_encode_jobs(
        SimpleNamespace(dataset=datasets), encoder.batch_size, 1)
    entries = sum(m["text_entries"] for m in manifest)
    batches = sum(m["text_encoder_micro_batches"] for m in manifest)
    assert entries == reference["encoded_text_entries"]
    assert batches == reference["text_encoder_micro_batches"]
    assert files == previous["text_files"]
    assert getattr(config, "_commit_hash", None) == previous["model_commit"]
    check = base.check_tokenizer_outputs(encoder, jobs, offline)
    offline.warmup_encoder(encoder, warmup)

    # Compare the instrumented path against the original path before full replay.
    sample = warmup[:8]
    expected = encoder.encode(sample)
    original_encode = encoder.encode
    probe_profiler = AggregateTransformerProfiler(encoder.model.model, device).start()
    probe = DetailedPass(encoder, probe_profiler)
    try:
        encoder.encode = probe.encode
        actual = encoder.encode(sample)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        encoder.encode = original_encode
        probe_profiler.close()
    del actual, expected
    base.progress(args.task, f"validated {entries} texts, {batches} micro-batches; token IDs and embeddings match")

    baseline = []
    for index in range(args.baseline_repeats):
        seconds = base.legacy_encode(jobs, device, offline)
        baseline.append(seconds)
        base.progress(args.task, f"uninstrumented {index + 1}: {seconds:.6f}s")
    runs = []
    for index in range(args.repeats):
        torch.cuda.reset_peak_memory_stats(device)
        profiler = AggregateTransformerProfiler(encoder.model.model, device).start()
        detail = DetailedPass(encoder, profiler)
        total = 0.0
        try:
            encoder.encode = detail.encode
            with torch.inference_mode():
                for _, dataset, path in jobs:
                    texts = offline.load_cached_texts(path)
                    torch.cuda.synchronize(device)
                    started = time.perf_counter()
                    embeddings = dataset.text2feature(texts)
                    torch.cuda.synchronize(device)
                    total += time.perf_counter() - started
                    del embeddings, texts
                    gc.collect()
            component = profiler.summary()
        finally:
            encoder.encode = original_encode
            profiler.close()
        assert detail.batches == batches
        assert detail.d2h_bytes == entries * config.dim * 4
        assert component["coverage_complete"]
        run = {
            "repeat": index + 1, "encode_total_seconds": total,
            "tokenize_seconds": detail.tokenize,
            "qkv_seconds": component["qkv_projection_seconds"],
            "attention_seconds": component["attention_seconds"],
            "ffn_seconds": component["ffn_seconds"],
            "token_h2d_seconds": detail.h2d, "embedding_d2h_seconds": detail.d2h,
            "token_h2d_bytes": detail.h2d_bytes, "embedding_d2h_bytes": detail.d2h_bytes,
            "actual_tokens": detail.actual_tokens,
            "shape_histogram": [{"B": b, "L": l, "count": c} for (b, l), c in sorted(detail.shapes.items())],
            "transformer_profile": component,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
        }
        if runs:
            assert run["shape_histogram"] == runs[0]["shape_histogram"]
        measured = sum(run[s + "_seconds"] for s in
            ["tokenize", "qkv", "attention", "ffn", "token_h2d", "embedding_d2h"])
        run["other_seconds"] = total - measured
        assert run["other_seconds"] >= 0
        runs.append(run)
        base.write_json(args.output_dir / f"{args.task}.partial.json", {"runs": runs})
        base.progress(args.task, f"detail {index + 1}/{args.repeats}: total={total:.6f}, tokenize={detail.tokenize:.6f}, "
                      f"QKV={run['qkv_seconds']:.6f}, attention={run['attention_seconds']:.6f}, FFN={run['ffn_seconds']:.6f}")

    stats = {key: offline.summarize(r[key] for r in runs) for key in
             ["encode_total_seconds", "tokenize_seconds", "qkv_seconds", "attention_seconds",
              "ffn_seconds", "token_h2d_seconds", "embedding_d2h_seconds", "other_seconds"]}
    summary = {key: val["median"] for key, val in stats.items()}
    total = summary["encode_total_seconds"]
    summary["other_seconds"] = total - sum(summary[s + "_seconds"] for s in
        ["tokenize", "qkv", "attention", "ffn", "token_h2d", "embedding_d2h"])
    for stage in ["tokenize", "qkv", "attention", "ffn", "token_h2d", "embedding_d2h", "other"]:
        summary[stage + "_percent"] = 100 * summary[stage + "_seconds"] / total
    summary["data_transfer_seconds"] = summary["token_h2d_seconds"] + summary["embedding_d2h_seconds"]
    summary["data_transfer_percent"] = 100 * summary["data_transfer_seconds"] / total
    summary["uninstrumented_seconds"] = offline.summarize(baseline)["median"]
    summary["instrumentation_change_percent"] = 100 * (total / summary["uninstrumented_seconds"] - 1)
    summary["previous_parallel8_seconds"] = previous["summary"]["encode_total_seconds"]
    summary["change_vs_previous_percent"] = 100 * (total / summary["previous_parallel8_seconds"] - 1)
    props = torch.cuda.get_device_properties(device)
    report = {
        "task": args.task, "completed_at": base.timestamp(), "report_version": 1,
        "device": str(device), "physical_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "device_name": props.name, "multiprocessors": props.multi_processor_count,
        "capability": [props.major, props.minor], "memory_bytes": props.total_memory,
        "torch_version": torch.__version__, "transformers_version": transformers.__version__,
        "tokenizers_version": tokenizers.__version__,
        "model_name": "sentence-transformers/multi-qa-distilbert-cos-v1",
        "model_commit": config._commit_hash, "model_dtype": str(next(encoder.model.parameters()).dtype),
        "model_config": {k: getattr(config, k) for k in ["dim", "hidden_dim", "n_heads", "n_layers"]},
        "attention_implementation": config._attn_implementation,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "allow_tf32": torch.backends.cuda.matmul.allow_tf32,
        "torch_num_threads": torch.get_num_threads(),
        "tokenizer_parallelism": os.environ.get("TOKENIZERS_PARALLELISM"),
        "rayon_num_threads": os.environ.get("RAYON_NUM_THREADS"),
        "text_batch_size": encoder.batch_size, "max_length": encoder.max_length,
        "seed": seed, "repeats": args.repeats, "warmup_batches": 1,
        "baseline_repeats": args.baseline_repeats,
        "encoded_text_entries": entries, "text_encoder_micro_batches": batches,
        "text_files": files, "text_manifest": manifest,
        "tokenizer_output_check": check, "instrumented_embedding_check": "bitwise_equal",
        "shape_histogram": runs[0]["shape_histogram"], "actual_tokens": runs[0]["actual_tokens"],
        "summary": summary, "timing_stats": stats, "baseline_runs": baseline, "runs": runs,
        "timing_scope": {
            "total": "Synchronized full text2feature wall time, including all transfers and CPU work; model load/disk read/warmup excluded.",
            "percent_denominator": "median encode_total_seconds from these same instrumented replays",
            "attention": "Complete eager attention module minus Q/K/V projections; includes O projection.",
            "transfers": "Synchronous host wall time for token H2D and embedding D2H, including CPU allocation and dispatch.",
            "other": "Total minus measured phase medians; includes embeddings/norms/residuals/pooling/concatenation/bookkeeping and synchronization.",
        },
    }
    base.write_json(args.output_dir / f"{args.task}.json", report)
    summarize(args.output_dir)
    base.progress(args.task, f"complete; instrumented vs uninstrumented={summary['instrumentation_change_percent']:+.2f}%")
    encoder.flush_model()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--baseline-repeats", type=int, default=1)
    args = parser.parse_args()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.summarize:
        summarize(args.output_dir)
    else:
        if args.task is None:
            parser.error("--task is required")
        if (args.output_dir / f"{args.task}.json").exists():
            raise FileExistsError("Use a new output directory")
        profile(args)


if __name__ == "__main__":
    main()
