"""Inventory saved RGAT checkpoints on CPU without changing their contents."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo

import torch


TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr")
BUFFER_SUFFIXES = ("running_mean", "running_var", "num_batches_tracked")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_write(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", required=True, type=Path)
    args = parser.parse_args()
    suite = args.suite.resolve()
    rows = []
    for task in TASKS:
        folder = suite / task
        best_path, last_path = folder / "best_model.pt", folder / "last_model.pt"
        best = torch.load(best_path, map_location="cpu", weights_only=False)
        assert best["task"] == task and best["backend"] == "RGAT"
        state = best["model"]
        parameters = {k: v for k, v in state.items() if not k.endswith(BUFFER_SUFFIXES)}
        count = sum(v.numel() for v in parameters.values())
        assert count == best["architecture"]["parameter_count"]
        assert all(v.dtype == torch.float32 for v in parameters.values())
        raw_bytes = sum(v.numel() * v.element_size() for v in parameters.values())
        state_bytes = sum(v.numel() * v.element_size() for v in state.values())
        trunk_bytes = sum(v.numel() * v.element_size() for k, v in parameters.items()
                          if k.startswith("model."))
        status = json.loads((folder / "status.json").read_text())
        result_path = folder / "result.json"
        result = json.loads(result_path.read_text()) if result_path.exists() else {}
        with (folder / "metrics.csv").open() as stream:
            last_metric = list(csv.DictReader(stream))[-1]
        assert int(last_metric["best_epoch"]) == best["epoch"]
        assert abs(float(last_metric["best_score"]) - best["best_score"]) < 1e-12
        row = dict(task=task, backend="RGAT", status=status["stage"],
                   best_checkpoint_path=str(best_path), best_checkpoint_bytes=best_path.stat().st_size,
                   best_checkpoint_MiB=round(best_path.stat().st_size / 2**20, 6),
                   best_checkpoint_sha256=sha256(best_path), best_epoch=best["epoch"],
                   best_validation_score=best["best_score"], metric=last_metric["metric"],
                   parameter_count=count, parameter_dtype="float32", parameter_bytes=raw_bytes,
                   parameter_MiB=round(raw_bytes / 2**20, 6), model_state_tensor_bytes=state_bytes,
                   rgat_trunk_parameter_bytes=trunk_bytes,
                   rgat_trunk_parameter_MiB=round(trunk_bytes / 2**20, 6),
                   last_checkpoint_path=str(last_path), last_checkpoint_bytes=last_path.stat().st_size,
                   last_checkpoint_sha256=sha256(last_path),
                   last_completed_epoch=int(last_metric["epoch"]),
                   test_score=result.get("test", {}).get("score"),
                   test_samples=result.get("test", {}).get("samples"))
        del state, parameters, best
        last = torch.load(last_path, map_location="cpu", weights_only=False)
        assert last["task"] == task and last["epoch"] == row["last_completed_epoch"]
        del last
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    payload = dict(recorded_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                   notes={"checkpoint": "Includes model, Adam, scheduler, RNG and training metadata.",
                          "parameters": "Full inference model: RGAT backbone, input projection and classifier; excludes buffers.",
                          "rgat_trunk": "model.* parameters: six RGAT layers and backbone BatchNorm; excludes input projection/classifier.",
                          "units": "1 MiB = 1048576 bytes. File sizes are serialized checkpoint sizes.",
                          "test": "Null means no complete test result exists; never substitute validation scores."},
                   tasks=rows)
    atomic_write(suite / "weights_manifest.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary = suite / "weights_manifest.csv.tmp"
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(suite / "weights_manifest.csv")
    lines = ["# RGAT 最佳权重登记", "", "记录时间：" + payload["recorded_at"], "",
             "文件大小包含优化器等续训状态；参数大小只统计完整推理模型的 FP32 参数。", "",
             "| 任务 | 最佳轮次 | 最佳验证指标 | checkpoint MiB | 参数 MiB | 权重路径 |",
             "|---|---:|---:|---:|---:|---|"]
    for row in rows:
        lines.append(f"| {row['task']} | {row['best_epoch']} | {100*row['best_validation_score']:.4f}% {row['metric']} | "
                     f"{row['best_checkpoint_MiB']:.2f} | {row['parameter_MiB']:.2f} | `{row['best_checkpoint_path']}` |")
    lines += ["", "Arxiv 的用户停止记录见 `arxiv/stop_record.json`；该任务尚无完整测试结果时，清单中 test_score 为 null。",
              "每份最佳及最后 checkpoint 的 SHA-256、精确字节数、模型状态张量大小、RGAT 主干参数大小详见 weights_manifest.json / .csv。", ""]
    atomic_write(suite / "weights_manifest.md", "\n".join(lines))


if __name__ == "__main__":
    main()
