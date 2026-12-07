"""Combine full Encode timings with GNN forward + pipeline Other; no inference."""

import argparse
import csv
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "WN18RR")


def read_report(directory, task):
    for suffix in (".json", ".log"):
        path = directory / (task + suffix)
        if not path.exists():
            continue
        content = path.read_text()
        if suffix == ".json":
            return json.loads(content), path
        match = re.search(r"^\{\s*$", content, re.MULTILINE)
        if match is None:
            raise ValueError(f"No JSON report in {path}")
        return json.loads(content[match.start():]), path
    raise FileNotFoundError(f"No {task}.json or {task}.log in {directory}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encode-dir", type=Path, required=True)
    parser.add_argument("--gnn-dir", type=Path, default=ROOT / "exp/encode/tf_profile/results/offline_tf_profile_260923005943")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for task in TASKS:
        encode, encode_path = read_report(args.encode_dir, task)
        gnn, gnn_path = read_report(args.gnn_dir, task)
        if encode.get("task", task) != task or gnn.get("task_names") != [task]:
            raise ValueError(f"Task mismatch for {task}")
        if not gnn.get("full_loader"):
            raise ValueError(f"Expected a full-loader GNN report: {gnn_path}")
        if "summary" in encode:
            encode_total = encode["summary"]["encode_total_seconds"]
        elif "encode_wall_seconds_including_transfer" in encode:
            encode_total = encode["encode_wall_seconds_including_transfer"]
        elif encode.get("report_version") == 4:
            encode_total = encode["encode_seconds"]
        else:
            raise ValueError(f"No full Encode wall time in {encode_path}")
        forward, other = gnn["gnn_seconds"], gnn["other_seconds"]
        if not all(math.isfinite(v) and v >= 0 for v in (encode_total, forward, other)):
            raise ValueError(f"Invalid timing for {task}")
        pipeline = forward + other
        total = encode_total + pipeline
        if total <= 0:
            raise ValueError(f"Nonpositive combined time for {task}")
        rows.append({
            "task": task,
            "encode_total_seconds": encode_total,
            "gnn_forward_seconds": forward,
            "gnn_other_seconds": other,
            "gnn_pipeline_seconds": pipeline,
            "combined_seconds": total,
            "encode_percent": 100 * encode_total / total,
            "gnn_percent": 100 * pipeline / total,
            "graph_batch_size": gnn["graph_batch_size"],
            "text_batch_size": encode["text_batch_size"],
            "encode_source": str(encode_path.resolve()),
            "gnn_source": str(gnn_path.resolve()),
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "encode_vs_gnn.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "Encode Total vs GNN pipeline. Units: seconds / (percent of combined time).",
        "",
        f"Encode source: `{args.encode_dir.resolve()}`.",
        f"GNN source: `{args.gnn_dir.resolve()}`.",
        "Encode Total includes tokenize, H2D, Transformer, pooling, D2H and CPU assembly.",
        "GNN pipeline = full model forward median + GNN pipeline Other median.",
        "Combined time = Encode Total + GNN pipeline. Source paths are also saved in CSV.",
        "",
        "| Task | Encode Total / (%) | GNN pipeline / (%) | Combined (s) |",
        "|---|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(f"| {row['task']} | {row['encode_total_seconds']:.3f} / ({row['encode_percent']:.2f}%) | "
                     f"{row['gnn_pipeline_seconds']:.3f} / ({row['gnn_percent']:.2f}%) | {row['combined_seconds']:.3f} |")
    lines.extend(["", "Measurement scope: these are sums of independently measured stage medians, not a continuous replay that passes newly encoded embeddings into the GNN. The source directories identify the measurement runs; this script performs no inference.", ""])
    (args.output_dir / "encode_vs_gnn.md").write_text("\n".join(lines))
    print(args.output_dir / "encode_vs_gnn.md")


if __name__ == "__main__":
    main()
