"""Plot completed six-task FP32 versus GNN A8W8 accuracy (PNG and PDF)."""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr")
LABELS = ("Cora\nNode", "Cora\nLink", "PubMed\nNode", "PubMed\nLink", "Arxiv", "WN18RR")
MODES = ("fp32", "a8w8_row")
os.environ.setdefault("MPLCONFIGDIR", str(HERE / "runtime/matplotlib"))


def _true(value):
    return str(value).strip().lower() == "true"


def read_completed_results(path):
    """Require all six full test sets and matching FP32 reference baselines."""
    path = Path(path)
    summary = path / "summary.csv" if path.is_dir() else path
    by_key = {}
    with summary.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["mode"] not in MODES or row["task"] not in TASKS:
                continue
            if row.get("backend") != "rgat":
                raise ValueError("Expected RGAT results")
            if not _true(row["full_test"]) or not _true(row["historical_fp32_matches"]):
                raise ValueError(f"Incomplete or unverified test result: {row['task']}/{row['mode']}")
            key = (row["task"], row["mode"], int(row["repeat"]))
            if key in by_key:
                raise ValueError(f"Duplicate result: {key}")
            values = {name: float(row[name]) for name in
                      ("accuracy_pct", "fp32_accuracy_pct", "accuracy_drop_pp")}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"Non-finite accuracy: {key}")
            if not 0 <= values["accuracy_pct"] <= 100:
                raise ValueError(f"Accuracy outside [0, 100]: {key}")
            if abs(values["fp32_accuracy_pct"] - values["accuracy_pct"] -
                   values["accuracy_drop_pp"]) > 1e-6:
                raise ValueError(f"Accuracy/drop mismatch: {key}")
            by_key[key] = values

    records = []
    for task in TASKS:
        repeats = {repeat for name, mode, repeat in by_key if name == task and mode == "fp32"}
        quant_repeats = {repeat for name, mode, repeat in by_key if name == task and mode == "a8w8_row"}
        if not repeats or repeats != quant_repeats:
            raise ValueError(f"Missing paired full-test FP32/a8w8_row results: {task}")
        for repeat in repeats:
            base, quant = by_key[task, "fp32", repeat], by_key[task, "a8w8_row", repeat]
            if abs(base["accuracy_pct"] - quant["fp32_accuracy_pct"]) > 1e-6:
                raise ValueError(f"Paired baseline mismatch: {task}/{repeat}")
        records.append({"task": task, "repeats": len(repeats),
                        "fp32": mean(by_key[task, "fp32", repeat]["accuracy_pct"] for repeat in repeats),
                        "a8w8_row": mean(by_key[task, "a8w8_row", repeat]["accuracy_pct"] for repeat in repeats),
                        "drop": mean(by_key[task, "a8w8_row", repeat]["accuracy_drop_pp"] for repeat in repeats)})
    return summary.resolve(), records


def make_figure(records, threshold_pp=0.5):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
        "axes.titlesize": 11, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
    })
    fig, (accuracy_ax, drop_ax) = plt.subplots(
        1, 2, figsize=(11.2, 3.8), gridspec_kw={"width_ratios": [1.35, 1]},
        layout="constrained")
    x = np.arange(len(records))
    baseline = np.array([row["fp32"] for row in records])
    quantized = np.array([row["a8w8_row"] for row in records])
    drops = np.array([row["drop"] for row in records])
    blue, orange = "#3F6C96", "#D88337"
    width = 0.36
    first = accuracy_ax.bar(x - width / 2, baseline, width, color=blue, label="FP32")
    second = accuracy_ax.bar(x + width / 2, quantized, width, color=orange, label="GNN A8W8")
    accuracy_ax.bar_label(first, fmt="%.2f", padding=3, fontsize=8, rotation=90)
    accuracy_ax.bar_label(second, fmt="%.2f", padding=3, fontsize=8, rotation=90)
    accuracy_ax.set(title="(a) Test accuracy", ylabel="Accuracy (%)", ylim=(0, 111))
    accuracy_ax.set_yticks(np.arange(0, 101, 20))
    accuracy_ax.legend(frameon=False, ncol=2, loc="upper left")

    colors = [orange if value > threshold_pp else blue for value in drops]
    bars = drop_ax.bar(x, drops, width=0.58, color=colors)
    drop_ax.axhline(0, color="#444444", linewidth=0.8)
    drop_ax.axhline(threshold_pp, color="#A64A40", linewidth=1, linestyle="--",
                    label=f"{threshold_pp:g} pp threshold")
    extent = max(float(np.max(np.abs(drops))), threshold_pp, 0.1)
    lower = min(float(drops.min()), 0) - 0.22 * extent
    upper = max(float(drops.max()), threshold_pp) + 0.32 * extent
    drop_ax.set(title="(b) Accuracy change", ylabel="FP32 - A8W8 (percentage points)",
                ylim=(lower, upper))
    for bar, value in zip(bars, drops):
        drop_ax.annotate(f"{value:+.3f}",
                         (bar.get_x() + bar.get_width() / 2, value),
                         xytext=(0, 4 if value >= 0 else -4), textcoords="offset points",
                         ha="center", va="bottom" if value >= 0 else "top", fontsize=8)
    drop_ax.legend(frameon=False, loc="upper left")
    for ax in (accuracy_ax, drop_ax):
        ax.set_xticks(x, LABELS)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.7)
        ax.set_axisbelow(True)
    fig.suptitle("FP32 Transformer embeddings + six frozen RGAT checkpoints", fontsize=12)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results/rgat_main",
                        help="Completed results directory or summary.csv; figures are saved beside the CSV")
    parser.add_argument("--threshold-pp", type=float, default=0.5)
    args = parser.parse_args()
    if not math.isfinite(args.threshold_pp) or args.threshold_pp < 0:
        parser.error("threshold-pp must be finite and nonnegative")
    results = args.results.expanduser().resolve()
    output = (results if results.is_dir() else results.parent) / "figures"
    if HERE not in output.parents:
        parser.error("Figure output must be inside lab3")
    try:
        summary, records = read_completed_results(results)
    except (KeyError, OSError, ValueError) as error:
        parser.error(str(error))
    output.mkdir(parents=True, exist_ok=True)
    fig = make_figure(records, args.threshold_pp)
    for suffix in ("png", "pdf"):
        path = output / f"rgat_fp32_vs_gnn_a8w8.{suffix}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        print(path)
    (output / "figure_data.json").write_text(json.dumps(
        {"summary": str(summary), "threshold_pp": args.threshold_pp,
         "repeat_aggregation": "arithmetic mean per task and mode", "tasks": records},
        indent=2, allow_nan=False) + "\n")
    import matplotlib.pyplot as plt
    plt.close(fig)


if __name__ == "__main__":
    main()
