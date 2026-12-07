"""Draw the two Cora degree-group intervention figures from measured CSV rows."""
import argparse
import csv
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lab1-matplotlib-cache")

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, ScalarFormatter
import matplotlib.pyplot as plt
import numpy as np


CONDITIONS = ("a8w8", "a4w4", "zero")
COLORS = {"a8w8": "#2878B5", "a8w4": "#8656A5", "a4w4": "#E07A2D", "zero": "#3E9B78"}


def configure_style():
    """Prefer a local CJK font; English fallback keeps the script portable."""
    chinese = False
    candidates = (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    )
    family = "DejaVu Sans"
    for candidate in candidates:
        if Path(candidate).is_file():
            font_manager.fontManager.addfont(candidate)
            family = font_manager.FontProperties(fname=candidate).get_name()
            chinese = True
            break
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": [family, "DejaVu Sans"],
        "font.size": 11,
        "axes.titlesize": 17,
        "axes.labelsize": 12,
        "axes.unicode_minus": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#A0A7AF",
        "axes.linewidth": 0.8,
        "xtick.color": "#333A44",
        "ytick.color": "#333A44",
        "text.color": "#202833",
        "axes.labelcolor": "#202833",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })
    return chinese


def read_data(path):
    with path.open(newline="") as stream:
        all_rows = list(csv.DictReader(stream))
    selected = [row for row in all_rows if row.get("condition") in CONDITIONS]
    lookup = {}
    for row in selected:
        key = (int(row["bin_id"]), row["condition"])
        if key in lookup:
            raise ValueError(f"Duplicate group/condition {key}; aggregate repeated trials explicitly first")
        lookup[key] = row
        for field in ("delta_acc", "delta_loss", "baseline_accuracy", "baseline_loss"):
            if not math.isfinite(float(row[field])):
                raise ValueError(f"Nonfinite {field} for {key}")
        if not math.isclose(float(row["delta_acc"]),
                            100 * (float(row["baseline_accuracy"]) - float(row["condition_accuracy"])),
                            abs_tol=1e-8):
            raise ValueError(f"Accuracy delta sign or units differ for {key}")
        if not math.isclose(float(row["delta_loss"]),
                            float(row["condition_loss"]) - float(row["baseline_loss"]),
                            abs_tol=1e-10):
            raise ValueError(f"Loss delta sign differs for {key}")
    expected = {(group, condition) for group in range(1, 11) for condition in CONDITIONS}
    if set(lookup) != expected:
        raise ValueError(f"Expected 10 groups x 3 measured conditions; missing={sorted(expected-set(lookup))}; extra={sorted(set(lookup)-expected)}")
    first = lookup[(1, CONDITIONS[0])]
    for row in selected:
        for field in ("repeat", "sampling_seed", "query_count", "baseline_correct"):
            if row.get(field) != first.get(field):
                raise ValueError(f"Mixed evaluation context: {field}")
        for field in ("baseline_accuracy", "baseline_loss"):
            if not math.isclose(float(row[field]), float(first[field]), rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"Mixed {field}")
    labels = []
    for group in range(1, 11):
        row = lookup[(group, CONDITIONS[0])]
        low, high = int(row["degree_min"]), int(row["degree_max"])
        for condition in CONDITIONS:
            other = lookup[(group, condition)]
            if (int(other["degree_min"]), int(other["degree_max"]), int(other["group_size"])) != (low, high, int(row["group_size"])):
                raise ValueError(f"Inconsistent group membership metadata for group {group}")
        interval = str(low) if low == high else f"{low}–{high}"
        labels.append(f"{group}\n({interval})")
    return lookup, labels, first


def draw(lookup, labels, first, metric, output_dir, chinese):
    accuracy = metric == "delta_acc"
    if chinese:
        title = "Cora 节点分类：各节点区间的准确率变化" if accuracy else "Cora 节点分类：各节点区间的损失变化"
        ylabel = "准确率下降（百分点）" if accuracy else "BCE 损失增加"
        xlabel = "节点区间（按度数从高到低排序；括号内为实际度数范围）"
        definition = "准确率下降 = FP32 准确率 − 干预准确率" if accuracy else "损失增加 = 干预损失 − FP32 损失；BCE 为二元交叉熵"
        baseline = (f"FP32 基线：准确率 {100*float(first['baseline_accuracy']):.4f}%" if accuracy
                    else f"FP32 基线：BCE 损失 {float(first['baseline_loss']):.6f}")
        footer = "每组约 271 个节点；使用同一组固定测试子图。正值表示退化，负值表示改善。"
    else:
        title = "Cora node classification: accuracy change by node group" if accuracy else "Cora node classification: loss change by node group"
        ylabel = "Accuracy drop (percentage points)" if accuracy else "BCE loss increase"
        xlabel = "Node group: descending degree, equal counts (observed degree range)"
        definition = "Accuracy drop = FP32 accuracy − intervention accuracy" if accuracy else "Loss increase = intervention loss − FP32 loss (BCE: binary cross-entropy)"
        baseline = (f"FP32 baseline: accuracy {100*float(first['baseline_accuracy']):.4f}%" if accuracy
                    else f"FP32 baseline: BCE loss {float(first['baseline_loss']):.6f}")
        footer = "About 271 nodes per group; identical fixed test subgraphs. Positive = degradation; negative = improvement."

    fig, ax = plt.subplots(figsize=(12.8, 5.9))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.22, top=0.75)
    fig.suptitle(title, x=0.085, y=0.97, ha="left", va="top", fontsize=17, fontweight="normal")
    fig.text(0.085, 0.903, definition, fontsize=10.5, color="#56606D")
    fig.text(0.985, 0.903, baseline, ha="right", fontsize=10.5, color="#56606D")
    positions = np.arange(10)
    width = 0.235
    values = []
    for index, condition in enumerate(CONDITIONS):
        heights = np.array([float(lookup[(group, condition)][metric]) for group in range(1, 11)])
        values.extend(heights.tolist())
        label = ("置零" if chinese else "Zero") if condition == "zero" else condition.upper()
        ax.bar(positions + (index-1)*width, heights, width=width,
               label=label, color=COLORS[condition],
               edgecolor="white", linewidth=0.35, zorder=3)
    ax.set_xticks(positions, labels)
    ax.tick_params(axis="x", length=0, pad=8)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.set_xlim(-0.65, 9.65)
    low, high = min(0.0, min(values)), max(0.0, max(values))
    span = high-low
    if span == 0:
        span = 1.0 if accuracy else 0.001
    ax.set_ylim(low-0.09*span, high+0.14*span)
    ax.set_ylabel(ylabel, labelpad=12)
    ax.set_xlabel(xlabel, labelpad=15)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
    formatter = ScalarFormatter(useOffset=False)
    formatter.set_scientific(False)
    ax.yaxis.set_major_formatter(formatter)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#E5E9EE", linewidth=0.7)
    ax.axhline(0, color="#56606D", linewidth=0.85, zorder=4)
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.035), ncol=3,
              frameon=False, borderaxespad=0, columnspacing=2.4,
              handlelength=1.5, handletextpad=0.6)
    fig.text(0.085, 0.035, footer, color="#65707D", fontsize=9.5)
    stem = "accuracy_change" if accuracy else "loss_change"
    for suffix in ("png", "pdf"):
        destination = output_dir / f"{stem}.{suffix}"
        fig.savefig(destination, dpi=220)
        print(destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    lookup, labels, first = read_data(args.csv)
    chinese = configure_style()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for metric in ("delta_acc", "delta_loss"):
        draw(lookup, labels, first, metric, args.output_dir, chinese)


if __name__ == "__main__":
    main()
