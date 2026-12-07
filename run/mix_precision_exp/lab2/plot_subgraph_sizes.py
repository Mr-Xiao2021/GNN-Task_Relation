"""Audit saved inference subgraphs and make one figure with six task panels.

Usage (project root, OFA environment):
    python -B run/mix_precision_exp/lab2/plot_subgraph_sizes.py
    python -B run/mix_precision_exp/lab2/plot_subgraph_sizes.py --plot-only

Inputs are the exact complete Lab1 test prompt graphs (one repeat, seed 10001),
not new random samples. Count feat_node_mask: targets plus neighbors, excluding
NOI/ClassNode. Repeated original IDs remain repeated GNN rows. Export each item's
original node IDs and target IDs, as well as source references for full topology.
All tasks share ten equal-width numeric bins over the pooled observed [min,max].
Bins are [left,right), except the last is [left,right]; displayed descending.
This is a histogram of subgraph sizes, not ten equally populated rank groups.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/lab2-matplotlib")
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RUNS = ROOT / "run/mix_precision_exp/lab1/select_quant/runs"
TASKS = ["cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr"]
LABELS = ["Cora_node", "Cora_link", "Pubmed_node", "Pubmed_link", "Arxiv", "WN18RR"]
NODE_COUNTS = dict(cora_node=2708, cora_link=2708, pubmed_node=19717,
                   pubmed_link=19717, arxiv=169343, wn18rr=40943)


def sha256(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect_task(task, all_sources):
    directory = RUNS / "cora_node_rank_20261113" if task == "cora_node" else RUNS / "five_tasks_20261113" / task
    manifest = json.loads((directory / "manifest.json").read_text())
    inputs = manifest["inputs"]
    settings = inputs["architecture_sampling"]
    assert inputs["task"] == task and inputs["repeats"] == 1
    assert settings["hop"] == 2 and settings["max_nodes_per_hop"] == 100
    seed = settings["seed"] + 10000
    if task == "cora_node":
        records = [dict(path=directory / "sampling.pt", count=manifest["test_queries_per_repeat"],
                        sha256=manifest["sampling_sha256"])]
    else:
        index_path = directory / "sampling/repeat_000/index.json"
        assert sha256(index_path) == manifest["sampling_index_sha256"][0]
        index = json.loads(index_path.read_text())
        assert index["complete"] and index["identity"]["seed"] == seed
        assert index["identity"]["input_fingerprint"] == manifest["input_fingerprint"]
        assert index["identity"]["queries"] == manifest["test_queries_per_repeat"]
        assert index["identity"]["batch_size"] == settings["eval_batch_size"]
        records = [dict(path=index_path.parent / row["file"], count=row["count"], sha256=row["sha256"])
                   for row in index["shards"]]
    rows = []
    for shard_number, record in enumerate(records):
        path = record["path"]
        assert sha256(path) == record["sha256"], path
        source_id = f"{task}:{shard_number:03d}"
        all_sources.append(dict(source_id=source_id, task=task, path=str(path.relative_to(ROOT)),
                                sha256=record["sha256"], subgraphs=record["count"],
                                repeat=0, sampling_seed=seed, batch_size=settings["eval_batch_size"],
                                hop=settings["hop"], max_nodes_per_hop=settings["max_nodes_per_hop"]))
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if task == "cora_node":
            assert payload["input_fingerprint"] == manifest["input_fingerprint"]
            assert payload["seeds"] == [seed] and len(payload["graphs"]) == 1
            graphs = payload["graphs"][0]
        else:
            graphs = payload["graphs"]
        assert len(graphs) == record["count"]
        for source_index, graph in enumerate(graphs):
            real = torch.as_tensor(graph.feat_node_mask).bool().numpy()
            target = torch.as_tensor(graph.target_node_mask).bool().numpy()
            auxiliary = (torch.as_tensor(graph.noi_node_mask).bool() |
                         torch.as_tensor(graph.true_nodes_mask).bool()).numpy()
            assert np.array_equal(auxiliary, ~real)
            assert not bool((target & ~real).any())
            x = np.asarray(graph.x)
            assert x.shape == (len(real), 1)
            ids = x[real, 0].astype(np.int64)
            targets = x[target, 0].astype(np.int64)
            expected_targets = 1 if task in ("cora_node", "pubmed_node", "arxiv") else 2
            assert len(targets) == expected_targets
            assert np.all((ids >= 0) & (ids < NODE_COUNTS[task]))
            assert np.all(x[~real, 0] >= NODE_COUNTS[task])
            assert expected_targets <= len(ids) <= 200 + expected_targets
            item = len(rows)
            rows.append(dict(task=task, repeat=0, item_index=item,
                             batch_index=item // settings["eval_batch_size"], sampling_seed=seed,
                             real_nodes=len(ids), unique_original_nodes=len(np.unique(ids)),
                             target_nodes=len(targets), auxiliary_nodes=int(auxiliary.sum()),
                             prompt_graph_nodes=len(real),
                             target_original_ids=json.dumps(targets.tolist(), separators=(",", ":")),
                             real_original_ids=json.dumps(ids.tolist(), separators=(",", ":")),
                             source_id=source_id, source_graph_index=source_index))
        del graphs, payload
        if shard_number % 10 == 0 or shard_number + 1 == len(records):
            print(f"{task}: {len(rows):,}/{manifest['test_queries_per_repeat']:,} graphs", flush=True)
    assert len(rows) == manifest["test_queries_per_repeat"]
    counts = np.array([row["real_nodes"] for row in rows])
    old_path = ROOT / "outputs/degree_top10_20261111" / f"{task}_counts.npz"
    matches_previous = "not_checked"
    if old_path.exists():
        with np.load(old_path) as old:
            previous = old["items"]
        assert previous.shape[0] == len(rows)
        matches_previous = bool(np.array_equal(previous[:, 2], counts))
    summary = dict(task=task, test_items=len(rows), min_real_nodes=int(counts.min()),
                   max_real_nodes=int(counts.max()), mean_real_nodes=float(counts.mean()),
                   median_real_nodes=float(np.median(counts)), total_real_node_rows=int(counts.sum()),
                   items_with_duplicate_original_ids=sum(r["real_nodes"] != r["unique_original_nodes"] for r in rows),
                   sampling_seed=seed, eval_batch_size=settings["eval_batch_size"],
                   hop=settings["hop"], max_nodes_per_hop=settings["max_nodes_per_hop"],
                   matches_previous_item_counts=matches_previous,
                   source_manifest=str((directory / "manifest.json").relative_to(ROOT)),
                   source_manifest_sha256=sha256(directory / "manifest.json"))
    print(json.dumps(summary), flush=True)
    return rows, summary


def collect():
    rows, summaries, sources = [], [], []
    for task in TASKS:
        task_rows, summary = collect_task(task, sources)
        rows.extend(task_rows)
        summaries.append(summary)
    assert len(rows) == sum(row["test_items"] for row in summaries)
    minimum = min(row["real_nodes"] for row in rows)
    maximum = max(row["real_nodes"] for row in rows)
    assert maximum > minimum
    edges = np.linspace(minimum, maximum, 11)
    assert np.allclose(np.diff(edges), edges[1] - edges[0])
    histograms = {}
    for task in TASKS:
        values = np.array([row["real_nodes"] for row in rows if row["task"] == task])
        histograms[task], _ = np.histogram(values, bins=edges)
        assert histograms[task].sum() == len(values)
    bins = []
    for group, index in enumerate(range(9, -1, -1), 1):
        left, right = float(edges[index]), float(edges[index + 1])
        label = f"[{left:g}, {right:g}" + ("]" if index == 9 else ")")
        bins.append(dict(bin_descending=group, interval=label, lower_bound=left,
                         upper_bound=right, width=right - left, upper_inclusive=index == 9,
                         **{task: int(histograms[task][index]) for task in TASKS}))
    # Keep the requested descending ordering while retaining original item IDs.
    order = {task: i for i, task in enumerate(TASKS)}
    rows.sort(key=lambda row: (order[row["task"]], -row["real_nodes"], row["item_index"]))
    write_csv("sampled_subgraphs.csv", rows)
    write_csv("subgraph_size_bins.csv", bins)
    write_csv("task_summary.csv", summaries)
    write_csv("sampling_sources.csv", sources)
    return bins, summaries


def plot(bins, summaries):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager, ticker
    font = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 3, figsize=(18, 11.5))
    fig.patch.set_facecolor("#f8fafc")
    colors = ["#4477AA", "#66CCEE", "#228833", "#CCBB44", "#AA3377", "#EE6677"]
    x = np.arange(10)
    total = {row["task"]: int(row["test_items"]) for row in summaries}
    for i, (ax, task, label, color) in enumerate(zip(axes.flat, TASKS, LABELS, colors)):
        values = [int(row[task]) for row in bins]
        assert sum(values) == total[task]
        bars = ax.bar(x, values, width=.74, color=color, zorder=3)
        ax.bar_label(bars, labels=[f"{v:,}" for v in values], padding=3,
                     fontsize=9)
        assert len(ax.patches) == 10
        ax.set_title(f"({chr(97 + i)}) {label}   |   N={total[task]:,}",
                     loc="left", fontsize=14, pad=13)
        ax.set_xticks(x, [row["interval"] for row in bins], rotation=45,
                      ha="right", fontsize=9)
        ax.set_xlabel("真实节点数区间（降序）", labelpad=8)
        ax.set_ylabel("子图数量", labelpad=8)
        ax.set_xlim(-.65, 9.65)
        ax.set_ylim(0, max(values) * 1.2)
        ax.yaxis.set_major_formatter(ticker.StrMethodFormatter("{x:,.0f}"))
        ax.yaxis.set_major_locator(ticker.MaxNLocator(nbins=5, integer=True))
        ax.grid(axis="y", color="#dfe5ed", linewidth=.8, zorder=0)
    assert sum(len(ax.patches) for ax in axes.flat) == 60
    fig.suptitle("六任务推理子图的真实节点数量分布", x=.065, ha="left", y=.97, fontsize=21)
    fig.text(.065, .93, f"完整测试集：{sum(total.values()):,} 个子图 · 各任务使用独立纵轴 · 共用十个等宽区间（宽度 20）", color="#475569", fontsize=12)
    fig.text(.065, .04, "真实节点包含 target 和邻居，排除 NOI / ClassNode；按实际 GNN 节点行计数，保留重复原图 ID。", fontsize=11, color="#475569")
    fig.text(.065, .015, "区间为左闭右开，最高区间 [182, 202] 包含右端点。采样配置：2-hop，每跳最多 100，seed=10001。", fontsize=11, color="#475569")
    fig.subplots_adjust(left=.065, right=.985, top=.86, bottom=.15, hspace=.72, wspace=.25)
    fig.savefig(HERE / "subgraph_size_distribution.png", dpi=180, facecolor=fig.get_facecolor())
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot-only", action="store_true", help="Redraw only from existing summary CSVs")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.plot_only:
        with (HERE / "subgraph_size_bins.csv").open() as handle:
            bins = list(csv.DictReader(handle))
        with (HERE / "task_summary.csv").open() as handle:
            summaries = list(csv.DictReader(handle))
    else:
        bins, summaries = collect()
    plot(bins, summaries)
    print(f"Completed: {HERE}", flush=True)


if __name__ == "__main__":
    main()
