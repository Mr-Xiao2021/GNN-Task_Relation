"""Account for cold offline encoding of the fixed test workload's unique (ID, tier) pairs.

Ordinary texts only. Both methods reuse every computed (ID, tier), sort by token
length within tier, and pad each batch to its longest text. Counts cover encoder
GEMMs only and exclude calibration, grouping, routing, and downstream inference.
"""
import argparse
import csv
import gzip
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT))
from run.mix_precision_exp.lab1.common.all_node_queue import atomic_csv
from run.mix_precision_exp.lab1.hope_quant.two_tier import published_encoder
from run.mix_precision_exp.lab1.task_aware_quant.population import INPUTS, TASKS
from run.mix_precision_exp.lab1.topotask_quant.debug_threshold.mixed_threshold import routing
from run.mix_precision_exp.lab3 import data


MIXED = HERE.parent / "topotask_quant/debug_threshold/mixed_threshold/results"
AUDIT = ROOT / "outputs/vertex_text_lengths_20261112"
OUT = HERE / "results/two_tier"
TIERS = ("a8w8", "a8w4", "a4w4")


def best_rows(task):
    with (MIXED / "summary.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["task"] == task]
    best = {}
    for backend in ("rgcn", "rgat"):
        choices = [r for r in rows if r["backend"] == backend]
        if sorted(int(r["alpha_percent"]) for r in choices) != [10, 20, 30, 40, 50]:
            raise ValueError(f"Incomplete TopoTask sweep for {task} {backend}")
        best[backend] = max(choices, key=lambda r: (int(r["correct"]), -int(r["alpha_percent"])))
    return best


def get_lengths(task, n):
    audit = json.loads((AUDIT / "summary.json").read_text())
    record, = (r for r in audit["datasets"] if task in r["tasks"])
    if record["nodes"] != n or record["source_sha256"] != data.file_sha256(record["source"]):
        raise ValueError(f"Changed source text for {task}")
    length_file = AUDIT / (record["dataset"].lower() + "_vertex_lengths.csv.gz")
    with gzip.open(length_file, "rt") as stream:
        lengths = []
        for i, row in enumerate(csv.DictReader(stream)):
            length = int(row["effective_tokens_max500"])
            if int(row["node_id"]) != i or length != min(500, int(row["tokens_before_truncation"])):
                raise ValueError("Unexpected text ID order or truncation")
            lengths.append(length)
    if len(lengths) != n or audit["encoding_max_length"] != 500:
        raise ValueError("Missing audited tokenizer lengths")
    model_path = ROOT / "cache_data/model" / ("models--" + audit["model"].replace("/", "--"))
    snapshot = (model_path / "refs/main").read_text().strip()
    cfg = json.loads((model_path / "snapshots" / snapshot / "config.json").read_text())
    return np.asarray(lengths), cfg, data.file_sha256(length_file)


def collect_routes(task, best, config, degree):
    params = SimpleNamespace(seed=int(config["original"]["architecture_sampling"]["seed"]))
    repeats, _ = data._fixed_graphs(data.INPUTS / task, config, params)
    graphs, = repeats
    norm_dir = "cora_node_fusion" if task == "cora_node" else "five_tasks_test_search_20261117/" + task
    norm = json.loads((routing.TOPO / "results" / norm_dir / "normalization.json").read_text())
    if norm["global_degree_scale"] != max(1, degree.max()):
        raise ValueError("Historical normalization differs")
    n = len(degree)
    required = {int(r["alpha_percent"]): np.zeros((3, n), dtype=bool) for r in best.values()}
    occurrences = {alpha: np.zeros(3, dtype=np.int64) for alpha in required}
    for i, graph in enumerate(graphs, 1):
        desc = routing._topology.describe_graph(graph, n, degree)
        scores = routing._fusion.fusion_scores(desc, norm["global_degree_scale"], norm["local_degree_scale"], 0.5, 0.5)
        for alpha, masks in required.items():
            codes, _ = routing.assign_precisions(desc, scores, alpha)
            masks[codes, desc["row_node_ids"]] = True
            occurrences[alpha] += np.bincount(codes, minlength=3)
        if i % 5000 == 0:
            print(f"{task}: {i}/{len(graphs)}", flush=True)
    for row in best.values():
        alpha = int(row["alpha_percent"])
        expected = [int(row[k + "_node_occurrences"]) for k in ("high", "medium", "low")]
        if (not np.array_equal(occurrences[alpha], expected)
                or int(row["query_count"]) != len(graphs) or row["sampling_sha256"] != config["sampling_sha256"]):
            raise ValueError(f"{task} α={alpha}: replay disagrees with official TopoTask results")
    return required, occurrences


def encoding_cost(required, lengths, cfg, batch_size):
    hidden, ff, layers = (int(cfg[k]) for k in ("dim", "hidden_dim", "n_layers"))
    flops = bitops = padded_tokens = batches = 0
    for mask, (a, w) in zip(required, ((8, 8), (8, 4), (4, 4))):
        tier_lengths = np.sort(lengths[mask], kind="stable")
        for offset in range(0, len(tier_lengths), batch_size):
            batch = tier_lengths[offset:offset + batch_size]
            b, l = len(batch), int(batch[-1])
            linear = layers * b * l * (4 * hidden**2 + 2 * hidden * ff)
            attention = layers * 2 * b * l**2 * hidden
            flops += 2 * (linear + attention)
            bitops += linear * a * w + attention * a * a
            padded_tokens += b * l
            batches += 1
    counts = {tier + "_encodes": int(required[i].sum()) for i, tier in enumerate(TIERS)}
    return dict(encodes=sum(counts.values()), **counts, batches=batches, padded_tokens=padded_tokens,
                gemm_flops=flops, gemm_bitops=bitops)


def run_task(task):
    config = json.loads((data.INPUTS / task / "config.json").read_text())
    with np.load(INPUTS / (task + ".npz"), allow_pickle=False) as snapshot:
        n = int(snapshot["num_nodes"])
        degree = np.bincount(snapshot["edge_index"].ravel(), minlength=n)
    lengths, cfg, length_hash = get_lengths(task, n)
    best = best_rows(task)
    required, occurrences = collect_routes(task, best, config, degree)
    visited = next(iter(required.values())).any(axis=0)
    ranking_file = HERE / "results" / task / "ranking.npz"
    with np.load(ranking_file, allow_pickle=False) as ranking:
        damage = ranking["D_down"]
    if damage.shape != (n,) or not np.isfinite(damage).all():
        raise ValueError("Invalid static damage score")
    static_mid = np.zeros(n, dtype=bool)
    static_mid[np.argsort(damage, kind="stable")[:n // 10]] = True
    static = np.stack((visited & ~static_mid, visited & static_mid, np.zeros_like(visited)))
    identity, encoder_hash = published_encoder(task)
    if identity["encode_batch_size"] != 8 or identity["max_length"] != 500:
        raise ValueError("Encoder grouping disagrees with existing caches")
    static_cost = encoding_cost(static, lengths, cfg, 8)
    output = []
    for backend, historical in best.items():
        alpha = int(historical["alpha_percent"])
        if not np.array_equal(visited, required[alpha].any(axis=0)):
            raise ValueError("TopoTask workload changes with alpha")
        topo = encoding_cost(required[alpha], lengths, cfg, 8)
        row = dict(task=task, backend=backend, topo_alpha_percent=alpha, topo_accuracy_pct=historical["accuracy_pct"],
                   test_queries=int(historical["query_count"]), native_vertices=n, visited_vertices=int(visited.sum()),
                   sampling_sha256=config["sampling_sha256"], static_ranking_sha256=data.file_sha256(ranking_file),
                   a8w4_source_sha256=encoder_hash,
                   effective_length_table_sha256=length_hash)
        for k, cost in (("static", static_cost), ("topo", topo)):
            row.update({k + "_" + name: value for name, value in cost.items()})
        row.update({f"topo_{tier}_occurrences": int(count) for tier, count in zip(TIERS, occurrences[alpha])})
        row.update({k + "_saving_pct": 100 * (1 - static_cost[k] / topo[k])
                    for k in ("encodes", "gemm_flops", "gemm_bitops")})
        output.append(row)
    atomic_csv(OUT / "cost" / (task + ".csv"), output)
    print(f"{task}: checked historical occurrence totals and published two cost rows", flush=True)


def summarize():
    rows = []
    for task in TASKS:
        with (OUT / "cost" / (task + ".csv")).open() as stream:
            subset = list(csv.DictReader(stream))
        if [(r["task"], r["backend"]) for r in subset] != [(task, "rgcn"), (task, "rgat")]:
            raise ValueError(f"Incomplete cost results for {task}")
        rows.extend(subset)
    atomic_csv(OUT / "encoding_cost.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS)
    args = parser.parse_args()
    if args.task:
        run_task(args.task)
    else:
        summarize()
