"""Build one expected-utility ranking over all original queries of a task."""
import time

SCRIPT_START = time.perf_counter()
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from run.mix_precision_exp.lab1.task_aware_quant.population import TASKS, load_population

ALPHAS = (10, 20, 30, 40, 50)


def accumulate(population, seed):
    node_count = len(population.degree)
    # Summing the integer terms separately within each step gives the original
    # sum without dependence on the order of floating-point additions across Q.
    counts = np.zeros((3, node_count), dtype=np.int64)
    local_sum = np.zeros_like(counts)
    rng = np.random.RandomState(seed)
    sample_seconds = 0.0
    started = time.perf_counter()
    for i in range(len(population.queries)):
        before_sample = time.perf_counter()
        ids, steps = population.sample_nodes(i, rng)
        sample_seconds += time.perf_counter() - before_sample
        local_degree = population.local_degrees(i, ids)
        indices = (steps - 1, ids)
        counts[indices] += 1
        local_sum[indices] += local_degree
    base = 1.0 + 0.5 * population.degree / population.global_scale
    numerator = counts * base + 0.5 * local_sum / max(1, population.local_scale)
    utility = (numerator / np.sqrt([1, 2, 3])[:, None]).sum(axis=0)
    query_counts = counts.sum(axis=0)
    if not np.isfinite(utility).all():
        raise ValueError("Non-finite cumulative task utility")
    score_seconds = time.perf_counter() - started - sample_seconds
    return utility, query_counts, sample_seconds, score_seconds


def rank_tables(utility, query_counts):
    active = np.flatnonzero(query_counts)
    # active is in ascending original ID order. Stable sort preserves ID ties.
    order = active[np.argsort(-utility[active], kind="stable")]
    tables, tier_counts = {}, {}
    for alpha in ALPHAS:
        high = (len(order) * alpha + 99) // 100
        low = len(order) * alpha // 100
        table = np.full(len(utility), -1, dtype=np.int8)
        table[order] = 1
        table[order[:high]] = 0
        table[order[len(order) - low:]] = 2
        tables[f"alpha{alpha}"] = table
        tier_counts[str(alpha)] = dict(high=high, middle=len(order) - high - low, low=low)
    return order, tables, tier_counts


def run(task, seed, output):
    # Time the complete fresh CLI invocation from first Python statement until
    # publication of the static tables; writing the timing report itself is excluded.
    now = time.perf_counter
    wall_start = SCRIPT_START
    started_at = datetime.fromtimestamp(time.time() - (now() - wall_start), timezone.utc)
    output.mkdir(parents=True, exist_ok=True)
    load_start = now()
    population = load_population(task)
    load_seconds = now() - load_start
    utility, counts, sample_seconds, score_seconds = accumulate(population, seed)
    rank_start = now()
    order, tables, tier_counts = rank_tables(utility, counts)
    rank_seconds = now() - rank_start
    write_start = now()
    dest = output / "ranking.npz"
    temporary = output / f".ranking.{os.getpid()}.tmp"
    with temporary.open("wb") as stream:
        np.savez(stream, utility=utility, query_counts=counts, order=order, **tables)
    temporary.replace(dest)
    write_seconds = now() - write_start
    wall_seconds = now() - wall_start
    finished_at = datetime.now(timezone.utc)
    report = dict(
        task=task, seed=seed, query_count=len(population.queries), node_count=len(utility),
        active_vertices=len(order), query_node_pairs=int(counts.sum()), tier_counts=tier_counts,
        normalization=dict(global_scale=population.global_scale, local_scale=population.local_scale),
        ordering="descending sum of per-query utility, ascending original ID on ties",
        table_bytes=tables["alpha10"].nbytes, ranking_file_bytes=dest.stat().st_size,
        ranking_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
        started_at=started_at.isoformat(), finished_at=finished_at.isoformat(),
        wall_seconds=wall_seconds, load_seconds=load_seconds, sample_seconds=sample_seconds,
        score_seconds=score_seconds, rank_seconds=rank_seconds, write_seconds=write_seconds,
        startup_and_other_seconds=wall_seconds - sum((load_seconds, sample_seconds, score_seconds,
                                                       rank_seconds, write_seconds)),
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        timer_scope="First Python statement through atomic ranking.npz publication; "
                    "score includes induced local degree construction; no GNN or text encoding",
    )
    temporary = output / f".offline.{os.getpid()}.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(output / "offline.json")
    print(f"{task} completed {len(population.queries)} queries in {wall_seconds:.3f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    run(args.task, args.seed, args.output)
