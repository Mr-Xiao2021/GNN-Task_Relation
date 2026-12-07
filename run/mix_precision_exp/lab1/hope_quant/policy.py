"""Build HOPE's static precision table from the task's sampling topology."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from run.mix_precision_exp.lab1.task_aware_quant.population import INPUTS, TASKS
from run.mix_precision_exp.lab2.TestSubgraph.sample_subgraphs import undirected_adjacency


ALPHAS = (10, 20, 30, 40, 50)
HOP_CAP = 100
GAMMA_0 = 0.25
GAMMA_2 = 0.25


def load_graph(task):
    """Read native vertices and sampling edges. Link/KG snapshots contain training edges."""
    with np.load(INPUTS / f"{task}.npz", allow_pickle=False) as data:
        num_nodes = int(data["num_nodes"])
        edges = data["edge_index"]
    edges = edges[:, edges[0] != edges[1]]
    return undirected_adjacency(edges, num_nodes)


def scores(adjacency):
    """Compute both structural sensitivity proxies with q_seed = 1 on every vertex."""
    degree = np.diff(adjacency.indptr)
    inv_degree = np.zeros(len(degree), dtype=np.float64)
    np.divide(1.0, degree, where=degree > 0, out=inv_degree)
    inv_variance = np.zeros_like(inv_degree)
    np.divide(inv_degree, np.minimum(degree, HOP_CAP), where=degree > 0, out=inv_variance)

    l1 = adjacency @ inv_degree
    l2 = np.maximum(0.0, adjacency @ (l1 * inv_degree) - l1 * inv_degree)
    gain = GAMMA_0 + l1 + GAMMA_2 * l2

    v1 = adjacency @ inv_variance
    v2 = adjacency @ (v1 * inv_variance)
    damage = 1.0 / np.square(1.0 + degree) + v1 + 0.5 * l1 + GAMMA_2 * v2
    return gain, damage, degree


def select_low(adjacency, degree, low_order, quota):
    """Select by ascending damage under the half-clean-neighbor guard, then fill."""
    selected = np.zeros(len(degree), dtype=bool)
    low_neighbors = np.zeros(len(degree), dtype=np.int32)
    limit = degree // 2
    strict_count = 0
    for vertex in low_order:
        if strict_count == quota:
            break
        if degree[vertex] < 2 or low_neighbors[vertex] > limit[vertex]:
            continue
        neighbors = adjacency.indices[adjacency.indptr[vertex]:adjacency.indptr[vertex + 1]]
        # No self-loops. Only neighbors gain one low-tier neighbor upon selection.
        if np.any(low_neighbors[neighbors] >= limit[neighbors]):
            continue
        selected[vertex] = True
        low_neighbors[neighbors] += 1
        strict_count += 1

    if strict_count < quota:
        remaining = low_order[~selected[low_order]]
        selected[remaining[:quota - strict_count]] = True
    return selected, strict_count


def build(task, output):
    start = perf_counter()
    adjacency = load_graph(task)
    gain, damage, degree = scores(adjacency)
    low_order = np.argsort(damage, kind="stable")
    high_order = np.argsort(-gain, kind="stable")
    score_seconds = perf_counter() - start
    n = len(degree)
    arrays = {"G_up": gain, "D_down": damage, "degree": degree}
    counts = {}
    for alpha in ALPHAS:
        k_low = alpha * n // 100
        k_high = (alpha * n + 99) // 100
        low, strict_count = select_low(adjacency, degree, low_order, k_low)
        high = high_order[~low[high_order]][:k_high]
        tiers = np.full(n, 1, dtype=np.int8)
        tiers[high] = 0
        tiers[low] = 2
        if np.bincount(tiers, minlength=3).tolist() != [k_high, n - k_low - k_high, k_low]:
            raise ValueError(f"{task} alpha={alpha}: tier quota mismatch")
        arrays[f"alpha{alpha}"] = tiers
        counts[alpha] = dict(high=k_high, middle=n-k_low-k_high, low=k_low,
                             strict_low=strict_count, fallback_low=k_low-strict_count,
                             high_degree_le1=int(np.count_nonzero(degree[high] <= 1)),
                             low_degree_le1=int(np.count_nonzero(degree[low] <= 1)),
                             below_half_clean_after_fill=int(np.count_nonzero(
                                 adjacency @ low.astype(np.int32) > degree // 2)))
    metadata = dict(task=task, native_vertices=n, undirected_edges=adjacency.nnz // 2,
                    seed_prior="uniform", hop_cap=HOP_CAP, gamma_0=GAMMA_0, gamma_2=GAMMA_2,
                    counts=counts, load_and_score_seconds=score_seconds,
                    load_score_and_assignment_seconds=perf_counter() - start)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        archive = stage / "ranking.npz"
        np.savez_compressed(archive, **arrays)
        metadata["ranking_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
        graph_hash = hashlib.sha256()
        for component in (adjacency.indptr, adjacency.indices):
            graph_hash.update(component.astype("<i8", copy=False).tobytes())
        metadata["simple_csr_sha256"] = graph_hash.hexdigest()
        report = stage / "offline.json"
        report.write_text(json.dumps(metadata, indent=2) + "\n")
        archive.replace(output / archive.name)
        report.replace(output / report.name)
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Output directory for this task")
    args = parser.parse_args()
    print(json.dumps(build(args.task, args.output), indent=2))
