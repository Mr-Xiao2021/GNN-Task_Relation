"""CPU topology features and forward-calibrated linear precision routing.

All features refer to ordinary original-node IDs, not prompt/NOI/class nodes.
Repeated sampled rows retain their inference multiplicity but share one route.
No functions in this module mutate a saved graph or inspect its task label.
"""
from __future__ import annotations

from collections import deque
import math

import numpy as np
from scipy.optimize import lsq_linear


def _numpy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)


def describe_graph(graph, node_count, global_degrees):
    """Describe a sampled ID graph without altering any of its rows or edges.

    Local degree counts distinct incident ordinary neighbors, excluding self
    loops. Cora has bidirectional edges, so this is its distinct incoming (and
    outgoing) neighbor count. ``step`` follows actual directed message edges:
    it is distance to a target plus the target->NOI edge. Zero marks nodes
    with no directed path to a target; their reciprocal-distance feature is 0.
    """
    node_count = int(node_count)
    if node_count <= 0:
        raise ValueError("node_count must be positive")
    raw_ids = _numpy(graph.x)
    if raw_ids.ndim != 2 or raw_ids.shape[1] != 1:
        raise ValueError("Expected stable text IDs in a one-column graph.x")
    ids = raw_ids[:, 0].astype(np.int64)
    if not np.array_equal(ids, raw_ids[:, 0]) or np.any(ids < 0):
        raise ValueError("Text IDs must be nonnegative integers")
    ordinary_rows = np.flatnonzero(ids < node_count).astype(np.int64)
    row_node_ids = ids[ordinary_rows].copy()
    node_ids, multiplicity = np.unique(row_node_ids, return_counts=True)
    if not len(node_ids):
        raise ValueError("The graph contains no ordinary nodes")

    degree = _numpy(global_degrees).reshape(-1)
    if len(degree) != node_count or not np.isfinite(degree).all() or np.any(degree < 0):
        raise ValueError("Global degrees must cover all ordinary original IDs")
    target_mask = _numpy(graph.target_node_mask).reshape(-1)
    if len(target_mask) != len(ids) or not np.isin(target_mask, [0, 1]).all():
        raise ValueError("Invalid target-node mask")
    target_ids = np.unique(ids[target_mask.astype(bool)])
    if not len(target_ids) or np.any(target_ids >= node_count):
        raise ValueError("Targets must be ordinary original nodes")

    raw_edges = _numpy(graph.edge_index)
    if raw_edges.ndim != 2 or raw_edges.shape[0] != 2:
        raise ValueError("edge_index must have shape (2, edges)")
    edge_index = raw_edges.astype(np.int64)
    if (not np.array_equal(edge_index, raw_edges) or np.any(edge_index < 0)
            or (edge_index.size and edge_index.max() >= len(ids))):
        raise ValueError("Invalid graph edge indices")
    edge_ids = ids[edge_index]
    keep = np.all(edge_ids < node_count, axis=0)
    pairs = {(int(a), int(b)) for a, b in edge_ids[:, keep].T}
    neighbors = {int(node): set() for node in node_ids}
    predecessors = {int(node): set() for node in node_ids}
    for source, target in pairs:
        predecessors[target].add(source)
        if source != target:
            neighbors[source].add(target)
            neighbors[target].add(source)

    distance = {int(node): 0 for node in target_ids}
    queue = deque(sorted(distance))
    while queue:
        receiver = queue.popleft()
        for sender in sorted(predecessors[receiver]):
            if sender not in distance:
                distance[sender] = distance[receiver] + 1
                queue.append(sender)

    return {
        "node_ids": node_ids.astype(np.int64),
        "global_degree": degree[node_ids].astype(np.float64),
        "local_degree": np.asarray([len(neighbors[int(node)]) for node in node_ids], dtype=np.float64),
        "step": np.asarray([distance[int(node)] + 1 if int(node) in distance else 0
                            for node in node_ids], dtype=np.int64),
        "multiplicity": multiplicity.astype(np.int64),
        "row_node_ids": row_node_ids,
        "ordinary_rows": ordinary_rows,
        "target_ids": target_ids.astype(int).tolist(),
        "is_bidirectional": all((b, a) in pairs for a, b in pairs),
        "ordinary_unique_directed_edges": len(pairs),
    }


def feature_matrix(desc, global_scale, local_scale):
    """Return [global degree / scale, local degree / scale, 1 / step].

    Scales are fixed by the caller before evaluation. Zero maxima become one;
    test degrees above a calibration maximum are not clipped or rescaled.
    """
    scales = np.asarray([global_scale, local_scale], dtype=np.float64)
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError("Normalization scales must be finite and nonnegative")
    scales = np.maximum(scales, 1.0)
    steps = np.asarray(desc["step"], dtype=np.int64)
    reciprocal = np.zeros(len(steps), dtype=np.float64)
    np.divide(1.0, steps, out=reciprocal, where=steps > 0)
    result = np.column_stack((np.asarray(desc["global_degree"]) / scales[0],
                              np.asarray(desc["local_degree"]) / scales[1], reciprocal))
    if not np.isfinite(result).all():
        raise ValueError("Non-finite topology features")
    return result


def probe_nodes(desc, count, rng):
    """Choose target IDs then stratified distance/degree candidates, label-free.

    At least all targets are retained, even if count is smaller. Remaining IDs
    are interleaved by distance, then by degree tercile inside each distance.
    The supplied NumPy Generator controls all randomness.
    """
    count = int(count)
    if count <= 0:
        raise ValueError("Probe count must be positive")
    node_ids = np.asarray(desc["node_ids"], dtype=np.int64)
    chosen = sorted(set(int(node) for node in desc["target_ids"]))
    desired = min(len(node_ids), max(count, len(chosen)))
    selected = set(chosen)
    remaining = [i for i, node in enumerate(node_ids) if int(node) not in selected]
    by_step = {}
    for index in remaining:
        by_step.setdefault(int(desc["step"][index]), []).append(index)
    sequences = {}
    for step, indices in by_step.items():
        ordered = sorted(indices, key=lambda i: (float(desc["global_degree"][i]),
                                                 float(desc["local_degree"][i]), int(node_ids[i])))
        strata = [list(rng.permutation(part)) for part in np.array_split(ordered, 3) if len(part)]
        strata = [strata[i] for i in rng.permutation(len(strata))]
        sequence = []
        while any(strata):
            for group in strata:
                if group:
                    sequence.append(int(node_ids[group.pop()]))
        sequences[step] = deque(sequence)
    steps = list(rng.permutation(sorted(sequences)))
    while len(chosen) < desired:
        added = False
        for step in steps:
            if sequences[step] and len(chosen) < desired:
                chosen.append(sequences[step].popleft())
                added = True
        if not added:
            break
    return chosen


def select_high(desc, scores, fraction):
    """Static greedy routing under a per-item ordinary-row budget.

    The integer budget is ceil(fraction * ordinary occurrences). All copies of
    one original ID are an indivisible group. Descending-score groups are
    accepted when they fit; oversized groups are skipped. Ties use original ID.
    Negative-score groups are eligible: the requested policy is a fixed top
    fraction, not a positive-predicted-gain threshold.
    """
    fraction = float(fraction)
    if not math.isfinite(fraction) or not 0 <= fraction <= 1:
        raise ValueError("fraction must lie in [0, 1]")
    node_ids = np.asarray(desc["node_ids"], dtype=np.int64)
    counts = np.asarray(desc["multiplicity"], dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(scores) != len(node_ids) or not np.isfinite(scores).all():
        raise ValueError("Scores must be finite and cover the unique ordinary nodes")
    if len(counts) != len(node_ids) or np.any(counts <= 0):
        raise ValueError("Invalid ordinary-node multiplicities")
    total = int(counts.sum())
    budget = min(total, max(0, int(math.ceil(fraction * total - 1e-12))))
    order = np.lexsort((node_ids, -scores))
    chosen, consumed, oversized = [], 0, 0
    for i in order:
        if consumed == budget:
            break
        cost = int(counts[i])
        if consumed + cost <= budget:
            chosen.append(int(node_ids[i]))
            consumed += cost
        else:
            oversized += 1
    info = {
        "requested_fraction": fraction,
        "budget_occurrences": budget,
        "high_occurrences": consumed,
        "low_occurrences": total - consumed,
        "total_occurrences": total,
        "high_fraction": consumed / total,
        "high_unique_nodes": len(chosen),
        "ordinary_unique_nodes": len(node_ids),
        "unused_budget_occurrences": budget - consumed,
        "skipped_oversized_groups": oversized,
    }
    return chosen, info


def fit_linear(features, benefits):
    """Fit normalized topology features to signed single-node upgrade benefits.

    The three feature columns are global degree, local degree, reciprocal step.
    Only the reciprocal-step coefficient is constrained nonnegative. Target RMS
    scaling improves solver tolerances for very small measured loss changes;
    exported coefficients and residuals are restored to original loss units.
    No ridge penalty, label clipping, or model training is used.
    """
    features = np.asarray(features, dtype=np.float64)
    benefits = np.asarray(benefits, dtype=np.float64).reshape(-1)
    if (features.ndim != 2 or features.shape[1] != 3 or len(features) != len(benefits)
            or len(features) < 4 or not np.isfinite(features).all()
            or not np.isfinite(benefits).all()):
        raise ValueError("Need at least four finite observations with three features")
    design = np.column_stack((features, np.ones(len(features), dtype=np.float64)))
    target_scale = float(np.sqrt(np.mean(benefits ** 2)))
    if target_scale == 0:
        target_scale = 1.0
    lower = np.array([-np.inf, -np.inf, 0.0, -np.inf])
    upper = np.full(4, np.inf)
    result = lsq_linear(design, benefits / target_scale, bounds=(lower, upper),
                        method="bvls", tol=1e-12, max_iter=1000)
    if not result.success or not np.isfinite(result.x).all():
        raise RuntimeError(f"Bounded linear calibration failed: {result.message}")
    coefficients = result.x * target_scale
    predicted = design @ coefficients
    residual = predicted - benefits
    residual_sum = float(np.dot(residual, residual))
    centered_sum = float(np.sum((benefits - benefits.mean()) ** 2))
    return {
        "feature_names": ["global_degree_normalized", "local_degree_normalized", "inverse_step"],
        "weights": coefficients[:3].tolist(),
        "bias": float(coefficients[3]),
        "coefficients": coefficients.tolist(),
        "rank": int(np.linalg.matrix_rank(design)),
        "singular_values": np.linalg.svd(design, compute_uv=False).tolist(),
        "observations": len(features),
        "target_rms_scale": target_scale,
        "residual_sum_squares": residual_sum,
        "rmse": float(np.sqrt(np.mean(residual ** 2))),
        "r2": 1.0 - residual_sum / centered_sum if centered_sum > 0 else None,
        "solver_status": int(result.status),
        "solver_message": str(result.message),
        "solver_optimality_scaled": float(result.optimality),
        "distance_constraint_active": bool(result.active_mask[2] == -1),
    }
