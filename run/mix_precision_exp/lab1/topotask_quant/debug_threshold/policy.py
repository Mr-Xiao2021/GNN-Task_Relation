"""Assign three encoding precisions to an existing TopoTask node ranking."""
import numpy as np


ALPHA_PERCENTAGES = (10, 20, 30, 40, 50)


def assign_precisions(desc, scores, alpha_percent):
    """Return ordinary-row precision codes and both unique/occurrence counts.

    Rank unique original IDs by descending score, then ascending ID. The top
    ceil(alpha * U) IDs receive A8W8 (code 0), the last floor(alpha * U) receive
    A4W4 (code 2), and the remaining IDs receive A8W4 (code 1). Here U counts
    distinct ordinary IDs in this item. This rounding leaves no middle group
    at alpha=50%, including an odd U. All copies of one ID receive the same code.
    """
    if alpha_percent not in ALPHA_PERCENTAGES:
        raise ValueError("alpha_percent must be one of 10, 20, 30, 40, 50")
    node_ids = np.asarray(desc["node_ids"], dtype=np.int64)
    row_ids = np.asarray(desc["row_node_ids"], dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if node_ids.ndim != 1 or row_ids.ndim != 1 or scores.shape != node_ids.shape:
        raise ValueError("Node IDs, ordinary row IDs, and scores must be vectors")
    if not len(node_ids) or not np.isfinite(scores).all():
        raise ValueError("A nonempty graph and finite scores are required")
    row_unique, row_inverse = np.unique(row_ids, return_inverse=True)
    sorted_node_order = np.argsort(node_ids)
    if not np.array_equal(node_ids[sorted_node_order], row_unique):
        raise ValueError("Unique IDs must exactly cover ordinary row IDs")

    count = len(node_ids)
    high_count = (int(alpha_percent) * count + 99) // 100
    low_count = int(alpha_percent) * count // 100
    ranking = np.lexsort((node_ids, -scores))
    unique_codes = np.ones(count, dtype=np.uint8)
    unique_codes[ranking[:high_count]] = 0
    unique_codes[ranking[count - low_count:]] = 2
    row_codes = unique_codes[sorted_node_order][row_inverse]

    unique_counts = np.bincount(unique_codes, minlength=3)
    occurrences = np.bincount(row_codes, minlength=3)
    statistics = {
        "alpha_percent": int(alpha_percent),
        "ordinary_unique_nodes": count,
        "total_node_occurrences": len(row_ids),
    }
    for code, precision in enumerate(("high", "medium", "low")):
        statistics[f"{precision}_unique_nodes"] = int(unique_counts[code])
        statistics[f"{precision}_node_occurrences"] = int(occurrences[code])
    return row_codes, statistics
