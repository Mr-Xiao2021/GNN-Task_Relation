"""Three-factor precision routing with validation-accuracy coordinate search.

Global/local topology is fused in the numerator; distance is an independent
decay factor. All three effects have predeclared positive parameter bounds.
This module neither loads test data nor trains a Transformer/GNN.
"""
from __future__ import annotations

import copy
import math

import numpy as np


GLOBAL_BOUNDS = (0.1, 0.9)
STEP_BOUNDS = (0.1, 1.0)
INITIAL = (0.5, 0.5)
SEARCH_STEPS = (0.1, 0.05, 0.025)
FORMULA = "(1 + w_global * global_degree/global_scale + w_local * local_degree/local_scale) / step**w_step"


def fusion_scores(desc, global_scale, local_scale, w_global, w_step):
    """Return float64 scores in the unique-node order of ``desc``.

    ``w_local = 1 - w_global``. Degree normalization uses caller-provided fixed
    maxima (floored at one) and never clips values. A zero step denotes no path
    to the target and receives score zero. Reachable degree-zero nodes retain
    the base numerator of one. No input arrays are changed.
    """
    w_global, w_step = float(w_global), float(w_step)
    if (not math.isfinite(w_global) or not GLOBAL_BOUNDS[0] <= w_global <= GLOBAL_BOUNDS[1]
            or not math.isfinite(w_step) or not STEP_BOUNDS[0] <= w_step <= STEP_BOUNDS[1]):
        raise ValueError("Fusion parameters violate their predeclared positive bounds")
    scales = np.asarray([global_scale, local_scale], dtype=np.float64)
    if not np.isfinite(scales).all() or np.any(scales < 0):
        raise ValueError("Normalization maxima must be finite and nonnegative")
    scales = np.maximum(scales, 1.0)
    global_degree = np.asarray(desc["global_degree"], dtype=np.float64)
    local_degree = np.asarray(desc["local_degree"], dtype=np.float64)
    steps = np.asarray(desc["step"], dtype=np.float64)
    if (global_degree.ndim != 1 or local_degree.shape != global_degree.shape
            or steps.shape != global_degree.shape
            or not np.isfinite(global_degree).all() or not np.isfinite(local_degree).all()
            or not np.isfinite(steps).all() or np.any(global_degree < 0)
            or np.any(local_degree < 0) or np.any(steps < 0)
            or not np.array_equal(steps, np.floor(steps))):
        raise ValueError("Degrees and nonnegative integer steps must have matching finite vectors")
    if "node_ids" in desc and len(desc["node_ids"]) != len(global_degree):
        raise ValueError("Topology feature vectors do not match unique node IDs")
    numerator = 1.0 + w_global * global_degree / scales[0] + (1.0-w_global) * local_degree / scales[1]
    scores = np.zeros(len(steps), dtype=np.float64)
    reachable = steps > 0
    scores[reachable] = numerator[reachable] / np.power(steps[reachable], w_step)
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite fusion scores")
    return scores


def _parameter_key(w_global, w_step):
    return (round(float(np.clip(w_global, *GLOBAL_BOUNDS)), 12),
            round(float(np.clip(w_step, *STEP_BOUNDS)), 12))


def _checked_metrics(result, expected_count=None):
    result = copy.deepcopy(dict(result))
    for field in ("correct", "query_count"):
        value = float(result[field])
        if not math.isfinite(value) or value != int(value):
            raise ValueError(f"{field} must be a finite integer")
        result[field] = int(value)
    if result["query_count"] <= 0 or not 0 <= result["correct"] <= result["query_count"]:
        raise ValueError("Invalid validation prediction counts")
    if expected_count is not None and result["query_count"] != expected_count:
        raise ValueError("Every candidate must evaluate the same validation sample count")
    for field in ("accuracy", "accuracy_pct", "loss"):
        result[field] = float(result[field])
        if not math.isfinite(result[field]):
            raise ValueError(f"Nonfinite validation {field}")
    accuracy = result["correct"] / result["query_count"]
    if (not math.isclose(result["accuracy"], accuracy, rel_tol=0, abs_tol=1e-12)
            or not math.isclose(result["accuracy_pct"], 100*accuracy, rel_tol=0, abs_tol=1e-10)):
        raise ValueError("Reported accuracy disagrees with validation counts")
    if not isinstance(result["policy_sha256"], str) or not result["policy_sha256"]:
        raise ValueError("Candidate policy identity is required")
    return result


def coordinate_search(evaluate):
    """Greedily maximize fixed-validation correct count using two coordinates.

    ``evaluate(w_global, w_step)`` returns correct/query_count/accuracy/
    accuracy_pct/loss/policy_sha256. Other JSON-compatible diagnostics are
    preserved. Only correct count influences decisions; equal accuracy always
    retains the incumbent. Each unique parameter point invokes the callback at
    most once. The callback may additionally cache identical routing policies.

    At each scale evaluate all feasible distinct neighbors in this fixed order:
    global minus, global plus, step minus, step plus. Move to the candidate with
    strictly highest correct count; exact candidate ties use the fixed order.
    With no strict improvement move to the next smaller scale. Strict integer
    improvement on the same query set bounds total accepted moves naturally.

    Returns ``(fit_metadata, trace_rows)``. Trace records every candidate visit,
    including memo hits; ``rounds`` records the accepted/held incumbent.
    """
    cache = {}
    trace = []
    rounds = []
    current = INITIAL
    current_metrics = _checked_metrics(evaluate(*current))
    query_count = current_metrics["query_count"]
    cache[current] = (0, current_metrics)
    trace.append({
        "visit_index": 0, "evaluation_index": 0, "stage": "initial", "round": -1,
        "step_size": 0.0, "direction": "initial", "current_w_global": current[0],
        "current_w_step": current[1], "candidate_w_global": current[0],
        "candidate_w_local": 1-current[0], "candidate_w_step": current[1],
        "incumbent_correct": current_metrics["correct"], "correct": current_metrics["correct"],
        "query_count": query_count, "accuracy": current_metrics["accuracy"],
        "accuracy_pct": current_metrics["accuracy_pct"], "loss": current_metrics["loss"],
        "policy_sha256": current_metrics["policy_sha256"], "cached": False,
        "accepted": False, "correct_gain": 0,
    })
    accepted_moves = 0
    for stage_index, step_size in enumerate(SEARCH_STEPS):
        while True:
            round_index = len(rounds)
            candidates = [
                ("global_minus", _parameter_key(current[0]-step_size, current[1])),
                ("global_plus", _parameter_key(current[0]+step_size, current[1])),
                ("step_minus", _parameter_key(current[0], current[1]-step_size)),
                ("step_plus", _parameter_key(current[0], current[1]+step_size)),
            ]
            seen = {current}
            best, best_metrics, best_trace = current, current_metrics, None
            candidate_visits = []
            for direction, candidate in candidates:
                if candidate in seen:
                    continue
                seen.add(candidate)
                cached = candidate in cache
                if not cached:
                    result = _checked_metrics(evaluate(*candidate), query_count)
                    cache[candidate] = (len(cache), result)
                evaluation_index, result = cache[candidate]
                row = {
                    "visit_index": len(trace), "evaluation_index": evaluation_index,
                    "stage": stage_index, "round": round_index, "step_size": step_size,
                    "direction": direction, "current_w_global": current[0],
                    "current_w_step": current[1], "candidate_w_global": candidate[0],
                    "candidate_w_local": 1-candidate[0], "candidate_w_step": candidate[1],
                    "incumbent_correct": current_metrics["correct"], "correct": result["correct"],
                    "query_count": query_count, "accuracy": result["accuracy"],
                    "accuracy_pct": result["accuracy_pct"], "loss": result["loss"],
                    "policy_sha256": result["policy_sha256"], "cached": cached,
                    "accepted": False, "correct_gain": result["correct"]-current_metrics["correct"],
                }
                trace.append(row)
                candidate_visits.append(row["visit_index"])
                if result["correct"] > best_metrics["correct"]:
                    best, best_metrics, best_trace = candidate, result, row
            moved = best != current
            rounds.append({
                "round": round_index, "stage": stage_index, "step_size": step_size,
                "start_w_global": current[0], "start_w_step": current[1],
                "start_correct": current_metrics["correct"], "candidate_visits": candidate_visits,
                "accepted": moved, "end_w_global": best[0], "end_w_step": best[1],
                "end_correct": best_metrics["correct"],
            })
            if not moved:
                break
            best_trace["accepted"] = True
            current, current_metrics = best, best_metrics
            accepted_moves += 1
            if accepted_moves > query_count:
                raise AssertionError("Strict validation-count improvement did not terminate")

    fitted = {
        "method": "validation-accuracy greedy coordinate search with fixed positive topology/distance priors",
        "feature_names": ["global_degree_normalized", "local_degree_normalized", "distance_decay_exponent"],
        "weights": [current[0], 1-current[0], current[1]],
        "w_global": current[0], "w_local": 1-current[0], "w_step": current[1],
        "bias": 0.0, "base_numerator": 1.0, "formula": FORMULA,
        "constraints": "w_global+w_local=1; each in [0.1,0.9]; w_step in [0.1,1.0]; all three weights do not sum to one",
        "bounds": {"w_global": list(GLOBAL_BOUNDS), "w_local": list(GLOBAL_BOUNDS), "w_step": list(STEP_BOUNDS)},
        "initial_weights": [INITIAL[0], 1-INITIAL[0], INITIAL[1]],
        "search_steps": list(SEARCH_STEPS), "objective": "maximize validation correct count only",
        "tie_rule": "retain incumbent on equal accuracy; improving candidate ties follow fixed neighbor order",
        "neighbor_order": ["global_minus", "global_plus", "step_minus", "step_plus"],
        "selected_validation_metrics": copy.deepcopy(current_metrics),
        "initial_validation_metrics": copy.deepcopy(cache[INITIAL][1]),
        "evaluations": len(cache), "candidate_visits": len(trace),
        "accepted_moves": accepted_moves, "rounds": rounds,
        "terminated": True, "termination_reason": "no strict neighbor improvement at final declared step size",
        "test_used_for_fitting": False,
    }
    return fitted, trace
