"""Compute batch and full-graph input / weight bytes, without intermediates.

Uses the complete saved test-batch shapes and audited FP32 checkpoints.
Weight includes the input projection, six RGCN layers, BN affine parameters,
and classification MLP, including biases, but excludes nontrainable buffers.
"""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    audit = json.loads((HERE / "memory_model_audit.json").read_text())
    with (HERE / "memory_batch_shapes.csv").open() as handle:
        batches = list(csv.DictReader(handle))
    results = []
    full_graph_results = []
    for task, details in audit["tasks"].items():
        rows = [row for row in batches if row["task"] == task]
        count = len(rows)
        weights = details["checkpoint"]["parameter_bytes"]
        dimension = details["architecture_sampling"]["emb_dim"]
        ordinary = sum(int(row["real_nodes"]) for row in rows) * dimension * 4
        all_nodes = sum(int(row["total_nodes"]) for row in rows) * dimension * 4
        result = dict(
            task=task, test_items=sum(int(row["items"]) for row in rows),
            batches=count, batch_size=details["architecture_sampling"]["eval_batch_size"],
            weight_bytes=weights, weight_mib=weights / 1024**2,
            mean_ordinary_input_bytes=ordinary / count,
            mean_all_node_input_bytes=all_nodes / count,
            mean_ordinary_input_mib=ordinary / count / 1024**2,
            mean_all_node_input_mib=all_nodes / count / 1024**2,
            ordinary_input_over_weight_percent=100 * ordinary / (count * weights),
            all_node_input_over_weight_percent=100 * all_nodes / (count * weights),
            ordinary_input_over_input_plus_weight_percent=100 * ordinary / (ordinary + count * weights),
            all_node_input_over_input_plus_weight_percent=100 * all_nodes / (all_nodes + count * weights),
        )
        results.append(result)
        print(json.dumps(result))
        node_groups = [group for group in details["feature_cache"]["groups"]
                       if group["ordinary_nodes"]]
        assert len(node_groups) == 1
        node_group = node_groups[0]
        nodes, width = node_group["shape"]
        assert width == dimension and node_group["dtype"] == "torch.float32"
        inputs = nodes * dimension * 4
        assert inputs == node_group["bytes"]
        full_graph_results.append(dict(
            task=task, scope="all original graph nodes, each counted once",
            total_nodes=nodes, feature_dim=dimension, dtype="float32",
            input_bytes=inputs, input_mib=inputs / 1024**2,
            weight_bytes=weights, weight_mib=weights / 1024**2,
            input_over_weight=inputs / weights,
            input_over_weight_percent=100 * inputs / weights,
            input_over_input_plus_weight_percent=100 * inputs / (inputs + weights),
        ))
    assert sum(row["test_items"] for row in results) == 82884
    with (HERE / "input_weight_ratio.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    with (HERE / "input_weight_ratio_full_graph.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(full_graph_results[0]))
        writer.writeheader()
        writer.writerows(full_graph_results)


if __name__ == "__main__":
    main()
