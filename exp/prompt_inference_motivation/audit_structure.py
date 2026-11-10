"""Measure input repetition and relation-transform rows; no model timing.

Run from the project root with the OFA environment. This deliberately preserves
the current sampler, including np.random.choice's default replacement behavior.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_array
from torch_geometric.utils import to_undirected

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
from gp.utils.graph import sample_fixed_hop_size_neighbor


def audit(name, classes):
    cache = PROJECT_ROOT / "cache_data" / name / "ST" / "processed"
    graph, _ = torch.load(cache / "geometric_data_processed.pt", map_location="cpu")
    test_ids = (
        graph.split["test"].cpu().numpy().reshape(-1)
        if name == "arxiv"
        else graph.test_masks[0].nonzero(as_tuple=True)[0].cpu().numpy()
    )
    edge_index = to_undirected(graph.edge_index, num_nodes=graph.num_nodes).numpy()
    adjacency = csr_array(
        (np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])),
        shape=(graph.num_nodes, graph.num_nodes),
    )
    targets = np.random.default_rng(1).choice(test_ids, size=512, replace=False)
    np.random.seed(1)
    batches = []
    for batch_targets in targets.reshape(4, 128):
        query_ids = []
        augmented_nodes = native_edges = active_rows = 0
        for target in batch_targets:
            sampled = sample_fixed_hop_size_neighbor(
                adjacency, [target], hop=2, max_nodes_per_hop=100
            )
            ids = np.r_[target, sampled]
            query_ids.append(ids)
            subgraph = adjacency[ids, :][:, ids].tocoo()
            augmented_nodes += len(ids) + 1 + classes
            native_edges += subgraph.nnz
            # Native relation + four directed prompt relation destinations.
            active_rows += len(np.unique(subgraph.col)) + 3 + classes
        occurrences = sum(len(ids) for ids in query_ids)
        query_unique_sum = sum(len(np.unique(ids)) for ids in query_ids)
        batch_unique = len(np.unique(np.concatenate(query_ids)))
        batches.append({
            "feature_node_occurrences": occurrences,
            "sum_query_unique_feature_nodes": query_unique_sum,
            "batch_unique_feature_nodes": batch_unique,
            "within_query_duplicate_occurrences": occurrences - query_unique_sum,
            "cross_query_duplicate_occurrences_after_query_dedup": query_unique_sum - batch_unique,
            "native_directed_edges": native_edges,
            "augmented_nodes": augmented_nodes,
            "dense_relation_transform_rows_per_layer": 5 * augmented_nodes,
            "active_relation_transform_rows_per_layer": active_rows,
        })
    totals = {key: sum(batch[key] for batch in batches) for key in batches[0]}
    avg = {key: value / len(batches) for key, value in totals.items()}
    return {
        "dataset": name,
        "num_classes": classes,
        "batches": batches,
        "per_batch_mean": avg,
        "total_input_repetition_fraction": 1 - totals["batch_unique_feature_nodes"] / totals["feature_node_occurrences"],
        "cross_query_repetition_fraction_after_query_dedup": 1 - totals["batch_unique_feature_nodes"] / totals["sum_query_unique_feature_nodes"],
        "within_query_duplicate_fraction": totals["within_query_duplicate_occurrences"] / totals["feature_node_occurrences"],
        "relation_transform_row_reduction_fraction": 1 - totals["active_relation_transform_rows_per_layer"] / totals["dense_relation_transform_rows_per_layer"],
    }


def main():
    results = {
        "protocol": {
            "seed": 1,
            "test_targets": 512,
            "batch_size": 128,
            "hop": 2,
            "max_nodes_per_hop": 100,
            "mask_index_for_cora_pubmed": 0,
            "target_sampling": "numpy.default_rng(1), without replacement, reset for each dataset",
            "neighbor_sampling": "current project sampler, numpy.random.seed(1) reset for each dataset",
            "adjacency": "torch_geometric.utils.to_undirected followed by CSR",
            "measurement": "structural counts only, not execution time, accuracy, memory traffic, or total FLOPs",
        },
        "datasets": [audit(name, classes) for name, classes in (("Cora", 7), ("Pubmed", 3), ("arxiv", 40))],
    }
    destination = Path(__file__).with_name("structure_audit.json")
    destination.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n")
    for dataset in results["datasets"]:
        print(json.dumps({key: value for key, value in dataset.items() if key != "batches"}))
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
