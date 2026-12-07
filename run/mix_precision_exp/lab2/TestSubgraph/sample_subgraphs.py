"""Sample all six test sets using only this directory's input snapshots.

No repository modules, model checkpoints, or previously sampled graphs are used.
The vertex order and replacement/visited behavior match the OFA sampler.
"""
import argparse
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import numpy as np
import scipy
from scipy.sparse import csr_array

HERE = Path(__file__).resolve().parent
TASKS = {
    "cora_node": (2068, 2708, 7, 1),
    "cora_link": (1056, 2708, 2, 2),
    "pubmed_node": (19157, 19717, 3, 1),
    "pubmed_link": (8866, 19717, 2, 2),
    "arxiv": (48603, 169343, 40, 1),
    "wn18rr": (3134, 40943, 11, 2),
}
ITEM_FIELDS = [
    "task", "item_index", "root_0", "root_1", "label", "source_item_id",
    "real_nodes", "auxiliary_nodes", "total_nodes", "unique_real_nodes",
]


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def undirected_adjacency(edges, num_nodes):
    """Boolean CSR merges parallel/reverse edges while retaining every node."""
    rows = np.concatenate((edges[0], edges[1]))
    cols = np.concatenate((edges[1], edges[0]))
    adjacency = csr_array(
        (np.ones(len(rows), dtype=np.bool_), (rows, cols)),
        shape=(num_nodes, num_nodes),
    )
    adjacency.sum_duplicates()
    adjacency.sort_indices()
    return adjacency


def sample_vertices(adjacency, roots, rng, hop, limit):
    visited = roots.copy()
    fringe = roots.copy()
    parts = [roots]
    for _ in range(hop):
        candidates = np.setdiff1d(adjacency[fringe, :].indices, visited)
        # All candidates become visited, including ones excluded by the cap.
        visited = np.union1d(visited, candidates)
        fringe = rng.choice(candidates, limit, replace=True) if len(candidates) > limit else candidates
        if not len(fringe):
            break
        parts.append(fringe)
    # Keep repeated samples as separate GNN vertex rows.
    return np.concatenate(parts)


def export_task(task, staging, writer, args):
    input_path = HERE / "inputs" / f"{task}.npz"
    input_hash = sha256(input_path)
    with np.load(input_path, allow_pickle=False) as payload:
        n = int(payload["num_nodes"])
        classes = int(payload["num_classes"])
        edges = payload["edge_index"]
        roots = payload["test_roots"]
        labels = payload["test_labels"]
        source_items = payload["source_item_ids"]
    expected_items, expected_n, expected_classes, root_count = TASKS[task]
    require((n, classes) == (expected_n, expected_classes), f"{task}: unexpected graph/classes")
    require(roots.shape == (expected_items, root_count), f"{task}: incomplete test set")
    require(labels.shape == source_items.shape == (expected_items,), f"{task}: misaligned test metadata")
    require(edges.ndim == 2 and edges.shape[0] == 2, f"{task}: invalid edge matrix")
    for name, values in (("edges", edges), ("roots", roots)):
        require(np.issubdtype(values.dtype, np.integer), f"{task}: noninteger {name}")
        require(bool(((values >= 0) & (values < n)).all()), f"{task}: {name} outside original node IDs")
    require(bool(((labels >= 0) & (labels < classes)).all()), f"{task}: invalid labels")
    adjacency = undirected_adjacency(edges, n)
    rng = np.random.RandomState(args.seed)
    auxiliary = classes + 1
    subgraph_path = staging / f"{task}_subgraph.txt"
    summary_path = staging / f"{task}_subgraph_summary.txt"
    total_real, duplicate_items = 0, 0
    minimum, maximum = n + 1, 0
    with subgraph_path.open("w", encoding="utf-8", newline="\n") as subgraphs, summary_path.open(
        "w", encoding="utf-8", newline="\n"
    ) as summaries:
        for item_index, target in enumerate(roots):
            ids = sample_vertices(adjacency, target, rng, args.hop, args.max_nodes_per_hop)
            real_count = len(ids)
            unique_count = len(np.unique(ids))
            total_count = real_count + auxiliary
            subgraphs.write(" ".join(map(str, ids.tolist())) + "\n")
            summaries.write(" ".join(map(str, [*target.tolist(), total_count])) + "\n")
            writer.writerow(dict(
                task=task, item_index=item_index, root_0=int(target[0]),
                root_1=int(target[1]) if root_count == 2 else "",
                label=int(labels[item_index]), source_item_id=int(source_items[item_index]),
                real_nodes=real_count, auxiliary_nodes=auxiliary, total_nodes=total_count,
                unique_real_nodes=unique_count,
            ))
            total_real += real_count
            duplicate_items += int(unique_count != real_count)
            minimum, maximum = min(minimum, real_count), max(maximum, real_count)
            if (item_index + 1) % 10000 == 0:
                print(f"{task}: {item_index + 1:,}/{expected_items:,}", flush=True)
    result = dict(
        num_test_items=expected_items, num_nodes=n, num_classes=classes,
        auxiliary_nodes=auxiliary, num_roots=root_count,
        input=dict(path=f"inputs/{task}.npz", sha256=input_hash),
        outputs={
            "subgraph": dict(path=subgraph_path.name, sha256=sha256(subgraph_path)),
            "summary": dict(path=summary_path.name, sha256=sha256(summary_path)),
        },
        min_real_nodes=minimum, max_real_nodes=maximum,
        mean_real_nodes=total_real / expected_items, total_real_node_rows=total_real,
        items_with_duplicate_ids=duplicate_items,
    )
    print(f"{task}: {expected_items:,} items exported; auxiliary nodes/item={auxiliary}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=10001, help="NumPy sampling seed, reset for each task")
    parser.add_argument("--hop", type=int, default=2)
    parser.add_argument("--max-nodes-per-hop", type=int, default=100)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or args.hop < 1 or args.max_nodes_per_hop < 1:
        parser.error("seed must be in [0, 2**32); hop and max-nodes-per-hop must be positive")
    missing = [task for task in TASKS if not (HERE / "inputs" / f"{task}.npz").is_file()]
    if missing:
        parser.error("Missing local inputs for " + ", ".join(missing) + "; run prepare_inputs.py first")
    manifest = dict(
        schema=1, generated_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
        sampling=dict(seed=args.seed, hop=args.hop, max_nodes_per_hop=args.max_nodes_per_hop,
                      replace=True, visited_before_truncation=True, rng="numpy.random.RandomState"),
        summary_columns={"node": ["root_0", "total_nodes"], "pair": ["root_0", "root_1", "total_nodes"]},
        item_order="input test_roots order; node target first, pair source/head then target/tail",
        vertex_ids="zero-based original graph IDs; auxiliary nodes excluded; repeated sampled IDs retained",
        total_nodes="number of exported vertex rows + one NOI + num_classes ClassNodes",
        runtime_dependencies="local inputs/*.npz, NumPy, SciPy; no other repository directories",
        versions=dict(numpy=np.__version__, scipy=scipy.__version__),
        code=dict(path=Path(__file__).name, sha256=sha256(Path(__file__))),
        tasks={},
    )
    provenance = HERE / "inputs" / "provenance.json"
    if provenance.is_file():
        manifest["input_provenance"] = dict(path="inputs/provenance.json", sha256=sha256(provenance))
    # Stage the complete six-task run before replacing any existing result.
    with TemporaryDirectory(prefix=".sampling-", dir=HERE) as temporary:
        staging = Path(temporary)
        item_path = staging / "items.csv"
        with item_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=ITEM_FIELDS)
            writer.writeheader()
            for task in TASKS:
                manifest["tasks"][task] = export_task(task, staging, writer, args)
        manifest["items_csv"] = dict(path="items.csv", sha256=sha256(item_path))
        manifest["total_test_items"] = sum(row["num_test_items"] for row in manifest["tasks"].values())
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        for path in sorted(staging.iterdir()):
            if path.name != "manifest.json":
                os.replace(path, HERE / path.name)
        os.replace(staging / "manifest.json", HERE / "manifest.json")
    print(f"Complete: {manifest['total_test_items']:,} subgraphs, 12 TXT files in {HERE}", flush=True)


if __name__ == "__main__":
    main()
