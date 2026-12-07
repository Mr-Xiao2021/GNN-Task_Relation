"""Count Cora node reuse across complete sampled train/test prompt graphs.

Reuses TaskData -> cora_node_train.build_data -> SubgraphHierDataset unchanged.
Defaults: five independent seeds, full train/test passes, plus a full-graph
target sweep to investigate HEAT's 31 visits. No model forward or training.
Every saved NPZ contains original node IDs for every sampled item, including
within-item duplicate IDs. Auxiliary nodes are excluded from visit statistics.

Run from any directory using the OFA Python environment:
    python -B run/mix_precision_exp/lab2/cora_node_revisit.py
"""
import argparse
import copy
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/lab2-revisit-triton")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np
import torch
from torch.utils.data import DataLoader
from gp.utils.utils import set_random_seed
from run.qat.tasks import TaskData


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_hash(value):
    value = torch.as_tensor(value).detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode())
    digest.update(str(tuple(value.shape)).encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def identity_collate(items):
    return items


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def original_ids(graph, nodes):
    mask = torch.as_tensor(graph.feat_node_mask).bool().numpy()
    target = torch.as_tensor(graph.target_node_mask).bool().numpy()
    aux = (torch.as_tensor(graph.noi_node_mask).bool() |
           torch.as_tensor(graph.true_nodes_mask).bool()).numpy()
    assert np.array_equal(~mask, aux) and not np.any(target & ~mask)
    ids = np.asarray(graph.x)[mask, 0].astype(np.int64)
    targets = np.asarray(graph.x)[target, 0].astype(np.int64)
    assert len(targets) == 1 and ids[0] == targets[0]
    assert np.all((ids >= 0) & (ids < nodes))
    assert len(ids) <= 201 and aux.sum() == 8
    return ids, int(targets[0])


def sample_split(dataset, split, seed, batch_size, nodes, membership, outdir,
                 reference=None):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=split == "train",
                        drop_last=False, num_workers=0, collate_fn=identity_collate)
    set_random_seed(seed)
    rows_per_node = np.zeros(nodes, dtype=np.int64)
    subgraphs_per_node = np.zeros(nodes, dtype=np.int64)
    targets_per_node = np.zeros(nodes, dtype=np.int64)
    offsets, flat_ids, targets, batch_indices = [0], [], [], []
    per_item = []
    for batch_index, graphs in enumerate(loader):
        for graph in graphs:
            ids, target = original_ids(graph, nodes)
            unique = np.unique(ids)
            np.add.at(rows_per_node, ids, 1)
            subgraphs_per_node[unique] += 1
            targets_per_node[target] += 1
            item = len(targets)
            if reference is not None:
                ref_ids, ref_target = original_ids(reference[item], nodes)
                assert target == ref_target and np.array_equal(ids, ref_ids), item
            targets.append(target)
            flat_ids.append(ids)
            offsets.append(offsets[-1] + len(ids))
            batch_indices.append(batch_index)
            per_item.append(dict(split=split, seed=seed, item_index=item,
                                 batch_index=batch_index, target_node_id=target,
                                 real_node_rows=len(ids), unique_original_nodes=len(unique),
                                 within_item_duplicate_rows=len(ids) - len(unique)))
    assert len(targets) == len(dataset)
    assert np.array_equal(np.sort(targets), np.sort(np.asarray(dataset.data_idx)))
    assert targets_per_node.max() == 1
    assert rows_per_node.sum() == offsets[-1]
    assert subgraphs_per_node.sum() == sum(row["unique_original_nodes"] for row in per_item)
    assert np.all(rows_per_node >= subgraphs_per_node)
    visited = subgraphs_per_node > 0
    visited_count = int(visited.sum())
    row_total, presence_total = int(rows_per_node.sum()), int(subgraphs_per_node.sum())
    summary = dict(
        split=split, seed=seed, target_items=len(targets), global_nodes=nodes,
        batch_size=batch_size, shuffled=split == "train", visited_nodes=visited_count,
        node_coverage_percent=100 * visited_count / nodes,
        row_visits_total=row_total, subgraph_visits_total=presence_total,
        within_item_duplicate_rows=row_total - presence_total,
        mean_rows_per_subgraph=row_total / len(targets),
        mean_unique_nodes_per_subgraph=presence_total / len(targets),
        mean_row_visits_all_nodes=row_total / nodes,
        mean_subgraph_visits_all_nodes=presence_total / nodes,
        mean_row_visits_visited_nodes=row_total / visited_count,
        mean_subgraph_visits_visited_nodes=presence_total / visited_count,
        repeat_row_visits_after_first=row_total - visited_count,
        repeat_subgraph_visits_after_first=presence_total - visited_count,
        mean_repeat_subgraph_visits_all_nodes=(presence_total - visited_count) / nodes,
        mean_repeat_subgraph_visits_visited_nodes=(presence_total - visited_count) / visited_count,
        median_subgraph_visits_all_nodes=float(np.median(subgraphs_per_node)),
        p90_subgraph_visits_all_nodes=float(np.percentile(subgraphs_per_node, 90)),
        max_subgraph_visits=int(subgraphs_per_node.max()),
        matches_saved_test_nodes=reference is not None,
    )
    frequencies = [dict(split=split, seed=seed, node_id=node, node_label_split=membership[node],
                        row_visits=int(rows_per_node[node]), subgraph_visits=int(subgraphs_per_node[node]),
                        target_visits=int(targets_per_node[node]),
                        neighbor_row_visits=int(rows_per_node[node] - targets_per_node[node]),
                        neighbor_subgraph_visits=int(subgraphs_per_node[node] - targets_per_node[node]),
                        repeat_subgraph_visits_after_first=max(int(subgraphs_per_node[node]) - 1, 0))
                   for node in range(nodes)]
    path = outdir / f"{split}_seed_{seed}.npz"
    np.savez_compressed(path, node_ids=np.concatenate(flat_ids), offsets=np.asarray(offsets),
                        target_ids=np.asarray(targets), batch_indices=np.asarray(batch_indices),
                        row_visits=rows_per_node, subgraph_visits=subgraphs_per_node)
    print(json.dumps(summary), flush=True)
    return summary, frequencies, per_item, dict(path=path.name, sha256=file_hash(path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10001, 10006)))
    parser.add_argument("--output", type=Path, default=HERE / "cora_node_revisit")
    args = parser.parse_args()
    assert len(args.seeds) == len(set(args.seeds))
    outdir = args.output.resolve()
    outdir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    os.chdir(ROOT)
    manifest_path = ROOT / "run/mix_precision_exp/lab1/select_quant/runs/cora_node_rank_20261113/manifest.json"
    manifest = json.loads(manifest_path.read_text())
    source = manifest["inputs"]
    vertices_path = Path(source["vertices"]["path"])
    assert file_hash(vertices_path) == source["vertices"]["sha256"]
    saved = torch.load(vertices_path, map_location="cpu", weights_only=False)
    params = SimpleNamespace(**saved["params"])
    assert params.hop == 2 and params.max_nodes_per_hop == 100 and params.train_sample_size <= 0
    test_batch_size = source["architecture_sampling"]["eval_batch_size"]
    task = TaskData("cora_node", ROOT, params.seed)
    nodes = int(task.graph.num_nodes)
    assert nodes == 2708
    assert tensor_hash(task.graph.edge_index) == source["graph_edges_sha256"]
    membership = np.full(nodes, "", dtype=object)
    for split, ids in task.split.items():
        assert torch.equal(torch.as_tensor(ids), torch.as_tensor(saved["split"][split]))
        assert tensor_hash(ids) == source["splits"][split]
        assert np.all(membership[np.asarray(ids)] == "")
        membership[np.asarray(ids)] = split
    assert np.all(membership != "")
    offset, groups = 0, []
    for texts in task.texts:
        groups.append(np.arange(offset, offset + len(texts), dtype=np.int64).reshape(-1, 1))
        offset += len(texts)
    assert len(groups[0]) == nodes
    datasets = task.build(params, task.prepare(groups))
    all_nodes = copy.copy(datasets["test"])
    all_nodes.data_idx = torch.arange(nodes)
    selected = {"train": datasets["train"], "test": datasets["test"], "all_nodes": all_nodes}
    reference_path = manifest_path.parent / "sampling.pt"
    assert file_hash(reference_path) == manifest["sampling_sha256"]
    reference = torch.load(reference_path, map_location="cpu", weights_only=False)
    assert reference["seeds"] == [10001]
    sources = dict(manifest=dict(path=str(manifest_path.relative_to(ROOT)), sha256=file_hash(manifest_path)),
                   vertices=source["vertices"], saved_test=dict(path=str(reference_path.relative_to(ROOT)),
                                                               sha256=manifest["sampling_sha256"]))
    np.savez_compressed(outdir / "original_graph_and_splits.npz",
                        edge_index=task.graph.edge_index.numpy(),
                        **{f"{name}_target_ids": np.asarray(ids) for name, ids in task.split.items()})
    summaries, frequencies, items, sampled_files = [], [], [], []
    for seed in args.seeds:
        for split, dataset in selected.items():
            result = sample_split(
                dataset, split, seed, params.batch_size if split == "train" else test_batch_size,
                nodes, membership, outdir,
                reference=reference["graphs"][0] if split == "test" and seed == 10001 else None,
            )
            summary, counts, item_rows, file_record = result
            summaries.append(summary)
            frequencies.extend(counts)
            items.extend(item_rows)
            sampled_files.append(file_record)
    write_csv(outdir / "summary.csv", summaries)
    write_csv(outdir / "node_visits.csv", frequencies)
    write_csv(outdir / "sampled_items.csv", items)
    aggregates = []
    for split in selected:
        subset = [r for r in summaries if r["split"] == split]
        row = dict(split=split, independent_passes=len(subset), target_items_per_pass=subset[0]["target_items"])
        for key in ("visited_nodes", "row_visits_total", "subgraph_visits_total", "mean_rows_per_subgraph",
                    "mean_row_visits_all_nodes", "mean_subgraph_visits_all_nodes",
                    "mean_subgraph_visits_visited_nodes", "mean_repeat_subgraph_visits_visited_nodes"):
            values = np.array([r[key] for r in subset])
            row.update({key + "_mean": float(values.mean()), key + "_std": float(values.std(ddof=0)),
                        key + "_min": float(values.min()), key + "_max": float(values.max())})
        aggregates.append(row)
    write_csv(outdir / "summary_across_seeds.csv", aggregates)
    (outdir / "manifest.json").write_text(json.dumps(dict(
        task="cora_node", global_nodes=nodes, seeds=args.seeds, hop=params.hop,
        max_nodes_per_hop=params.max_nodes_per_hop,
        training_pass="shuffle=True, one visit per training target, no optimizer/model execution",
        test_pass="shuffle=False, one visit per test target",
        all_nodes_pass="diagnostic: each of 2708 original nodes serves as target once, including validation nodes",
        train_batch_size=params.batch_size, test_batch_size=test_batch_size, workers=0,
        auxiliary_nodes="excluded", include_first_visit=True,
        subgraph_visits="one count per original ID per subgraph (within-item ID deduplication)",
        row_visits="one count per sampled node row; retain within-item duplicate IDs",
        denominator_all_nodes=nodes, denominator_visited_nodes="union of original IDs in this pass",
        sampling_replacement="original sampler unchanged: np.random.choice defaults to replacement=True",
        split_sizes={name: len(ids) for name, ids in task.split.items()}, sources=sources,
        sampled_files=sampled_files,
        source_hashes={str(path.relative_to(ROOT)): file_hash(path) for path in (
            Path(__file__).resolve(), ROOT / "run/qat/tasks.py", ROOT / "run/cora_node_train.py",
            ROOT / "ofa_datasets.py", ROOT / "gp/utils/graph.py")},
        torch_version=torch.__version__, numpy_version=np.__version__,
    ), indent=2) + "\n")
    print("Completed:", outdir, flush=True)


if __name__ == "__main__":
    main()
