"""Create local six-task topology/query snapshots from read-only source data.

Run with the OFA environment, for example:
    python -B prepare_inputs.py --source-root /path/to/GNN-Task_Relation

No repository modules or experiment artifacts are imported/read. All generated
files live in this script's inputs/ directory. Sampling is a separate step.
"""

import argparse
from datetime import datetime, timedelta, timezone
import gzip
import hashlib
import json
from pathlib import Path

import networkx
import numpy as np
import torch
import torch_geometric
from torch_geometric.utils import to_networkx


HERE = Path(__file__).resolve().parent
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr")
EXPECTED_NODES = {"cora": 2708, "pubmed": 19717, "arxiv": 169343, "wn18rr": 40943}
EXPECTED_ITEMS = dict(cora_node=2068, cora_link=1056, pubmed_node=19157,
                      pubmed_link=8866, arxiv=48603, wn18rr=3134)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def as_int64(value):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    array = np.asarray(value)
    require(array.dtype.kind in "iu", f"Expected integer data, got {array.dtype}")
    return np.asarray(array, dtype=np.int64)


def validate_splits(splits, size, name):
    """Every original item belongs to exactly one split, retaining its order."""
    require(tuple(splits) == ("train", "valid", "test"), f"{name}: invalid split names/order")
    joined = np.concatenate([as_int64(values).reshape(-1) for values in splits.values()])
    require(joined.size == size, f"{name}: splits do not cover all {size} items")
    require(np.array_equal(np.sort(joined), np.arange(size, dtype=np.int64)),
            f"{name}: overlapping, missing, or out-of-range split items")


class Sources:
    def __init__(self, root):
        self.root = root
        self.records = {}

    def path(self, relative, role):
        relative = str(relative)
        path = self.root / relative
        require(path.is_file(), f"Missing local source: {path}")
        if relative not in self.records:
            self.records[relative] = dict(path=relative, role=role,
                                          bytes=path.stat().st_size, sha256=sha256(path))
        return path

    def load(self, relative, role):
        return torch.load(self.path(relative, role), map_location="cpu", weights_only=False)


def snapshot(num_nodes, edge_index, roots, labels, source_item_ids, num_classes):
    result = dict(num_nodes=np.asarray(num_nodes, dtype=np.int64),
                  edge_index=as_int64(edge_index), test_roots=as_int64(roots),
                  test_labels=as_int64(labels).reshape(-1),
                  source_item_ids=as_int64(source_item_ids).reshape(-1),
                  num_classes=np.asarray(num_classes, dtype=np.int64))
    edges, queries = result["edge_index"], result["test_roots"]
    require(edges.ndim == 2 and edges.shape[0] == 2 and edges.shape[1] > 0,
            "Expected a nonempty [2,E] topology")
    require(queries.ndim == 2 and queries.shape[1] in (1, 2) and len(queries) > 0,
            "Expected nonempty [Q,1] or [Q,2] test roots")
    require(int(edges.min()) >= 0 and int(edges.max()) < num_nodes, "Topology ID out of range")
    require(int(queries.min()) >= 0 and int(queries.max()) < num_nodes, "Query ID out of range")
    require(len(result["test_labels"]) == len(queries) == len(result["source_item_ids"]),
            "Query, label, and source-item counts differ")
    require(int(result["test_labels"].min()) >= 0 and int(result["test_labels"].max()) < num_classes,
            "Query label out of range")
    return result


def fixed_link_split(edge_index, num_nodes, seed):
    """Local reproduction of the project's pair-wise 85/5/10 link protocol.

    The negative RNG, its batch sizes, acceptance order, and split slicing are
    intentional: changing any of these changes the actual test query pairs.
    """
    lo, hi = edge_index.min(0).values, edge_index.max(0).values
    keys, inverse = torch.unique(lo * num_nodes + hi, return_inverse=True)
    permutation = torch.randperm(len(keys), generator=torch.Generator().manual_seed(seed))
    train_end, valid_end = int(len(keys) * .85), int(len(keys) * .90)
    membership = torch.empty(len(keys), dtype=torch.long)
    membership[permutation[:train_end]] = 0
    membership[permutation[train_end:valid_end]] = 1
    membership[permutation[valid_end:]] = 2
    splits = {name: (membership[inverse] == i).nonzero().flatten()
              for i, name in enumerate(("train", "valid", "test"))}
    validate_splits(splits, edge_index.shape[1], "link positive edges")
    positive_key_sets = [set((lo[ids] * num_nodes + hi[ids]).tolist()) for ids in splits.values()]
    require(all(positive_key_sets[i].isdisjoint(positive_key_sets[j])
                for i in range(3) for j in range(i)), "Link pair leaked across positive splits")

    positive_keys = set(keys.tolist())
    forbidden = set(positive_keys)
    requested = edge_index.shape[1]
    require(num_nodes * (num_nodes - 1) // 2 - len(forbidden) >= requested,
            "Not enough distinct non-edges for balanced link queries")
    rng = np.random.default_rng(seed + 17)
    negatives = []
    while len(negatives) < requested:
        candidates = rng.integers(0, num_nodes, size=(max(1024, requested - len(negatives)), 2))
        for u, v in candidates:
            key = int(min(u, v) * num_nodes + max(u, v))
            if u == v or key in forbidden:
                continue
            forbidden.add(key)
            negatives.append((u, v))
            if len(negatives) == requested:
                break
    negatives = np.asarray(negatives, dtype=np.int64)
    neg_keys = np.minimum(negatives[:, 0], negatives[:, 1]) * num_nodes + np.maximum(
        negatives[:, 0], negatives[:, 1])
    require(np.all(negatives[:, 0] != negatives[:, 1]), "Self-link in negative queries")
    require(len(np.unique(neg_keys)) == requested, "Duplicate negative pairs across splits")
    require(positive_keys.isdisjoint(neg_keys.tolist()), "A negative query is a known positive")
    offset, negative_splits = 0, {}
    for name, ids in splits.items():
        negative_splits[name] = negatives[offset:offset + len(ids)]
        offset += len(ids)
    require(offset == requested, "Negative split coverage mismatch")
    return splits, negative_splits


def citation_tasks(sources, name, split_seed):
    title = {"cora": "Cora", "pubmed": "Pubmed"}[name]
    relative = f"data/single_graph/{title}/{name}.pt"
    raw = sources.load(relative, f"{title} original graph, node masks, and labels")
    n = int(raw.num_nodes)
    require(n == EXPECTED_NODES[name], f"Unexpected {title} node count: {n}")
    labels = as_int64(raw.y).reshape(-1)
    require(len(labels) == n, f"{title}: original label count mismatch")
    splits = {}
    for split_name, attribute in (("train", "train_masks"), ("valid", "val_masks"), ("test", "test_masks")):
        mask = torch.as_tensor(getattr(raw, attribute)[0])
        require(mask.dtype == torch.bool and tuple(mask.shape) == (n,),
                f"{title}: expected a boolean first {attribute} mask")
        splits[split_name] = mask.nonzero().flatten().numpy()
    validate_splits(splits, n, f"{title} node")
    # Preserve NetworkX's node/neighbor insertion order, as in source preprocessing.
    graph = to_networkx(raw, to_undirected=True)
    edges = torch.tensor(list(graph.edges()), dtype=torch.long).T.contiguous()
    require(graph.number_of_nodes() == n, f"{title}: node loss during undirected conversion")
    classes = 7 if name == "cora" else 3
    test_ids = splits["test"]
    node = snapshot(n, edges, test_ids[:, None], labels[test_ids], test_ids, classes)

    edge_splits, negative_splits = fixed_link_split(edges, n, split_seed)
    test_edge_ids = edge_splits["test"].numpy()
    positives = edges[:, edge_splits["test"]].T.numpy()
    negatives = negative_splits["test"]
    roots = np.concatenate((positives, negatives))
    link_labels = np.concatenate((np.ones(len(positives), dtype=np.int64),
                                  np.zeros(len(negatives), dtype=np.int64)))
    item_ids = np.concatenate((test_edge_ids, np.full(len(negatives), -1, dtype=np.int64)))
    train_edges = edges[:, edge_splits["train"]]
    link = snapshot(n, train_edges, roots, link_labels, item_ids, 2)
    details = dict(source_files=[relative], original_edge_records=int(edges.shape[1]),
                   undirected_conversion="to_networkx(raw, to_undirected=True); list(graph.edges())",
                   node_split_counts={k: len(v) for k, v in splits.items()},
                   link_positive_split_counts={k: len(v) for k, v in edge_splits.items()},
                   link_negative_split_counts={k: len(v) for k, v in negative_splits.items()},
                   link_negative_validation="all splits: no self-pairs, known positives, or repeated undirected pairs",
                   link_positive_validation="disjoint undirected pairs across train/valid/test",
                   node_item_order="first test mask nonzero indices in original node order",
                   link_item_order="all test positive records in original edge order, then fixed test negatives")
    return {name + "_node": node, name + "_link": link}, details


def arxiv_task(sources):
    directory = "cache_data/arxiv/raw/ogbn_arxiv"
    graph_relative = directory + "/processed/geometric_data_processed.pt"
    payload = sources.load(graph_relative, "Original OGB graph; read existing file without dataset constructor")
    require(isinstance(payload, tuple) and len(payload) >= 1, "Unexpected OGB processed container")
    graph = payload[0]
    n = int(graph.num_nodes)
    require(n == EXPECTED_NODES["arxiv"], f"Unexpected Arxiv node count: {n}")
    labels = as_int64(graph.y).reshape(-1)
    require(len(labels) == n, "Arxiv original label count mismatch")
    splits, source_files = {}, [graph_relative]
    for name in ("train", "valid", "test"):
        relative = directory + f"/split/time/{name}.csv.gz"
        source_files.append(relative)
        with gzip.open(sources.path(relative, f"Official OGB time {name} node IDs"), "rt", encoding="utf-8") as handle:
            splits[name] = np.asarray([int(line.strip()) for line in handle], dtype=np.int64)
    validate_splits(splits, n, "Arxiv node")
    ids = splits["test"]
    result = snapshot(n, graph.edge_index, ids[:, None], labels[ids], ids, 40)
    details = dict(source_files=source_files, split_counts={k: len(v) for k, v in splits.items()},
                   item_order="official split/time/test.csv.gz line order",
                   topology="original directed edge records, before sampler's undirected expansion")
    return result, details


def wn18rr_task(sources):
    directory = "data/KG/WN18RR"
    entities_relative = directory + "/entity2text.txt"
    with sources.path(entities_relative, "Original WN18RR entity-ID order").open(encoding="utf-8") as handle:
        entities = [line.strip().split("\t")[0] for line in handle]
    require(all(entities) and len(entities) == len(set(entities)), "Empty/duplicate WN18RR entity IDs")
    entity_to_id = {name: i for i, name in enumerate(entities)}
    relation_to_id, parts, relations, added_entities = {}, {}, {}, []
    source_files = [entities_relative]
    for split_name in ("train", "valid", "test"):
        relative = directory + f"/{split_name}.txt"
        source_files.append(relative)
        pairs, labels = [], []
        with sources.path(relative, f"Original WN18RR {split_name} triples").open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                tokens = line.split()
                require(len(tokens) == 3, f"{relative}:{line_number}: expected head relation tail")
                head, relation, tail = tokens
                for entity in (head, tail):
                    if entity not in entity_to_id:
                        entity_to_id[entity] = len(entities)
                        entities.append(entity)
                        added_entities.append(entity)
                if relation not in relation_to_id:
                    relation_to_id[relation] = len(relation_to_id)
                pairs.append((entity_to_id[head], entity_to_id[tail]))
                labels.append(relation_to_id[relation])
        parts[split_name] = np.asarray(pairs, dtype=np.int64)
        relations[split_name] = np.asarray(labels, dtype=np.int64)
    require(len(entities) == EXPECTED_NODES["wn18rr"], "Unexpected WN18RR entity count")
    require(len(relation_to_id) == 11, "Unexpected WN18RR relation count")
    require({name: len(pairs) for name, pairs in parts.items()} == dict(train=86835, valid=3034, test=3134),
            "WN18RR official triple counts differ")
    result = snapshot(len(entities), parts["train"].T, parts["test"], relations["test"],
                      np.arange(len(parts["test"]), dtype=np.int64), len(relation_to_id))
    details = dict(source_files=source_files, split_counts={k: len(v) for k, v in parts.items()},
                   item_order="test.txt line order; one relation-classification query per triple; no negative queries",
                   topology="train.txt triples only, before sampler's undirected expansion",
                   entity_mapping="entity2text order, then unseen head/tail entities in train/valid/test file order",
                   appended_entities=added_entities, relation_to_id=relation_to_id)
    return result, details, entities


def write_npz(path, arrays):
    temporary = path.with_suffix(".npz.tmp")
    try:
        with temporary.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        # Verify the actual serialized contract before publishing the snapshot.
        with np.load(temporary, allow_pickle=False) as saved:
            require(set(saved.files) == set(arrays), f"{path.name}: serialized field mismatch")
            for key, expected in arrays.items():
                require(saved[key].dtype == np.dtype("int64") and np.array_equal(saved[key], expected),
                        f"{path.name}: serialized array mismatch: {key}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_text(path, text):
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True,
                        help="Read-only root containing data/ and original cache_data/arxiv/raw/ data")
    parser.add_argument("--split-seed", type=int, default=1, help="Fixed link split seed (default: 1)")
    args = parser.parse_args()
    require(0 <= args.split_seed < 2**63, "split-seed must be in [0, 2**63)")
    source_root = args.source_root.expanduser().resolve()
    require(source_root.is_dir(), f"Source root does not exist: {source_root}")
    torch.set_num_threads(2)
    sources = Sources(source_root)
    tasks, datasets = {}, {}
    for name in ("cora", "pubmed"):
        prepared, details = citation_tasks(sources, name, args.split_seed)
        tasks.update(prepared)
        datasets[name] = details
        print(f"Prepared {name}: node={len(prepared[name + '_node']['test_roots']):,}, "
              f"link={len(prepared[name + '_link']['test_roots']):,} test items", flush=True)
    tasks["arxiv"], datasets["arxiv"] = arxiv_task(sources)
    print(f"Prepared arxiv: {len(tasks['arxiv']['test_roots']):,} test items", flush=True)
    tasks["wn18rr"], datasets["wn18rr"], entity_ids = wn18rr_task(sources)
    print(f"Prepared wn18rr: {len(tasks['wn18rr']['test_roots']):,} test items", flush=True)
    require(set(tasks) == set(TASKS), "Missing/extra task snapshots")
    counts = {task: len(tasks[task]["test_roots"]) for task in TASKS}
    require(counts == EXPECTED_ITEMS, f"Complete test query counts differ: {counts}")

    output = HERE / "inputs"
    output.mkdir(parents=True, exist_ok=True)
    task_records = {}
    for task in TASKS:
        arrays = tasks[task]
        path = output / f"{task}.npz"
        write_npz(path, arrays)
        labels, label_counts = np.unique(arrays["test_labels"], return_counts=True)
        task_records[task] = dict(path=str(path.relative_to(HERE)), sha256=sha256(path),
                                  bytes=path.stat().st_size, num_nodes=int(arrays["num_nodes"]),
                                  num_classes=int(arrays["num_classes"]),
                                  topology_edge_records=int(arrays["edge_index"].shape[1]),
                                  num_test_items=len(arrays["test_roots"]),
                                  roots_per_item=int(arrays["test_roots"].shape[1]),
                                  first_test_roots=arrays["test_roots"][0].tolist(),
                                  label_counts={str(k): int(v) for k, v in zip(labels, label_counts)},
                                  shapes={k: list(v.shape) for k, v in arrays.items()})
        print(f"Saved {path.name}: {len(arrays['test_roots']):,} items", flush=True)
    entity_path = output / "wn18rr_entity_ids.txt"
    write_text(entity_path, "\n".join(entity_ids) + "\n")
    provenance = dict(
        schema_version=1,
        generated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        source_root=str(source_root), split_seed=args.split_seed,
        generator=dict(path=Path(__file__).name, sha256=sha256(Path(__file__))),
        versions=dict(numpy=np.__version__, torch=torch.__version__,
                      torch_geometric=torch_geometric.__version__, networkx=networkx.__version__),
        sources=list(sources.records.values()), datasets=datasets, tasks=task_records,
        counts=counts, total_test_items=sum(counts.values()),
        wn18rr_entity_ids=dict(path=str(entity_path.relative_to(HERE)), sha256=sha256(entity_path),
                               rows=len(entity_ids)),
        npz_contract={
            "dtype": "int64 for every field; allow_pickle=False",
            "num_nodes": "scalar: all original vertices, including isolated ones",
            "edge_index": "[2,E]: actual sampling topology before undirected expansion; no auxiliary vertices",
            "test_roots": "[Q,1] for node tasks, [Q,2] for link/KG; original node IDs in item order",
            "test_labels": "[Q]: class IDs; link positives=1 followed by negatives=0",
            "source_item_ids": "[Q]: node ID; link positive original edge index / negative -1; WN test line index",
            "num_classes": "scalar: number of class nodes; total auxiliary nodes = num_classes + 1",
        },
        checks=dict(complete_test_counts="passed", original_node_split_partition="passed",
                    link_positive_pair_disjointness="passed", link_negative_legality_and_global_uniqueness="passed",
                    query_and_topology_id_bounds="passed", serialized_npz_roundtrip="passed"),
    )
    write_text(output / "provenance.json", json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    print(f"Complete: {sum(counts.values()):,} test items across {len(TASKS)} tasks; {output}", flush=True)


if __name__ == "__main__":
    main()
