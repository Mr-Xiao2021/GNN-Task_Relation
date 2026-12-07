"""Full query populations and the two-hop OFA sampler used for offline ranking."""
import json
from pathlib import Path

import numpy as np

from run.mix_precision_exp.lab2.TestSubgraph.sample_subgraphs import undirected_adjacency


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
INPUTS = HERE.parents[1] / "lab2/TestSubgraph/inputs"
NORMALIZATIONS = HERE.parent / "topotask_quant/debug_param/results"
TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr")
MAX_NODES_PER_HOP = 100


def _all_kg_queries(train_edges, num_nodes):
    """Use the KG loader's original entity numbering and triple record order."""
    directory = ROOT / "data/KG/WN18RR"
    with (directory / "entity2text.txt").open() as stream:
        mapping = {line.split("\t", 1)[0]: i for i, line in enumerate(stream)}
    parts = []
    for split in ("train", "valid", "test"):
        pairs = []
        with (directory / f"{split}.txt").open() as stream:
            for line in stream:
                head, _, tail = line.split()
                pair = (mapping.setdefault(head, len(mapping)), mapping.setdefault(tail, len(mapping)))
                pairs.append(pair)
        parts.append(np.asarray(pairs, dtype=np.int64))
    if len(mapping) != num_nodes or not np.array_equal(parts[0], train_edges.T):
        raise ValueError("WN18RR train triples or entity IDs differ from the original snapshot")
    return np.concatenate(parts)


def _pair_keys(pairs, num_nodes):
    a, b = pairs.T
    return np.minimum(a, b) * num_nodes + np.maximum(a, b)


class Population:
    def __init__(self, queries, adjacency, degree, local_scale, remove_target):
        self.queries = queries
        self.adjacency = adjacency
        self.degree = degree
        self.global_scale = max(1, int(degree.max()))
        self.local_scale = local_scale
        self.remove_target = remove_target
        self._active = np.zeros(len(degree), dtype=bool)

    def sample_nodes(self, index, rng):
        """Return (unique original IDs, steps) sorted by ID for one query.

        Match OFA's discovery-before-truncation and replacement sampling.
        Parallel sampled rows carry one global ID. All task adapters propagate
        in both directions. The hop where an ID is retained is its shortest
        distance to either seed in the sampled graph (step starts at one).
        Removing a target edge connects/disconnects only the two seeds.
        """
        roots = np.unique(self.queries[index])
        visited = roots
        frontier = roots
        layers = [roots]
        for _ in range(2):
            if len(frontier) == 1:
                start = self.adjacency.indptr[frontier[0]]
                stop = self.adjacency.indptr[frontier[0] + 1]
                neighbors = self.adjacency.indices[start:stop]
            else:
                neighbors = self.adjacency[frontier, :].indices
            candidates = np.setdiff1d(neighbors, visited)
            if not len(candidates):
                break
            visited = np.union1d(visited, candidates)
            if len(candidates) > MAX_NODES_PER_HOP:
                frontier = np.unique(rng.choice(candidates, MAX_NODES_PER_HOP, replace=True))
            else:
                frontier = candidates
            layers.append(frontier)
        ids = np.concatenate(layers)
        steps = np.repeat(np.arange(1, len(layers) + 1), [len(layer) for layer in layers])
        order = np.argsort(ids)
        return ids[order], steps[order]

    def local_degrees(self, index, ids):
        """Distinct incident neighbors in the induced ordinary graph, excluding self."""
        rows = self.adjacency[ids, :]
        self._active[ids] = True
        try:
            prefix = np.empty(len(rows.indices) + 1, dtype=np.int64)
            prefix[0] = 0
            np.cumsum(self._active[rows.indices], out=prefix[1:])
        finally:
            self._active[ids] = False
        degrees = np.diff(prefix[rows.indptr])
        if self.remove_target[index]:
            # ids are unique and sorted. Both endpoints are always present.
            degrees[np.searchsorted(ids, self.queries[index])] -= 1
        return degrees


def load_population(task_name):
    """Load all original nodes, positive edge records or KG triples as roots.

    The sampling topology for link/KG tasks consists only of training edges.
    On a training query the local induced graph masks its target edge. For KG
    another record on the same undirected pair keeps that neighbor present.
    """
    if task_name not in TASKS:
        raise ValueError(f"Unknown task {task_name}")
    with np.load(INPUTS / f"{task_name}.npz", allow_pickle=False) as data:
        n = int(data["num_nodes"])
        edges = data["edge_index"].astype(np.int64, copy=False)
    degree = np.bincount(edges.reshape(-1), minlength=n)
    # The sampler's visited set already excludes self. Removing self-loops
    # here also keeps local distinct-neighbor counts accurate for WN18RR.
    neighbors = edges[:, edges[0] != edges[1]]
    adjacency = undirected_adjacency(neighbors, n)
    if task_name.endswith("_link"):
        with np.load(INPUTS / f"{task_name.replace('_link', '_node')}.npz", allow_pickle=False) as data:
            queries = data["edge_index"].T.astype(np.int64, copy=False)
        remove = np.isin(_pair_keys(queries, n), _pair_keys(edges.T, n))
    elif task_name == "wn18rr":
        queries = _all_kg_queries(edges, n)
        _, inverse, counts = np.unique(_pair_keys(edges.T, n), return_inverse=True,
                                       return_counts=True)
        remove = np.zeros(len(queries), dtype=bool)
        remove[:len(inverse)] = counts[inverse] == 1
    else:
        queries = np.arange(n, dtype=np.int64)[:, None]
        remove = np.zeros(n, dtype=bool)
    if queries.shape[1] == 2:
        remove &= queries[:, 0] != queries[:, 1]
    folder = "cora_node_fusion" if task_name == "cora_node" else "five_tasks_test_search_20261117/" + task_name
    norm = json.loads((NORMALIZATIONS / folder / "normalization.json").read_text())
    if norm["global_degree_scale"] != max(1, int(degree.max())):
        raise ValueError(f"{task_name}: topology degree differs from the calibrated reference")
    return Population(queries, adjacency, degree, norm["local_degree_scale"], remove)
