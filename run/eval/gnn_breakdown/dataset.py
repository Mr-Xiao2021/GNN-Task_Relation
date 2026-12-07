"""六任务的本地数据、随机 FP32 特征和动态 prompt 子图；不读取模型或联网。"""
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_array
from torch.utils.data import Dataset
from torch_geometric.data import Data
from torch_geometric.utils import to_networkx, to_undirected


CLASSES = {
    "cora_node": 7, "cora_link": 2, "pubmed_node": 3,
    "pubmed_link": 2, "arxiv": 40, "wn18rr": 11,
}


def _fixed_link_split(edge_index, num_nodes, seed):
    # 同一无向对整体划分；负边排除全图正边、自环和所有已采样负边。
    lo, hi = edge_index.min(0).values, edge_index.max(0).values
    pairs, inverse = torch.unique(lo * num_nodes + hi, return_inverse=True)
    permutation = torch.randperm(len(pairs), generator=torch.Generator().manual_seed(seed))
    train_end, valid_end = int(len(pairs) * 0.85), int(len(pairs) * 0.90)
    membership = torch.empty(len(pairs), dtype=torch.long)
    membership[permutation[:train_end]] = 0
    membership[permutation[train_end:valid_end]] = 1
    membership[permutation[valid_end:]] = 2
    splits = {
        name: (membership[inverse] == i).nonzero().flatten()
        for i, name in enumerate(("train", "valid", "test"))
    }
    forbidden, requested = set(pairs.tolist()), edge_index.shape[1]
    if num_nodes * (num_nodes - 1) // 2 - len(forbidden) < requested:
        raise ValueError("可用无向负边不足，无法构造等量负样本")
    rng, negatives = np.random.default_rng(seed + 17), []
    while len(negatives) < requested:
        for u, v in rng.integers(0, num_nodes, size=(max(1024, requested - len(negatives)), 2)):
            key = int(min(u, v) * num_nodes + max(u, v))
            if u == v or key in forbidden:
                continue
            forbidden.add(key)
            negatives.append((u, v))
            if len(negatives) == requested:
                break
    negatives = np.asarray(negatives, dtype=np.int64)
    offset, negative_splits = 0, {}
    for name, indices in splits.items():
        negative_splits[name] = negatives[offset:offset + len(indices)]
        offset += len(indices)
    return splits, negative_splits


def _load_papers(task_name, args):
    name = "Cora" if task_name.startswith("cora_") else "Pubmed"
    graph = torch.load(
        Path(args.data_root) / "data/single_graph" / name / f"{name.lower()}.pt",
        map_location="cpu", weights_only=False,
    )
    # 与原始预处理相同：NetworkX 无向图只存一次节点对，保持其边顺序。
    edges = torch.tensor(list(to_networkx(graph, to_undirected=True).edges()), dtype=torch.long).T
    num_nodes = int(graph.num_nodes)
    if task_name.endswith("_link"):
        splits, negatives = _fixed_link_split(edges, num_nodes, args.seed)
        positive = edges[:, splits["test"]].T.numpy()
        targets = np.concatenate([positive, negatives["test"]], axis=0)
        labels = np.concatenate([
            np.ones(len(positive), dtype=np.int64), np.zeros(len(positive), dtype=np.int64)
        ])
        edges = edges[:, splits["train"]]
    else:
        indices = graph.test_masks[0].nonzero().flatten()
        targets = indices.numpy().reshape(-1, 1)
        labels = graph.y[indices].reshape(-1).long().numpy()
    return dict(num_nodes=num_nodes, edge_index=edges.contiguous(),
                targets=targets, labels=labels, edge_labels=None)


def _load_arxiv(args):
    candidates = [
        Path(args.data_root) / "cache_data/arxiv/raw/ogbn_arxiv",
        Path(args.data_root) / "cache_data/arxiv/ST/ogbn_arxiv",
    ]
    cache_root = next((path for path in candidates
                       if (path / "processed/geometric_data_processed.pt").is_file()
                       and (path / "split/time/test.csv.gz").is_file()), None)
    if cache_root is None:
        raise FileNotFoundError("缺少 Arxiv 本地 OGB 图缓存或官方 test.csv.gz")
    graph, _ = torch.load(cache_root / "processed/geometric_data_processed.pt",
                         map_location="cpu", weights_only=False)
    indices = np.loadtxt(cache_root / "split/time/test.csv.gz", dtype=np.int64, ndmin=1)
    return dict(
        num_nodes=int(graph.num_nodes), edge_index=graph.edge_index.long().contiguous(),
        targets=indices.reshape(-1, 1),
        labels=graph.y[torch.from_numpy(indices)].reshape(-1).long().numpy(),
        edge_labels=None,
    )


def _load_wn18rr(args):
    data_dir = Path(args.data_root) / "data/KG/WN18RR"
    with (data_dir / "entity2text.txt").open(encoding="utf-8") as stream:
        entities = [line.strip().split("\t")[0] for line in stream]
    entity_to_id = {entity: index for index, entity in enumerate(entities)}
    relation_to_id, splits = {}, {}
    for name in ("train", "valid", "test"):
        edges, labels = [], []
        with (data_dir / f"{name}.txt").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                head, relation, tail = line.split()
                for entity in (head, tail):
                    if entity not in entity_to_id:
                        entity_to_id[entity] = len(entity_to_id)
                if relation not in relation_to_id:
                    relation_to_id[relation] = len(relation_to_id)
                edges.append((entity_to_id[head], entity_to_id[tail]))
                labels.append(relation_to_id[relation])
        splits[name] = (np.asarray(edges, dtype=np.int64).reshape(-1, 2),
                        np.asarray(labels, dtype=np.int64))
    if len(relation_to_id) != 11:
        raise ValueError(f"WN18RR 关系数应为 11，实际为 {len(relation_to_id)}")
    train_edges, train_labels = splits["train"]
    test_edges, test_labels = splits["test"]
    return dict(num_nodes=len(entity_to_id), edge_index=torch.from_numpy(train_edges.T.copy()),
                targets=test_edges, labels=test_labels, edge_labels=torch.from_numpy(train_labels))


def _random_features(count, width, rng):
    values = rng.standard_normal((count, width), dtype=np.float32)
    values /= np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)
    return values


def _sample_neighbors(adj, roots, hop, limit):
    visited, fringe, nodes = np.array(roots), np.array(roots), np.array([])
    for _ in range(hop):
        fringe = np.setdiff1d(adj[fringe].nonzero()[1], visited)
        # 保留源采样语义：全部候选先标记已访问，再有放回截断；下一跳只展开抽中者。
        visited = np.union1d(visited, fringe)
        if len(fringe) > limit:
            fringe = np.random.choice(fringe, limit)
        if len(fringe) == 0:
            break
        nodes = np.concatenate([nodes, fringe])
    return nodes.astype(np.int64)


class PromptDataset(Dataset):
    def __init__(self, task_name, graph, args):
        self.task_name = task_name
        self.num_classes = CLASSES[task_name]
        self.num_nodes = graph["num_nodes"]
        self.edge_index, self.edge_labels = graph["edge_index"], graph["edge_labels"]
        self.targets, self.labels = graph["targets"], graph["labels"]
        self.hop, self.limit = args.hop, args.max_nodes_per_hop
        edges = to_undirected(self.edge_index)
        self.adj = csr_array((np.ones(edges.shape[1], dtype=np.float32),
                              (edges[0].numpy(), edges[1].numpy())),
                             shape=(self.num_nodes, self.num_nodes))
        self.is_kg = self.edge_labels is not None
        rng = np.random.default_rng(args.seed)
        self.node_features = _random_features(self.num_nodes, args.input_dim, rng)
        self.edge_features = _random_features(22 if self.is_kg else 1, args.input_dim, rng)
        self.noi_features = _random_features(1, args.input_dim, rng)
        self.class_features = _random_features(self.num_classes, args.input_dim, rng)
        self.prompt_features = _random_features(3 if self.is_kg else 1, args.input_dim, rng)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, index):
        roots = self.targets[index]
        neighbors = np.r_[roots, _sample_neighbors(self.adj, roots, self.hop, self.limit)]
        if self.is_kg:
            node_mask = torch.zeros(self.num_nodes, dtype=torch.bool)
            node_mask[neighbors] = True
            edge_mask = node_mask[self.edge_index[0]] & node_mask[self.edge_index[1]]
            mapping = torch.zeros(self.num_nodes, dtype=torch.long)
            mapping[neighbors] = torch.arange(len(neighbors))
            edges = mapping[self.edge_index[:, edge_mask]]
            relations = self.edge_labels[edge_mask]
            edges = torch.cat([edges, edges[[1, 0]]], dim=1)
            edge_features = self.edge_features[torch.cat([relations, relations + 11]).numpy()]
        else:
            subgraph = self.adj[neighbors, :][:, neighbors].tocoo()
            edges = torch.from_numpy(np.stack([subgraph.row, subgraph.col]).astype(np.int64))
            edge_features = self.edge_features.repeat(edges.shape[1], axis=0)
        feature_count, classes = len(neighbors), self.num_classes
        targets = torch.arange(len(roots))
        noi_targets = torch.full_like(targets, feature_count)
        class_nodes = torch.arange(feature_count + 1, feature_count + 1 + classes)
        noi_classes = torch.full_like(class_nodes, feature_count)
        prompt_edges = [torch.stack([targets, noi_targets]), torch.stack([noi_targets, targets]),
                        torch.stack([noi_classes, class_nodes]), torch.stack([class_nodes, noi_classes])]
        endpoint_features = (self.prompt_features[[1, 2]] if self.is_kg
                             else self.prompt_features.repeat(len(roots), axis=0))
        class_edge_features = self.prompt_features[:1].repeat(classes, axis=0)
        edge_types = torch.cat([torch.zeros(edges.shape[1], dtype=torch.long)] + [
            torch.full((edge.shape[1],), kind, dtype=torch.long)
            for edge, kind in zip(prompt_edges, (1, 3, 2, 4))
        ])
        node_features = np.concatenate([
            self.node_features[neighbors], self.noi_features, self.class_features
        ], axis=0)
        features = np.concatenate([edge_features, endpoint_features, endpoint_features,
                                   class_edge_features, class_edge_features], axis=0)
        class_mask = torch.zeros(len(node_features), dtype=torch.bool)
        class_mask[-classes:] = True
        return Data(
            x=torch.from_numpy(node_features), edge_index=torch.cat([edges] + prompt_edges, dim=1),
            edge_attr=torch.from_numpy(features), edge_type=edge_types,
            true_nodes_mask=class_mask, y=torch.tensor([[int(self.labels[index])]], dtype=torch.long),
        )


def load_dataset(task_name, args):
    if task_name not in CLASSES:
        raise ValueError(f"不支持的任务：{task_name}")
    if args.input_dim < 1 or args.hop < 0 or args.max_nodes_per_hop < 1:
        raise ValueError("input_dim/max_nodes_per_hop 必须为正，hop 不得为负")
    if task_name == "arxiv":
        graph = _load_arxiv(args)
    elif task_name == "wn18rr":
        graph = _load_wn18rr(args)
    else:
        graph = _load_papers(task_name, args)
    return PromptDataset(task_name, graph, args)
