"""Task-specific data only; reuse the six existing prompt-graph builders."""
import copy
import importlib
from pathlib import Path

import numpy as np
import torch

from data.KG.gen_data import KGOFADataset
from data.single_graph.gen_data import SingleGraphOFADataset


# 每个任务映射到本地数据名、下游类别数和 checkpoint 选择指标；Link 的类别数为 2。
TASKS = {
    "cora_node": ("Cora", 7, "accuracy"),
    "cora_link": ("Cora", 2, "auc"),
    "pubmed_node": ("Pubmed", 3, "accuracy"),
    "pubmed_link": ("Pubmed", 2, "auc"),
    "arxiv": ("arxiv", 40, "accuracy"),
    "wn18rr": ("WN18RR", 11, "accuracy"),
}
# 编码列表的顺序必须与 gen_data() 返回的 texts 一致；KG 的 NOI/类别文本位置与节点数据不同。
FIELDS = (
    "node_text_feat",
    "edge_text_feat",
    "noi_node_text_feat",
    "class_node_text_feat",
    "prompt_edge_text_feat",
)
KG_FIELDS = (FIELDS[0], FIELDS[1], FIELDS[3], FIELDS[4], FIELDS[2])


# 将同一无向节点对的正反向记录一起划分，防止反向边跨 train/val/test 泄漏。
# 固定负边排除全部已知正边、自环和重复节点对；每个划分按正边记录数配置等量负边。
def fixed_link_split(edge_index, num_nodes, seed):
    """Split undirected pairs together; retain all original directed records.

    Negatives exclude every known positive (including its reverse), self-links,
    and negatives from the other splits. No dense N-by-N allocation.
    """
    # 第1步：将每条有向边映射到无向节点对。
    # 例：(3→7)和(7→3)都映射为 min(3,7)*N+max(3,7)，得到相同的 pair_key。
    lo, hi = edge_index.min(0).values, edge_index.max(0).values
    pair_keys, inverse = torch.unique(lo * num_nodes + hi, return_inverse=True)
    # pair_keys: 去重后的无向对编码；inverse: 每条原始边对应的 pair_keys 下标。

    # 第2步：在无向节点对层面做 85%/5%/10% 随机划分。
    generator = torch.Generator().manual_seed(seed)
    permutation = torch.randperm(len(pair_keys), generator=generator)
    train_end, valid_end = int(len(permutation) * 0.85), int(len(permutation) * 0.90)
    # membership[i] ∈ {0(train), 1(valid), 2(test)}，表示第 i 个无向对的归属。
    membership = torch.empty(len(pair_keys), dtype=torch.long)
    membership[permutation[:train_end]] = 0
    membership[permutation[train_end:valid_end]] = 1
    membership[permutation[valid_end:]] = 2

    # 第3步：将无向对的划分映射回原始有向边索引。
    split = {
        name: (membership[inverse] == i).nonzero().flatten()
        for i, name in enumerate(("train", "valid", "test"))
    }
    # 保证 A→B 和 B→A 两个方向的有向边落在同一个 split 中，不会跨 set 泄漏。

    # 第4步：构建负边候选池。forbidden 初始包含所有已知正边对的 key，
    # 确保负边不会与正边重叠；之后逐步加入已采样的负边 key，避免重复。
    forbidden = set(pair_keys.tolist())
    requested = edge_index.shape[1]  # 需要采样与原始有向边等量的负边。
    if num_nodes * (num_nodes - 1) // 2 - len(forbidden) < requested:
        raise ValueError("Not enough distinct undirected non-edges for balanced splits")
    rng = np.random.default_rng(seed + 17)
    negatives = []
    while len(negatives) < requested:
        # 每次批量随机生成一批节点对，逐批过滤直到凑够 requested 条。
        for u, v in rng.integers(
            0, num_nodes, size=(max(1024, requested - len(negatives)), 2)
        ):
            key = int(min(u, v) * num_nodes + max(u, v))
            if u == v or key in forbidden:  # 排除自环和已占用的节点对。
                continue
            forbidden.add(key)
            negatives.append((u, v))
            if len(negatives) == requested:
                break
    negatives = torch.tensor(negatives, dtype=torch.long)

    # 第5步：按 train/valid/test 的正边数量，等量切分负边。
    # 每个 split 中正边和负边数量相等，保证类别平衡。
    offset, negative_split = 0, {}
    for name, indices in split.items():
        negative_split[name] = negatives[offset : offset + len(indices)]
        offset += len(indices)
    return split, negative_split


# 六任务的数据适配层：统一读取原图、文本与划分，再交给已有 _train.py 构造 prompt 图。
class TaskData:
    # 正常构造文本数据集，由 gen_data() 读取原始数据；ST 编码统一交给 encode_features()。
    # 节点任务沿用官方划分；Link 固定正负边；Link/KG 的度数只根据训练底图统计。
    def __init__(self, task, root, seed):
        self.task = task
        self.name, self.classes, self.metric = TASKS[task]
        cls = KGOFADataset if task == "wn18rr" else SingleGraphOFADataset
        self.raw = cls(self.name, load_texts=True, root=str(Path(root) / "cache_data"))
        source = Path(root) / "data" / ("KG" if task == "wn18rr" else "single_graph")
        self.sources = [str(source / self.name)]
        self.texts = self.raw.texts
        self.graph = self.raw.data
        self.fields = KG_FIELDS if task == "wn18rr" else FIELDS
        self.module = importlib.import_module(f"run.{task}_train")
        self.negative_edges = None
        if self.metric == "auc":
            self.split, self.negative_edges = fixed_link_split(
                self.graph.edge_index, self.graph.num_nodes, seed
            )
            self.topology = self.graph.edge_index[:, self.split["train"]]
            self.split_protocol = "85/5/10 by undirected pair; preserve directed records; fixed disjoint non-edges"
        elif task == "wn18rr":
            converted = self.raw.get_idx_split()
            counts = [len(converted[k][0]) for k in ("train", "valid", "test")]
            ends = np.cumsum([0] + counts)
            self.split = {
                k: torch.arange(int(ends[i]), int(ends[i + 1]))
                for i, k in enumerate(("train", "valid", "test"))
            }
            self.topology = torch.tensor(converted["train"][0]).T
            self.split_protocol = (
                "official triple splits; train triples only for topology"
            )
        else:
            self.split = (
                self.graph.split
                if task == "arxiv"
                else {
                    k: getattr(self.graph, attr)[0].nonzero().flatten()
                    for k, attr in (
                        ("train", "train_masks"),
                        ("valid", "val_masks"),
                        ("test", "test_masks"),
                    )
                }
            )
            self.topology = self.graph.edge_index
            self.split_protocol = (
                "official node splits; transductive topology, no held-out labels used"
            )
        self.degree = torch.bincount(
            self.topology.flatten(), minlength=self.graph.num_nodes
        )

    # 复制原图容器并注入本配置的数值特征，保留原始文本数据供其他候选继续编码。
    def prepare(self, groups):
        result = copy.copy(self.raw)
        result.data = self.graph.clone()
        for field, values in zip(self.fields, groups):
            setattr(result.data, field, values)
        return result

    # 调用对应 _train.py 的 build_data；链接任务额外传入固定划分和负边供所有候选共享。
    def build(self, params, prepared):
        kwargs = dict(dataset=prepared)
        if self.negative_edges is not None:
            kwargs.update(split=self.split, negative_edges=self.negative_edges)
        # self.module = importlib.import_module(f"run.{task}_train")
        return self.module.build_data(params, **kwargs)

    # 返回实际监督样本数；二分类 Link 含等量正负边，因此是正边记录数的两倍。
    @property
    def counts(self):
        multiplier = 2 if self.negative_edges is not None else 1
        return {k: multiplier * len(v) for k, v in self.split.items()}


# 从关键/普通顶点两组按人数比例固定抽取校准文本，使多个候选使用同一批样本。
# limit=0 或上限覆盖全部顶点时返回全部 ID；抽样不使用类别标签。
def calibration_vertices(key_ids, other_ids, limit, seed):
    """Fixed sampling within key/non-key strata; all vertices when limit=0."""
    total = len(key_ids) + len(other_ids)
    if limit <= 0 or limit >= total:
        return torch.arange(total)
    generator = torch.Generator().manual_seed(seed + 101)
    key_count = max(1, min(len(key_ids), round(limit * len(key_ids) / total)))
    other_count = min(len(other_ids), limit - key_count)
    key_count = min(len(key_ids), limit - other_count)
    return (
        torch.cat(
            (
                key_ids[torch.randperm(len(key_ids), generator=generator)[:key_count]],
                other_ids[
                    torch.randperm(len(other_ids), generator=generator)[:other_count]
                ],
            )
        )
        .sort()
        .values
    )