# -*- coding: utf-8 -*-
"""
dataset_loader.py
=================
真实图数据集拓扑、任务划分与文本句长加载器（无 OneForAll 原库耦合，独立简洁实现）。

支持直接读取远程主机 H100 `/data1/xxr_data/GNN/GNN-Task_Relation` 下的四套数据：
  1. Cora Node / Cora Link     : `cache_data/Cora/ST/processed/` 或 `data/single_graph/Cora/cora.pt`
  2. PubMed Node / PubMed Link : `cache_data/Pubmed/ST/processed/` 或 `data/single_graph/Pubmed/pubmed.pt`
  3. Arxiv                     : `cache_data/arxiv/ST/processed/` 或 `cache_data/arxiv/raw/ogbn_arxiv`
  4. WN18RR                    : `cache_data/WN18RR/ST/processed/` 或 `data/KG/WN18RR/*.txt`

若本地开发环境无数据集文件，自动或通过 `--synthetic` 切换为同规模随机稀疏图拓扑，方便随时本地调试。

重要计时原则：
  所有随机特征张量池（768维向量池）与随机 Token 张量池（input_ids / attention_mask）
  均在本模块的预备阶段一次性在 GPU 上生成完毕，**绝不混入后续任何一段推理计时范围**！
"""

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union
import numpy as np
import scipy.sparse as sp
import torch

from config import TaskSpec


@dataclass
class TaskGraphDatabase:
    """
    单个任务在内存中准备好的底图结构与预分配 GPU 张量池（全部在计时前构建完成）。
    """
    spec: TaskSpec
    num_graph_nodes: int                     # 原图总节点数 V
    adj_undir: sp.csr_matrix                 # 用于 2-hop 邻居采样的无向稀疏邻接矩阵 [V, V]

    # 仅 WN18RR (kg_link) 使用的已知训练三元组库（用于检索诱导子图内的有向关系边）
    kg_train_src: Optional[np.ndarray]       # [E_train]
    kg_train_dst: Optional[np.ndarray]       # [E_train]
    kg_train_rel: Optional[np.ndarray]       # [E_train], 取值 0..10
    # 为加速 WN18RR 子图边提取而建立的按源节点 CSR 邻接索引
    kg_csr_indptr: Optional[np.ndarray]      # [V + 1]
    kg_csr_dst: Optional[np.ndarray]         # [E_train]
    kg_csr_rel: Optional[np.ndarray]         # [E_train]

    # 待测推理查询列表：node_cls 为 int 列表 [u, ...]；link 任务为 (u, v) 元组列表
    test_queries: List[Union[int, Tuple[int, int]]]

    # ==================== 预分配在 GPU 上的输入张量池（计时器外生成） ====================
    # 顶点池总行数 = V (原图顶点: 0..V-1) + 1 (NOI节点: V) + C (类别节点: V+1..V+C)
    gpu_token_ids: Optional[torch.Tensor]    # [V + 1 + C, max_seq_len] int64 (仅开启 Transformer 时分配)
    gpu_attn_mask: Optional[torch.Tensor]    # [V + 1 + C, max_seq_len] int64 (仅开启 Transformer 时分配)
    cpu_token_lens: np.ndarray               # [V + 1 + C] int32，记录每个顶点的有效 Token 长度以模拟 padding="longest"

    # 当关闭 Transformer 时直接按索引取用的随机归一化节点特征池
    gpu_node_feat_pool: torch.Tensor         # [V + 1 + C, 768]
    # 边特征池：前 num_edge_text_feats 行为 ② edge_text_feat，后 num_prompt_edge_feats 行为 ⑤ prompt_edge_text_feat
    gpu_edge_feat_pool: torch.Tensor         # [E_lib + P_lib, 768]

    is_synthetic: bool = False
    source_desc: str = ""


def _build_symmetric_csr(edge_index_np: np.ndarray, num_nodes: int) -> sp.csr_matrix:
    """将边表 [2, E] 转换为无自环、去重的对称无向 CSR 稀疏矩阵（对齐 OFA `to_undirected` 邻接构建）。"""
    if edge_index_np.shape[1] == 0:
        return sp.csr_matrix((num_nodes, num_nodes), dtype=np.int8)
    src = edge_index_np[0]
    dst = edge_index_np[1]
    all_src = np.concatenate([src, dst])
    all_dst = np.concatenate([dst, src])
    # 去除自环以匹配 networkx to_undirected / PyG 默认采样习惯（保留原图自环外的一阶邻居）
    non_self = all_src != all_dst
    all_src = all_src[non_self]
    all_dst = all_dst[non_self]
    vals = np.ones(len(all_src), dtype=np.int8)
    mat = sp.coo_matrix((vals, (all_src, all_dst)), shape=(num_nodes, num_nodes)).tocsr()
    mat.sum_duplicates()
    if mat.nnz > 0:
        mat.data[:] = 1
    return mat


def _estimate_token_lengths(texts: List[str], max_seq_len: int) -> np.ndarray:
    """
    根据真实英文文本估算 WordPiece 分词后的有效 Token 长度：
    句首 [CLS] + 词数 * 1.3 (子词膨胀系数) + 句尾 [SEP]，截断至 [6, max_seq_len]。
    """
    lens = np.empty(len(texts), dtype=np.int32)
    for i, t in enumerate(texts):
        if isinstance(t, str) and len(t) > 0:
            approx = int(len(t.split()) * 1.3) + 2
            lens[i] = min(max(approx, 6), max_seq_len)
        else:
            lens[i] = min(32, max_seq_len)
    return lens


def _build_kg_csr(src: np.ndarray, dst: np.ndarray, rel: np.ndarray, num_nodes: int):
    """为 WN18RR 训练三元组构建按头实体排序的 CSR 数组，使诱导子图有向边检索达到 O(|sub_nodes| * deg) 复杂度。"""
    order = np.argsort(src, kind="mergesort")
    src_sorted = src[order]
    dst_sorted = dst[order].astype(np.int64)
    rel_sorted = rel[order].astype(np.int64)
    counts = np.bincount(src_sorted, minlength=num_nodes)
    indptr = np.zeros(num_nodes + 1, dtype=np.int64)
    np.cumsum(counts, out=indptr[1:])
    return indptr, dst_sorted, rel_sorted


def _load_from_compact_npz(
    spec: TaskSpec, data_root: str, max_seq_len: int, rng: np.random.Generator
):
    """
    从脱离 PyG 依赖的纯 NumPy 紧凑真实拓扑包 `compact_topo_cache/<Dataset>.npz` 加载。
    同时检索 `<data_root>/compact_topo_cache/` 与本文件同级目录 `./compact_topo_cache/`。
    """
    candidates = [
        os.path.join(data_root, "compact_topo_cache", f"{spec.dataset_dir_name}.npz"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "compact_topo_cache", f"{spec.dataset_dir_name}.npz"),
    ]
    npz_path = next((p for p in candidates if os.path.exists(p)), None)
    if npz_path is None:
        return None

    pack = np.load(npz_path)
    num_nodes = int(pack["num_nodes"])
    edge_index_np = pack["edge_index"].astype(np.int64)
    node_lens = np.minimum(pack["node_lens"].astype(np.int32), max_seq_len)
    noi_all = np.minimum(pack["noi_lens"].astype(np.int32), max_seq_len)
    cls_all = np.minimum(pack["cls_lens"].astype(np.int32), max_seq_len)

    if spec.task_type == "node_cls":
        adj_undir = _build_symmetric_csr(edge_index_np, num_nodes)
        queries = [int(u) for u in pack["test_idx"]]
        all_lens = np.concatenate([node_lens, noi_all[:1], cls_all[: spec.num_classes]])
        return num_nodes, adj_undir, None, None, None, queries, all_lens, f"真实数据集紧凑包 ({npz_path})"

    elif spec.task_type == "cite_link":
        num_total_edges = edge_index_np.shape[1]
        perm = rng.permutation(num_total_edges)
        train_offset = int(num_total_edges * 0.85)
        val_offset = int(num_total_edges * 0.90)
        train_edges = edge_index_np[:, perm[:train_offset]]
        test_pos_edges = edge_index_np[:, perm[val_offset:]]

        adj_undir = _build_symmetric_csr(train_edges, num_nodes)
        pos_queries = [(int(test_pos_edges[0, i]), int(test_pos_edges[1, i])) for i in range(test_pos_edges.shape[1])]
        neg_queries = []
        target_neg = len(pos_queries)
        while len(neg_queries) < target_neg:
            u = int(rng.integers(0, num_nodes))
            v = int(rng.integers(0, num_nodes))
            if u != v and adj_undir[u, v] == 0:
                neg_queries.append((u, v))
        queries = pos_queries + neg_queries
        rng.shuffle(queries)

        noi_len = noi_all[1:2] if len(noi_all) > 1 else noi_all[:1]
        offset_cls = 7 if spec.dataset_dir_name == "Cora" else 3
        cls_len = cls_all[offset_cls : offset_cls + 2]
        all_lens = np.concatenate([node_lens, noi_len, cls_len])
        return num_nodes, adj_undir, None, None, None, queries, all_lens, f"真实数据集紧凑包 ({npz_path})"

    elif spec.task_type == "kg_link":
        adj_undir = _build_symmetric_csr(edge_index_np, num_nodes)
        kg_src = edge_index_np[0].astype(np.int64)
        kg_dst = edge_index_np[1].astype(np.int64)
        kg_rel = pack["edge_types"].astype(np.int64)
        test_pairs = pack["test_pairs"]
        queries = [(int(pair[0]), int(pair[1])) for pair in test_pairs]
        all_lens = np.concatenate([node_lens, noi_all[:1], cls_all[: spec.num_classes]])
        return num_nodes, adj_undir, kg_src, kg_dst, kg_rel, queries, all_lens, f"真实数据集紧凑包 ({npz_path})"

    raise ValueError(f"未知的 task_type: {spec.task_type}")


def _load_from_processed_cache(
    spec: TaskSpec, data_root: str, max_seq_len: int, rng: np.random.Generator
):
    """优先从 `cache_data/<Dataset>/ST/processed/` 加载真实图结构与真实文本句长。"""
    proc_dir = os.path.join(data_root, "cache_data", spec.dataset_dir_name, "ST", "processed")
    gd_path = os.path.join(proc_dir, "geometric_data_processed.pt")
    txt_path = os.path.join(proc_dir, "texts.pkl")
    side_path = os.path.join(proc_dir, "data.pt")

    if not os.path.exists(gd_path):
        return None

    data, _ = torch.load(gd_path, map_location="cpu", weights_only=False)
    texts = torch.load(txt_path, map_location="cpu", weights_only=False) if os.path.exists(txt_path) else None
    side = torch.load(side_path, map_location="cpu", weights_only=False) if os.path.exists(side_path) else None

    if spec.task_type == "node_cls":
        # Cora Node / PubMed Node / Arxiv：全图转无向图
        edge_index_np = data.edge_index.cpu().numpy()
        if hasattr(data, "num_nodes") and data.num_nodes is not None:
            num_nodes = int(data.num_nodes)
        elif texts is not None:
            num_nodes = len(texts[0])
        else:
            num_nodes = int(data.x.shape[0])

        adj_undir = _build_symmetric_csr(edge_index_np, num_nodes)

        # 提取测试集待测节点列表
        if hasattr(data, "test_masks"):
            test_idx = torch.nonzero(data.test_masks[0], as_tuple=True)[0].cpu().numpy()
        elif hasattr(data, "split") and isinstance(data.split, dict):
            test_idx = np.asarray(data.split["test"])
        else:
            test_idx = np.arange(min(1000, num_nodes))

        queries = [int(u) for u in test_idx]

        # 估算节点、NOI、Class 文本 Token 长度
        if texts is not None:
            node_lens = _estimate_token_lengths(texts[0], max_seq_len)
            noi_lens = _estimate_token_lengths(texts[2][:1], max_seq_len)
            cls_lens = _estimate_token_lengths(texts[3][: spec.num_classes], max_seq_len)
            all_lens = np.concatenate([node_lens, noi_lens, cls_lens])
        else:
            all_lens = np.full(num_nodes + 1 + spec.num_classes, min(180, max_seq_len), dtype=np.int32)

        return num_nodes, adj_undir, None, None, None, queries, all_lens

    elif spec.task_type == "cite_link":
        # Cora Link / PubMed Link：严格按 85% 训练边构建无向底图（防测试边泄漏，对齐 TG-Pipeline.md 1.1 节）
        edge_index_np = data.edge_index.cpu().numpy()
        num_nodes = len(texts[0]) if texts is not None else int(data.y.shape[0])
        num_total_edges = edge_index_np.shape[1]

        perm = rng.permutation(num_total_edges)
        train_offset = int(num_total_edges * 0.85)
        val_offset = int(num_total_edges * 0.90)
        train_edges = edge_index_np[:, perm[:train_offset]]
        test_pos_edges = edge_index_np[:, perm[val_offset:]]

        adj_undir = _build_symmetric_csr(train_edges, num_nodes)

        # 构造正边 + 等量随机负边查询对 (u, v)
        pos_queries = [(int(test_pos_edges[0, i]), int(test_pos_edges[1, i])) for i in range(test_pos_edges.shape[1])]
        neg_queries = []
        target_neg = len(pos_queries)
        while len(neg_queries) < target_neg:
            u = int(rng.integers(0, num_nodes))
            v = int(rng.integers(0, num_nodes))
            if u != v and adj_undir[u, v] == 0:
                neg_queries.append((u, v))
        queries = pos_queries + neg_queries
        rng.shuffle(queries)

        if texts is not None:
            node_lens = _estimate_token_lengths(texts[0], max_seq_len)
            noi_lens = _estimate_token_lengths(texts[2][1:2] if len(texts[2]) > 1 else texts[2][:1], max_seq_len)
            # 引文链路二分类文本位于 label_text 之后
            offset_cls = 7 if spec.dataset_dir_name == "Cora" else 3
            cls_lens = _estimate_token_lengths(texts[3][offset_cls : offset_cls + 2], max_seq_len)
            all_lens = np.concatenate([node_lens, noi_lens, cls_lens])
        else:
            all_lens = np.full(num_nodes + 1 + spec.num_classes, min(180, max_seq_len), dtype=np.int32)

        return num_nodes, adj_undir, None, None, None, queries, all_lens

    elif spec.task_type == "kg_link":
        # WN18RR：训练三元组构建无向采样邻接，保留有向 (src, dst, rel) 用于子图关系边挂载
        edge_index_np = data.edge_index.cpu().numpy()
        edge_types_np = data.edge_types.cpu().numpy()
        num_nodes = len(texts[0]) if texts is not None else int(data.x.shape[0])

        adj_undir = _build_symmetric_csr(edge_index_np, num_nodes)
        kg_src = edge_index_np[0].astype(np.int64)
        kg_dst = edge_index_np[1].astype(np.int64)
        kg_rel = edge_types_np.astype(np.int64)

        # 测试集三元组 (h, t) 作为查询输入（不暴露真实关系 r_true）
        if isinstance(side, list) and len(side) > 0 and isinstance(side[0], dict) and "test" in side[0]:
            test_edges = side[0]["test"][0]
            queries = [(int(pair[0]), int(pair[1])) for pair in test_edges]
        else:
            queries = [(int(kg_src[i]), int(kg_dst[i])) for i in range(min(3000, len(kg_src)))]

        if texts is not None:
            # KGOFADataset 中 texts 顺序: [node_text(40943), edge_text(22), label_text(11), prompt_edge(5), noi_node(1)]
            node_lens = _estimate_token_lengths(texts[0], max_seq_len)
            noi_lens = _estimate_token_lengths(texts[4][:1], max_seq_len)
            cls_lens = _estimate_token_lengths(texts[2][: spec.num_classes], max_seq_len)
            all_lens = np.concatenate([node_lens, noi_lens, cls_lens])
        else:
            all_lens = np.full(num_nodes + 1 + spec.num_classes, min(48, max_seq_len), dtype=np.int32)

        return num_nodes, adj_undir, kg_src, kg_dst, kg_rel, queries, all_lens

    raise ValueError(f"未知的 task_type: {spec.task_type}")


def _load_synthetic_fallback(spec: TaskSpec, max_seq_len: int, rng: np.random.Generator):
    """当未找到真实数据集文件时，生成同规模随机图拓扑供本地开发与自测使用。"""
    num_nodes = spec.synthetic_num_nodes
    num_edges = num_nodes * spec.synthetic_avg_deg
    src = rng.integers(0, num_nodes, size=num_edges, dtype=np.int64)
    dst = rng.integers(0, num_nodes, size=num_edges, dtype=np.int64)
    edge_index_np = np.vstack([src, dst])
    adj_undir = _build_symmetric_csr(edge_index_np, num_nodes)

    if spec.task_type == "node_cls":
        queries = [int(u) for u in rng.choice(num_nodes, size=min(500, num_nodes), replace=False)]
        kg_src = kg_dst = kg_rel = None
    elif spec.task_type == "cite_link":
        queries = [(int(rng.integers(0, num_nodes)), int(rng.integers(0, num_nodes))) for _ in range(500)]
        kg_src = kg_dst = kg_rel = None
    else:
        queries = [(int(rng.integers(0, num_nodes)), int(rng.integers(0, num_nodes))) for _ in range(500)]
        kg_src = src
        kg_dst = dst
        kg_rel = rng.integers(0, spec.num_classes, size=num_edges, dtype=np.int64)

    avg_len = 40 if spec.task_type == "kg_link" else 180
    node_lens = rng.integers(max(12, avg_len // 2), min(max_seq_len, int(avg_len * 1.4)) + 1, size=num_nodes, dtype=np.int32)
    prompt_lens = np.full(1 + spec.num_classes, min(24, max_seq_len), dtype=np.int32)
    all_lens = np.concatenate([node_lens, prompt_lens])

    return num_nodes, adj_undir, kg_src, kg_dst, kg_rel, queries, all_lens


def prepare_task_database(
    spec: TaskSpec,
    data_root: str,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int = 500,
    fixed_seq_len: int = 0,
    enable_transformer: bool = True,
    use_synthetic: bool = False,
    seed: int = 42,
) -> TaskGraphDatabase:
    """
    加载指定任务的图结构，并在 GPU 上一次性预分配所有随机输入张量池（严格排除在计时区间之外）。
    """
    rng = np.random.default_rng(seed)
    is_synthetic = False
    source_desc = ""

    if use_synthetic:
        is_synthetic = True
        source_desc = "合成随机图 (Synthetic)"
        loaded = _load_synthetic_fallback(spec, max_seq_len, rng)
    else:
        compact = _load_from_compact_npz(spec, data_root, max_seq_len, rng)
        if compact is not None:
            *loaded_tuple, source_desc = compact
            loaded = tuple(loaded_tuple)
        else:
            loaded = _load_from_processed_cache(spec, data_root, max_seq_len, rng)
            if loaded is not None:
                source_desc = f"真实数据集 ({data_root})"
            else:
                is_synthetic = True
                source_desc = "合成随机图 (Synthetic)"
                loaded = _load_synthetic_fallback(spec, max_seq_len, rng)

    num_nodes, adj_undir, kg_src, kg_dst, kg_rel, queries, cpu_token_lens = loaded

    if fixed_seq_len > 0:
        effective_max_len = fixed_seq_len
        cpu_token_lens = np.full_like(cpu_token_lens, fixed_seq_len)
    else:
        effective_max_len = max_seq_len

    # 若为 WN18RR，构建 CSR 索引加速子图内有向关系边提取
    if kg_src is not None:
        kg_indptr, kg_csr_dst, kg_csr_rel = _build_kg_csr(kg_src, kg_dst, kg_rel, num_nodes)
    else:
        kg_indptr = kg_csr_dst = kg_csr_rel = None

    total_vertex_pool = num_nodes + 1 + spec.num_classes
    total_edge_pool = spec.num_edge_text_feats + spec.num_prompt_edge_feats

    # ==================== 在 GPU 上预生成随机输入池（不计入任何推理耗时！） ====================
    if enable_transformer:
        gpu_token_ids = torch.randint(
            low=100,
            high=30000,
            size=(total_vertex_pool, effective_max_len),
            dtype=torch.long,
            device=device,
        )
        # 按每个顶点的有效句长构造 attention_mask (前 len_i 个位置为 1，其余 PAD 位置为 0)
        lens_gpu = torch.from_numpy(cpu_token_lens).to(device=device, dtype=torch.long).unsqueeze(1)
        pos_range = torch.arange(effective_max_len, device=device, dtype=torch.long).unsqueeze(0)
        gpu_attn_mask = (pos_range < lens_gpu).to(torch.long)
    else:
        gpu_token_ids = None
        gpu_attn_mask = None

    # 预生成 L2 归一化的 768 维随机顶点特征池与边特征池
    raw_node_pool = torch.randn((total_vertex_pool, 768), dtype=dtype, device=device)
    gpu_node_feat_pool = torch.nn.functional.normalize(raw_node_pool, p=2, dim=1)

    raw_edge_pool = torch.randn((total_edge_pool, 768), dtype=dtype, device=device)
    gpu_edge_feat_pool = torch.nn.functional.normalize(raw_edge_pool, p=2, dim=1)

    torch.cuda.synchronize(device)

    return TaskGraphDatabase(
        spec=spec,
        num_graph_nodes=num_nodes,
        adj_undir=adj_undir,
        kg_train_src=kg_src,
        kg_train_dst=kg_dst,
        kg_train_rel=kg_rel,
        kg_csr_indptr=kg_indptr,
        kg_csr_dst=kg_csr_dst,
        kg_csr_rel=kg_csr_rel,
        test_queries=queries,
        gpu_token_ids=gpu_token_ids,
        gpu_attn_mask=gpu_attn_mask,
        cpu_token_lens=cpu_token_lens,
        gpu_node_feat_pool=gpu_node_feat_pool,
        gpu_edge_feat_pool=gpu_edge_feat_pool,
        is_synthetic=is_synthetic,
        source_desc=source_desc,
    )
