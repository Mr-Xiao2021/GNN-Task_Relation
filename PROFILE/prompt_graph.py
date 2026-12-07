# -*- coding: utf-8 -*-
"""
prompt_graph.py
===============
第一段计算：待测 Item 局部 2-Hop 邻居采样与 5 关系异构 Prompt Subgraph 在线拼装。

严格遵循 TG-Pipeline.md 第 3.1 ~ 3.2 节：
  1. 围绕单个待测目标（节点 `u` 或节点对 `(u, v)` / `(h, t)`）在底图无向邻接上扩展 K=2 跳，每跳最多保留 100 个邻居；
  2. 将采样出的 N_feat 个局部特征节点、1 个 NOI 任务汇聚点、C 个候选类别点按顺序排列（共 N = N_feat + 1 + C 个顶点）；
  3. 组装 5 种结构关系边（`edge_type` in {0, 1, 2, 3, 4}）：
     - r=0 (f2f): 原图子图内部连边（WN18RR 同时拆出正向边 r' 与逆向边 r'+11）
     - r=1 (f2n): 待测目标节点 -> NOI 节点（WN18RR 区分源点 h 与汇点 t 的提示边向量）
     - r=2 (n2c): NOI 节点 -> C 个类别节点
     - r=3 (n2f): NOI 节点 -> 待测目标节点
     - r=4 (c2n): C 个类别节点 -> NOI 节点
  4. 支持单 item (`batch_size=1`) 直接构建，也支持多 item 拼成一个不连通超图 Batch（对齐 `OFA_collater`）。
"""

from dataclasses import dataclass
from typing import List, Tuple, Union
import numpy as np
import scipy.sparse as sp
import torch

from dataset_loader import TaskGraphDatabase


@dataclass
class PromptSubgraphBatch:
    """
    组装完成的单个 Item（或一个 Batch 的 Items）对应的异构 Prompt 子图 GPU 张量包。
    """
    num_items: int                           # Batch 内包含的待测样本数 B（默认 B=1）
    num_nodes: int                           # 总顶点数 N = sum_b (N_feat_b + 1 + C)
    num_feat_nodes: int                      # 原图局部子图顶点数之和 sum_b N_feat_b
    num_edges: int                           # 总边数 E
    rel_edge_counts: List[int]               # 5 种关系 r=0..4 各自的边数 [E_0, E_1, E_2, E_3, E_4]
    max_token_len: int                       # 当前子图内所有顶点的最大有效 Token 长度 L_sub

    # GPU 索引与拓扑张量
    node_pool_ids: torch.Tensor              # [N] 指向 db 顶点池的全局行号（供 Stage 2 Transformer 取 Token 或直接取特征）
    edge_index: torch.Tensor                 # [2, E] 按关系 r=0..4 排好序的边索引
    edge_type: torch.Tensor                  # [E] 取值 0..4
    edge_attr: torch.Tensor                  # [E, 768] 边特征矩阵
    true_nodes_mask: torch.Tensor            # [N] 标记最后 C 个候选类别节点的布尔掩码
    rel_slices: List[Tuple[int, int]]        # 关系 r=0..4 在 edge_index / edge_attr 中的连续切片区间
    rel_deg_inv: List[torch.Tensor]          # 关系 r=0..4 下各节点的入度倒数 [N, 1]（供 RGCN 均值聚合使用）


def sample_khop_neighbors(
    adj_undir: sp.csr_matrix,
    seed_nodes: List[int],
    num_hops: int = 2,
    max_nodes_per_hop: int = 100,
    rng: np.random.Generator = None,
) -> np.ndarray:
    """
    固定上限 K-Hop 邻居采样（对齐 OFA `sample_fixed_hop_size_neighbor` 与 TG-Pipeline.md 第 3.1 节）。
    保证种子节点永远排在局部下标最前面（单点任务为 [0]，点对任务为 [0, 1]）。
    """
    # 若点对任务首尾节点相同，去重防局部编号冲突，同时记录种子数
    unique_seeds = []
    for s in seed_nodes:
        if s not in unique_seeds:
            unique_seeds.append(int(s))

    visited = np.array(unique_seeds, dtype=np.int64)
    fringe = np.array(unique_seeds, dtype=np.int64)
    sampled_hops = []

    for _ in range(num_hops):
        if len(fringe) == 0:
            break
        # 利用 CSR 邻接表快速提取一阶邻居
        sub_csr = adj_undir[fringe]
        next_nodes = np.unique(sub_csr.indices)
        fringe = np.setdiff1d(next_nodes, visited, assume_unique=True)
        if len(fringe) == 0:
            break
        visited = np.union1d(visited, fringe)

        if len(fringe) > max_nodes_per_hop:
            if rng is not None:
                fringe = rng.choice(fringe, size=max_nodes_per_hop, replace=False)
            else:
                fringe = np.random.choice(fringe, size=max_nodes_per_hop, replace=False)
        sampled_hops.append(fringe)

    if sampled_hops:
        extra = np.concatenate(sampled_hops)
        return np.concatenate([ np.array(unique_seeds, dtype=np.int64), extra ])
    return np.array(unique_seeds, dtype=np.int64)


def _extract_single_item_topology(
    query: Union[int, Tuple[int, int]],
    db: TaskGraphDatabase,
    num_hops: int,
    max_nodes_per_hop: int,
    rng: np.random.Generator,
):
    """在 CPU 上为单个待测 Item 抽取 2-hop 子图并生成 5 种关系的边与池索引。"""
    spec = db.spec
    V = db.num_graph_nodes
    C = spec.num_classes
    edge_lib_offset = spec.num_edge_text_feats  # 提示边向量在 gpu_edge_feat_pool 中的起始行号

    # 1. 采样 2-hop 局部子图节点并抽取 r=0 (f2f) 内部边
    if spec.task_type == "node_cls":
        seed_nodes = [int(query)]
        sub_nodes = sample_khop_neighbors(db.adj_undir, seed_nodes, num_hops, max_nodes_per_hop, rng)
        target_ids = [0]

        sub_coo = db.adj_undir[sub_nodes, :][:, sub_nodes].tocoo()
        r0_src = sub_coo.row.astype(np.int64)
        r0_dst = sub_coo.col.astype(np.int64)
        r0_feat_idx = np.zeros(len(r0_src), dtype=np.int64)

    elif spec.task_type == "cite_link":
        u, v = int(query[0]), int(query[1])
        seed_nodes = [u, v]
        sub_nodes = sample_khop_neighbors(db.adj_undir, seed_nodes, num_hops, max_nodes_per_hop, rng)
        target_ids = [0, 0] if u == v else [0, 1]

        sub_coo = db.adj_undir[sub_nodes, :][:, sub_nodes].tocoo()
        r0_src = sub_coo.row.astype(np.int64)
        r0_dst = sub_coo.col.astype(np.int64)
        r0_feat_idx = np.zeros(len(r0_src), dtype=np.int64)

    elif spec.task_type == "kg_link":
        h, t = int(query[0]), int(query[1])
        seed_nodes = [h, t]
        sub_nodes = sample_khop_neighbors(db.adj_undir, seed_nodes, num_hops, max_nodes_per_hop, rng)
        target_ids = [0, 0] if h == t else [0, 1]

        # 利用 CSR 快速筛选两端均落在 sub_nodes 内的已知训练三元组 (h', r', t')
        global2local = {int(g): idx for idx, g in enumerate(sub_nodes)}
        fwd_s, fwd_d, fwd_r = [], [], []
        indptr = db.kg_csr_indptr
        csr_dst = db.kg_csr_dst
        csr_rel = db.kg_csr_rel
        for s_local, g_src in enumerate(sub_nodes):
            start, end = indptr[g_src], indptr[g_src + 1]
            for pos in range(start, end):
                g_dst = int(csr_dst[pos])
                d_local = global2local.get(g_dst, -1)
                if d_local >= 0:
                    fwd_s.append(s_local)
                    fwd_d.append(d_local)
                    fwd_r.append(int(csr_rel[pos]))

        if len(fwd_s) > 0:
            fwd_s_arr = np.array(fwd_s, dtype=np.int64)
            fwd_d_arr = np.array(fwd_d, dtype=np.int64)
            fwd_r_arr = np.array(fwd_r, dtype=np.int64)
            # 同时构造正向边 (r') 与逆向边 (r' + 11)
            r0_src = np.concatenate([fwd_s_arr, fwd_d_arr])
            r0_dst = np.concatenate([fwd_d_arr, fwd_s_arr])
            r0_feat_idx = np.concatenate([fwd_r_arr, fwd_r_arr + 11])
        else:
            r0_src = np.empty(0, dtype=np.int64)
            r0_dst = np.empty(0, dtype=np.int64)
            r0_feat_idx = np.empty(0, dtype=np.int64)
    else:
        raise ValueError(f"未知的 task_type: {spec.task_type}")

    N_feat = len(sub_nodes)
    noi_local = N_feat
    cls_locals = np.arange(N_feat + 1, N_feat + 1 + C, dtype=np.int64)

    # 2. 顶点在全局预分配池中的行号：[sub_nodes (0..V-1), NOI (V), Classes (V+1..V+C)]
    prompt_pool_ids = np.arange(V, V + 1 + C, dtype=np.int64)
    node_pool_ids = np.concatenate([sub_nodes, prompt_pool_ids])

    # 3. 构造 4 类结构提示边 (r = 1, 2, 3, 4)
    t_arr = np.array(target_ids, dtype=np.int64)
    noi_for_t = np.full(len(target_ids), noi_local, dtype=np.int64)
    noi_for_c = np.full(C, noi_local, dtype=np.int64)

    r1_src, r1_dst = t_arr, noi_for_t          # f2n
    r2_src, r2_dst = noi_for_c, cls_locals     # n2c
    r3_src, r3_dst = noi_for_t, t_arr          # n2f
    r4_src, r4_dst = cls_locals, noi_for_c     # c2n

    if spec.task_type == "kg_link":
        # WN18RR: 提示边 1 连接源点 h，提示边 2 连接汇点 t，提示边 0 连接类别点
        r1_feat_idx = np.array([edge_lib_offset + 1, edge_lib_offset + 2], dtype=np.int64)
        r3_feat_idx = np.array([edge_lib_offset + 1, edge_lib_offset + 2], dtype=np.int64)
    else:
        r1_feat_idx = np.full(len(target_ids), edge_lib_offset + 0, dtype=np.int64)
        r3_feat_idx = np.full(len(target_ids), edge_lib_offset + 0, dtype=np.int64)

    r2_feat_idx = np.full(C, edge_lib_offset + 0, dtype=np.int64)
    r4_feat_idx = np.full(C, edge_lib_offset + 0, dtype=np.int64)

    rel_edges = [
        (r0_src, r0_dst, r0_feat_idx),
        (r1_src, r1_dst, r1_feat_idx),
        (r2_src, r2_dst, r2_feat_idx),
        (r3_src, r3_dst, r3_feat_idx),
        (r4_src, r4_dst, r4_feat_idx),
    ]
    return node_pool_ids, N_feat, rel_edges


def build_prompt_subgraph_batch(
    queries: List[Union[int, Tuple[int, int]]],
    db: TaskGraphDatabase,
    device: torch.device,
    dtype: torch.dtype,
    num_hops: int = 2,
    max_nodes_per_hop: int = 100,
    rng: np.random.Generator = None,
) -> PromptSubgraphBatch:
    """
    第一段核心入口：将 1 个（单 item 模式）或 B 个待测查询组装为 5 关系异构 Prompt 子图并传输至 GPU。
    注意：所有边按关系 r = 0, 1, 2, 3, 4 连续分块排列，既完全等价于原算法，又支持无同步高速切片。
    """
    C = db.spec.num_classes
    all_node_pool_ids = []
    true_mask_np_list = []

    # 按关系 r=0..4 汇总 batch 内所有小图的边（加上各自的节点偏移 node_offset）
    per_rel_src = [[] for _ in range(5)]
    per_rel_dst = [[] for _ in range(5)]
    per_rel_feat = [[] for _ in range(5)]

    node_offset = 0
    total_feat_nodes = 0

    for q in queries:
        node_pool_ids, n_feat, rel_edges = _extract_single_item_topology(
            q, db, num_hops=num_hops, max_nodes_per_hop=max_nodes_per_hop, rng=rng
        )
        n_sub = len(node_pool_ids)
        total_feat_nodes += n_feat
        all_node_pool_ids.append(node_pool_ids)

        mask = np.zeros(n_sub, dtype=bool)
        mask[n_feat + 1 : n_feat + 1 + C] = True
        true_mask_np_list.append(mask)

        for r in range(5):
            s_arr, d_arr, f_arr = rel_edges[r]
            if len(s_arr) > 0:
                per_rel_src[r].append(s_arr + node_offset)
                per_rel_dst[r].append(d_arr + node_offset)
                per_rel_feat[r].append(f_arr)

        node_offset += n_sub

    total_nodes = node_offset
    node_pool_ids_np = np.concatenate(all_node_pool_ids)
    true_mask_np = np.concatenate(true_mask_np_list)
    max_token_len = int(db.cpu_token_lens[node_pool_ids_np].max())

    src_parts, dst_parts, type_parts, feat_parts = [], [], [], []
    rel_slices: List[Tuple[int, int]] = []
    rel_edge_counts: List[int] = []
    edge_cursor = 0

    for r in range(5):
        if per_rel_src[r]:
            s_cat = np.concatenate(per_rel_src[r])
            d_cat = np.concatenate(per_rel_dst[r])
            f_cat = np.concatenate(per_rel_feat[r])
        else:
            s_cat = np.empty(0, dtype=np.int64)
            d_cat = np.empty(0, dtype=np.int64)
            f_cat = np.empty(0, dtype=np.int64)

        cnt = len(s_cat)
        rel_edge_counts.append(cnt)
        rel_slices.append((edge_cursor, edge_cursor + cnt))
        edge_cursor += cnt

        src_parts.append(s_cat)
        dst_parts.append(d_cat)
        type_parts.append(np.full(cnt, r, dtype=np.int64))
        feat_parts.append(f_cat)

    edge_index_np = np.vstack([np.concatenate(src_parts), np.concatenate(dst_parts)])
    edge_type_np = np.concatenate(type_parts)
    edge_feat_idx_np = np.concatenate(feat_parts)

    # 传输拓扑索引到 GPU，并从预置边特征池索引出边特征
    node_pool_ids_gpu = torch.from_numpy(node_pool_ids_np).to(device=device, dtype=torch.long)
    edge_index_gpu = torch.from_numpy(edge_index_np).to(device=device, dtype=torch.long)
    edge_type_gpu = torch.from_numpy(edge_type_np).to(device=device, dtype=torch.long)
    edge_feat_idx_gpu = torch.from_numpy(edge_feat_idx_np).to(device=device, dtype=torch.long)
    true_nodes_mask_gpu = torch.from_numpy(true_mask_np).to(device=device, dtype=torch.bool)

    edge_attr_gpu = db.gpu_edge_feat_pool[edge_feat_idx_gpu]

    # 预计算每种关系下各节点的入度倒数 1 / max(deg_r, 1)（纯拓扑常量，6 层 RGCN 共享）
    rel_deg_inv: List[torch.Tensor] = []
    for r in range(5):
        s, e = rel_slices[r]
        dst_r = edge_index_gpu[1, s:e]
        deg = torch.zeros((total_nodes, 1), dtype=dtype, device=device)
        if dst_r.numel() > 0:
            ones = torch.ones((dst_r.size(0), 1), dtype=dtype, device=device)
            deg.index_add_(0, dst_r, ones)
        deg.clamp_min_(1.0)
        rel_deg_inv.append(1.0 / deg)

    return PromptSubgraphBatch(
        num_items=len(queries),
        num_nodes=total_nodes,
        num_feat_nodes=total_feat_nodes,
        num_edges=edge_cursor,
        rel_edge_counts=rel_edge_counts,
        max_token_len=max_token_len,
        node_pool_ids=node_pool_ids_gpu,
        edge_index=edge_index_gpu,
        edge_type=edge_type_gpu,
        edge_attr=edge_attr_gpu,
        true_nodes_mask=true_nodes_mask_gpu,
        rel_slices=rel_slices,
        rel_deg_inv=rel_deg_inv,
    )
