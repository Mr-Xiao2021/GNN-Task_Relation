# -*- coding: utf-8 -*-
"""
gnn_layers.py
=============
第三段核心算子：展开式关系图卷积层 `RGCNEdgeConv` 与关系图注意力层 `RGATEdgeConv`。

严格遵循 TG-Pipeline.md 第 4.2 节，并内置细粒度 CUDA Event 计时探针，
精确剥离单层 GNN 内部的三大核心阶段：
  1. Message     （边级消息生成：Gather 源节点特征 x[src] + 融合边特征 xe + 非线性激活 / 注意力权重计算）
  2. Aggregation （邻居消息聚合：Scatter-Add 稀疏累加到目标节点 dst + 入度均值归一化）
  3. Combination （节点特征变换：5 个关系专属权重矩阵 GEMM 累加 + 自环 Root 权重矩阵 GEMM + Bias）

设计要点：
  - 细粒度计时仅在 CUDA Stream 中压入轻量级 `cuda.Event.record()`，**绝不在算子中途调用 synchronize()**，
    从而不打断 GPU 硬件流水线与 CPU 算子发射，最后在整图推理结束时统一同步并汇总耗时。
  - 默认支持基于 Prompt 子图构建期排好序的关系切片 `rel_slices`（消除 PyG `edge_type == r` 布尔掩码触发的
    30 次 CPU-GPU 隐式同步），同时也支持 `--keep_bool_mask` 复现原始 PyG 布尔索引行为做对比。
"""

from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


class LayerEventRecorder:
    """
    轻量级无阻塞 CUDA Event 记录器。
    在 GPU 前向传播期间只记录成对的起止 Event，待整轮前向结束后统一计算各阶段耗时（毫秒）。
    """

    def __init__(self, enabled: bool = False):
        self.enabled = enabled
        self.records: List[Tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

    def record_span(self, stage_name: str):
        """上下文管理器：记录某一个细粒度阶段的 GPU 起止时间戳。"""
        return _CudaSpanContext(self, stage_name)

    def clear(self):
        self.records.clear()

    def collect_ms(self) -> Dict[str, float]:
        """在外部完成 `torch.cuda.synchronize()` 后调用，汇总同名阶段的 GPU 毫秒数。"""
        totals: Dict[str, float] = {}
        for name, start_evt, end_evt in self.records:
            totals[name] = totals.get(name, 0.0) + start_evt.elapsed_time(end_evt)
        return totals


class _CudaSpanContext:
    """内部辅助类：使用 with 语句包裹单个细粒度算子阶段。"""

    def __init__(self, recorder: LayerEventRecorder, stage_name: str):
        self.recorder = recorder
        self.stage_name = stage_name
        self.start_evt: Optional[torch.cuda.Event] = None
        self.end_evt: Optional[torch.cuda.Event] = None

    def __enter__(self):
        if self.recorder.enabled:
            self.start_evt = torch.cuda.Event(enable_timing=True)
            self.end_evt = torch.cuda.Event(enable_timing=True)
            self.start_evt.record()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.recorder.enabled and self.start_evt is not None and self.end_evt is not None:
            self.end_evt.record()
            self.recorder.records.append((self.stage_name, self.start_evt, self.end_evt))


class RGCNEdgeConvProfile(nn.Module):
    """
    带边特征的关系图卷积算子（展开自 OFA `gp/nn/layer/pyg.py::RGCNEdgeConv`）。
    共 5 种结构关系 r in {0, 1, 2, 3, 4}：
      - Message:     m_e = ReLU(x[src] + xe)
      - Aggregation: aggr[dst] = sum_{e -> dst}(m_e) / max(deg_r(dst), 1)
      - Combination: out = sum_{r=0..4} (aggr_r @ W_r) + x @ W_root + bias
    """

    def __init__(self, in_channels: int = 768, out_channels: int = 768, num_relations: int = 5):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations

        # 5 种结构关系的专属变换矩阵 [5, D, D]、自环矩阵 [D, D] 与偏置 [D]
        self.weight = nn.Parameter(torch.empty(num_relations, in_channels, out_channels))
        self.root = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.root)
        nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        xe: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        rel_slices: Optional[List[Tuple[int, int]]] = None,
        rel_deg_inv: Optional[List[torch.Tensor]] = None,
        recorder: Optional[LayerEventRecorder] = None,
        keep_bool_mask: bool = False,
    ) -> torch.Tensor:
        """
        参数:
            x:           [N, D] 当前层输入顶点特征
            xe:          [E, D] 经 llm_proj 投影后的固定边特征（各层复用）
            edge_index:  [2, E] 边起止节点索引 (第 0 行 src, 第 1 行 dst)
            edge_type:   [E]    结构关系编号 0..4
            rel_slices:  长度为 5 的列表，记录每种关系 r 在已排序边表中的起止下标 (start, end)
            rel_deg_inv: 长度为 5 的列表，记录每种关系 r 下各节点入度倒数 1 / max(deg_r, 1) [N, 1]
            recorder:    细粒度 CUDA Event 计时记录器（关闭细粒度时为 None，零额外开销）
            keep_bool_mask: 若为 True，则复现 PyG 原始 `edge_type == r` 动态掩码切片
        """
        N, D = x.shape
        out = torch.zeros((N, self.out_channels), dtype=x.dtype, device=x.device)

        # 快速路径：不开启细粒度计时时直接无分支执行
        if recorder is None or not recorder.enabled:
            for r in range(self.num_relations):
                if not keep_bool_mask and rel_slices is not None:
                    s, e = rel_slices[r]
                    src = edge_index[0, s:e]
                    dst = edge_index[1, s:e]
                    edge_r = xe[s:e]
                else:
                    mask = edge_type == r
                    src = edge_index[0, mask]
                    dst = edge_index[1, mask]
                    edge_r = xe[mask]

                # Message: Gather 源点特征 + 边特征相加 + ReLU
                messages = F.relu(x[src] + edge_r)

                # Aggregation: 按目标节点累加并除以当前关系下的入度
                aggregated = torch.zeros((N, D), dtype=x.dtype, device=x.device)
                if src.numel() > 0:
                    aggregated.index_add_(0, dst, messages)
                    if not keep_bool_mask and rel_deg_inv is not None:
                        aggregated = aggregated * rel_deg_inv[r]
                    else:
                        ones = torch.ones((dst.size(0), 1), dtype=x.dtype, device=x.device)
                        deg = torch.zeros((N, 1), dtype=x.dtype, device=x.device).index_add_(0, dst, ones).clamp_min_(1.0)
                        aggregated = aggregated / deg

                # Combination: 乘当前关系专属矩阵并累加
                out = out + torch.matmul(aggregated, self.weight[r])

            # Root 自环分支与偏置
            out = out + torch.matmul(x, self.root) + self.bias
            return out

        # ==================== 细粒度剖析路径（Message / Aggregation / Combination） ====================
        for r in range(self.num_relations):
            if not keep_bool_mask and rel_slices is not None:
                s, e = rel_slices[r]
                src = edge_index[0, s:e]
                dst = edge_index[1, s:e]
                edge_r = xe[s:e]
            else:
                with recorder.record_span("Mask_Indexing"):
                    mask = edge_type == r
                    src = edge_index[0, mask]
                    dst = edge_index[1, mask]
                    edge_r = xe[mask]

            # 1. Message 阶段：源节点特征 Gather (x[src]) + 边特征逐元素相加 + ReLU 激活
            with recorder.record_span("Message"):
                x_neighbor = x[src]
                messages = F.relu(x_neighbor + edge_r)

            # 2. Aggregation 阶段：Scatter-Add 稀疏归约到目标顶点 + 入度均值归一化
            with recorder.record_span("Aggregation"):
                aggregated = torch.zeros((N, D), dtype=x.dtype, device=x.device)
                if src.numel() > 0:
                    aggregated.index_add_(0, dst, messages)
                    if not keep_bool_mask and rel_deg_inv is not None:
                        aggregated = aggregated * rel_deg_inv[r]
                    else:
                        ones = torch.ones((dst.size(0), 1), dtype=x.dtype, device=x.device)
                        deg = torch.zeros((N, 1), dtype=x.dtype, device=x.device).index_add_(0, dst, ones).clamp_min_(1.0)
                        aggregated = aggregated / deg

            # 3. Combination 阶段（关系变换部分）：稠密矩阵乘 aggregated @ W_r 并累加到输出
            with recorder.record_span("Combination"):
                out = out + torch.matmul(aggregated, self.weight[r])

        # 3. Combination 阶段（自环残差部分）：稠密矩阵乘 x @ W_root + bias
        with recorder.record_span("Combination"):
            out = out + torch.matmul(x, self.root) + self.bias

        return out


def softmax_by_destination(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """
    按目标节点 dst 与注意力头 head 分组执行边级 Softmax（对齐 TG-Pipeline.md 第 4.2 节方案 B）。
    scores: [E_r, H]
    dst:    [E_r]
    """
    if scores.numel() == 0:
        return scores
    heads = scores.shape[1]
    group_index = dst[:, None].expand(-1, heads)

    max_score = scores.new_full((num_nodes, heads), -1e9 if scores.dtype != torch.float16 else -1e4)
    max_score.scatter_reduce_(0, group_index, scores, reduce="amax", include_self=True)

    exp_score = (scores - max_score[dst]).exp()
    denominator = scores.new_zeros((num_nodes, heads))
    denominator.index_add_(0, dst, exp_score)

    return exp_score / (denominator[dst] + 1e-12)


class RGATEdgeConvProfile(nn.Module):
    """
    带边特征的关系图注意力网络算子（展开自 OFA `gp/nn/layer/pyg.py::RGATEdgeConv`）。
    默认 heads=8, d=96, aggr="sum", add_self_loops=False, share_att=False：
      - Message:     边线性投影 lin_edge(xe) + Gather 源点 x[src] + LeakyReLU 注意力打分 + 边级分组 Softmax 加权
      - Aggregation: aggr[dst] = sum_{e -> dst}(alpha_e * (x[src] + lin_edge(xe)))
      - Combination: out = sum_{r=0..4} (aggr_r @ W_r) + x @ W_root + bias
    """

    def __init__(
        self,
        in_channels: int = 768,
        out_channels: int = 768,
        num_relations: int = 5,
        heads: int = 8,
        share_att: bool = False,
    ):
        super().__init__()
        assert in_channels % heads == 0, "in_channels 必须能被 heads 整除"
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_relations = num_relations
        self.heads = heads
        self.head_dim = in_channels // heads
        self.share_att = share_att

        self.lin_edge = nn.Linear(in_channels, out_channels)
        att_rels = 1 if share_att else num_relations
        self.att = nn.Parameter(torch.empty(att_rels, heads, self.head_dim))
        self.weight = nn.Parameter(torch.empty(num_relations, in_channels, out_channels))
        self.root = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin_edge.weight)
        nn.init.zeros_(self.lin_edge.bias)
        nn.init.xavier_uniform_(self.att)
        nn.init.xavier_uniform_(self.weight)
        nn.init.xavier_uniform_(self.root)
        nn.init.zeros_(self.bias)

    def forward(
        self,
        x: torch.Tensor,
        xe: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        rel_slices: Optional[List[Tuple[int, int]]] = None,
        rel_deg_inv: Optional[List[torch.Tensor]] = None,
        recorder: Optional[LayerEventRecorder] = None,
        keep_bool_mask: bool = False,
    ) -> torch.Tensor:
        N, D = x.shape
        H, d = self.heads, self.head_dim
        out = torch.zeros((N, self.out_channels), dtype=x.dtype, device=x.device)

        if recorder is None or not recorder.enabled:
            node_heads = x.view(N, H, d)
            edge_heads = self.lin_edge(xe).view(-1, H, d)

            for r in range(self.num_relations):
                if not keep_bool_mask and rel_slices is not None:
                    s, e = rel_slices[r]
                    src = edge_index[0, s:e]
                    dst = edge_index[1, s:e]
                    eh_r = edge_heads[s:e]
                else:
                    mask = edge_type == r
                    src = edge_index[0, mask]
                    dst = edge_index[1, mask]
                    eh_r = edge_heads[mask]

                values = node_heads[src] + eh_r
                att_vec = self.att[0] if self.share_att else self.att[r]
                scores = (F.leaky_relu(values, negative_slope=0.01) * att_vec).sum(dim=-1)
                alpha = softmax_by_destination(scores, dst, N)
                messages = values * alpha.unsqueeze(-1)

                aggregated = torch.zeros((N, H, d), dtype=x.dtype, device=x.device)
                if src.numel() > 0:
                    aggregated.index_add_(0, dst, messages)
                out = out + torch.matmul(aggregated.view(N, D), self.weight[r])

            out = out + torch.matmul(x, self.root) + self.bias
            return out

        # ==================== 细粒度剖析路径（Message / Aggregation / Combination） ====================
        with recorder.record_span("Message"):
            node_heads = x.view(N, H, d)
            edge_heads = self.lin_edge(xe).view(-1, H, d)

        for r in range(self.num_relations):
            if not keep_bool_mask and rel_slices is not None:
                s, e = rel_slices[r]
                src = edge_index[0, s:e]
                dst = edge_index[1, s:e]
                eh_r = edge_heads[s:e]
            else:
                with recorder.record_span("Mask_Indexing"):
                    mask = edge_type == r
                    src = edge_index[0, mask]
                    dst = edge_index[1, mask]
                    eh_r = edge_heads[mask]

            # 1. Message 阶段：源节点 Gather + 注意力打分 + 分组 Softmax + 消息加权
            with recorder.record_span("Message"):
                values = node_heads[src] + eh_r
                att_vec = self.att[0] if self.share_att else self.att[r]
                scores = (F.leaky_relu(values, negative_slope=0.01) * att_vec).sum(dim=-1)
                alpha = softmax_by_destination(scores, dst, N)
                messages = values * alpha.unsqueeze(-1)

            # 2. Aggregation 阶段：按目标节点求和归约
            with recorder.record_span("Aggregation"):
                aggregated = torch.zeros((N, H, d), dtype=x.dtype, device=x.device)
                if src.numel() > 0:
                    aggregated.index_add_(0, dst, messages)
                aggregated_flat = aggregated.view(N, D)

            # 3. Combination 阶段：乘关系权重矩阵并累加
            with recorder.record_span("Combination"):
                out = out + torch.matmul(aggregated_flat, self.weight[r])

        with recorder.record_span("Combination"):
            out = out + torch.matmul(x, self.root) + self.bias

        return out
