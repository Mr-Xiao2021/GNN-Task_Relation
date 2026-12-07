# -*- coding: utf-8 -*-
"""
ofa_model.py
============
第三段完整推理网络：OFA 后端图神经网络（`BinGraphModel` / `BinGraphAttModel` 展开式重构）。

严格遵循 TG-Pipeline.md 第 4.1 ~ 4.4 节的四模块顺序推理架构：
  - 模块一 (Input_Proj)  : 点边共享线性层 `llm_proj(768 -> D)`；边特征 `xe` 只投影一次并在全部 L 层复用。
  - 模块二 (GNN Convs)   : L 层 `RGCNEdgeConv` 或 `RGATEdgeConv`（细粒度拆分为 Message / Aggregation / Combination）。
  - 模块三 (Norm_Act_JK) : 每层后接独立 `BatchNorm1d(D)`，仅前 L-1 层接 `ReLU`，末层不做 `ReLU`；
                           随后按 `jk_mode` 取末层 (`last`) 或跨层缩放点积注意力池化 (`none`)。
  - 模块四 (MLP_Readout) : 仅抠取 `true_nodes_mask` 标记的最后 B*C 个候选类别节点，
                           经共享 `MLP(D -> 2D -> D -> 1)` 打分输出预测结果。
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F

from gnn_layers import LayerEventRecorder, RGATEdgeConvProfile, RGCNEdgeConvProfile


class OFAGNNModel(nn.Module):
    """展开式重构的 OneForAll 图主干与分类读出模型。"""

    def __init__(
        self,
        in_dim: int = 768,
        hidden_dim: int = 768,
        num_layers: int = 6,
        num_relations: int = 5,
        backbone: str = "rgcn",
        heads: int = 8,
        jk_mode: str = "last",
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.num_relations = num_relations
        self.backbone = backbone
        self.jk_mode = jk_mode

        # 模块一：点边共享输入投影层 llm_proj (768 -> D)
        self.llm_proj = nn.Linear(in_dim, hidden_dim)

        # 模块二 & 三：L 层关系图卷积 + 每层独立的 BatchNorm1d
        convs = []
        bns = []
        for _ in range(num_layers):
            if backbone == "rgcn":
                convs.append(RGCNEdgeConvProfile(hidden_dim, hidden_dim, num_relations=num_relations))
            elif backbone == "rgat":
                convs.append(
                    RGATEdgeConvProfile(hidden_dim, hidden_dim, num_relations=num_relations, heads=heads)
                )
            else:
                raise ValueError(f"不支持的 GNN 主干类型: {backbone}")
            bns.append(nn.BatchNorm1d(hidden_dim))

        self.convs = nn.ModuleList(convs)
        self.bns = nn.ModuleList(bns)

        # 模块四：三层共享二分类打分器 MLP (D -> 2D -> D -> 1)
        self.mlp_lin1 = nn.Linear(hidden_dim, 2 * hidden_dim)
        self.mlp_bn1 = nn.BatchNorm1d(2 * hidden_dim)
        self.mlp_lin2 = nn.Linear(2 * hidden_dim, hidden_dim)
        self.mlp_bn2 = nn.BatchNorm1d(hidden_dim)
        self.mlp_lin3 = nn.Linear(hidden_dim, 1)

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_type: torch.Tensor,
        edge_attr: torch.Tensor,
        true_nodes_mask: torch.Tensor,
        num_classes: int,
        eval_type: str = "multiclass",
        rel_slices: Optional[list] = None,
        rel_deg_inv: Optional[list] = None,
        recorder: Optional[LayerEventRecorder] = None,
        keep_bool_mask: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        完整前向推理流程。
        当传入 `recorder` 且 `recorder.enabled=True` 时，细粒度记录各子模块 GPU 耗时。
        """
        fine = recorder is not None and recorder.enabled

        # ==================== 1. 点边共享线性投影 (Input_Proj) ====================
        if fine:
            with recorder.record_span("Input_Proj"):
                h0 = self.llm_proj(x)
                xe = self.llm_proj(edge_attr)
        else:
            h0 = self.llm_proj(x)
            xe = self.llm_proj(edge_attr)

        # ==================== 2 & 3. L 层消息传递 + BN/ReLU + JK ====================
        h = h0
        layer_outputs = [] if self.jk_mode == "none" else None

        for l in range(self.num_layers):
            h = self.convs[l](
                h,
                xe,
                edge_index,
                edge_type,
                rel_slices=rel_slices,
                rel_deg_inv=rel_deg_inv,
                recorder=recorder,
                keep_bool_mask=keep_bool_mask,
            )

            # 层间归一化与激活：前 L-1 层做 BN + ReLU，最后一层仅做 BN！
            if fine:
                with recorder.record_span("Norm_Act_JK"):
                    h = self.bns[l](h)
                    if l < self.num_layers - 1:
                        h = F.relu(h)
                    if layer_outputs is not None:
                        layer_outputs.append(h)
            else:
                h = self.bns[l](h)
                if l < self.num_layers - 1:
                    h = F.relu(h)
                if layer_outputs is not None:
                    layer_outputs.append(h)

        # 跨层融合 (Jumping Knowledge)
        if self.jk_mode == "last":
            node_emb = h
        else:
            if fine:
                with recorder.record_span("Norm_Act_JK"):
                    H_stack = torch.stack(layer_outputs, dim=1)               # [N, L, D]
                    query = h0.unsqueeze(1)                                   # [N, 1, D]
                    attn_scores = torch.bmm(query, H_stack.transpose(1, 2)) / math.sqrt(self.hidden_dim)
                    attn_weights = F.softmax(attn_scores, dim=-1)             # [N, 1, L]
                    node_emb = torch.bmm(attn_weights, H_stack).squeeze(1)    # [N, D]
            else:
                H_stack = torch.stack(layer_outputs, dim=1)
                query = h0.unsqueeze(1)
                attn_scores = torch.bmm(query, H_stack.transpose(1, 2)) / math.sqrt(self.hidden_dim)
                attn_weights = F.softmax(attn_scores, dim=-1)
                node_emb = torch.bmm(attn_weights, H_stack).squeeze(1)

        # ==================== 4. 类别节点提取与共享 MLP 打分 (MLP_Readout) ====================
        if fine:
            with recorder.record_span("MLP_Readout"):
                class_emb = node_emb[true_nodes_mask]                         # [B * C, D]
                z = F.relu(self.mlp_bn1(self.mlp_lin1(class_emb)))            # [B * C, 2D]
                z = F.relu(self.mlp_bn2(self.mlp_lin2(z)))                    # [B * C, D]
                logits = self.mlp_lin3(z).view(-1, num_classes)               # [B, C]
                if eval_type == "multiclass":
                    pred = torch.argmax(logits, dim=-1)
                else:
                    pred = F.softmax(logits, dim=-1)[:, 1]
        else:
            class_emb = node_emb[true_nodes_mask]
            z = F.relu(self.mlp_bn1(self.mlp_lin1(class_emb)))
            z = F.relu(self.mlp_bn2(self.mlp_lin2(z)))
            logits = self.mlp_lin3(z).view(-1, num_classes)
            if eval_type == "multiclass":
                pred = torch.argmax(logits, dim=-1)
            else:
                pred = F.softmax(logits, dim=-1)[:, 1]

        return pred, logits
