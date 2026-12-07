# -*- coding: utf-8 -*-
"""
transformer_encoder.py
======================
第二段计算：展开式 Sentence-BERT（`multi-qa-distilbert-cos-v1`）在线顶点文本编码器。

严格遵循 TG-Pipeline.md 第 2 节：
  1. 词嵌入 (Word Embeddings) + 绝对位置嵌入 (Position Embeddings) -> LayerNorm
  2. 6 层相同的 Transformer Encoder Block：
     - 12 头自注意力 (Multi-Head Self-Attention, D=768, H=12, d_k=64) + 残差 LayerNorm
     - 前馈网络 FFN (768 -> 3072 -> GELU -> 768) + 残差 LayerNorm
  3. 掩码均值池化 (Masked Mean Pooling)：仅对真实非 PAD Token 求均值
  4. L2 单位超球面归一化 (L2 Normalization)：每行向量模长恒为 1.0

注：仅用于 Profiling 推理耗时，权重采用预初始化的 GPU 随机张量，不依赖联网下载 HuggingFace 模型。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class DistilBertLayer(nn.Module):
    """单层 DistilBERT Transformer Encoder（12 头自注意力 + FFN）。"""

    def __init__(self, dim: int = 768, num_heads: int = 12, ffn_dim: int = 3072):
        super().__init__()
        assert dim % num_heads == 0, "dim 必须能被 num_heads 整除"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        # 12 头自注意力线性映射层
        self.q_lin = nn.Linear(dim, dim)
        self.k_lin = nn.Linear(dim, dim)
        self.v_lin = nn.Linear(dim, dim)
        self.out_lin = nn.Linear(dim, dim)
        self.sa_layer_norm = nn.LayerNorm(dim, eps=1e-12)

        # 前馈全连接网络 (768 -> 3072 -> GELU -> 768)
        self.ffn_lin1 = nn.Linear(dim, ffn_dim)
        self.ffn_lin2 = nn.Linear(ffn_dim, dim)
        self.output_layer_norm = nn.LayerNorm(dim, eps=1e-12)

    def forward(self, x: torch.Tensor, key_mask: torch.Tensor) -> torch.Tensor:
        """
        参数:
            x:        [B, L, 768] 当前层序列隐状态
            key_mask: [B, 1, 1, L] 注意力屏蔽偏置（PAD 位置为大负数，有效位置为 0）
        返回:
            x_out:    [B, L, 768] 更新后的序列隐状态
        """
        B, L, D = x.shape
        H, d_k = self.num_heads, self.head_dim

        # 1. 多头自注意力 (Multi-Head Self-Attention)
        Q = self.q_lin(x).view(B, L, H, d_k).transpose(1, 2)        # [B, 12, L, 64]
        K = self.k_lin(x).view(B, L, H, d_k).transpose(1, 2)        # [B, 12, L, 64]
        V = self.v_lin(x).view(B, L, H, d_k).transpose(1, 2)        # [B, 12, L, 64]

        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # [B, 12, L, L]
        scores = scores + key_mask
        probs = F.softmax(scores, dim=-1)                           # [B, 12, L, L]
        context = torch.matmul(probs, V)                            # [B, 12, L, 64]
        context = context.transpose(1, 2).contiguous().view(B, L, D)

        attn_out = self.out_lin(context)                            # [B, L, 768]
        x = self.sa_layer_norm(x + attn_out)

        # 2. 前馈网络 (FFN: 768 -> 3072 -> GELU -> 768)
        ffn_hidden = F.gelu(self.ffn_lin1(x))                       # [B, L, 3072]
        ffn_out = self.ffn_lin2(ffn_hidden)                         # [B, L, 768]
        x = self.output_layer_norm(x + ffn_out)

        return x


class SentenceBertEncoder(nn.Module):
    """
    展开式 Sentence-BERT (`sentence-transformers/multi-qa-distilbert-cos-v1`) 编码器。
    输入当前 Prompt 子图内所有顶点的 Token ID 与 Attention Mask，在线编码输出 [N, 768] 归一化特征。
    """

    def __init__(
        self,
        vocab_size: int = 30522,
        max_position_embeddings: int = 512,
        dim: int = 768,
        num_layers: int = 6,
        num_heads: int = 12,
        ffn_dim: int = 3072,
        chunk_size: int = 256,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.dim = dim
        self.num_layers = num_layers
        self.num_heads = num_heads
        self.ffn_dim = ffn_dim
        self.chunk_size = chunk_size

        # 初始词嵌入与绝对位置嵌入
        self.word_embeddings = nn.Embedding(vocab_size, dim)
        self.position_embeddings = nn.Embedding(max_position_embeddings, dim)
        self.emb_layer_norm = nn.LayerNorm(dim, eps=1e-12)

        # 预先注册位置索引缓冲，避免在前向推理计时范围内动态生成 arange 张量
        self.register_buffer(
            "position_ids_buf",
            torch.arange(max_position_embeddings, dtype=torch.long).unsqueeze(0),
            persistent=False,
        )

        # 6 层 Transformer Encoder
        self.layers = nn.ModuleList(
            [DistilBertLayer(dim=dim, num_heads=num_heads, ffn_dim=ffn_dim) for _ in range(num_layers)]
        )

    def _encode_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """对单个分块 [B, L] 执行完整 6 层编码 + Masked Mean Pooling + L2 Norm。"""
        B, L = input_ids.shape
        pos_ids = self.position_ids_buf[:, :L]                      # [1, L]

        # 1. 嵌入相加与 LayerNorm
        x = self.word_embeddings(input_ids) + self.position_embeddings(pos_ids)
        x = self.emb_layer_norm(x)                                  # [B, L, 768]

        # 构造自注意力掩码偏置（兼容 FP16/BF16/FP32，防止 FP16 下 -1e9 溢出）
        mask_dtype = x.dtype
        neg_inf = -1e4 if mask_dtype == torch.float16 else -1e9
        key_mask = (1.0 - attention_mask.to(mask_dtype))[:, None, None, :] * neg_inf

        # 2. 依次穿过 6 层 Transformer Encoder
        for layer in self.layers:
            x = layer(x, key_mask)

        # 3. 掩码均值池化 (Masked Mean Pooling)
        mask_float = attention_mask.unsqueeze(-1).to(mask_dtype)    # [B, L, 1]
        sum_embeddings = (x * mask_float).sum(dim=1)                # [B, 768]
        token_counts = mask_float.sum(dim=1).clamp(min=1e-6)        # [B, 1]
        pooled = sum_embeddings / token_counts                      # [B, 768]

        # 4. L2 归一化（OFA 中 LLMModel.encode 统一输出标准化向量）
        sentence_embeddings = F.normalize(pooled, p=2, dim=1)       # [B, 768]
        return sentence_embeddings

    @torch.no_grad()
    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        对 Prompt 子图中的全部 N 个顶点进行在线 Sentence-BERT 编码。
        当单个子图顶点数 N <= chunk_size 时直接一次过完；若大 Batch 导致 N > chunk_size，按块切分执行。
        """
        num_nodes = input_ids.shape[0]
        if num_nodes <= self.chunk_size:
            return self._encode_batch(input_ids, attention_mask)

        outs = []
        for start in range(0, num_nodes, self.chunk_size):
            end = min(start + self.chunk_size, num_nodes)
            outs.append(self._encode_batch(input_ids[start:end], attention_mask[start:end]))
        return torch.cat(outs, dim=0)
