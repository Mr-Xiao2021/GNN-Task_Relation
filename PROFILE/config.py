# -*- coding: utf-8 -*-
"""
config.py
=========
OneForAll (OFA) 三段式在线推理与细粒度 GNN 性能剖析（Profiling）配置文件。

严格依据 TG-Pipeline.md（第 0 ~ 6 节）定义六大端到端推理任务的关键拓扑与模型超参数：
  - cora_node   : Cora 论文节点 7 分类 (2-hop, max=100, C=7)
  - cora_link   : Cora 共引链路存在性 2 分类 (85% 训练边底图, 2-hop, max=100, C=2)
  - pubmed_node : PubMed 论文节点 3 分类 (2-hop, max=100, C=3)
  - pubmed_link : PubMed 共引链路存在性 2 分类 (85% 训练边底图, 2-hop, max=100, C=2)
  - arxiv       : ogbn-arxiv 论文节点 40 分类 (2-hop, max=100, C=40)
  - WN18RR      : WordNet 知识图谱实体对 11 种语义关系分类 (训练三元组底图, 2-hop, max=100, C=11)
"""

import argparse
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TaskSpec:
    """单个推理任务的结构规格定义（对齐 TG-Pipeline.md 第 0 节速查表与第 1.2/1.3 节）。"""
    name: str                    # 任务标识名
    dataset_dir_name: str        # 对应数据集目录名 (Cora / Pubmed / arxiv / WN18RR)
    task_type: str               # "node_cls" | "cite_link" | "kg_link"
    num_classes: int             # 候选类别节点数 C
    num_hops: int                # K-hop 采样跳数（统一为 2）
    max_nodes_per_hop: int       # 每跳最大采样邻居数（默认 100）
    num_edge_text_feats: int     # 原图边特征库 ② 的向量条数（引文网=1，WN18RR=22）
    num_prompt_edge_feats: int   # 提示边特征库 ⑤ 的向量条数（引文网=1，WN18RR=3）
    eval_type: str               # "multiclass" | "binary_link_auc"
    synthetic_num_nodes: int     # 无真实数据集时的合成底图节点数
    synthetic_avg_deg: int       # 无真实数据集时的合成底图平均度数


# 六大标准任务注册表
TASK_SPECS: Dict[str, TaskSpec] = {
    "cora_node": TaskSpec(
        name="cora_node",
        dataset_dir_name="Cora",
        task_type="node_cls",
        num_classes=7,
        num_hops=2,
        max_nodes_per_hop=100,
        num_edge_text_feats=1,
        num_prompt_edge_feats=1,
        eval_type="multiclass",
        synthetic_num_nodes=2708,
        synthetic_avg_deg=4,
    ),
    "cora_link": TaskSpec(
        name="cora_link",
        dataset_dir_name="Cora",
        task_type="cite_link",
        num_classes=2,
        num_hops=2,
        max_nodes_per_hop=100,
        num_edge_text_feats=1,
        num_prompt_edge_feats=1,
        eval_type="binary_link_auc",
        synthetic_num_nodes=2708,
        synthetic_avg_deg=4,
    ),
    "pubmed_node": TaskSpec(
        name="pubmed_node",
        dataset_dir_name="Pubmed",
        task_type="node_cls",
        num_classes=3,
        num_hops=2,
        max_nodes_per_hop=100,
        num_edge_text_feats=1,
        num_prompt_edge_feats=1,
        eval_type="multiclass",
        synthetic_num_nodes=19717,
        synthetic_avg_deg=5,
    ),
    "pubmed_link": TaskSpec(
        name="pubmed_link",
        dataset_dir_name="Pubmed",
        task_type="cite_link",
        num_classes=2,
        num_hops=2,
        max_nodes_per_hop=100,
        num_edge_text_feats=1,
        num_prompt_edge_feats=1,
        eval_type="binary_link_auc",
        synthetic_num_nodes=19717,
        synthetic_avg_deg=4,
    ),
    "arxiv": TaskSpec(
        name="arxiv",
        dataset_dir_name="arxiv",
        task_type="node_cls",
        num_classes=40,
        num_hops=2,
        max_nodes_per_hop=100,
        num_edge_text_feats=1,
        num_prompt_edge_feats=1,
        eval_type="multiclass",
        synthetic_num_nodes=169343,
        synthetic_avg_deg=14,
    ),
    "WN18RR": TaskSpec(
        name="WN18RR",
        dataset_dir_name="WN18RR",
        task_type="kg_link",
        num_classes=11,
        num_hops=2,
        max_nodes_per_hop=100,
        num_edge_text_feats=22,
        num_prompt_edge_feats=3,
        eval_type="multiclass",
        synthetic_num_nodes=40943,
        synthetic_avg_deg=4,
    ),
}

ALL_TASK_NAMES: List[str] = list(TASK_SPECS.keys())


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(
        description="OFA 三段式在线推理 (Subgraph -> Transformer -> GNN) 与 GNN 细粒度计算/访存瓶颈剖析工具"
    )

    # 数据集与任务选项
    parser.add_argument(
        "--data_root",
        type=str,
        default="/data1/xxr_data/GNN/GNN-Task_Relation",
        help="OFA 数据集根目录（包含 data/ 与 cache_data/ 子目录）",
    )
    parser.add_argument(
        "--task",
        type=str,
        default="all",
        choices=ALL_TASK_NAMES + ["all"],
        help="指定评测任务名称，或设为 'all' 依次评测全部六大任务",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="强制使用合成随机图拓扑（无需本地数据集文件即可自测代码）",
    )

    # 核心模式开关：三段式全流程 vs 关闭 Transformer 单独细粒度测 GNN
    parser.add_argument(
        "--disable_transformer",
        "--gnn_only",
        dest="disable_transformer",
        action="store_true",
        help="关闭前端 Transformer 在线编码，使用预生成的随机节点特征单独测试 GNN，"
             "并开启 GNN 细粒度时间拆解（Message / Aggregation / Combination）与计算/访存瓶颈诊断",
    )
    parser.add_argument(
        "--keep_bool_mask",
        action="store_true",
        help="是否在每层 GNN 内保留原始 PyG 的 `edge_type == r` 布尔掩码动态切片（默认使用子图构建期预切片以消除 CPU-GPU 同步干扰）",
    )

    # 模型结构参数（对齐 OFA 默认配置）
    parser.add_argument(
        "--backbone",
        type=str,
        default="rgcn",
        choices=["rgcn", "rgat", "both"],
        help="GNN 主干算子类型：rgcn (RGCNEdgeConv) / rgat (RGATEdgeConv) / both (依次对比两者)",
    )
    parser.add_argument(
        "--num_layers",
        type=int,
        default=6,
        help="GNN 消息传递层数 L（单任务默认 6，e2e 联合配置可设为 7）",
    )
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=768,
        help="GNN 隐藏层特征维度 D（默认 768，与 Sentence-BERT 输出对齐）",
    )
    parser.add_argument(
        "--heads",
        type=int,
        default=8,
        help="RGAT 多头注意力头数 H（默认 8，每头维度 768/8=96）",
    )
    parser.add_argument(
        "--jk_mode",
        type=str,
        default="last",
        choices=["last", "none"],
        help="跨层融合模式：'last' 取最后一层输出 (BinGraphModel)；'none' 跨层注意力池化 (BinGraphAttModel)",
    )

    # Sentence-BERT (DistilBERT) 编码器参数
    parser.add_argument(
        "--max_seq_len",
        type=int,
        default=500,
        help="Sentence-BERT 最大截断 Token 长度（OFA 默认 max_length=500）",
    )
    parser.add_argument(
        "--fixed_seq_len",
        type=int,
        default=0,
        help="若 >0 则强制所有顶点使用固定 Token 序列长度；若 =0（默认）则按真实文本长度动态对齐到子图最长句长",
    )
    parser.add_argument(
        "--llm_chunk_size",
        type=int,
        default=256,
        help="在线 Transformer 编码单次最大并发顶点数（防大 batch 下显存溢出；单 item 子图通常 <250 个点一次跑完）",
    )

    # Profiling 采样与硬件选项
    parser.add_argument(
        "--batch_size",
        type=int,
        default=1,
        help="每次送入三段式推理的待测 item 个数（默认 1，即单个 item 独立构成 Prompt 子图在线推理）",
    )
    parser.add_argument(
        "--num_hops",
        type=int,
        default=2,
        help="子图采样跳数 K（默认 2）",
    )
    parser.add_argument(
        "--max_nodes_per_hop",
        type=int,
        default=100,
        help="子图每跳最大保留邻居数（默认 100）",
    )
    parser.add_argument(
        "--num_items",
        type=int,
        default=100,
        help="正式计时的迭代次数（每个迭代包含 batch_size 个待测 item）",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="正式计时前的 GPU 预热迭代次数（消除首次 CUDA Kernel 编译/Cache 冷启动误差）",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="fp32",
        choices=["fp32", "fp16", "bf16"],
        help="推理浮点精度（OFA 默认为 fp32）",
    )
    parser.add_argument(
        "--tf32",
        action="store_true",
        help="在 fp32 模式下启用 NVIDIA Hopper/Ampere TensorCore TF32 加速（PyTorch 默认关闭）",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="运行设备（默认使用 GPU0 即 cuda:0）",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，保证采样子图与计时可复现",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default="",
        help="可选：将完整剖析统计结果导出至指定 JSON 文件路径",
    )

    return parser.parse_args()
