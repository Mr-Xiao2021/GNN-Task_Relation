# -*- coding: utf-8 -*-
"""
profiler.py
===========
OFA 三段式推理计时器与 GNN 细粒度计算/访存瓶颈（Roofline）剖析引擎。

提供两大评测流水线：
  1. `profile_three_stage_pipeline`（默认开启 Transformer）：
     严格按 `Item -> Prompt Subgraph 构建 -> Transformer 在线编码顶点 -> GNN 推理输出` 三段式执行，
     使用 CUDA Event 独立精确统计 Transformer 耗时与 GNN 耗时（排除所有随机张量生成开销）。

  2. `profile_gnn_fine_grained`（`--disable_transformer` 关闭 Transformer 单独测 GNN）：
     预先在计时范围外准备好子图与随机节点特征，单独剖析 GNN 内部细粒度阶段耗时占比：
       - 卷积层核心三阶段：`Message` / `Aggregation` / `Combination`（并重点统计 `Message + Combination`）
       - 外围阶段：`Input_Proj` / `Norm_Act_JK` / `MLP_Readout`
     同时结合子图真实平均规模 (N, E) 计算各阶段 FLOPs、理论访存字节数、算术强度 (FLOPs/Byte)、
     实测有效算力 (TFLOPS) 与等效带宽 (GB/s)，定量判定 GNN 究竟受限于计算瓶颈还是访存/延迟瓶颈。
"""

import time
from typing import Any, Dict, List, Tuple
import numpy as np
import torch

from dataset_loader import TaskGraphDatabase
from gnn_layers import LayerEventRecorder
from ofa_model import OFAGNNModel
from prompt_graph import PromptSubgraphBatch, build_prompt_subgraph_batch
from transformer_encoder import SentenceBertEncoder


def _make_query_batches(queries: list, batch_size: int, total_iters: int) -> List[list]:
    """从测试集查询列表中循环切分出 total_iters 个长度为 batch_size 的查询批次。"""
    batches = []
    n_q = len(queries)
    cursor = 0
    for _ in range(total_iters):
        batch = []
        for _ in range(batch_size):
            batch.append(queries[cursor % n_q])
            cursor += 1
        batches.append(batch)
    return batches


def profile_three_stage_pipeline(
    db: TaskGraphDatabase,
    encoder: SentenceBertEncoder,
    gnn_model: OFAGNNModel,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 1,
    num_hops: int = 2,
    max_nodes_per_hop: int = 100,
    warmup: int = 20,
    num_items: int = 100,
    keep_bool_mask: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    三段式在线推理全流程 Profiling：
      Stage 1: 待测 Item -> 采样 2-hop 邻居并拼装 Prompt Subgraph
      Stage 2: 对该 Prompt Subgraph 内所有顶点在线执行 6 层 Sentence-BERT 编码
      Stage 3: 送入 OFA GNN (llm_proj + L层 RGCN/RGAT + MLP) 得到分类打分
    """
    rng = np.random.default_rng(seed)
    total_iters = warmup + num_items
    query_batches = _make_query_batches(db.test_queries, batch_size, total_iters)

    subgraph_ms_list: List[float] = []
    transformer_ms_list: List[float] = []
    gnn_ms_list: List[float] = []

    node_counts: List[int] = []
    feat_node_counts: List[int] = []
    edge_counts: List[int] = []
    seq_lens: List[int] = []

    for it, q_batch in enumerate(query_batches):
        is_measured = it >= warmup

        # -------------------- 第一段：构建 Prompt 子图 --------------------
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        sg: PromptSubgraphBatch = build_prompt_subgraph_batch(
            q_batch,
            db,
            device=device,
            dtype=dtype,
            num_hops=num_hops,
            max_nodes_per_hop=max_nodes_per_hop,
            rng=rng,
        )
        torch.cuda.synchronize(device)
        t1 = time.perf_counter()
        stage1_ms = (t1 - t0) * 1000.0

        # 从预分配的 GPU Token 池按索引切出当前子图顶点的 Token ID 与 Attention Mask
        # 注意：此处仅做视图/索引读取，随机张量早已在预备阶段生成完毕
        L_sub = sg.max_token_len
        sub_input_ids = db.gpu_token_ids[sg.node_pool_ids, :L_sub]
        sub_attn_mask = db.gpu_attn_mask[sg.node_pool_ids, :L_sub]
        torch.cuda.synchronize(device)

        # -------------------- 第二段：Transformer 在线编码顶点 --------------------
        evt_tf_start = torch.cuda.Event(enable_timing=True)
        evt_tf_end = torch.cuda.Event(enable_timing=True)
        evt_gnn_start = torch.cuda.Event(enable_timing=True)
        evt_gnn_end = torch.cuda.Event(enable_timing=True)

        evt_tf_start.record()
        x_encoded = encoder(sub_input_ids, sub_attn_mask)  # [N, 768]
        evt_tf_end.record()

        # -------------------- 第三段：GNN 推理计算结果 --------------------
        evt_gnn_start.record()
        _pred, _logits = gnn_model(
            x=x_encoded,
            edge_index=sg.edge_index,
            edge_type=sg.edge_type,
            edge_attr=sg.edge_attr,
            true_nodes_mask=sg.true_nodes_mask,
            num_classes=db.spec.num_classes,
            eval_type=db.spec.eval_type,
            rel_slices=sg.rel_slices,
            rel_deg_inv=sg.rel_deg_inv,
            recorder=None,
            keep_bool_mask=keep_bool_mask,
        )
        evt_gnn_end.record()

        torch.cuda.synchronize(device)

        if is_measured:
            subgraph_ms_list.append(stage1_ms)
            transformer_ms_list.append(evt_tf_start.elapsed_time(evt_tf_end))
            gnn_ms_list.append(evt_gnn_start.elapsed_time(evt_gnn_end))
            node_counts.append(sg.num_nodes)
            feat_node_counts.append(sg.num_feat_nodes)
            edge_counts.append(sg.num_edges)
            seq_lens.append(L_sub)

    avg_sub = float(np.mean(subgraph_ms_list))
    avg_tf = float(np.mean(transformer_ms_list))
    avg_gnn = float(np.mean(gnn_ms_list))
    gpu_compute_total = avg_tf + avg_gnn
    e2e_total = avg_sub + gpu_compute_total

    return {
        "mode": "three_stage",
        "task": db.spec.name,
        "backbone": gnn_model.backbone,
        "batch_size": batch_size,
        "num_items_measured": num_items,
        "is_synthetic": db.is_synthetic,
        "avg_nodes": float(np.mean(node_counts)),
        "avg_feat_nodes": float(np.mean(feat_node_counts)),
        "avg_edges": float(np.mean(edge_counts)),
        "avg_max_seq_len": float(np.mean(seq_lens)),
        "subgraph_ms_mean": avg_sub,
        "subgraph_ms_p50": float(np.percentile(subgraph_ms_list, 50)),
        "transformer_ms_mean": avg_tf,
        "transformer_ms_std": float(np.std(transformer_ms_list)),
        "transformer_ms_p50": float(np.percentile(transformer_ms_list, 50)),
        "gnn_ms_mean": avg_gnn,
        "gnn_ms_std": float(np.std(gnn_ms_list)),
        "gnn_ms_p50": float(np.percentile(gnn_ms_list, 50)),
        "gpu_total_ms_mean": gpu_compute_total,
        "e2e_total_ms_mean": e2e_total,
        "transformer_pct_of_gpu": (avg_tf / gpu_compute_total * 100.0) if gpu_compute_total > 0 else 0.0,
        "gnn_pct_of_gpu": (avg_gnn / gpu_compute_total * 100.0) if gpu_compute_total > 0 else 0.0,
        "tf_to_gnn_ratio": (avg_tf / avg_gnn) if avg_gnn > 0 else 0.0,
    }


def _compute_gnn_roofline_metrics(
    avg_N: float,
    avg_E: float,
    batch_size: int,
    num_classes: int,
    hidden_dim: int,
    num_layers: int,
    backbone: str,
    jk_mode: str,
    elem_bytes: int,
    stage_ms: Dict[str, float],
    gpu_name: str = "",
) -> Dict[str, Dict[str, Any]]:
    """
    定量计算 GNN 各细粒度阶段的理论计算量 (FLOPs)、显存流量 (Bytes)、算术强度 (FLOPs/Byte)、
    实测有效算力 (TFLOPS) 与等效访存带宽 (GB/s)，用于判定计算瓶颈 vs 访存瓶颈。
    """
    N = avg_N
    E = avg_E
    D = float(hidden_dim)
    L = float(num_layers)
    M_cls = float(batch_size * num_classes)
    s = float(elem_bytes)

    # 1. Message 阶段
    if backbone == "rgcn":
        # RGCN Message: x[src] Gather + xe 相加 + ReLU (无权重矩阵乘！)
        msg_flops = L * (2.0 * E * D)
        # 读源节点 x[src] (E*D) + 读边特征 xe (E*D) + 写消息 messages (E*D) + 读边索引 src (E*8B)
        msg_bytes = L * (3.0 * E * D * s + E * 8.0)
        msg_op_desc = "Gather(x[src]) + Add(xe) + ReLU (纯向量/不规则访存，无GEMM)"
    else:
        # RGAT Message: lin_edge(xe) [GEMM] + Gather(x[src]) + LeakyReLU + 内积 + 分组Softmax + 加权
        msg_flops = L * (2.0 * E * D * D + 8.0 * E * D)
        msg_bytes = L * ((D * D + 9.0 * E * D) * s + 2.0 * E * 8.0)
        msg_op_desc = "lin_edge GEMM + Gather(x[src]) + Edge-Softmax + 加权"

    # 2. Aggregation 阶段
    if backbone == "rgcn":
        # 5 个关系的零张量初始化 + index_add_ 散射累加 + 入度倒数乘法
        aggr_flops = L * (E * D + 5.0 * N * D)
        # 读 messages (E*D) + 原子读写 aggregated + 5 次清零/归一化读写 + 读 dst 索引
        aggr_bytes = L * ((2.0 * E * D + 15.0 * N * D) * s + E * 8.0)
        aggr_op_desc = "index_add_(dst) 稀疏原子累加 + 入度均值归一化"
    else:
        aggr_flops = L * (E * D)
        aggr_bytes = L * ((2.0 * E * D + 10.0 * N * D) * s + E * 8.0)
        aggr_op_desc = "index_add_(dst) 稀疏求和归约"

    # 3. Combination 阶段
    # 每层 5 个关系矩阵乘 (aggregated @ W_r) + 1 个自环矩阵乘 (x @ W_root) = 每层 6 次 [N, D] x [D, D] GEMM！
    comb_flops = L * (6.0 * 2.0 * N * D * D + 6.0 * N * D)
    comb_weight_bytes = L * (6.0 * D * D * s)          # 仅读取 36 个 [768, 768] 权重矩阵的流量！
    comb_act_bytes = L * (18.0 * N * D * s)            # 读写激活张量的流量
    comb_bytes = comb_weight_bytes + comb_act_bytes
    comb_op_desc = f"每层 6 次 [N={N:.0f}, {int(D)}]x[{int(D)}, {int(D)}] 稠密 GEMM"

    # 4. Input_Proj (llm_proj: 分别对 x [N,768] 与 edge_attr [E,768] 调用两次独立线性投影)
    proj_flops = 2.0 * (N + E) * 768.0 * D
    proj_bytes = (2.0 * 768.0 * D + (N + E) * (768.0 + D)) * s

    # 5. Norm_Act_JK (L 次 BatchNorm1d + L-1 次 ReLU + 可选 JK 注意力)
    norm_flops = L * 5.0 * N * D + (4.0 * N * L * D if jk_mode == "none" else 0.0)
    norm_bytes = L * 4.0 * N * D * s + (3.0 * N * L * D * s if jk_mode == "none" else 0.0)

    # 6. MLP_Readout (D -> 2D -> D -> 1，仅作用在 B*C 个类别节点上)
    mlp_flops = 2.0 * M_cls * (D * 2.0 * D + 2.0 * D * D + D * 1.0)
    mlp_bytes = ((D * 2.0 * D + 2.0 * D * D + D) + M_cls * 8.0 * D) * s

    raw_specs = {
        "Message": (msg_flops, msg_bytes, msg_op_desc),
        "Aggregation": (aggr_flops, aggr_bytes, aggr_op_desc),
        "Combination": (comb_flops, comb_bytes, comb_op_desc),
        "Input_Proj": (proj_flops, proj_bytes, "点边共享线性投影 llm_proj"),
        "Norm_Act_JK": (norm_flops, norm_bytes, "BatchNorm1d + ReLU + JK"),
        "MLP_Readout": (mlp_flops, mlp_bytes, f"类别节点 MLP (仅 M={M_cls:.0f} 行)"),
    }

    # 根据当前 GPU 型号设定 FP32 计算受限有效算力判定阈值（V100 峰值 15.7 TF, A100 19.5 TF, H100 PCIe 51 TF）
    gpu_upper = gpu_name.upper()
    if "V100" in gpu_upper:
        compute_thresh_tf = 6.5
    elif "A100" in gpu_upper:
        compute_thresh_tf = 8.0
    else:
        compute_thresh_tf = 10.0

    analysis: Dict[str, Dict[str, Any]] = {}
    for name, (flops, nbytes, desc) in raw_specs.items():
        ms = stage_ms.get(name, 0.0)
        sec = ms / 1000.0
        ai = flops / max(nbytes, 1.0)
        eff_tflops = (flops / sec / 1e12) if sec > 0 else 0.0
        eff_bw_gbs = (nbytes / sec / 1e9) if sec > 0 else 0.0

        # 结合算术强度 (AI) 与实测有效算力综合判定瓶颈
        if ai < 2.0:
            bound_tag = "强访存/延迟受限 (Memory/Latency-Bound)"
        elif eff_tflops < compute_thresh_tf:
            bound_tag = "权重访存/小矩阵延迟受限 (Skinny-GEMM Memory-Bound)"
        else:
            bound_tag = "计算受限 (Compute-Bound)"

        analysis[name] = {
            "time_ms": ms,
            "gflops": flops / 1e9,
            "traffic_mb": nbytes / (1024.0 * 1024.0),
            "arithmetic_intensity": ai,
            "effective_tflops": eff_tflops,
            "effective_bw_gbs": eff_bw_gbs,
            "bound_diagnosis": bound_tag,
            "description": desc,
        }

    # 额外补充 Combination 阶段的纯权重读取占比，揭示单子图下为何 GEMM 也是访存受限
    analysis["Combination"]["weight_traffic_pct"] = (
        comb_weight_bytes / max(comb_bytes, 1.0) * 100.0
    )
    return analysis


def profile_gnn_fine_grained(
    db: TaskGraphDatabase,
    gnn_model: OFAGNNModel,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 1,
    num_hops: int = 2,
    max_nodes_per_hop: int = 100,
    warmup: int = 20,
    num_items: int = 100,
    keep_bool_mask: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    关闭 Transformer 单独剖析 GNN 的细粒度耗时占比与计算/访存瓶颈：
      1. 在计时开始之前，先把所有待测子图以及对应的随机 768 维节点特征 `x` 全部在 GPU 上准备完毕（0 生成开销入计时！）；
      2. 测量纯净整网 GNN 耗时 + 开启 `LayerEventRecorder` 测量各细粒度阶段耗时（Message / Aggregation / Combination 等）；
      3. 输出 `Message + Combination` vs `Aggregation` 占比以及 Roofline 算术强度与有效算力/带宽分析。
    """
    rng = np.random.default_rng(seed)
    query_batches = _make_query_batches(db.test_queries, batch_size, num_items)

    # 预构建待测子图与随机特征输入（完全在计时范围外！）
    prepared_inputs: List[Tuple[torch.Tensor, PromptSubgraphBatch]] = []
    for q_batch in query_batches:
        sg = build_prompt_subgraph_batch(
            q_batch,
            db,
            device=device,
            dtype=dtype,
            num_hops=num_hops,
            max_nodes_per_hop=max_nodes_per_hop,
            rng=rng,
        )
        x_rand = db.gpu_node_feat_pool[sg.node_pool_ids]
        prepared_inputs.append((x_rand, sg))

    torch.cuda.synchronize(device)

    # -------------------- 第一轮：纯净无插桩 GNN 整网总时间测量 --------------------
    for w in range(warmup):
        x_w, sg_w = prepared_inputs[w % len(prepared_inputs)]
        gnn_model(
            x=x_w,
            edge_index=sg_w.edge_index,
            edge_type=sg_w.edge_type,
            edge_attr=sg_w.edge_attr,
            true_nodes_mask=sg_w.true_nodes_mask,
            num_classes=db.spec.num_classes,
            eval_type=db.spec.eval_type,
            rel_slices=sg_w.rel_slices,
            rel_deg_inv=sg_w.rel_deg_inv,
            recorder=None,
            keep_bool_mask=keep_bool_mask,
        )
    torch.cuda.synchronize(device)

    clean_gnn_ms: List[float] = []
    for x_in, sg in prepared_inputs:
        s_evt = torch.cuda.Event(enable_timing=True)
        e_evt = torch.cuda.Event(enable_timing=True)
        s_evt.record()
        gnn_model(
            x=x_in,
            edge_index=sg.edge_index,
            edge_type=sg.edge_type,
            edge_attr=sg.edge_attr,
            true_nodes_mask=sg.true_nodes_mask,
            num_classes=db.spec.num_classes,
            eval_type=db.spec.eval_type,
            rel_slices=sg.rel_slices,
            rel_deg_inv=sg.rel_deg_inv,
            recorder=None,
            keep_bool_mask=keep_bool_mask,
        )
        e_evt.record()
        torch.cuda.synchronize(device)
        clean_gnn_ms.append(s_evt.elapsed_time(e_evt))

    # -------------------- 第二轮：细粒度 CUDA Event 阶段拆解测量 --------------------
    recorder = LayerEventRecorder(enabled=True)
    for w in range(warmup):
        recorder.clear()
        x_w, sg_w = prepared_inputs[w % len(prepared_inputs)]
        gnn_model(
            x=x_w,
            edge_index=sg_w.edge_index,
            edge_type=sg_w.edge_type,
            edge_attr=sg_w.edge_attr,
            true_nodes_mask=sg_w.true_nodes_mask,
            num_classes=db.spec.num_classes,
            eval_type=db.spec.eval_type,
            rel_slices=sg_w.rel_slices,
            rel_deg_inv=sg_w.rel_deg_inv,
            recorder=recorder,
            keep_bool_mask=keep_bool_mask,
        )
        torch.cuda.synchronize(device)

    stage_names = ["Input_Proj", "Message", "Aggregation", "Combination", "Norm_Act_JK", "MLP_Readout"]
    if keep_bool_mask:
        stage_names.insert(1, "Mask_Indexing")

    stage_samples: Dict[str, List[float]] = {k: [] for k in stage_names}

    for x_in, sg in prepared_inputs:
        recorder.clear()
        gnn_model(
            x=x_in,
            edge_index=sg.edge_index,
            edge_type=sg.edge_type,
            edge_attr=sg.edge_attr,
            true_nodes_mask=sg.true_nodes_mask,
            num_classes=db.spec.num_classes,
            eval_type=db.spec.eval_type,
            rel_slices=sg.rel_slices,
            rel_deg_inv=sg.rel_deg_inv,
            recorder=recorder,
            keep_bool_mask=keep_bool_mask,
        )
        # 整张图跑完后仅做一次同步，读取流上所有 CUDA Event 时间差
        torch.cuda.synchronize(device)
        iter_ms = recorder.collect_ms()
        for k in stage_names:
            stage_samples[k].append(iter_ms.get(k, 0.0))

    stage_mean_ms = {k: float(np.mean(v)) for k, v in stage_samples.items()}
    total_stages_ms = sum(stage_mean_ms.values())

    msg_ms = stage_mean_ms["Message"]
    aggr_ms = stage_mean_ms["Aggregation"]
    comb_ms = stage_mean_ms["Combination"]
    conv_core_ms = msg_ms + aggr_ms + comb_ms + stage_mean_ms.get("Mask_Indexing", 0.0)

    avg_nodes = float(np.mean([sg.num_nodes for _, sg in prepared_inputs]))
    avg_feat_nodes = float(np.mean([sg.num_feat_nodes for _, sg in prepared_inputs]))
    avg_edges = float(np.mean([sg.num_edges for _, sg in prepared_inputs]))
    avg_rel_edges = np.mean([sg.rel_edge_counts for _, sg in prepared_inputs], axis=0).tolist()

    elem_bytes = 2 if dtype in (torch.float16, torch.bfloat16) else 4
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else ""
    roofline = _compute_gnn_roofline_metrics(
        avg_N=avg_nodes,
        avg_E=avg_edges,
        batch_size=batch_size,
        num_classes=db.spec.num_classes,
        hidden_dim=gnn_model.hidden_dim,
        num_layers=gnn_model.num_layers,
        backbone=gnn_model.backbone,
        jk_mode=gnn_model.jk_mode,
        elem_bytes=elem_bytes,
        stage_ms=stage_mean_ms,
        gpu_name=gpu_name,
    )

    return {
        "mode": "gnn_fine_grained",
        "task": db.spec.name,
        "backbone": gnn_model.backbone,
        "batch_size": batch_size,
        "num_layers": gnn_model.num_layers,
        "hidden_dim": gnn_model.hidden_dim,
        "jk_mode": gnn_model.jk_mode,
        "num_items_measured": num_items,
        "is_synthetic": db.is_synthetic,
        "avg_nodes": avg_nodes,
        "avg_feat_nodes": avg_feat_nodes,
        "avg_edges": avg_edges,
        "avg_rel_edges": avg_rel_edges,
        "clean_gnn_total_ms": float(np.mean(clean_gnn_ms)),
        "clean_gnn_p50_ms": float(np.percentile(clean_gnn_ms, 50)),
        "instrumented_sum_ms": total_stages_ms,
        "stage_mean_ms": stage_mean_ms,
        "stage_pct_of_gnn": {
            k: (v / total_stages_ms * 100.0) if total_stages_ms > 0 else 0.0
            for k, v in stage_mean_ms.items()
        },
        "conv_core_ms": conv_core_ms,
        "conv_core_pct": {
            "Message": (msg_ms / conv_core_ms * 100.0) if conv_core_ms > 0 else 0.0,
            "Aggregation": (aggr_ms / conv_core_ms * 100.0) if conv_core_ms > 0 else 0.0,
            "Combination": (comb_ms / conv_core_ms * 100.0) if conv_core_ms > 0 else 0.0,
            "Message_plus_Combination": ((msg_ms + comb_ms) / conv_core_ms * 100.0) if conv_core_ms > 0 else 0.0,
            "Pure_GEMM_Combination": (comb_ms / conv_core_ms * 100.0) if conv_core_ms > 0 else 0.0,
            "Gather_Elem_Scatter_Msg_plus_Aggr": ((msg_ms + aggr_ms) / conv_core_ms * 100.0) if conv_core_ms > 0 else 0.0,
        },
        "roofline": roofline,
    }
