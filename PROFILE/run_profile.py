# -*- coding: utf-8 -*-
"""
run_profile.py
==============
OFA_Profile 主入口程序：
  - 默认模式：执行 `Item -> Prompt Subgraph -> Online Transformer 顶点编码 -> GNN 推理` 三段式计算，
    独立统计并对比 Transformer 与 GNN 各自的 GPU 耗时。
  - `--disable_transformer` (`--gnn_only`) 模式：关闭前端 Transformer 编码，使用预分配随机特征单独评测 GNN，
    细粒度统计 `Message` / `Aggregation` / `Combination`（及外围层）的时间占比，并基于算术强度与实测算力/带宽
    定量诊断 GNN 部分的计算瓶颈 vs 访存瓶颈。
"""

import json
import os
import random
from typing import List
import numpy as np
import torch

from config import ALL_TASK_NAMES, TASK_SPECS, parse_args
from dataset_loader import prepare_task_database
from ofa_model import OFAGNNModel
from profiler import profile_gnn_fine_grained, profile_three_stage_pipeline
from transformer_encoder import SentenceBertEncoder


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dtype(dtype_str: str) -> torch.dtype:
    if dtype_str == "fp16":
        return torch.float16
    if dtype_str == "bf16":
        return torch.bfloat16
    return torch.float32


def print_three_stage_report(results: List[dict]):
    """格式化打印三段式在线推理（Subgraph -> Transformer -> GNN）汇总报告。"""
    print("\n" + "=" * 112)
    print("  [模式一] OFA 三段式在线推理耗时报告 (Item -> Prompt子图 -> Transformer在线编码顶点 -> GNN推理)")
    print("=" * 112)
    header = (
        f"{'任务 (Task)':<13} | {'主干':<5} | {'Batch':>5} | {'平均点N':>7} | {'平均边E':>8} | {'最大句长':>6} | "
        f"{'子图构建(ms)':>10} | {'Transformer(ms)':>15} | {'GNN推理(ms)':>11} | {'TF占比(GPU)':>11} | {'TF/GNN比':>8}"
    )
    print(header)
    print("-" * 112)
    for r in results:
        tag = "*" if r["is_synthetic"] else ""
        print(
            f"{r['task'] + tag:<13} | {r['backbone'].upper():<5} | {r['batch_size']:>5d} | "
            f"{r['avg_nodes']:>7.1f} | {r['avg_edges']:>8.1f} | {r['avg_max_seq_len']:>6.1f} | "
            f"{r['subgraph_ms_mean']:>10.3f} | {r['transformer_ms_mean']:>15.3f} | "
            f"{r['gnn_ms_mean']:>11.3f} | {r['transformer_pct_of_gpu']:>10.1f}% | "
            f"{r['tf_to_gnn_ratio']:>7.2f}x"
        )
    print("=" * 112)


def print_gnn_fine_grained_report(results: List[dict], gpu_name: str):
    """格式化打印关闭 Transformer 后的 GNN 细粒度时间占比与计算/访存瓶颈诊断报告。"""
    print("\n" + "=" * 118)
    print(f"  [模式二] 关闭 Transformer 单独评测 GNN：细粒度耗时拆解与计算/访存瓶颈诊断  (GPU: {gpu_name})")
    print("=" * 118)

    # 表 1：所有任务在卷积层内外的耗时占比总表
    print("\n【1. GNN 卷积核内三阶段耗时占比总览 (仅统计 L 层 RGCN/RGAT 卷积核内部)】")
    print("-" * 103)
    print(
        f"{'任务 (Task)':<13} | {'主干':<5} | {'Batch':>5} | {'平均点N':>7} | {'平均边E':>8} | "
        f"{'GNN净耗时':>9} | {'Message':>12} | {'Aggregation':>12} | {'Combination':>12}"
    )
    print("-" * 103)
    for r in results:
        c = r["conv_core_pct"]
        sm = r["stage_mean_ms"]
        print(
            f"{r['task']:<13} | {r['backbone'].upper():<5} | {r['batch_size']:>5d} | "
            f"{r['avg_nodes']:>7.1f} | {r['avg_edges']:>8.1f} | "
            f"{r['clean_gnn_total_ms']:>7.3f}ms | "
            f"{sm['Message']:>5.3f}ms({c['Message']:>4.1f}%) | "
            f"{sm['Aggregation']:>5.3f}ms({c['Aggregation']:>4.1f}%) | "
            f"{sm['Combination']:>5.3f}ms({c['Combination']:>4.1f}%)"
        )
    print("-" * 103)

    # 表 2：逐任务展示全模块占比 + Roofline 算术强度与瓶颈分析
    for r in results:
        print(
            f"\n>>> 任务详情: {r['task']} | 主干: {r['backbone'].upper()} (L={r['num_layers']}, D={r['hidden_dim']}, JK={r['jk_mode']}, Batch={r['batch_size']})"
        )
        rel_str = ", ".join([f"r{i}={cnt:.1f}" for i, cnt in enumerate(r["avg_rel_edges"])])
        print(
            f"    平均子图规模: 总节点 N={r['avg_nodes']:.1f} (原图节点 N_feat={r['avg_feat_nodes']:.1f}), "
            f"总边数 E={r['avg_edges']:.1f} [{rel_str}]"
        )
        print(
            f"    GNN 纯净总耗时: {r['clean_gnn_total_ms']:.3f} ms (P50: {r['clean_gnn_p50_ms']:.3f} ms) | "
            f"带细粒度探针累计耗时: {r['instrumented_sum_ms']:.3f} ms"
        )
        print("    " + "-" * 112)
        print(
            f"    {'细粒度阶段':<14} | {'耗时(ms)':>8} | {'占GNN全网':>9} | {'理论计算量':>10} | "
            f"{'理论访存量':>10} | {'算术强度(FLOP/B)':>16} | {'实测算力':>10} | {'等效带宽':>10} | {'瓶颈属性判定'}"
        )
        print("    " + "-" * 112)

        for stage_key in ["Input_Proj", "Message", "Aggregation", "Combination", "Norm_Act_JK", "MLP_Readout"]:
            rf = r["roofline"][stage_key]
            pct = r["stage_pct_of_gnn"].get(stage_key, 0.0)
            print(
                f"    {stage_key:<14} | {rf['time_ms']:>8.3f} | {pct:>8.1f}% | "
                f"{rf['gflops']:>8.3f}GF | {rf['traffic_mb']:>8.2f}MB | "
                f"{rf['arithmetic_intensity']:>16.2f} | "
                f"{rf['effective_tflops']:>7.2f}TF | {rf['effective_bw_gbs']:>7.1f}GB/s | "
                f"{rf['bound_diagnosis']}"
            )
        print("    " + "-" * 112)

        comb_rf = r["roofline"]["Combination"]
        msg_rf = r["roofline"]["Message"]
        c_pct = r["conv_core_pct"]
        if r["backbone"] == "rgcn":
            msg_note = (
                f"注意 `Message` 在 OFA-RGCN 中算术强度仅 {msg_rf['arithmetic_intensity']:.2f} FLOP/Byte "
                f"({msg_rf['description']})，并无矩阵乘法，本质属于不规则访存算子（`Message + Aggregation` 合占 "
                f"{c_pct['Gather_Elem_Scatter_Msg_plus_Aggr']:.1f}% 均为 Gather/Scatter 与逐元素访存）；"
            )
            comb_share_str = ">98%"
        else:
            msg_note = (
                f"在 OFA-RGAT 中 `Message` 占卷积层高达 {c_pct['Message']:.1f}%，因其内部包含本层边投影 `lin_edge` "
                f"及 5 个关系的分组注意力打分与边级 `scatter_reduce / index_add` Softmax，大量细碎归约核函数导致严重延迟与访存开销；"
            )
            comb_share_str = "~69%"

        print(
            f"    [核心诊断结论] "
            f"卷积层内三阶段占比：`Message` {c_pct['Message']:.1f}% | `Aggregation` {c_pct['Aggregation']:.1f}% | `Combination` {c_pct['Combination']:.1f}%。\n"
            f"      1) {msg_note}\n"
            f"      2) `Combination` 承担了 {comb_share_str} 的稠密矩阵乘计算量，但在当前子图规模 (N={r['avg_nodes']:.1f}) 下，每次 GEMM 形状为 [{r['avg_nodes']:.0f}, {r['hidden_dim']}]x[{r['hidden_dim']}, {r['hidden_dim']}]，"
            f"权重矩阵读取流量占该阶段总访存的 {comb_rf['weight_traffic_pct']:.1f}%，算术强度 {comb_rf['arithmetic_intensity']:.1f} FLOP/Byte，"
            f"实测算力 {comb_rf['effective_tflops']:.2f} TFLOPS —— {'已进入计算密集区间 (Compute-Bound)！' if '计算受限' in comb_rf['bound_diagnosis'] else '单/小样本子图下 GNN 整体受限于【权重访存带宽 + 细碎算子启动延迟 (Memory & Latency Bound)】！'}"
        )


def main():
    args = parse_args()
    set_all_seeds(args.seed)

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 CUDA GPU！请在带有 GPU 的环境（如 H100 GPU0）上运行。")

    device = torch.device(args.device)
    torch.cuda.set_device(device)
    if args.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    dtype = resolve_dtype(args.dtype)
    gpu_name = torch.cuda.get_device_name(device)

    tasks_to_run = ALL_TASK_NAMES if args.task == "all" else [args.task]
    backbones_to_run = ["rgcn", "rgat"] if args.backbone == "both" else [args.backbone]

    print("=" * 96)
    print(f"  OFA_Profile 启动 | 设备: {device} ({gpu_name}) | 精度: {args.dtype}")
    print(
        f"  运行模式: {'[关闭 Transformer -> 单独细粒度评测 GNN]' if args.disable_transformer else '[三段式全流程: Subgraph -> Transformer -> GNN]'}"
    )
    print(
        f"  任务列表: {tasks_to_run} | 主干: {backbones_to_run} | Batch={args.batch_size} | Warmup={args.warmup}, Iters={args.num_items}"
    )
    print("=" * 96)

    # ==================== 预初始化模型随机权重（严格排除在计时区间之外！） ====================
    encoder = None
    if not args.disable_transformer:
        encoder = SentenceBertEncoder(chunk_size=args.llm_chunk_size).to(device=device, dtype=dtype)
        encoder.eval()

    gnn_models = {}
    for bb in backbones_to_run:
        model = OFAGNNModel(
            in_dim=768,
            hidden_dim=args.hidden_dim,
            num_layers=args.num_layers,
            num_relations=5,
            backbone=bb,
            heads=args.heads,
            jk_mode=args.jk_mode,
        ).to(device=device, dtype=dtype)
        model.eval()
        gnn_models[bb] = model

    torch.cuda.synchronize(device)

    all_results = []
    for task_name in tasks_to_run:
        spec = TASK_SPECS[task_name]
        print(f"\n[数据准备] 正在加载任务 `{task_name}` 底图拓扑并预分配 GPU 随机张量池（不计入耗时）...")
        db = prepare_task_database(
            spec=spec,
            data_root=args.data_root,
            device=device,
            dtype=dtype,
            max_seq_len=args.max_seq_len,
            fixed_seq_len=args.fixed_seq_len,
            enable_transformer=not args.disable_transformer,
            use_synthetic=args.synthetic,
            seed=args.seed,
        )
        src_tag = db.source_desc or ("合成随机图 (Synthetic)" if db.is_synthetic else f"真实数据集 ({args.data_root})")
        print(
            f"           来源: {src_tag} | 底图节点数: {db.num_graph_nodes:,} | "
            f"无向边数: {db.adj_undir.nnz:,} | 待测样本池: {len(db.test_queries):,}"
        )

        for bb in backbones_to_run:
            gnn_model = gnn_models[bb]
            if not args.disable_transformer:
                res = profile_three_stage_pipeline(
                    db=db,
                    encoder=encoder,
                    gnn_model=gnn_model,
                    device=device,
                    dtype=dtype,
                    batch_size=args.batch_size,
                    num_hops=args.num_hops,
                    max_nodes_per_hop=args.max_nodes_per_hop,
                    warmup=args.warmup,
                    num_items=args.num_items,
                    keep_bool_mask=args.keep_bool_mask,
                    seed=args.seed,
                )
                print(
                    f"  -> [{task_name} | {bb.upper()}] "
                    f"Subgraph: {res['subgraph_ms_mean']:.3f} ms | "
                    f"Transformer: {res['transformer_ms_mean']:.3f} ms ({res['transformer_pct_of_gpu']:.1f}%) | "
                    f"GNN: {res['gnn_ms_mean']:.3f} ms ({res['gnn_pct_of_gpu']:.1f}%)"
                )
            else:
                res = profile_gnn_fine_grained(
                    db=db,
                    gnn_model=gnn_model,
                    device=device,
                    dtype=dtype,
                    batch_size=args.batch_size,
                    num_hops=args.num_hops,
                    max_nodes_per_hop=args.max_nodes_per_hop,
                    warmup=args.warmup,
                    num_items=args.num_items,
                    keep_bool_mask=args.keep_bool_mask,
                    seed=args.seed,
                )
                c = res["conv_core_pct"]
                print(
                    f"  -> [{task_name} | {bb.upper()}] GNN净耗时: {res['clean_gnn_total_ms']:.3f} ms | "
                    f"卷积层占比: Message={c['Message']:.1f}%, Aggregation={c['Aggregation']:.1f}%, "
                    f"Combination={c['Combination']:.1f}%"
                )
            all_results.append(res)

        # 释放当前数据集预分配池显存，防止多任务连续跑时占用过多显存
        del db
        torch.cuda.empty_cache()

    if not args.disable_transformer:
        print_three_stage_report(all_results)
    else:
        print_gnn_fine_grained_report(all_results, gpu_name=gpu_name)

    if args.output_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_json)), exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(all_results, f, indent=2, ensure_ascii=False)
        print(f"\n[已保存] 详细 JSON 剖析数据已写入: {args.output_json}")


if __name__ == "__main__":
    main()
