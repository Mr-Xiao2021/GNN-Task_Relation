# -*- coding: utf-8 -*-
"""
run_batch_sweep.py
==================
针对 GNN 细粒度剖析（关闭 Transformer），一次性遍历多个 Batch Size（默认 16, 32, 64, 128）、
全部六大任务（cora_node, cora_link, pubmed_node, pubmed_link, arxiv, WN18RR）以及 RGCN / RGAT 两种主干，
并将格式化报表分别输出至：
  result/rgcn/{h100|v100}/result.txt
  result/rgat/{h100|v100}/result.txt
"""

import argparse
import io
import json
import os
from typing import Dict, List
import torch

from config import ALL_TASK_NAMES, TASK_SPECS
from dataset_loader import prepare_task_database
from ofa_model import OFAGNNModel
from profiler import profile_gnn_fine_grained
from run_profile import resolve_dtype, set_all_seeds


def detect_gpu_tag(gpu_name: str) -> str:
    upper = gpu_name.upper()
    if "H100" in upper:
        return "h100"
    if "V100" in upper:
        return "v100"
    if "A100" in upper:
        return "a100"
    return upper.replace(" ", "_").lower()


def format_backbone_report(
    backbone: str,
    gpu_name: str,
    dtype_str: str,
    batch_sizes: List[int],
    results_by_task_bs: Dict[str, Dict[int, dict]],
) -> str:
    buf = io.StringIO()
    w = buf.write

    w("=" * 124 + "\n")
    w(f"  OFA GNN 细粒度多批次性能剖析报告 | 主干: {backbone.upper()} | 硬件: {gpu_name} | 精度: {dtype_str}\n")
    w(f"  测试批次列表 (Batch Sizes): {batch_sizes} | 层数 L=6, 维度 D=768, JK='last'\n")
    w("=" * 124 + "\n\n")

    # ==================== 第一部分：跨 Batch 总览对比表（重点观察单 Item 平摊耗时与算力饱和拐点） ====================
    w("【一、六大任务跨 Batch (16 / 32 / 64 / 128) 核心指标与卷积三阶段占比总表】\n")
    w("说明：\n")
    w("  - `Batch净耗时` 为跑完 1 个 Batch（含 B 个拼接子图）的总耗时；`单Item平摊 = Batch净耗时 / Batch`。\n")
    w("  - 若某 Batch 已充分掩盖 Kernel 启动延迟与权重读取开销，继续翻倍 Batch 时 `单Item平摊耗时` 将趋于稳定不再明显下降。\n")
    w("-" * 124 + "\n")
    w(
        f"{'任务 (Task)':<13} | {'Batch':>5} | {'平均点N':>8} | {'平均边E':>8} | "
        f"{'Batch净耗时':>10} | {'单Item平摊':>10} | "
        f"{'Message':>14} | {'Aggregation':>14} | {'Combination':>15} | "
        f"{'Comb算力':>9} | {'Aggr带宽':>10}\n"
    )
    w("-" * 124 + "\n")

    for task_name in ALL_TASK_NAMES:
        for bs in batch_sizes:
            r = results_by_task_bs[task_name][bs]
            c = r["conv_core_pct"]
            sm = r["stage_mean_ms"]
            clean_ms = r["clean_gnn_total_ms"]
            per_item_ms = clean_ms / float(bs)
            comb_tf = r["roofline"]["Combination"]["effective_tflops"]
            aggr_bw = r["roofline"]["Aggregation"]["effective_bw_gbs"]
            w(
                f"{task_name:<13} | {bs:>5d} | {r['avg_nodes']:>8.1f} | {r['avg_edges']:>8.1f} | "
                f"{clean_ms:>8.3f}ms | {per_item_ms:>8.4f}ms | "
                f"{sm['Message']:>6.3f}ms({c['Message']:>4.1f}%) | "
                f"{sm['Aggregation']:>6.3f}ms({c['Aggregation']:>4.1f}%) | "
                f"{sm['Combination']:>7.3f}ms({c['Combination']:>4.1f}%) | "
                f"{comb_tf:>7.2f}TF | {aggr_bw:>7.1f}GB/s\n"
            )
        w("-" * 124 + "\n")

    # ==================== 第二部分：逐任务、逐 Batch 完整全模块 Roofline 明细表 ====================
    w("\n\n【二、逐任务 × 逐 Batch 全模块（含外围层）Roofline 详细剖析】\n")
    for task_name in ALL_TASK_NAMES:
        w("\n" + "#" * 124 + "\n")
        w(f"# 任务: {task_name}  (主干: {backbone.upper()}, GPU: {gpu_name})\n")
        w("#" * 124 + "\n")
        for bs in batch_sizes:
            r = results_by_task_bs[task_name][bs]
            clean_ms = r["clean_gnn_total_ms"]
            per_item_ms = clean_ms / float(bs)
            rel_str = ", ".join([f"r{i}={cnt:.1f}" for i, cnt in enumerate(r["avg_rel_edges"])])
            w(
                f"\n>>> [{task_name} | {backbone.upper()} | Batch={bs}] "
                f"总节点 N={r['avg_nodes']:.1f} (N_feat={r['avg_feat_nodes']:.1f}), 总边数 E={r['avg_edges']:.1f} [{rel_str}]\n"
            )
            w(
                f"    Batch 纯净总耗时: {clean_ms:.3f} ms (P50: {r['clean_gnn_p50_ms']:.3f} ms) | "
                f"单 Item 平摊耗时: {per_item_ms:.4f} ms/item | 细粒度探针累计: {r['instrumented_sum_ms']:.3f} ms\n"
            )
            w("    " + "-" * 116 + "\n")
            w(
                f"    {'细粒度阶段':<14} | {'耗时(ms)':>8} | {'占GNN全网':>9} | {'理论计算量':>10} | "
                f"{'理论访存量':>10} | {'算术强度(FLOP/B)':>16} | {'实测算力':>10} | {'等效带宽':>10} | {'瓶颈属性判定'}\n"
            )
            w("    " + "-" * 116 + "\n")
            for stage_key in ["Input_Proj", "Message", "Aggregation", "Combination", "Norm_Act_JK", "MLP_Readout"]:
                rf = r["roofline"][stage_key]
                pct = r["stage_pct_of_gnn"].get(stage_key, 0.0)
                w(
                    f"    {stage_key:<14} | {rf['time_ms']:>8.3f} | {pct:>8.1f}% | "
                    f"{rf['gflops']:>8.3f}GF | {rf['traffic_mb']:>8.2f}MB | "
                    f"{rf['arithmetic_intensity']:>16.2f} | "
                    f"{rf['effective_tflops']:>7.2f}TF | {rf['effective_bw_gbs']:>7.1f}GB/s | "
                    f"{rf['bound_diagnosis']}\n"
                )
            w("    " + "-" * 116 + "\n")
            comb_rf = r["roofline"]["Combination"]
            c_pct = r["conv_core_pct"]
            w(
                f"    [卷积层内占比] Message: {c_pct['Message']:.1f}% | Aggregation: {c_pct['Aggregation']:.1f}% | "
                f"Combination: {c_pct['Combination']:.1f}% "
                f"(Combination 权重流量占比: {comb_rf['weight_traffic_pct']:.1f}%, 算术强度: {comb_rf['arithmetic_intensity']:.1f} FLOP/B)\n"
            )

    return buf.getvalue()


def main():
    parser = argparse.ArgumentParser(description="OFA GNN 多批次 (16, 32, 64, 128) 批量剖析导出工具")
    parser.add_argument("--data_root", type=str, default="/data1/xxr_data/GNN/GNN-Task_Relation")
    parser.add_argument("--batch_sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    parser.add_argument("--num_items", type=int, default=30, help="每个 Batch 配置正式测量的迭代批次数")
    parser.add_argument("--warmup", type=int, default=10, help="每个 Batch 配置的 GPU 预热批次数")
    parser.add_argument("--dtype", type=str, default="fp32", choices=["fp32", "fp16", "bf16"])
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--out_root", type=str, default="")
    parser.add_argument("--gpu_tag", type=str, default="", help="可选手动指定硬件目录名，如 h100 或 v100")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_all_seeds(args.seed)
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    dtype = resolve_dtype(args.dtype)
    gpu_name = torch.cuda.get_device_name(device)
    gpu_tag = args.gpu_tag if args.gpu_tag else detect_gpu_tag(gpu_name)

    base_dir = args.out_root if args.out_root else os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    backbones = ["rgcn", "rgat"]

    print(f"[Batch Sweep 启动] GPU: {gpu_name} (tag={gpu_tag}) | Batches={args.batch_sizes}")

    gnn_models = {
        bb: OFAGNNModel(in_dim=768, hidden_dim=768, num_layers=6, num_relations=5, backbone=bb, heads=8, jk_mode="last")
        .to(device=device, dtype=dtype)
        .eval()
        for bb in backbones
    }
    torch.cuda.synchronize(device)

    all_records: Dict[str, Dict[str, Dict[int, dict]]] = {
        bb: {t: {} for t in ALL_TASK_NAMES} for bb in backbones
    }

    for task_name in ALL_TASK_NAMES:
        spec = TASK_SPECS[task_name]
        db = prepare_task_database(
            spec=spec,
            data_root=args.data_root,
            device=device,
            dtype=dtype,
            enable_transformer=False,
            seed=args.seed,
        )
        print(f"\n=== 任务 `{task_name}` (待测样本总数: {len(db.test_queries):,}) ===")
        for bs in args.batch_sizes:
            for bb in backbones:
                res = profile_gnn_fine_grained(
                    db=db,
                    gnn_model=gnn_models[bb],
                    device=device,
                    dtype=dtype,
                    batch_size=bs,
                    num_hops=2,
                    max_nodes_per_hop=100,
                    warmup=args.warmup,
                    num_items=args.num_items,
                    seed=args.seed,
                )
                all_records[bb][task_name][bs] = res
                c = res["conv_core_pct"]
                per_item = res["clean_gnn_total_ms"] / float(bs)
                print(
                    f"  [{bb.upper():<4} | B={bs:>3d}] N={res['avg_nodes']:>7.1f}, E={res['avg_edges']:>7.1f} | "
                    f"Total={res['clean_gnn_total_ms']:>6.2f}ms ({per_item:.4f}ms/item) | "
                    f"Msg={c['Message']:>4.1f}%, Aggr={c['Aggregation']:>4.1f}%, Comb={c['Combination']:>4.1f}% | "
                    f"CombTF={res['roofline']['Combination']['effective_tflops']:.2f}"
                )
        del db
        torch.cuda.empty_cache()

    for bb in backbones:
        out_dir = os.path.join(base_dir, bb, gpu_tag)
        os.makedirs(out_dir, exist_ok=True)
        txt_path = os.path.join(out_dir, "result.txt")
        json_path = os.path.join(out_dir, "result.json")

        report_txt = format_backbone_report(
            backbone=bb,
            gpu_name=gpu_name,
            dtype_str=args.dtype,
            batch_sizes=args.batch_sizes,
            results_by_task_bs=all_records[bb],
        )
        with open(txt_path, "w", encoding="utf-8") as f:
            f.write(report_txt)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(all_records[bb], f, indent=2, ensure_ascii=False)
        print(f"[导出完成] {txt_path}")


if __name__ == "__main__":
    main()
