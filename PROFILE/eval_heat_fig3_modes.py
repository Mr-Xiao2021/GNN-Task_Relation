# -*- coding: utf-8 -*-
"""
eval_heat_fig3_modes.py
=======================
在 H100 GPU0 上按统一规范测量两阶段（全图顶点一次性编码 + 全量目标子图 GNN 推理）的 Transformer 与 GNN 耗时及占比：
  - 采样跳数  : 六大任务统一 2-hop (max_nodes_per_hop = 100)
  - 前端编码  : Transformer FP32 (batch_size = 64)，一次性编码全图 V 个唯一顶点
  - 后端 GNN  : RGCN 与 RGAT 均评测，统一开启 keep_bool_mask = True：
                * 六大任务统一测 GNN (batch_size = 4)
                * WN18RR 额外测一组 GNN (batch_size = 64)
  - 目标子图数: 节点分类取全图节点数 V；引文链路预测统一按去重无向边数处理 (Cora=5,278, PubMed=44,324)；WN18RR 取全量三元组 93,003。
  - 计时边界  : 所有随机权重与随机输入张量池均在计时前预分配在 GPU 显存中（0 生成开销混入计时）。
"""

import io
import json
import os
from typing import Dict, List
import numpy as np
import torch

from config import ALL_TASK_NAMES, TASK_SPECS
from dataset_loader import prepare_task_database
from ofa_model import OFAGNNModel
from prompt_graph import build_prompt_subgraph_batch
from run_profile import set_all_seeds
from transformer_encoder import SentenceBertEncoder

# 统一按全图节点数 / 无向边数确定的目标子图总数 M
UNDIRECTED_TARGET_SUBGRAPH_COUNTS: Dict[str, int] = {
    "cora_node": 2708,      # 全图节点数
    "cora_link": 5278,      # Cora 去重无向边数 (10556 / 2)
    "pubmed_node": 19717,   # 全图节点数
    "pubmed_link": 44324,   # PubMed 去重无向边数
    "arxiv": 169343,        # 全图节点数
    "WN18RR": 93003,        # WN18RR 全量三元组数 (train 86835 + valid 3034 + test 3134)
}


def measure_full_graph_tf_seconds(
    encoder: SentenceBertEncoder,
    gpu_token_ids: torch.Tensor,
    gpu_attn_mask: torch.Tensor,
    cpu_node_lens: np.ndarray,
    num_total_vertices: int,
    llm_batch_size: int = 64,
    device: torch.device = torch.device("cuda:0"),
    max_sample_vertices: int = 8192,
    warmup_batches: int = 12,
) -> float:
    """
    测量将原图全部 V 个唯一顶点一次性以 FP32 (batch_size=64) 编码的纯 GPU 总耗时（秒）。
    当 V <= max_sample_vertices 时 100% 全量实测；否则全图等距均匀抽样并按精确比例 V / N_sampled 折算。
    """
    V = num_total_vertices
    if V <= max_sample_vertices:
        sampled_indices = np.arange(V, dtype=np.int64)
    else:
        step = V / float(max_sample_vertices)
        sampled_indices = (np.arange(max_sample_vertices) * step).astype(np.int64)

    batches = []
    for s in range(0, len(sampled_indices), llm_batch_size):
        idx_np = sampled_indices[s : s + llm_batch_size]
        L_batch = int(cpu_node_lens[idx_np].max())
        idx_gpu = torch.from_numpy(idx_np).to(device=device, dtype=torch.long)
        ids_b = gpu_token_ids[idx_gpu, :L_batch]
        mask_b = gpu_attn_mask[idx_gpu, :L_batch]
        batches.append((ids_b, mask_b))

    torch.cuda.synchronize(device)

    for w in range(min(warmup_batches, len(batches))):
        b_ids, b_mask = batches[w % len(batches)]
        encoder(b_ids, b_mask)
    torch.cuda.synchronize(device)

    start_evt = torch.cuda.Event(enable_timing=True)
    end_evt = torch.cuda.Event(enable_timing=True)
    start_evt.record()
    for b_ids, b_mask in batches:
        encoder(b_ids, b_mask)
    end_evt.record()
    torch.cuda.synchronize(device)

    sampled_ms = start_evt.elapsed_time(end_evt)
    scale = float(V) / float(len(sampled_indices))
    return (sampled_ms * scale) / 1000.0


def measure_gnn_per_subgraph_ms(
    db,
    gnn_model: OFAGNNModel,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    num_hops: int = 2,
    keep_bool_mask: bool = True,
    num_batches: int = 60,
    warmup: int = 15,
    seed: int = 42,
) -> float:
    """
    测量统一 2-hop、keep_bool_mask=True 下，平均每张子图分摊的纯 GNN 推理耗时（ms / subgraph）。
    所有子图采样与随机特征索引均在计时器启动前准备完毕。
    """
    rng = np.random.default_rng(seed)
    queries = db.test_queries
    n_q = len(queries)

    prepared = []
    cursor = 0
    for _ in range(num_batches):
        q_batch = [queries[(cursor + k) % n_q] for k in range(batch_size)]
        cursor += batch_size
        sg = build_prompt_subgraph_batch(
            q_batch, db, device=device, dtype=dtype, num_hops=num_hops, max_nodes_per_hop=100, rng=rng
        )
        x_in = db.gpu_node_feat_pool[sg.node_pool_ids]
        prepared.append((x_in, sg))

    torch.cuda.synchronize(device)

    for w in range(warmup):
        xw, sgw = prepared[w % len(prepared)]
        gnn_model(
            x=xw,
            edge_index=sgw.edge_index,
            edge_type=sgw.edge_type,
            edge_attr=sgw.edge_attr,
            true_nodes_mask=sgw.true_nodes_mask,
            num_classes=db.spec.num_classes,
            eval_type=db.spec.eval_type,
            rel_slices=sgw.rel_slices,
            rel_deg_inv=sgw.rel_deg_inv,
            recorder=None,
            keep_bool_mask=keep_bool_mask,
        )
    torch.cuda.synchronize(device)

    s_evt = torch.cuda.Event(enable_timing=True)
    e_evt = torch.cuda.Event(enable_timing=True)
    s_evt.record()
    for x_in, sg in prepared:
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

    total_ms = s_evt.elapsed_time(e_evt)
    return total_ms / float(num_batches * batch_size)


def format_report(gpu_name: str, records: List[dict]) -> str:
    buf = io.StringIO()
    w = buf.write
    w("=" * 124 + "\n")
    w(f"  OFA 两阶段全局耗时与占比报告 (Transformer FP32 B=64 + 统一 2-Hop GNN keep_bool_mask=True) | GPU: {gpu_name}\n")
    w("  说明：引文链路任务统一按无向边数计 (Cora=5,278, PubMed=44,324)；GNN 默认 B=4，WN18RR 额外提供 B=64。\n")
    w("=" * 124 + "\n\n")

    for bb in ["rgcn", "rgat"]:
        w(f"【主干网络: {bb.upper()} (L=6, D=768, keep_bool_mask=True, 2-hop)】\n")
        w("-" * 124 + "\n")
        w(
            f"{'任务 (Task)':<16} | {'编码顶点数 V':>10} | {'目标子图数 M':>10} | {'GNN Batch':>9} | "
            f"{'Transformer(s)':>14} | {'单图GNN(ms)':>11} | {'GNN总时间(s)':>12} | {'端到端合计(s)':>13} | "
            f"{'TF占比':>8} | {'GNN占比':>8}\n"
        )
        w("-" * 124 + "\n")
        for rec in records:
            if rec["backbone"] != bb:
                continue
            label = rec["task"] if rec["gnn_batch"] == 4 else f"{rec['task']} (B64)"
            w(
                f"{label:<16} | {rec['V_nodes']:>10,d} | {rec['M_subgraphs']:>10,d} | {rec['gnn_batch']:>9d} | "
                f"{rec['tf_total_s']:>13.2f}s | {rec['gnn_per_sub_ms']:>9.3f}ms | "
                f"{rec['gnn_total_s']:>11.2f}s | {rec['total_s']:>12.2f}s | "
                f"{rec['tf_pct']:>7.1f}% | {rec['gnn_pct']:>7.1f}%\n"
            )
        w("-" * 124 + "\n\n")
    return buf.getvalue()


def main():
    set_all_seeds(42)
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    dtype = torch.float32
    gpu_name = torch.cuda.get_device_name(device)
    data_root = "/data1/xxr_data/GNN/GNN-Task_Relation"

    encoder = SentenceBertEncoder(chunk_size=256).to(device=device, dtype=dtype).eval()
    gnn_models = {
        bb: OFAGNNModel(in_dim=768, hidden_dim=768, num_layers=6, num_relations=5, backbone=bb, heads=8, jk_mode="last")
        .to(device=device, dtype=dtype)
        .eval()
        for bb in ["rgcn", "rgat"]
    }
    torch.cuda.synchronize(device)

    # 对共享同一底图的数据集 (Cora / Pubmed)，缓存全图顶点编码时间避免重复测量产生随机抽样微小抖动
    tf_cache_by_dset: Dict[str, float] = {}
    records: List[dict] = []

    for task_name in ALL_TASK_NAMES:
        spec = TASK_SPECS[task_name]
        db = prepare_task_database(
            spec=spec,
            data_root=data_root,
            device=device,
            dtype=dtype,
            enable_transformer=True,
            seed=42,
        )
        V = db.num_graph_nodes
        M = UNDIRECTED_TARGET_SUBGRAPH_COUNTS[task_name]

        if spec.dataset_dir_name not in tf_cache_by_dset:
            tf_s = measure_full_graph_tf_seconds(
                encoder=encoder,
                gpu_token_ids=db.gpu_token_ids,
                gpu_attn_mask=db.gpu_attn_mask,
                cpu_node_lens=db.cpu_token_lens[:V],
                num_total_vertices=V,
                llm_batch_size=64,
                device=device,
                max_sample_vertices=8192,
                warmup_batches=12,
            )
            tf_cache_by_dset[spec.dataset_dir_name] = tf_s
        else:
            tf_s = tf_cache_by_dset[spec.dataset_dir_name]

        gnn_batches_to_test = [4, 64] if task_name == "WN18RR" else [4]

        for bb in ["rgcn", "rgat"]:
            for g_bs in gnn_batches_to_test:
                n_batches = 30 if g_bs >= 64 else 60
                per_sub_ms = measure_gnn_per_subgraph_ms(
                    db=db,
                    gnn_model=gnn_models[bb],
                    device=device,
                    dtype=dtype,
                    batch_size=g_bs,
                    num_hops=2,
                    keep_bool_mask=True,
                    num_batches=n_batches,
                    warmup=15,
                    seed=42,
                )
                gnn_total_s = (M * per_sub_ms) / 1000.0
                tot_s = tf_s + gnn_total_s
                tf_pct = (tf_s / tot_s * 100.0) if tot_s > 0 else 0.0
                gnn_pct = (gnn_total_s / tot_s * 100.0) if tot_s > 0 else 0.0

                rec = {
                    "task": task_name,
                    "backbone": bb,
                    "V_nodes": V,
                    "M_subgraphs": M,
                    "gnn_batch": g_bs,
                    "tf_total_s": tf_s,
                    "gnn_per_sub_ms": per_sub_ms,
                    "gnn_total_s": gnn_total_s,
                    "total_s": tot_s,
                    "tf_pct": tf_pct,
                    "gnn_pct": gnn_pct,
                }
                records.append(rec)
                print(
                    f"[{task_name:<11} | {bb.upper()} | B={g_bs:>2d}] "
                    f"TF={tf_s:>6.2f}s | GNN={gnn_total_s:>6.2f}s ({per_sub_ms:.3f}ms/sub) | "
                    f"Ratio = {tf_pct:4.1f}% / {gnn_pct:4.1f}%"
                )

        del db
        torch.cuda.empty_cache()

    report_txt = format_report(gpu_name, records)
    print("\n" + report_txt)

    res_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "result")
    os.makedirs(res_dir, exist_ok=True)
    txt_out = os.path.join(res_dir, "heat_fig3_2hop_h100.txt")
    json_out = os.path.join(res_dir, "heat_fig3_2hop_h100.json")
    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(report_txt)
    with open(json_out, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)
    print(f"[已保存] {txt_out}")


if __name__ == "__main__":
    main()
