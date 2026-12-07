# -*- coding: utf-8 -*-
"""
export_compact_topo.py
======================
从已有 OFA `cache_data/<Dataset>/ST/processed/` 中提取脱离 PyG 版本依赖的纯 NumPy 紧凑真实拓扑与句长包（`.npz`）。

解决痛点：
  当把 `OFA_Profile` 迁移到未准备数百 MB/GB 原始数据集与向量缓存的新机器（如 n15）时，
  实际上在线三段式 Profiling 只需要各数据集的：
    1. 真实底图边表 `edge_index`（以及 WN18RR 的关系编号 `edge_types`）
    2. 真实测试集划分索引（`test_idx` 或 `test_pairs`）
    3. 各顶点的真实英文文本分词长度分布（无需保存沉重的 768 维离线浮点特征矩阵！）
  四个数据集（Cora / Pubmed / arxiv / WN18RR）全部打包压缩后仅约 6~8 MB，
  且纯 NumPy 格式彻底消除了不同机器间 `torch_geometric` 版本不一致的反序列化报错。
"""

import argparse
import os
import numpy as np
import torch

from dataset_loader import _estimate_token_lengths


def export_dataset(data_root: str, out_dir: str, dset_name: str, max_seq_len: int = 500):
    proc_dir = os.path.join(data_root, "cache_data", dset_name, "ST", "processed")
    gd_path = os.path.join(proc_dir, "geometric_data_processed.pt")
    txt_path = os.path.join(proc_dir, "texts.pkl")
    side_path = os.path.join(proc_dir, "data.pt")

    data, _ = torch.load(gd_path, map_location="cpu", weights_only=False)
    texts = torch.load(txt_path, map_location="cpu", weights_only=False)
    side = torch.load(side_path, map_location="cpu", weights_only=False) if os.path.exists(side_path) else None

    edge_index = data.edge_index.cpu().numpy().astype(np.int32)
    num_nodes = len(texts[0])
    node_lens = _estimate_token_lengths(texts[0], max_seq_len).astype(np.int16)

    out_path = os.path.join(out_dir, f"{dset_name}.npz")

    if dset_name in ("Cora", "Pubmed"):
        test_idx = torch.nonzero(data.test_masks[0], as_tuple=True)[0].cpu().numpy().astype(np.int32)
        noi_lens = _estimate_token_lengths(texts[2], max_seq_len).astype(np.int16)
        cls_lens = _estimate_token_lengths(texts[3], max_seq_len).astype(np.int16)
        np.savez_compressed(
            out_path,
            num_nodes=np.int32(num_nodes),
            edge_index=edge_index,
            test_idx=test_idx,
            node_lens=node_lens,
            noi_lens=noi_lens,
            cls_lens=cls_lens,
        )
    elif dset_name == "arxiv":
        test_idx = np.asarray(data.split["test"], dtype=np.int32)
        noi_lens = _estimate_token_lengths(texts[2][:1], max_seq_len).astype(np.int16)
        cls_lens = _estimate_token_lengths(texts[3][:40], max_seq_len).astype(np.int16)
        np.savez_compressed(
            out_path,
            num_nodes=np.int32(num_nodes),
            edge_index=edge_index,
            test_idx=test_idx,
            node_lens=node_lens,
            noi_lens=noi_lens,
            cls_lens=cls_lens,
        )
    elif dset_name == "WN18RR":
        edge_types = data.edge_types.cpu().numpy().astype(np.int16)
        test_pairs = np.asarray(side[0]["test"][0], dtype=np.int32)
        noi_lens = _estimate_token_lengths(texts[4][:1], max_seq_len).astype(np.int16)
        cls_lens = _estimate_token_lengths(texts[2][:11], max_seq_len).astype(np.int16)
        np.savez_compressed(
            out_path,
            num_nodes=np.int32(num_nodes),
            edge_index=edge_index,
            edge_types=edge_types,
            test_pairs=test_pairs,
            node_lens=node_lens,
            noi_lens=noi_lens,
            cls_lens=cls_lens,
        )
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"[导出完成] {dset_name:<8} -> {out_path} ({size_kb:,.1f} KB)")


def main():
    parser = argparse.ArgumentParser(description="导出紧凑型真实图拓扑与句长数据包 (.npz)")
    parser.add_argument("--data_root", type=str, default="/data1/xxr_data/GNN/GNN-Task_Relation")
    parser.add_argument("--out_dir", type=str, default="./compact_topo_cache")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for d in ["Cora", "Pubmed", "arxiv", "WN18RR"]:
        export_dataset(args.data_root, args.out_dir, d)


if __name__ == "__main__":
    main()
