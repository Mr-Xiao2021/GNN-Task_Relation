# Lab 3：RGAT GNN A8W8

与本目录 RGCN 实验使用完全相同的 FP32 Transformer 输出、固定测试子图、顺序和 batch size，改用 `run/rgat_train/runs/rgat-six-20261119-234941/<task>/best_model.pt` 的六个 RGAT 模型。Transformer **复用 `run/mix_precision_exp/fp32/` 缓存，不重新编码文本**。

架构为 6 层、768 维、5 种结构关系、8 个注意力头、每头 96 维、`JK=last`、`share_att=False`、`add_self_loops=False`。最终仍读取各 class node，经 MLP 输出分类分数；NOI 是图内消息传递节点。

## 量化范围

- 主模式 `a8w8_row`：数学 `X[N,Din] @ W[Din,Dout]` 的 X 每行一尺度、W 每个输出列一尺度。对称 absmax，整数范围 `[-127,127]`，无重训或标签参与的校准。
- 共享节点/边输入投影、各层 `lin_edge`、所有关系矩阵、root 矩阵、分类 MLP 均为 A8/W8 操作数。
- 注意力临时表示为 `[E,8,96]`，A8 前展平成 `[E,768]`，确保仍是每条边的完整向量一尺度。聚合后的顶点同理。
- 注意力参数 `att[R,8,96]` 对每种关系、每个 head 独立取 96 维 absmax；每个向量是数学 `[96,1]` 点积的一列 W，同样执行 W8。
- leaky-ReLU 后注意力输入、加权消息、sum 聚合结果和各层 BN/ReLU 输出均执行 A8。保留原 RGAT 的 value 路径 `(x_j + edge_attr) * alpha` 和按目标节点、关系、head 分组的 softmax。
- BN、bias、累加、attention scores、softmax 概率及最终 logits 保留 FP32。**采用 QDQ 精度模拟，不运行 INT8 内核或测量部署加速。**

核心位置为 `rgat_model.py` 的 `edge_activation`、`QuantizedRGATEdgeConv._attention_weights`、`forward/message`。共同的逐行/逐列 QDQ、输入投影和分类 MLP 复用 `model.py`。已有 RGCN 源文件和结果均不更改，以保留其 manifest 哈希。

## 运行

在仓库根目录执行：

```bash
# 后台完整六任务；立即返回 PID、日志位置
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/rgat_run.py \
  --device cuda:1 --launch

# 前台完整六任务，默认输出 results/rgat_main
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/rgat_run.py --device cuda:1

# 六任务首 batch 检查
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/rgat_run.py \
  --device cuda:1 --max-batches 1 --output run/mix_precision_exp/lab3/results/rgat_smoke_check

# 模型及注意力量化语义测试
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/test_rgat_model.py

# 完成后生成 PNG/PDF 图
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/rgat_plot.py
```

所有输出均限制在 lab3 子目录。完整测试必须与固定图历史 RGAT 基线正确数完全一致，Link AUC 误差不超过 `1e-6` 才会发布结果。训练结束时另一次随机采样的 test score 不用作此处基线。
代码或配置改变后需指定新的输出目录；相同 manifest 的完整任务可直接跳过。后台进程的命令、PID 和绝对输出目录记录在 `launch.json`，后台异常写入总 `status.json` 和日志。

历史数值也已与 `lab1/topotask_quant/rgat/results/summary.csv` 的 `baseline_accuracy_pct` 对照；六任务的基线、checkpoint SHA256 和固定采样 SHA256 均一致。

| 任务 | 测试查询 | 固定图 RGAT FP32 正确数 |
|---|---:|---:|
| cora_node | 2,068 | 1,498 |
| cora_link | 1,056 | 938 |
| pubmed_node | 19,157 | 14,030 |
| pubmed_link | 8,866 | 8,420 |
| arxiv | 48,603 | 35,439 |
| wn18rr | 3,134 | 3,077 |

查看 `results/rgat_main/status.json`、`console.log` 和 `tasks/<task>/status.json`。完整结果保存在 `summary.csv`、`comparison.md`，逐样本 logits 和标签在各任务 `predictions.pt`，输入、权重、代码哈希在 `manifest.json`。同样记录 Accuracy/AUC、准确率下降百分点、预测一致率、正确与错误的双向翻转数及 logit 误差；默认用 0.5 pp 作为报告阈值。

## 2026-11-29 完整结果

GPU 1（NVIDIA H100 PCIe），Torch 2.1.2，关闭 TF32；82,884 条查询全部完成，六项重算 FP32 正确数与历史基线完全一致。

| Task | 历史及本次 FP32 (%) | A8W8 (%) | Accuracy 下降 (pp) | 预测一致率 (%) |
|---|---:|---:|---:|---:|
| cora_node | 72.4371 | 72.6789 | -0.2418 | 98.1141 |
| cora_link | 88.8258 | 88.9205 | -0.0947 | 99.9053 |
| pubmed_node | 73.2369 | 73.2474 | -0.0104 | 99.3318 |
| pubmed_link | 94.9695 | 94.9808 | -0.0113 | 99.8985 |
| arxiv | 72.9153 | 72.8453 | +0.0700 | 99.3210 |
| wn18rr | 98.1812 | 98.1812 | +0.0000 | 100.0000 |

最大 Accuracy 下降为 Arxiv 的 0.06995 pp，WN18RR 的类别预测与 FP32 完全一致，六项均满足预设 0.5 pp 的 Accuracy 下降阈值。两项 Link 的 AUC 另见完整 CSV；该阈值只约束 Accuracy。

新增 7 项模型/注意力量化语义测试全部通过；真实 Cora 固定 batch 的 FP32 输出与原 RGAT 最大绝对 logit 误差为 0，六项权重严格加载。独立指标与输入完整性审计见 [verification.json](results/rgat_main/verification.json)。

结果：[comparison.md](results/rgat_main/comparison.md) · [CSV](results/rgat_main/summary.csv) · [PNG](results/rgat_main/figures/rgat_fp32_vs_gnn_a8w8.png) · [PDF](results/rgat_main/figures/rgat_fp32_vs_gnn_a8w8.pdf)。
