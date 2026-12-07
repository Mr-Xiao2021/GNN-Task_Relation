# Lab 3：Transformer FP32，GNN 逐顶点 A8W8

验证六任务已有 **RGCN** 最佳权重在推理时量化为 A8W8 后的准确率变化。无需重训、无需用测试集选量化参数。所有新增代码、实验输出和运行缓存均位于本目录，其他实验文件只读。

## 主实验定义

对数学乘法 `X[N, Din] @ W[Din, Dout]`：

- **A8：X 每个顶点一行独立尺度**，沿特征维取绝对值最大值。
- **W8：W 每个输出列独立尺度**，沿输入维取绝对值最大值。RGCN 每种关系的权重独立计算尺度；`nn.Linear.weight` 存成 `[Dout, Din]`，因此对应其存储布局中的每行。
- 有符号对称范围 `[-127,127]`，`scale = absmax / 127`，四舍五入、裁剪、反量化。全零向量保持零。激活动态取尺度，权重尺度固定，未使用标签或校准数据。

`model.py` 中 `a8w8_row` 为主实验，`a8w8_tensor` 为可选的整张量共享激活尺度对照。二者权重量化方式相同。

Transformer 保持原 FP32：使用既有 ST/FP32 输出缓存，校验文件及编码配置身份哈希，不加载任何 Transformer 量化缓存。离线复用已编码的输出，只改变 GNN 数值精度，从而隔离 GNN 的影响。

GNN 量化覆盖共享节点/边输入投影、全部六层 RGCN 的关系和 root 矩阵、ReLU 消息、mean 聚合结果、BN/ReLU 后的逐层顶点向量，以及类别节点 MLP。原生顶点、NOI、类别节点、所有边均执行相同量化；矩阵乘的两个操作数均经过 A8/W8。bias、BN、累加和最后的分类 logits 保持 FP32；未折叠 BN。

这是 **QDQ 精度模拟**：量化值反量化为 FP32 后执行运算。它验证上述量化方案的任务准确率，不测整数内核速度，也不代表特定硬件的定点累加或定点重缩放结果。

## 保持原模型和测试输入

每个节点在 GNN 中是一行向量；六个默认 checkpoint 为 6 层、768 维、5 种边类型、`JK=last`。图内有一个 NOI，但实际最终读出的是 `true_nodes_mask` 选中的各个 **class node**，再由 MLP 给每个类别一个 logit；本实验完整保留这个结构。

`data.py` 独立读取 `lab1/select_quant/inputs/<task>/` 的固定子图，并严格核验 checkpoint、vertices、FP32 特征和全部子图文件的 SHA256。与 `lab1/topotask_quant` 使用相同的 FP32 基线与测试查询：

| Task | 测试查询数 | Batch size | 历史 FP32 正确数 |
|---|---:|---:|---:|
| cora_node | 2,068 | 4 | 1,373 |
| cora_link | 1,056 | 8 | 864 |
| pubmed_node | 19,157 | 8 | 14,017 |
| pubmed_link | 8,866 | 8 | 8,253 |
| arxiv | 48,603 | 8 | 34,957 |
| wn18rr | 3,134 | 8 | 3,055 |

三个模式在完全相同的固定子图、查询顺序和 batch 上推理，均为 `eval()` + `no_grad()`，关闭 TF32。完整实验先重算 FP32；正确数必须与历史记录完全一致，Link AUC 绝对误差不得超过 `1e-6`，否则报错。Accuracy 按整个测试集逐样本计算，Link AUC 使用全测试集 `softmax(logits)[:,1]`。WN18RR 是 11 类关系预测。

这也在本目录内解决了前次 review 的两个运行问题：数据适配和模型不再依赖已删除的 `run.qat`，设备直接传给新模型，不经过会先占用 `cuda:0` 的旧 `SentenceEncoder`。Arxiv 直接重放本地子图和文本向量，运行时无需联网。旧的 `run/eval` 文件未修改。

## 运行

在仓库根目录执行：

```bash
# 六任务完整 FP32 + 逐顶点 A8W8；默认输出 lab3/results/main
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/run.py --device cuda:0

# 单任务，或额外比较整张量激活尺度
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/run.py \
  --tasks cora_node --modes a8w8_row a8w8_tensor --device cuda:0 \
  --output run/mix_precision_exp/lab3/results/scale_comparison

# 独立 FP32 推理入口
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/run.py \
  --modes fp32 --device cpu --output run/mix_precision_exp/lab3/results/fp32_cpu

# 小规模检查；前缀样本结果只用于检查运行，不判断准确率
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/run.py \
  --device cuda:0 --max-batches 1 --output run/mix_precision_exp/lab3/results/smoke

# 语义检查：真实模型对照、六权重严格加载、量化轴和极值等
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/test_model.py
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/test_metrics.py

# 完整结果生成六任务准确率、下降百分点图（PNG/PDF）
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab3/plot.py
```

`--output` 必须位于 lab3 内。完整任务已完成时可重用同一命令跳过；输入、代码或配置发生变化时要求指定新的输出目录。中断的任务会从该任务开头重跑。显式 `--device cpu` 不访问 GPU。

## 输出和判读

- `results/main/comparison.md`：六任务汇总表。
- `results/main/summary.csv`：Accuracy、百分点差、Link AUC、预测一致率、正确变错误/错误变正确数、logit 误差。
- `results/main/tasks/<task>/manifest.json`：输入哈希、checkpoint、代码哈希、运行和量化配置。
- `results/main/tasks/<task>/predictions.pt`：原顺序标签和两种精度 logits，可独立复算指标。
- `results/main/tasks/<task>/results.json`、`status.json`：单任务结果与运行状态；总 `status.json` 记录整个队列。
- `results/main/figures/`：准确率与下降百分点的 PNG/PDF 及绘图数据。

`accuracy_drop_pp = 100 × (FP32 accuracy − A8W8 accuracy)`；正值表示精度退化，负值表示提高。`within_threshold` 默认按下降不超过 **0.5 个百分点** 标记，阈值在运行前通过 `--max-drop-pp` 指定。应同时检查预测一致率和翻转数，避免把正确和错误变化的抵消理解为预测完全不变。结论仅适用于这六份权重、固定测试集和明示的量化方案。

## 2026-11-29 完整结果

使用 GPU 0（NVIDIA H100 PCIe），Torch 2.1.2，关闭 TF32，六任务共 82,884 条测试查询。重算的六项 FP32 正确数均与历史记录完全相同，两项 Link 的 FP32 AUC 也通过 `1e-6` 校验。

| Task | 历史及重算 FP32 Accuracy (%) | GNN A8W8 Accuracy (%) | 下降 (pp) | 预测一致率 (%) |
|---|---:|---:|---:|---:|
| cora_node | 66.3926 | 66.2959 | +0.0967 | 97.9691 |
| cora_link | 81.8182 | 82.0076 | -0.1894 | 98.6742 |
| pubmed_node | 73.1691 | 73.1482 | +0.0209 | 99.2118 |
| pubmed_link | 93.0859 | 93.0070 | +0.0790 | 99.7857 |
| arxiv | 71.9235 | 71.9071 | +0.0165 | 99.4404 |
| wn18rr | 97.4793 | 97.4474 | +0.0319 | 99.9681 |

六项均满足预设 0.5 pp 阈值，最大下降 0.0967 pp；这组结果支持该逐顶点 A8 / 逐列 W8 方案下 RGCN 任务准确率接近无损。Link AUC 分别为 91.2798% → 91.4185%（Cora）、97.9632% → 97.9542%（PubMed）。

验证包含 8 项模型/量化语义测试和 8 项指标/结果完整性测试，均通过。另从保存的 logits 独立重算指标，以 SciPy 排名法复核 Link AUC，并核对输入和代码哈希；审计记录见 [verification.json](results/main/verification.json)。完整表见 [comparison.md](results/main/comparison.md)，图见 [PNG](results/main/figures/rgcn_fp32_vs_gnn_a8w8.png) / [PDF](results/main/figures/rgcn_fp32_vs_gnn_a8w8.pdf)。
