# HOPE 静态三档 PTQ

HOPE 根据任务底图，为每个原生顶点预先选定 A8W8、A8W4 或 A4W4。一个任务和 α 对应一张分档表，RGCN、RGAT 及所有查询共享这张表。部署时每个顶点只需按指定档位编码一次。本实验从已发布的三档缓存取相应行，首次取出后跨查询复用；实际运行了冻结 GNN 的完整测试推理，Transformer 前向调用数为零。编码延迟、重新生成向量的 FLOPs 和硬件节能未在本轮测量。[回放实现](../task_aware_quant/evaluation.py)

## 单次编码对标 TopoTask 的两档方案

六个任务共用固定的 90/10 规则。按全图 `D_down` 升序，同分按原生 ID 排序，前 `floor(N/10)` 个顶点用 A8W4，其余用 A8W8。用各任务原 PTQ 训练校准文本计算 A8W4 的 768 维平均残差 `mean(FP32 − A8W4)`，只加到选中顶点的 A8W4 向量上。该校正只用前向结果，编码器、GNN 均冻结。校准后，每个访问到的原生顶点只需一份向量。比例在 Cora Node 上试验后固定，并原样用于其余五任务。[两档实现](two_tier.py)

每个任务、模型分别取 TopoTask 五个 α 中的最高测试准确率作为参照。12 项等权平均为两档 81.99%、TopoTask 81.89%、全 A8W8 81.98%、FP32 82.04%。两档 8 项较高、1 项持平、3 项较低。低于 TopoTask 的为 PubMed Node–RGCN（−0.25 个百分点）、PubMed Node–RGAT（−0.65）和 WN18RR–RGCN（−0.10）。90% 的顶点使用高档，全 A8W8 对照与两档平均准确率只差 0.01 个百分点；这些结果尚不能单独量化结构排序的贡献。[逐项准确率及 TopoTask 最佳 α](results/two_tier/summary.csv)

对固定测试工作负载，两种方案均从空缓存开始，假定没有淘汰。静态两档按访问过的节点 ID 去重，TopoTask 按实际访问的（节点 ID，档位）去重。每档按真实文本长度排序，每 8 条组批，计入每批补齐后的 Transformer 矩阵乘法。TopoTask 的最高准确率若并列，成本计算选其中最小 α。12 项等权平均，静态两档所需编码行数下降 52.49%，估算 GEMM FLOPs 下降 52.55%，GEMM BitOps 下降 26.62%。WN18RR–RGCN 的 BitOps 上升 14.01%。这是编码工作量估算，校准、GNN、实际硬件时延另计。[工作量明细](results/two_tier/encoding_cost.csv)

在仓库根目录运行以下命令可复现两档结果。每任务的原始三档策略产物 `results/<task>/ranking.npz` 提供 `D_down`，可先用下文的 `run.py --stage policy` 生成。

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/hope_quant/two_tier.py --device cuda:0
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/hope_quant/two_tier.py --stage summary
for task in cora_node cora_link pubmed_node pubmed_link wn18rr arxiv; do
  /data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/hope_quant/encoding_cost.py --task "$task"
done
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/hope_quant/encoding_cost.py
```

## 原三档方案的分档规则

使用去自环、去重、无向的任务采样底图。Node 任务沿用原图，Link 和 WN18RR 使用训练边。所有原生顶点均参与分档，种子先验统一为 1，离线打分只读取顶点数和底图的边。两个分数分别估计升到 A8W8 的传播影响和降到 A4W4 的风险。它们是结构指标，实际分类损失通过冻结模型评估。[实现](policy.py)

对邻接矩阵 $A$ 和度向量 $d$，令 $r=1/d$，$s=1/(d\min(d,100))$，孤立点的 $r,s$ 均设为 0。下式的 $\odot$ 表示逐元素乘法。

$$
L_1=Ar,\qquad L_2=\max(0,A(L_1\odot r)-L_1\odot r),\qquad
G_{up}=0.25+L_1+0.25L_2.
$$

$$
V_1=As,\qquad V_2=A(V_1\odot s),\qquad
D_{down}=1/(1+d)^2+V_1+0.5L_1+0.25V_2.
$$

1. 按 $D_{down}$ 升序选 A4W4。第一轮只选度数至少为 2 的点，并要求该点与其每个邻居都至少保留一半非 A4W4 邻居。图无自环，降档时只更新邻接点的计数。度为 1 的点必须保留唯一的非低档邻居。
2. 如第一轮未填满 $\lfloor\alpha U\rfloor$ 个低档名额，沿用损伤升序补齐。补入时放宽邻居约束。每个任务的 `offline.json` 记录严格选入数、补入数和最终邻居约束违反数。$U$ 是全图原生顶点数。
3. 从其余点中，按 $G_{up}$ 降序选 $\lceil\alpha U\rceil$ 个 A8W8，剩余用 A8W4。两种排序同分均以原生 ID 升序打破并列。α 取 10%、20%、30%、40%、50%。

## 六任务准确率

Accuracy 单位为百分比，Link 任务还在每任务的 `test.csv` 记录 0～1 的 AUROC。对照共享固定测试子图、检查点和 FP32 基线。HEAT 的 A8W8/A8W4 全程只用两档；α=50% 时，HOPE 与 HEAT 的 A8W8/A4W4 使用相同的两档和近似 50/50 顶点配额。HEAT 的十分组取整可能造成少量顶点数差异。TopoTask 按每个查询子图分档，HOPE 全图只分一次。[六任务五档准确率](results/accuracy.csv) · [60 组与各基线的逐项比较](results/comparison.csv)

| 任务 | 模型 | FP32 | α10 | α20 | α30 | α40 | α50 |
|---|---|---:|---:|---:|---:|---:|---:|
| Cora Node | RGCN | 66.39 | 54.30 | 52.22 | 50.77 | 46.95 | 44.05 |
| Cora Node | RGAT | 72.44 | 64.36 | 62.86 | 61.36 | 58.70 | 56.87 |
| Cora Link | RGCN | 81.82 | 74.91 | 76.33 | 78.50 | 78.12 | 77.84 |
| Cora Link | RGAT | 88.83 | 84.85 | 84.94 | 84.19 | 84.00 | 85.13 |
| PubMed Node | RGCN | 73.17 | 68.84 | 68.36 | 67.19 | 66.54 | 64.81 |
| PubMed Node | RGAT | 73.24 | 68.48 | 66.66 | 65.07 | 63.29 | 60.80 |
| PubMed Link | RGCN | 93.09 | 90.65 | 91.15 | 90.18 | 89.85 | 89.66 |
| PubMed Link | RGAT | 94.97 | 93.02 | 93.40 | 93.10 | 93.05 | 93.00 |
| WN18RR | RGCN | 97.48 | 96.20 | 95.98 | 95.72 | 95.69 | 95.63 |
| WN18RR | RGAT | 98.18 | 96.46 | 96.14 | 96.30 | 96.36 | 96.23 |
| Arxiv | RGCN | 71.92 | 67.24 | 67.07 | 66.60 | 65.75 | 64.20 |
| Arxiv | RGAT | 72.92 | 66.94 | 66.56 | 65.57 | 64.15 | 62.22 |

12 个任务与后端组合等权平均。按同一个 α 选择，HOPE 在 α=10% 时平均最高，为 77.19%，FP32 为 82.04%。若事后为每行选择最高的测试准确率，平均为 77.58%，距 FP32 4.45 个百分点。α=50% 的两档对照中，HOPE 平均 74.20%，HEAT A8W8/A4W4 平均 74.62%，HOPE 6 组较高、6 组较低。

六个任务在 α=50% 都触发了低档名额回退。PubMed Link 在 α=30% 时已有 647 个低档名额经回退补齐，最终 470 个度数不超过 1 的点被分为 A4W4。[PubMed Link 分档明细](results/pubmed_link/offline.json)

## Cora Node 低档选择对照

α=10%，固定 $G_{up}$ 最高的 271 个高档点、270 个低档名额以及原测试集全部 2,068 个查询。HOPE 按损伤和邻居保护选低档。“同长度内按度数”在每个精确 token 长度层内选度数最小的点，各层名额与 HOPE 相同。两组的低档文本覆盖相同的 171 种长度，各组都是 45,321 个有效 token。所有表共用同一套已发布的 PTQ 向量。[分档与长度核验](results/ablation_assignments.csv) · [完整推理记录](results/ablation_test.csv)

| 低档选法 | RGCN | RGAT |
|---|---:|---:|
| HOPE 损伤分数与邻居保护 | 54.30% | 64.36% |
| 同长度内选度数最小的点 | 55.51% | 65.04% |
| 直接选度数最小的点 | 55.85% | 65.09% |

配平长度后，HOPE 的 RGCN 少判对 25 个，RGAT 少判对 14 个。这组 HOPE 的高、中、低档与 Cora Node 主实验 α=10% 逐节点相同。

## 复现

从仓库根目录运行。第一条命令建立六任务分档、回放全部测试并汇总，第二条复现 Cora Node 对照。

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/hope_quant/run.py --gpu 0
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/hope_quant/ablation.py
```

`--stage policy` 只生成分档，`--stage test` 复用已有分档进行推理，`--stage summary` 只汇总。可用 `--tasks cora_node` 指定单任务；默认汇总覆盖六个任务。需要保留多次运行时，使用 `--results` 指定独立目录。对照脚本使用 CPU 并从结果目录读取 Cora Node 的分档。[运行入口](run.py) · [低档对照脚本](ablation.py)

每任务目录中的 `ranking.npz` 保存节点度数、两个分数及五张按原生 ID 索引的 int8 精度表，编码 0、1、2 分别表示 A8W8、A8W4、A4W4。`offline.json` 保存配额、回退、底图及精度表哈希。`test.csv` 保存正确数、查询数、特征复用计数和推理输入哈希。
