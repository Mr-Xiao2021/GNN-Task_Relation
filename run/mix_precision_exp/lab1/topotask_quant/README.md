# TopoTask 六任务混合精度结果

本目录保存 Cora Node、Cora Link、PubMed Node、PubMed Link、Arxiv 和 WN18RR 在冻结的 RGCN、RGAT 上的结果。每个子图按拓扑分数给原生节点排名，从当前发布的 A8W8、A8W4、A4W4 三张顶点向量表中按节点 ID 取值。全 A8W8 基线与混合推理的高档节点使用同一张 A8W8 表。辅助节点和边使用 FP32 特征。[节点排名与分档](debug_threshold/README.md) · [Transformer 编码与缓存发布](../../node-llm-quant/README.md)

## 查看结果

绘制六任务准确率图时，每个后端用下面一张 Accuracy 表。每行对应一个任务，横坐标依次取 α＝10%、20%、30%、40%、50%，纵坐标取 `alpha10_pct` 到 `alpha50_pct`。两条水平基线分别取 `fp32_pct` 和 `all_a8w8_pct`。

| GNN | 六任务 Accuracy（%） | 链接预测 AUC（%） |
|---|---|---|
| RGCN | [comparison_rgcn.csv](debug_threshold/mixed_threshold/results/comparison_rgcn.csv) | [comparison_rgcn_auc.csv](debug_threshold/mixed_threshold/results/comparison_rgcn_auc.csv) |
| RGAT | [comparison_rgat.csv](debug_threshold/mixed_threshold/results/comparison_rgat.csv) | [comparison_rgat_auc.csv](debug_threshold/mixed_threshold/results/comparison_rgat_auc.csv) |

混合精度长表有 **60 行**（6 个任务 × 2 个后端 × 5 个 α），包含正确数、查询数、准确率和各精度档的实际节点数量。基线长表有 **24 行**（6 个任务 × 2 个后端 × FP32、全 A8W8 两项）。[混合精度长表](debug_threshold/mixed_threshold/results/summary.csv) · [基线长表](debug_threshold/mixed_threshold/results/baselines.csv)

## 文件组织

| 路径 | 内容 |
|---|---|
| `debug_threshold/mixed_threshold/results/` | 跨任务汇总、作图用的宽表和每个任务的子目录 |
| `debug_threshold/mixed_threshold/results/<任务>/` | 该任务的 `results.csv`、`baselines.csv`、评估清单、路由和运行状态 |
| `debug_threshold/mixed_threshold/` | 缓存加载、节点路由、GNN 推理、六任务队列和汇总脚本 |
| `debug_threshold/policy.py` | α 预算的取整、并列节点的排序和三档分配 |
| `debug_param/` | 排名使用的拓扑计算、融合评分和六任务的归一化参数 |
| `../../{a8w8,a8w4,a4w4}/<数据集>/<任务>.pt` | 三档公共特征文件，各自的 `features[0]` 保存原生节点向量 |

六个任务的 18 张原生节点向量表均已逐一核对。每个任务的 `manifest.json` 记录三档公共文件的路径、文件 SHA-256、量化状态 SHA-256 和原生节点张量 SHA-256。随附的 `publication_receipt.json` 将这次核对与实测结果关联。汇总时程序验证发布清单和结果 CSV 的校验值。[Cora Node 输入记录](debug_threshold/mixed_threshold/results/cora_node/manifest.json) · [结果核对记录](debug_threshold/mixed_threshold/results/cora_node/publication_receipt.json)

## 常用命令

在仓库根目录运行以下命令可重新生成汇总表。

```bash
python3 -B run/mix_precision_exp/lab1/topotask_quant/debug_threshold/mixed_threshold/summarize.py
```

六任务 GNN 评估支持先用 `--dry-run` 查看计划，再用 `--gpu 0` 启动队列。单任务复跑和结果对比见实验文档。[评估说明](debug_threshold/README.md)
