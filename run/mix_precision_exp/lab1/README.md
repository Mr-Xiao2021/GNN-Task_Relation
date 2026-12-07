# Lab 1 文本编码精度策略

六个任务：Cora Node、Cora Link、PubMed Node、PubMed Link、Arxiv、WN18RR。所有已完成实验使用同一任务的固定测试子图、离线文本特征与 FP32 GNN 权重；普通节点的策略同时覆盖预测目标和邻居，辅助、类别、提示和边特征保持 FP32。

| 实验目录 | 普通节点精度策略 | 每次完整六任务评估 |
| --- | --- | --- |
| [select_quant](select_quant/README.md) | 选中度数组分别使用 A8W8、A8W4、A4W4，其余节点用 FP32 | 两种 GNN，共 360 条干预结果和 12 条 FP32 基线 |
| [escape_quant](escape_quant/README.md) | 选中度数组保留 FP32，其余节点分别使用 A8W8、A8W4、A4W4 | 每任务十组 × 三档，共 180 条 RGCN 干预结果 |
| [heat_quant](heat_quant/README.md) | 全图按度数降序排名，前约 α% 的原生节点取较高精度，其余取较低精度 | 每个 α 有 48 行，覆盖两种 GNN、FP32 基线和三种精度组合 |
| [topotask_quant](topotask_quant/README.md) | 在每个查询子图内按拓扑分数分配三档精度 | 两种 GNN、五个 α，共 60 条混合精度结果 |
| [task_aware_quant](task_aware_quant/README.md) | 根据全量查询为每个原生顶点预先选定精度 | 两种 GNN、五个 α，共 60 条混合精度结果 |
| [hope_quant](hope_quant/README.md) | 按全图结构预先分档 | 三档主实验和两档对照 |
| [all_a8w8](all_a8w8/README.md) / [all_a4w4](all_a4w4/README.md) | 所有普通节点使用同一精度 | 每档覆盖六任务、两种 GNN |

## 指标约定

- `delta_acc = 100 × (FP32准确率 − 干预准确率)`，单位为百分点。
- `delta_loss = 干预平均BCE − FP32平均BCE`；BCE 为二元交叉熵。
- 正值表示退化，负值表示改善。链接任务另记录 AUROC。
- 度数从高到低稳定排序，等节点数分十组，同度节点可能跨组；分组来自原实验，不重新划分。
- `all_a8w8` 是当前目录名。其历史 CSV 中 `strategy=uniform_quant`、`condition=a8w8` 保留原样，二者指向同一个全节点 A8W8 实验。

## 数据与运行

六任务的公开特征表位于 `run/mix_precision_exp/{fp32,a8w8,a8w4,a4w4}/<数据集>/<任务>.pt`。Select、Escape、HEAT 均从这里读取向量，在各自的 `code/tasks.py` 中维护任务定义。固定测试子图及校验信息在 `select_quant/inputs/<任务>/`。[缓存生成与发布](../node-llm-quant/README.md)

上表链接给出各实验的启动命令、输出目录与结果口径。Escape 的三档结果需用当前入口生成；旧两档 CSV 使用的是不同版本的节点向量。
