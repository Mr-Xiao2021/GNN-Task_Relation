# RGAT：全部原生顶点 A8W8

从 `run/mix_precision_exp/a8w8/` 读取 2026-11-26 发布的
`balanced_token_dynamic` 顶点缓存。所有原生顶点使用 A8W8 文本向量，辅助节点、
边特征、RGAT 权重和计算保持 FP32。沿用固定完整测试子图，并重新计算同一 RGAT
模型的 FP32 基线。Accuracy、BCE 和两项 Link 任务的 AUC 分别保存。

本目录使用 [共享队列与运行说明](../README.md)。`rgat/run.py` 也转到同一入口，
会联合运行 **RGCN、RGAT 的 A8W8 和 A4W4 全六任务**，默认 GPU 0 串行。

```bash
python3 -B run/mix_precision_exp/lab1/all_a8w8/rgat/run.py --launch --gpu 0
python3 -B run/mix_precision_exp/lab1/all_a8w8/rgat/run.py --status
```

`results/summary.csv` 保存六条 RGAT A8W8 结果；`results/<task>/` 保存单任务结果、
FP32 基线和缓存/权重来源清单。合并的 24 条结果位于 `../comparison.csv`。
准确率下降单位为百分点，等于 `100 × (FP32 Accuracy − A8W8 Accuracy)`。
