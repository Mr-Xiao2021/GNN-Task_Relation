# 全部原生顶点使用新版 A4W4

使用 `run/mix_precision_exp/a4w4/<dataset>/<task>.pt` 中 2026-11-26 发布的
`balanced_token_dynamic` 缓存，将 `features[0]` 用于全部原生顶点，包括目标与邻居。
辅助、提示、类别、边文本与 GNN 权重和计算保持 FP32；推理直接查缓存。

与 A8W8 共用 [完整运行和指标说明](../all_a8w8/README.md)：沿用
`select_quant/inputs/` 的固定完整测试输入，重新计算每任务、每后端的 FP32 基线，
联合运行六任务的 RGCN、RGAT、A8W8 和 A4W4，默认 **GPU 0 串行**。

```bash
# 本入口会运行两后端、两精度的完整实验
python3 -B run/mix_precision_exp/lab1/all_a4w4/run.py --launch --gpu 0
python3 -B run/mix_precision_exp/lab1/all_a4w4/run.py --dry-run --gpu 0
python3 -B run/mix_precision_exp/lab1/all_a4w4/run.py --status

# 沿用返回的状态目录续跑
python3 -B run/mix_precision_exp/lab1/all_a4w4/run.py --launch --gpu 0 --run-dir run/mix_precision_exp/lab1/all_a8w8/runs/<时间戳>
```

`results/summary.csv` 保存 RGCN 六条 A4W4 结果，`rgat/results/summary.csv` 保存
RGAT 六条 A4W4 结果。各 `results/<task>/` 保存单任务 CSV、FP32 基线和来源清单。
两精度、两后端共 24 条结果合并于 `../all_a8w8/comparison.csv`；
状态与日志统一保存在 `../all_a8w8/runs/<时间戳>/`。

Accuracy 为正确预测数除以完整测试查询数。下降量为
`100 × (FP32 Accuracy − A4W4 Accuracy)`，单位百分点；负值表示提高。
BCE 是全部查询和类别上的平均二元交叉熵，损失变化为 `A4W4 BCE − FP32 BCE`。
两项 Link 任务另报告 AUC，不与 Accuracy 混用。汇总随完整任务完成而更新。
