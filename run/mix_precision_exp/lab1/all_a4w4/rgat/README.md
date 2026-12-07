# RGAT：全部原生顶点 A4W4

读取 `run/mix_precision_exp/a4w4/` 的 2026-11-26 新版
`balanced_token_dynamic` 缓存，全部目标与邻居顶点使用 A4W4 文本向量，
辅助节点、边特征与 RGAT 权重和计算保持 FP32。

运行入口和指标口径见 [上级说明](../README.md) 与
[共享队列说明](../../all_a8w8/README.md)。`rgat/run.py` 启动同一队列，
联合运行六任务、两后端与两精度，默认 GPU 0 串行，并重新计算各模型的 FP32 基线。

`results/summary.csv` 保存六条 RGAT A4W4 结果，`results/<task>/` 保存单任务 CSV、
基线和来源清单。准确率下降为 `100 × (FP32 Accuracy − A4W4 Accuracy)`，
单位百分点；另记录 BCE，两个 Link 任务额外记录 AUC。
