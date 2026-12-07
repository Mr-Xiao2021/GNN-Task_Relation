# 五任务 TopoTask 混合精度评估

从仓库根目录启动五任务队列。队列依次运行 Cora Link、WN18RR、PubMed Link、PubMed Node 和 Arxiv。

```bash
bash run/mix_precision_exp/lab1/topotask_quant/debug_threshold/launch_five.sh --dry-run
bash run/mix_precision_exp/lab1/topotask_quant/debug_threshold/launch_five.sh --gpu 0
```

RGCN 和 RGAT 共用已发布的节点向量。每个任务分别测量 FP32、全 A8W8，以及高精度预算为 10%、20%、30%、40%、50% 的五种 TopoTask 路由。高、中、低三档分别使用 A8W8、A8W4、A4W4。每个任务产生 4 条基线和 10 条混合结果，五项任务共 70 条。

队列状态和各任务日志位于 `mixed_threshold/queue_status.json`、`mixed_threshold/logs/`。每个任务的基线与混合结果分别写入 `mixed_threshold/results/<task>/baselines.csv` 和 `results.csv`。汇总表按当前发布的三档特征哈希筛选结果。

单独启动 Cora Node 用 `launch.sh`，六项全部启动用 `mixed_threshold/launch.sh`。三个入口共用 `topotask-mixed` 会话和队列锁。使用 `launch_five.sh --stop` 可停止当前队列。[实验说明](README.md)
