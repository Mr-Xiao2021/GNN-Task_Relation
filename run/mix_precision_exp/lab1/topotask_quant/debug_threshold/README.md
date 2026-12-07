# TopoTask 三档缓存评估

六个任务在同一批固定测试子图上评估 FP32 RGCN 和 RGAT。每个后端分别运行全 FP32、全 A8W8 及 α 为 10%、20%、30%、40%、50% 的五项三档推理。

## 节点选择

每个子图按不同原生节点 ID 排名，分数为 `(1 + 0.5 × 全局度 / 全局度尺度 + 0.5 × 局部度 / 局部度尺度) / sqrt(step)`。`step` 是到最近目标的有向距离加一，不可达节点得零分，同分时按节点 ID 升序。设子图内有 U 个不同原生节点，前 `ceil(αU)` 个使用 A8W8，后 `floor(αU)` 个使用 A4W4，其余使用 A8W4。同一节点在该子图内的各次出现使用同一档。辅助节点和边从 FP32 特征表取值。[预算分配](policy.py) · [排名与填表](mixed_threshold/routing.py)

高、中、低三张表分别来自公共目录 `a8w8/`、`a8w4/`、`a4w4/`。读取时核验当前发布记录、特征及状态 SHA-256、节点顺序和 FP32 基准。全 A8W8 基线与高档使用同一张表。编码、量化方式与缓存重建见 [node-llm-quant](../../../node-llm-quant/README.md)。

## 运行

在仓库根目录执行。以下命令预览六任务的队列，再启动正式评估。

```bash
bash run/mix_precision_exp/lab1/topotask_quant/debug_threshold/mixed_threshold/launch.sh --dry-run
bash run/mix_precision_exp/lab1/topotask_quant/debug_threshold/mixed_threshold/launch.sh --gpu 0
```

按任务的输出位于 `mixed_threshold/results/<任务>/`。`manifest.json` 记录当前使用的三档缓存、采样、模型和路由；`baselines.csv` 有 4 项基线，`results.csv` 有 10 项混合结果。更换缓存后重新执行会用新输入计算对应指标。同一输入下可续跑已完成条目。[评估入口](mixed_threshold/worker.py)

以下命令独立重跑 Cora Node 的全部 14 项并写入 `reproductions/`。若正式结果包含相同指纹，则同时对比正确数和 AUC。

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/topotask_quant/debug_threshold/reproduce.py --task cora_node
```
