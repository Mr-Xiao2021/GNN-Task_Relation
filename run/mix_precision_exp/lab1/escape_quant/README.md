# Escape 分组混合精度评估

将全图原生节点按度数降序、同度数按节点 ID 排序，近似等分成十组。每次让一组保留 FP32，其他九组一起采用 A8W8、A8W4 或 A4W4。辅助节点、提示、边特征和冻结的 RGCN 使用 FP32。每个任务评估 10 × 3 个条件，六任务共 180 行。

任务定义在 [code/tasks.py](code/tasks.py)。运行时读取 `select_quant/inputs/<任务>/` 的固定测试子图，按原生节点 ID 从 `run/mix_precision_exp/{fp32,a8w8,a8w4,a4w4}/<数据集>/<任务>.pt` 取向量。共享的加载代码核验图、分组、权重及向量发布记录。每个任务先用原测试查询重算全 FP32，对照 Select 的 RGCN 基线核验正确数、平均 BCE 和 Link AUC，然后评估各组。

## 运行

在仓库根目录启动六个任务，日志及结果保存在脚本打印的 `runs/new_<时间戳>/`。第一个参数可以指定新运行的绝对输出路径。

```bash
bash run/mix_precision_exp/lab1/escape_quant/launch.sh
```

单独评估一个任务时，将输出指定为该任务的目录。相同输入和代码可在该目录续跑。

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/escape_quant/run.py \
  --task cora_link --device cuda:0 --output /tmp/escape-run/cora_link
```

双卡队列的状态和绘图命令如下。将 `RUN_ROOT` 替换为该次运行的输出目录，六任务完成后可以绘图。

```bash
python3 -B run/mix_precision_exp/lab1/escape_quant/code/status.py RUN_ROOT
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/common/plot_strategy_tasks.py \
  --strategy escape_quant --results-dir RUN_ROOT
```

每个任务的 `results.csv` 中，`condition` 是组外精度，`selected_precision=fp32`。`exempt_*` 和 `quantized_*` 分别记录组内、组外节点在固定子图中的实际覆盖情况。准确率下降以百分点表示，等于 FP32 准确率减干预准确率。损失变化等于干预平均 BCE 减 FP32 平均 BCE。`manifest.json` 记录本次特征来源和输入指纹，`baseline_verification.json` 记录 FP32 核验结果。
