# select_quant 与 escape_quant

两种策略都使用同一任务的固定 FP32 GNN 检查点、同一节点分组、同一份完整测试子图、同一批大小，以及原有离线文本特征。节点按原有度数降序等人数分为十组，同度按节点编号固定顺序。普通节点的精度选择覆盖目标和邻居在所有子图中的出现；所有辅助、类别、提示及边特征均使用 FP32。

| 策略 | 当前选中组的普通节点 | 其他组的普通节点 | 每个任务条件数 |
| --- | --- | --- | --- |
| select_quant | A8W8 / A4W4 / 置零 | FP32 | 30 |
| escape_quant | FP32 | A8W8 / A4W4 | 20 |

两者统一相对于全 FP32 基线报告：`delta_acc = 100 × (FP32准确率 − 干预准确率)`，单位百分点；`delta_loss = 干预平均BCE − FP32平均BCE`，其中BCE为二元交叉熵。链接任务额外保留AUROC（ROC曲线下面积）字段，准确率仍是二分类正确率。WN18RR按原11类关系分类流程处理。

## 文件位置

原策略新增带名称的CSV导出，位于 `lab1/results/select_quant/<任务>/results.csv`。其中 `source.json` 指向历史原始实验并记录CSV校验值；历史实验的manifest、采样、缓存、CSV及图不改写。

新策略位于 `lab1/results/escape_quant/<任务>/results.csv`。两种CSV均有 `strategy`、`selected_precision`、`outside_precision` 列。escape_quant中 `condition` 表示组外精度，`group_size` 是当前FP32豁免组人数，`quantized_node_count` 是被量化的其余普通节点总数。豁免组和量化补集的采样覆盖统计以 `exempt_` / `quantized_` 区分，不能把豁免组的覆盖统计误读成实际被量化的覆盖。

新实验读取原始缓存，复用历史采样：Cora Node使用原 `sampling.pt`，其余五任务使用原采样分片。读取前校验checkpoint、特征文件、图及划分、固定负边/关系标签、分组和采样文件校验值；每任务重新执行一次全FP32推理核对历史基线，再执行20个完整测试条件。每完成一个条件原子保存CSV和恢复状态。新策略不会重新文本编码或重新采样。

## 后台运行

GPU调度只在Bash，Python计算入口只使用调用者传入的设备。GPU1立即处理Arxiv，GPU0处理另外五任务；两张卡并行，每进程PyTorch显存上限12GiB。Cora Node恢复原评估批大小4，其余任务恢复8。

```bash
bash run/mix_precision_exp/lab1/escape_quant/launch.sh
```

可指定不同的结果根目录和tmux会话名前缀。单个任务失败会记录日志，并继续同卡后续任务；相同代码、输入和参数可以按已完成条件恢复。

```bash
python3 run/mix_precision_exp/lab1/escape_quant/status.py \
  run/mix_precision_exp/lab1/results/escape_quant
```

六任务共120条新干预记录，本轮只生成CSV。`pipeline_status.json`、`status.json`和`run.log`记录任务状态；套件目录的`plan.tsv`与`gpu*_events.tsv`记录队列安排和退出状态。
