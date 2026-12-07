# 六任务全节点 A8W8 对照

策略名称为 `uniform_quant`，本轮唯一条件为 `a8w8`。所有原图普通节点（包括目标节点和邻居）使用现有 A8W8 Transformer 离线编码，覆盖所有度数区间。辅助、提示、类别和边文本特征维持 FP32，与 select_quant / escape_quant 的干预范围一致。GNN 权重和计算均为固定 FP32。

复用原始测试子图、训练/测试划分、固定负边、检查点、批大小与离线特征，不重新编码或采样。每个任务先重新执行全 FP32 测试并核对原始基线，再完整执行一次全节点 A8W8 测试。

变化量：`delta_acc = 100 × (FP32准确率 − A8W8准确率)`，单位百分点；`delta_loss = A8W8平均BCE − FP32平均BCE`。BCE 为二元交叉熵。正值表示退化，负值表示改善。链接任务另存 AUROC。

代码位于 `lab1/uniform_quant/`。结果位于 `lab1/results/uniform_a8w8/<task>/results.csv`，包括基线、A8W8 绝对指标及变化量。套件目录 `summary.csv` 汇总全部六个任务，待完成任务指标留空；每完成一个任务自动更新。原有结果保持原状。

后台启动：

```bash
bash run/mix_precision_exp/lab1/uniform_quant/launch.sh
```

GPU 调度仅在 Bash：GPU 0 运行 Cora Node、Cora Link、PubMed Node、PubMed Link、WN18RR，GPU 1 同时运行 Arxiv。每进程 PyTorch 显存上限 12 GiB。状态和错误记录在各任务 `pipeline_status.json` 与 `run.log`，队列退出状态记录在 `gpu*_events.tsv`。

只读查看进度及已完成结果：

```bash
python3 run/mix_precision_exp/lab1/uniform_quant/summarize.py \
  run/mix_precision_exp/lab1/results/uniform_a8w8
```
