# Lab 1 多任务观察

对 `cora_link`、`pubmed_node`、`pubmed_link`、`arxiv`、`wn18rr` 运行与 Cora 节点观察相同的十组干预。每个任务固定 `run/eval` 的 FP32 GNN 检查点和完整测试查询，节点按度数降序、同度按原节点编号排序，等人数分成十组。每组分别替换 A8W8、A4W4 或全零向量，其余普通节点与全部辅助、边文本保持 FP32。

度数来自节点任务的完整图或链接/关系任务的训练底图。链接任务精确恢复 checkpoint 的正负边；WN18RR 采用原11类关系预测流程和知识图谱文本字段顺序。每个普通节点的替换覆盖它在所有查询中的出现位置，包含目标和邻居。

只为本轮所需三档 FP32/A8W8/A4W4 生成全节点与辅助文本缓存。原生FP32编码后，以全部文本进行两遍FP32校准，沿用现有静态量化器；量化为模拟低位舍入/裁剪/反量化，矩阵乘和缓存张量仍是FP32。激活scale逐量化位置固定，权重scale逐输出通道固定，编码与推理阶段不训练。

缓存位于 `run/mix_precision_exp/<精度>/<数据集>/<任务>.pt`；量化状态为同目录 `<任务>_quant_state.pt`；校准统计为 `calibration/<数据集>/<任务>.pt`。各任务来源独立校验。Arxiv使用原有 `cache_data/arxiv/ST/processed/texts.pkl`，只替换原数据构造中的远程节点文本读取，并逐组验证全部文本与缓存一致。数据源路径与校验值记录在运行清单。

编码每4096条文本保存分片，对齐原始编码batch边界；完整字段仍写入普通缓存文件。测试子图一次采样，保存为每1024查询一片的稳定文本ID图；各条件按相同原节点查表恢复特征。编码分片、采样随机状态和已完成条件均可恢复。失败的完整测试条件重新计算；已有完整条件不会重跑。保留编码分片以供恢复，会额外占用约一份特征缓存空间。

## 启动与GPU安排

GPU调度仅在 `launch_suite.sh`、`queue.sh`。默认GPU1立即运行规模最大的Arxiv，GPU0运行其余四个任务；两个后台队列并行。Python计算入口只使用 `--device`，不选择物理GPU、不排队调度。每进程PyTorch显存上限12GiB，编码batch为8、GNN batch为8、CPU线程为4。

```bash
bash run/mix_precision_exp/lab1/multitask/launch_suite.sh \
  /data1/xxr_data/GNN/GNN-Task_Relation/run/mix_precision_exp/lab1/results/five_tasks_20261113
```

输出为 `<套件目录>/<任务>/results.csv`，每任务30行，共150行干预数据。CSV逐条件写入，`delta_acc`是 `100 × (FP32准确率 − 干预准确率)`，单位百分点；`delta_loss`是 `干预平均BCE − FP32平均BCE`。BCE指二元交叉熵，按所有查询与类别标签平均。链接任务额外保存ROC曲线下面积 `baseline_auc/condition_auc` 和下降量 `delta_auc`，这些列不替代准确率。每条记录包含相同完整测试集的计数分母，保留负变化。

每任务还保存 `baseline.json`、`node_bins.csv`、`adapter_verification.json`、`manifest.json`、`results_state.json`、`pipeline_status.json`、`run.log`。套件目录的 `plan.tsv` 是任务安排，`gpu*_events.tsv` 记录开始/完成/失败。失败任务不阻断同卡后续任务；可对该任务用相同参数、同代码与输出目录重启恢复。

```bash
python3 run/mix_precision_exp/lab1/multitask/status.py \
  run/mix_precision_exp/lab1/results/five_tasks_20261113
```

本轮不绘图。以前的 Cora 节点结果和 `lab1` 单任务实现保留原样；新实现独立放在 `multitask/`。

## 检查

`test_encode_multi.py` 验证六任务缓存、知识图谱字段顺序、分片恢复和量化状态身份。
`test_evaluate_multi.py` 验证两类链接任务与十一类关系任务的全部干预、正负样本、类别读出、分片与列表一致性、采样中断恢复及错误来源拒绝。真实运行前还会对照原数值特征数据集验证图结构、特征和FP32模型输出。
