# 六任务 RGAT 后端训练

六个入口对应现有 `run/*_train.py` 的任务划分、prompt graph构造和分类目标：

|任务|入口|验证/测试指标|
|---|---|---|
|Cora_node|cora_node_rgat_train.py|accuracy|
|Cora_link|cora_link_rgat_train.py|AUC|
|Pubmed_node|pubmed_node_rgat_train.py|accuracy|
|Pubmed_link|pubmed_link_rgat_train.py|AUC|
|Arxiv|arxiv_rgat_train.py|accuracy|
|WN18RR关系预测|wn18rr_rgat_train.py|accuracy|

数据模式固定为 **load_texts=False / load_text=False**，读取已有ST数值缓存，并使用
`run/mix_precision_exp/fp32/<dataset>/<task>.pt` 的FP32特征。训练不创建Transformer，
不更新Transformer权重，不重新编码文本；缺失缓存会明确报错。节点输入投影、RGAT层、
BatchNorm与ClassNode分类头都参与训练。分类目标仍为各ClassNode的BCE监督。

## 默认配置

- RGAT六层、768维、五类结构关系、八个注意力头（每头96维），`share_att=False`，
  `add_self_loops=False`，`JK=last`，dropout=0，rwpe=None。
- 完整训练集，每epoch每个target恰好取一次并打乱，不使用train-limit或有放回target采样。
- 2-hop、每跳上限100，保留现有邻居采样行为。
- **最多300个epoch；前200轮不累计早停计数，之后验证指标连续10轮未提高则早停。**
  最早在第210轮停止。节点/关系分类使用验证accuracy，Cora_link/Pubmed_link使用验证AUC。
- Adam，lr=1e-4，weight decay=0；StepLR每15轮乘0.5，沿用原训练流程。
- 训练micro-batch=16，梯度累积8步（通常对应128个item/更新）；最后一组按实际item数计算。
  BatchNorm使用micro-batch的统计，因此与直接batch=128的运行不能视为数值完全一致。
- 验证batch=32，CPU线程2，DataLoader workers=0，seed=1，FP32训练。
- 按验证指标保存best checkpoint；训练结束或早停后加载best，对完整测试集评估。
  测试指标不参与模型选择或早停。

Link的训练/验证/测试按无向节点对固定划分，负边固定，采样只使用训练底图；
WN18RR使用官方三元组划分，采样只使用训练三元组。辅助节点保持既有构造。

## 后台启动

从项目根目录执行：

```bash
bash run/rgat_train/launch.sh
```

默认新建 `rgat-six-YYYYmmdd-HHMMSS` tmux会话，六任务各一个窗口、独立训练进程，
全部使用物理GPU 0，不修改已有tmux会话、不占用GPU 1。每个进程的PyTorch分配预算
默认10GiB，六进程合计预算60GiB，适用于当前80GB H100；CUDA上下文等额外开销不包含在此预算中。
启动器在创建会话后立即返回，不等待训练完成。实际参数与命令保存于suite.json。

先查看将执行的命令而不启动任务：

```bash
bash run/rgat_train/launch.sh --dry-run
```

例如只启动一个任务，或修改GPU/训练轮数：

```bash
bash run/rgat_train/launch.sh --tasks cora_node --gpu 0 --epochs 300
```

显式指定的新session名称与输出目录必须不存在，启动器不会覆盖已有训练结果。

## 查看进度

```bash
python3 -B run/rgat_train/status.py
python3 -B run/rgat_train/status.py --suite rgat-six-YYYYmmdd-HHMMSS --json
tmux attach -t rgat-six-YYYYmmdd-HHMMSS
tail -f run/rgat_train/runs/rgat-six-YYYYmmdd-HHMMSS/cora_node/train.log
```

每个任务的输出目录是 `runs/<suite>/<task>/`：

- `status.json`：当前阶段、epoch、step、已处理样本、验证最优值与早停进度。
- `metrics.csv`：逐epoch的训练损失与验证指标。
- `best_model.pt`：验证指标最优的RGAT checkpoint。
- `last_model.pt`：最后完整epoch的模型、优化器、scheduler、随机状态，用于恢复。
- `result.json`：训练完成后的best验证结果与完整测试结果。
- `train.log`：训练stdout/stderr；`pid.json`记录监督进程及实际训练进程PID；
  `exit_code.json`在进程退出时保存退出码，失败不会被当作完成。

## 单任务运行与恢复

```bash
CUDA_VISIBLE_DEVICES=0 /data1/xxr_data/new_conda/ofa/bin/python -B -u \
  run/rgat_train/cora_node_rgat_train.py \
  --output run/rgat_train/runs/manual/cora_node --epochs 300
```

恢复一个已有任务（请确保原训练进程已经停止）：

```bash
CUDA_VISIBLE_DEVICES=0 /data1/xxr_data/new_conda/ofa/bin/python -B -u \
  run/rgat_train/cora_node_rgat_train.py \
  --output run/rgat_train/runs/<suite>/cora_node \
  --resume run/rgat_train/runs/<suite>/cora_node/last_model.pt \
  --epochs 300 --early-stop-start 200 --early-stop-patience 10
```

`--preflight`只执行启动检查，不进行完整训练；启动器默认不加此参数。所有新增训练、
模型工厂、数据适配、启动/状态工具均在本目录，未修改原RGCN训练与eval入口。
