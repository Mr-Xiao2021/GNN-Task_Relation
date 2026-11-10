# HEAT 前端量化：代码审查说明

目录已由 `run/quant` 更名为 `run/qat`。六任务的独立 FP32 权重推理入口、默认权重与运行方法见 [run/README.md](../README.md)。

本实现比较 FP32 与六组 HEAT 前端配置。每种方法先用冻结的 Sentence Transformer（ST）离线编码全部文本，再从相同种子初始化 FP32 GNN，调用对应任务原有的 `train_<task>()` 完整训练。ST 不接收训练梯度。

主入口采用逐候选完整训练，默认每项 50 epoch，没有 SH 淘汰或 GNN 量化；每次新实验重新校准、编码，特征只保存在当前进程内存中。PubMed_node 的 FP32、A10W8_A6W6、A8W8_A4W4 另已从第 50 轮续训至累计 150 次更新，结果见 2.3.3 节，最新权重路径见 2.4.1 节。

## 第一章：变更文件与阅读顺序

建议从 [experiment.py](experiment.py) 的 `main()` 开始，按下表阅读。这里列出的是工作区相对于提交 `5213efd` 的实现。

| 阅读顺序 | 文件与函数 | 职责 |
| --- | --- | --- |
| 1 | [experiment.py](experiment.py)：`main()` | 组织 FP32 基线、Fig.4 遮蔽、校准和逐候选训练。 |
| 2 | [tasks.py](tasks.py)：`TaskData.__init__()` | 加载原图和原始文本，确定样本划分、固定负边及顶点度数。 |
| 3 | [data/ofa_data.py](../../data/ofa_data.py)：初始化与 `_process()` | `load_texts=True` 直接通过 `gen_data()` 构造原图和文本；`load_texts=False` 保留原 PyG 编码缓存流程。 |
| 4 | `experiment.calibrate()`、[models/heat_quant.py](../../models/heat_quant.py) | 收集 FP32 激活统计；为指定 A/W 位宽确定 scale，并在 ST 计算中模拟量化误差。 |
| 5 | `experiment.encode_features()`、`TaskData.prepare()` | 按顶点分组离线编码，将数值特征按原 ID 写回图；辅助文本采用高位配置。 |
| 6 | `experiment.train_method()`、`TaskData.build()` | 初始化模型，调用本任务的 `build_data()` 和原 `train_<task>()`。 |
| 7 | [training.py](training.py)：`evaluate()` | 仅做训练后的统一评估，供 Fig.4、Fig.12 和重载推理使用；其中没有训练循环。 |
| 8 | [run_gpu_queue.sh](run_gpu_queue.sh) | 将六个候选分到两张卡，保存完整命令、任务日志和退出状态。 |

`run/qat` 只保留上述四个运行文件和本 README。现有数值与数据检查放在 [tests/quant](../../tests/quant/)；旧 JSON 汇总、旧缓存预检、重复策略文档和重复启动脚本已移除。

### 1.1 六任务如何复用原代码

`TaskData.module` 按任务导入相应模块；`build()` 返回 `{"train": ..., "val": ..., "test": ...}` 三个 prompt 数据集。`train_method()` 随后调用同一模块的原训练函数。

| 入口模块 | 原训练函数 | prompt 数据集 | 类别数 | 验证选模指标 |
| --- | --- | --- | ---: | --- |
| [cora_node_train.py](../cora_node_train.py) | `train_cora_node` | `SubgraphHierDataset` | 7 | Accuracy |
| [cora_link_train.py](../cora_link_train.py) | `train_cora_link` | `SubgraphLinkHierDataset` | 2 | AUC |
| [pubmed_node_train.py](../pubmed_node_train.py) | `train_pubmed_node` | `SubgraphHierDataset` | 3 | Accuracy |
| [pubmed_link_train.py](../pubmed_link_train.py) | `train_pubmed_link` | `SubgraphLinkHierDataset` | 2 | AUC |
| [arxiv_train.py](../arxiv_train.py) | `train_arxiv` | `SubgraphHierDataset` | 40 | Accuracy |
| [wn18rr_train.py](../wn18rr_train.py) | `train_wn18rr` | `SubgraphKGHierDataset` | 11 | Accuracy |

六个 `build_data()` 增加已编码数据的注入入口，两个 Link 任务额外接收固定划分和负边；[ofa_datasets.py](../../ofa_datasets.py) 因此增加固定负边入口。原训练函数的 DataLoader、BCE、Adam、StepLR、验证选模和 checkpoint 保存流程继续使用。共享的 `build_model()` 位于 Cora_node 模块，只构造 FP32 RGCN 与类别节点打分模型。

节点任务沿用数据集固定/官方划分。Cora_link、PubMed_link 按无向节点对划分 85%/5%/10%，正反向记录属于同一集合；每个集合配置等量固定负边，排除所有已知正边、自环和重复节点对。Link 与 WN18RR 仅用训练边构造消息传递底图；WN18RR 沿用官方三元组划分。

### 1.2 前端量化的具体内容

`texts[0]` 是全部原图顶点的文本。按图中边端点出现次数累计度数，最高的 `ceil(alpha*N)` 个顶点使用高位配置，其余使用低位配置；同度时按顶点 ID 排序。Link/KG 的度数只由训练底图计算。类别、NOI、边等辅助文本统一使用高位配置。

校准执行两遍 FP32 前向：第一遍确定范围，第二遍累计排除 padding 的 4096-bin 激活直方图。除 Arxiv 外使用全部顶点；Arxiv 默认从关键与普通两组按人数比例抽取最多 2048 个顶点。辅助文本全部参与校准，正式编码仍覆盖全部顶点。

同一进程的候选共享校准统计。固定 A/W 位宽后，选择量化重建均方误差最小的裁剪范围：激活逐张量，权重逐输出通道。位宽不超过 6 时搜索最大绝对值的 20%～100%，更高位宽搜索 95%～100%，步长 1%。代码中的 `scale` 表示裁剪端点；高低位状态均从原 FP32 数据独立生成，并在 GNN 训练前冻结。

量化覆盖 Linear 输入与权重，以及 attention 的 QKᵀ、PV 两次矩阵乘法。Linear 使用 A×W，attention 两个输入使用 A×A；Softmax、LayerNorm、GELU、bias、残差、pooling 和累加保留浮点。实现通过舍入、裁剪、反量化模拟误差，输出特征仍是 FP32 数组。

## 第二章：实验产出与运行脚本

### 2.1 两组实验分别得到什么

Fig.4 固定已训练的最佳 FP32 GNN，分别评估原特征、清零最低度数 10% 顶点特征、清零最高度数 10% 顶点特征。三种条件保持图结构和权重不变，不重新训练。

Fig.12 对 FP32 和六组 HEAT 分别编码、独立训练 GNN，报告各自最佳验证 checkpoint 的测试 Accuracy；两个 Link 任务同时报告 AUC。每个候选均有结果，没有中途淘汰。A 为激活位宽、W 为权重位宽，名称中前一组用于关键顶点，后一组用于普通顶点。

| GPU | HEAT 配置 | 额外实验 |
| --- | --- | --- |
| 0 | `A8W8_A6W6`、`A8W8_A4W4`、`A8W8_A2W4` | `--skip-fp32`，只运行三个候选 |
| 1 | `A10W8_A6W6`、`A10W8_A4W4`、`A10W8_A2W4` | 先运行 FP32 和 Fig.4 |

每种方法在模型初始化前重设相同种子。训练及训练内验证沿用原函数的随机流程；训练后的统一评估每次按 `seed + 10000 + repeat` 固定采样，供各方法和遮蔽条件比较。统一评估不参与选模；它与原训练函数末尾打印的指标可能因采样不同而略有差异。

### 2.2 双卡与单任务命令

在仓库根目录运行。以下保留 2026-10-17 跳过已完成 Cora_node、运行其余五任务的双卡启动命令；该轮队列已全部完成，结果见 2.3 节。重跑时须更换 `OUTPUT_ROOT` 和 tmux 会话名，避免向已有实验追加日志。

```bash
tmux new-session -d -s heat-gpu0 \
  -c /data1/xxr_data/GNN/GNN-Task_Relation \
  'OUTPUT_ROOT=outputs/heat_frontend_parallel_20261017 TASK_LIST="cora_link pubmed_node pubmed_link arxiv wn18rr" bash run/qat/run_gpu_queue.sh 0'
tmux new-session -d -s heat-gpu1 \
  -c /data1/xxr_data/GNN/GNN-Task_Relation \
  'OUTPUT_ROOT=outputs/heat_frontend_parallel_20261017 TASK_LIST="cora_link pubmed_node pubmed_link arxiv wn18rr" bash run/qat/run_gpu_queue.sh 1'
tmux set-option -t heat-gpu0 remain-on-exit on
tmux set-option -t heat-gpu1 remain-on-exit on

tmux attach -t heat-gpu0
# 另一张卡：tmux attach -t heat-gpu1
```

不设置 `TASK_LIST` 时，脚本默认运行全部六任务。每卡一个进程，按任务顺序运行；单任务失败后记录错误并继续下一任务，队列最终返回非零退出码。两卡分别校准，使用相同的 seed、样本划分、顶点选择和校准抽样规则。

单独比较 Cora_node 的 FP32 与全部六个候选，可直接使用实验入口：

```bash
mkdir -p outputs/heat_cora_review
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /data1/xxr_data/new_conda/ofa/bin/python -u run/qat/experiment.py \
  --task cora_node --output outputs/heat_cora_review \
  --epochs 50 --workers 0 2>&1 | tee outputs/heat_cora_review/run.log
```

附加 `--heat-configs A10W8_A6W6` 可只比较 FP32 和一个候选。双卡脚本默认使用上述 Python，也可通过 `PYTHON_BIN` 指定环境。ST 从本地模型缓存读取；Arxiv 的原数据加载流程仍可能访问数据源。

| 设置 | 默认值或当前命令 | 含义 |
| --- | --- | --- |
| `--epochs` / `--seed` | 50 / 1 | 每个方法的训练预算 / 随机种子 |
| `--alpha` | 0.1 | 高位编码的顶点比例 |
| `--batch-size` | 128 | GNN 训练与评估的 batch size |
| `--encode-batch-size` / `--max-length` | 16 / 500 | ST 文本 batch size / token 上限 |
| `--workers` | CLI 默认 4，后台命令为 0 | DataLoader worker 数 |
| `--arxiv-calibration-nodes` | 2048；0 表示全部 | Arxiv 校准顶点数上限 |
| prompt 采样 | 2-hop，每跳最多 100 个顶点 | 原数据集的邻域采样规则 |
| ST / GNN | `multi-qa-distilbert-cos-v1` / 6 层 RGCN | 768 维特征；GNN FP32，dropout=0 |
| 优化器 | Adam，lr=0.0001，weight decay=0 | StepLR 每 15 epoch 将学习率乘 0.5 |

### 2.3 已完成结果与日志依据

原六任务实验完成 FP32 和六组 HEAT，共 42 组方法，均为 seed=1、50 epoch。2026-11-07 又完成 PubMed_node 三组配置的 50→150 轮续训，见 2.3.3 节；所有 GNN 保持 FP32。原 Fig.12 数据取日志中的 `FIG12` 行，续训统一评估取 `RESUMED` 行和 `metrics.json`，Fig.4 数据取原日志的 `FIG4` 行。原结果与续训结果分别标明预算；训练内验证和统一评估的区别见 2.1 节。

Accuracy 和 AUC 均以百分比表示。各任务在相同训练预算的结果表内比较配置，**加粗每个验证/测试指标列的最高值，并列最高全部加粗**；耗时列不加粗。Link 的最佳 checkpoint 按验证 AUC 选择，其余任务按验证 Accuracy 选择；各指标列的最大值可能来自不同配置，测试指标不参与选模。

Cora_node 单独运行，其余五任务由双卡队列完成。下表时间均为 Asia/Shanghai；双卡任务的完成时间取两张卡中较晚的一次 `DONE`。

| 任务 | 完成时间 | FP32 / A10W8 组日志 | A8W8 组日志 |
| --- | --- | --- | --- |
| Cora_node | 2026-10-17 20:55:05 | [全部七组方法与 Fig.4](../../outputs/heat_frontend_full_20261017/run.log) | 同一日志 |
| Cora_link | 2026-10-17 22:30:02 | [GPU1 日志（含 Fig.4）](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log) | [GPU0 日志](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/run.log) |
| PubMed_node（原 50 轮） | 2026-10-17 22:53:32 | [GPU1 日志（含 Fig.4）](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/run.log) | [GPU0 日志](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/run.log) |
| PubMed_node（续训 150 次更新，三配置） | 2026-11-07 12:58:17 | [续训总日志（GPU0 串行）](../../outputs/heat_pubmed_resume150_20261107_122357/logs/queue.log) | [A8W8_A4W4 续训日志](../../outputs/heat_pubmed_resume150_20261107_122357/logs/HEAT_A8W8_A4W4.log) |
| PubMed_link | 2026-10-18 14:49:13 | [GPU1 日志（含 Fig.4）](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log) | [GPU0 日志](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/run.log) |
| Arxiv | 2026-10-19 19:02:24 | [GPU1 日志（含 Fig.4）](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log) | [GPU0 日志](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/run.log) |
| WN18RR | 2026-10-20 13:15:27 | [GPU1 日志（含 Fig.4）](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log) | [GPU0 日志](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/run.log) |

两队列均以 `QUEUE FINISHED ... failed=0` 结束：[GPU0 总日志](../../outputs/heat_frontend_parallel_20261017/logs/gpu0.log)于 2026-10-19 21:45:04 完成，[GPU1 总日志](../../outputs/heat_frontend_parallel_20261017/logs/gpu1.log)于 2026-10-20 13:15:27 完成。原 42 组方法对应的 `best_model.pt`、`last_model.pt` 及 36 组 HEAT 的 `quant_state.pt` 均已核对存在。PubMed_node 续训另保存三组 best/last、两组冻结量化状态副本及 100/150 轮快照；[完成记录](../../outputs/heat_pubmed_resume150_20261107_122357/finished.json)显示 `failed=[]`。

#### 2.3.1 Cora_node：Fig.12

| 配置 | 验证 Accuracy | 测试 Accuracy | 原训练函数耗时（秒） | 统一评估耗时（秒） |
| --- | ---: | ---: | ---: | ---: |
| FP32 | **64.4000%** | **66.3926%** | 156.55 | 6.02 |
| A8W8_A6W6 | 61.0000% | 60.9768% | 147.02 | 5.87 |
| A8W8_A4W4 | 43.0000% | 42.0213% | 134.47 | 3.90 |
| A8W8_A2W4 | 52.6000% | 47.7273% | 122.21 | 3.85 |
| A10W8_A6W6 | 61.8000% | 61.0251% | 121.15 | 4.53 |
| A10W8_A4W4 | 41.4000% | 40.7640% | 125.43 | 3.98 |
| A10W8_A2W4 | 48.2000% | 43.1335% | 119.02 | 4.32 |

#### 2.3.2 Cora_link：Fig.12

| 配置 | 验证 Accuracy | 测试 Accuracy | 验证 AUC | 测试 AUC | 原训练函数耗时（秒） | 统一评估耗时（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 79.9242% | **81.8182%** | 89.2060% | **91.2798%** | 1016.58 | 2.63 |
| A8W8_A6W6 | **82.5758%** | 81.2500% | **89.2885%** | 89.3882% | 1654.96 | 3.51 |
| A8W8_A4W4 | 77.2727% | 77.6515% | 86.0638% | 87.1244% | 1446.00 | 3.57 |
| A8W8_A2W4 | 75.5682% | 75.5682% | 87.5861% | 89.2784% | 1894.97 | 3.95 |
| A10W8_A6W6 | 80.3030% | 79.8295% | 88.9334% | 89.6655% | 1015.65 | 2.68 |
| A10W8_A4W4 | 79.3561% | 80.5871% | 87.6464% | 88.6190% | 1022.18 | 2.60 |
| A10W8_A2W4 | 71.4015% | 72.0644% | 87.2590% | 89.4847% | 1013.63 | 2.76 |

#### 2.3.3 PubMed_node：原 50 轮与续训 150 次更新

2026-11-07 12:58:17，FP32、A10W8_A6W6、A8W8_A4W4 三组全部完成累计 **150 次 Adam 更新**，无失败。训练节点为 60 个、batch size 为 128，每轮一次更新；从原第 50 轮 `last_model.pt` 恢复模型、Adam 和 StepLR，从第 51 轮继续，保持原学习率衰减。使用原冻结量化状态重新编码，GNN 仍为 FP32。原 checkpoint 未保存随机数状态，邻居采样重新设 seed=1，本次属于续训实验。

**最新：150 次更新预算内按验证指标选出的 best 权重。** 验证与测试均为固定采样种子的统一评估 Accuracy，提升以原 50 轮预算内 best 的测试 Accuracy 为基准，单位为百分点；其余四种 HEAT 配置仍只有原 50 轮结果。

| 配置 | best 轮次 | 验证 Accuracy | 测试 Accuracy | 原 50 轮测试 Accuracy | 测试提升（百分点） | 结果依据 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| FP32 | 87 | **72.4000%** | **73.1691%** | **70.1049%** | +3.0642 | [metrics.json](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/metrics.json) |
| A10W8_A6W6 | 78 | 68.0000% | 66.7902% | 46.8393% | +19.9509 | [metrics.json](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/metrics.json) |
| A8W8_A4W4 | 79 | 66.0000% | 63.7783% | 40.3560% | +23.4223 | [metrics.json](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/metrics.json) |

量化组测试 Accuracy 分别提升 **19.9509、23.4223 个百分点**，支持原 50 次更新不足是此前性能下降的重要因素；续训后与 FP32 的差距分别为 6.3789、9.3908 个百分点。三组在第 78～87 轮达到最佳训练内验证指标，100→150 轮均未再刷新最佳；这是当前 seed 和学习率计划下的结果。

新权重与快照见 2.4.1 节的 PubMed_node 清单；[续训实验说明](../../outputs/heat_pubmed_resume150_20261107_122357/README.md)、[总日志](../../outputs/heat_pubmed_resume150_20261107_122357/logs/queue.log)和[完成状态](../../outputs/heat_pubmed_resume150_20261107_122357/status.json)保留完整来源。

**历史对照：原 50 轮 Fig.12。** 以下七种配置使用相同的原 50 轮预算。

| 配置 | 验证 Accuracy | 测试 Accuracy | 原训练函数耗时（秒） | 统一评估耗时（秒） |
| --- | ---: | ---: | ---: | ---: |
| FP32 | **70.0000%** | **70.1049%** | 147.04 | 33.47 |
| A8W8_A6W6 | 45.4000% | 41.0033% | 176.28 | 44.63 |
| A8W8_A4W4 | 44.2000% | 40.3560% | 174.31 | 46.83 |
| A8W8_A2W4 | 45.2000% | 41.9168% | 168.30 | 44.36 |
| A10W8_A6W6 | 46.2000% | 46.8393% | 145.34 | 33.36 |
| A10W8_A4W4 | 49.6000% | 47.8050% | 153.55 | 37.90 |
| A10W8_A2W4 | 44.6000% | 41.2956% | 146.71 | 38.69 |

#### 2.3.4 PubMed_link：Fig.12

| 配置 | 验证 Accuracy | 测试 Accuracy | 验证 AUC | 测试 AUC | 原训练函数耗时（秒） | 统一评估耗时（秒） |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | 93.0280% | 93.0859% | **97.7691%** | 97.9632% | 10594.82 | 29.62 |
| A8W8_A6W6 | 92.3962% | 92.6799% | 97.5856% | 97.8418% | 14736.15 | 40.66 |
| A8W8_A4W4 | 90.9070% | 91.1911% | 97.2786% | 97.8248% | 15863.02 | 42.80 |
| A8W8_A2W4 | 90.4332% | 90.1421% | 97.0698% | 97.1930% | 14268.30 | 32.29 |
| A10W8_A6W6 | **93.2085%** | **93.4243%** | 97.6543% | **98.0670%** | 10463.88 | 29.82 |
| A10W8_A4W4 | 92.2383% | 92.0708% | 97.0838% | 97.4789% | 18141.79 | 41.44 |
| A10W8_A2W4 | 91.7870% | 91.6873% | 97.0368% | 96.9757% | 18408.98 | 56.02 |

#### 2.3.5 Arxiv：Fig.12

| 配置 | 验证 Accuracy | 测试 Accuracy | 原训练函数耗时（秒） | 统一评估耗时（秒） |
| --- | ---: | ---: | ---: | ---: |
| FP32 | **73.7743%** | **71.9235%** | 27689.42 | 524.82 |
| A8W8_A6W6 | 72.5360% | 71.1479% | 26718.96 | 300.97 |
| A8W8_A4W4 | 70.2540% | 68.6563% | 25945.65 | 308.20 |
| A8W8_A2W4 | 71.2037% | 69.6150% | 25614.30 | 289.38 |
| A10W8_A6W6 | 72.5125% | 70.6397% | 21303.93 | 267.19 |
| A10W8_A4W4 | 70.3715% | 69.5142% | 21000.59 | 265.28 |
| A10W8_A2W4 | 70.5158% | 68.6295% | 25974.98 | 305.28 |

#### 2.3.6 WN18RR：Fig.12

| 配置 | 验证 Accuracy | 测试 Accuracy | 原训练函数耗时（秒） | 统一评估耗时（秒） |
| --- | ---: | ---: | ---: | ---: |
| FP32 | **97.7917%** | **97.4793%** | 16423.03 | 15.17 |
| A8W8_A6W6 | 97.3303% | **97.4793%** | 13406.70 | 15.45 |
| A8W8_A4W4 | 97.2973% | 96.7454% | 12851.81 | 13.48 |
| A8W8_A2W4 | 97.5280% | 97.1602% | 13027.99 | 14.42 |
| A10W8_A6W6 | 97.3632% | 97.2240% | 15747.12 | 18.75 |
| A10W8_A4W4 | 97.2314% | 97.1283% | 16235.45 | 14.73 |
| A10W8_A2W4 | 97.6928% | 97.4474% | 16653.75 | 16.23 |

#### 2.3.7 六任务 Fig.4：固定 FP32 模型的特征遮蔽

各任务使用其最佳 FP32 GNN，依次评估不遮蔽、清零最低度数 10% 顶点特征、清零最高度数 10% 顶点特征；不改变图结构，也不重新训练。下表加粗各任务三种条件中验证/测试 Accuracy 的最高值，并列同样加粗。

| 任务 | 遮蔽条件 | 遮蔽顶点数 | 验证 Accuracy | 测试 Accuracy | 统一评估耗时（秒） |
| --- | --- | ---: | ---: | ---: | ---: |
| Cora_node | 不遮蔽 | 0 | **64.4000%** | **66.3926%** | 5.81 |
| Cora_node | 最低度数 10% | 271 | 62.6000% | 63.9265% | 5.75 |
| Cora_node | 最高度数 10% | 271 | 58.8000% | 59.4294% | 5.93 |
| Cora_link | 不遮蔽 | 0 | **79.9242%** | **81.8182%** | 2.63 |
| Cora_link | 最低度数 10% | 271 | 79.5455% | 79.8295% | 2.64 |
| Cora_link | 最高度数 10% | 271 | 64.0152% | 65.4356% | 2.63 |
| PubMed_node | 不遮蔽 | 0 | **70.0000%** | **70.1049%** | 34.91 |
| PubMed_node | 最低度数 10% | 1972 | 68.4000% | 68.7686% | 33.77 |
| PubMed_node | 最高度数 10% | 1972 | 60.8000% | 61.8312% | 34.27 |
| PubMed_link | 不遮蔽 | 0 | **93.0280%** | **93.0859%** | 29.69 |
| PubMed_link | 最低度数 10% | 1972 | 90.9070% | 90.7625% | 29.25 |
| PubMed_link | 最高度数 10% | 1972 | 89.1020% | 88.6984% | 29.31 |
| Arxiv | 不遮蔽 | 0 | **73.7743%** | **71.9235%** | 456.39 |
| Arxiv | 最低度数 10% | 16935 | 72.0762% | 70.9030% | 275.23 |
| Arxiv | 最高度数 10% | 16935 | 65.4116% | 63.6278% | 267.44 |
| WN18RR | 不遮蔽 | 0 | **97.7917%** | **97.4793%** | 17.11 |
| WN18RR | 最低度数 10% | 4095 | 96.6051% | 96.4901% | 18.78 |
| WN18RR | 最高度数 10% | 4095 | 91.0349% | 90.8743% | 18.71 |

两个 Link 任务同一批 Fig.4 评估的 AUC 如下，同样按任务和指标列加粗三种条件中的最高值：

| 任务 | 遮蔽条件 | 验证 AUC | 测试 AUC |
| --- | --- | ---: | ---: |
| Cora_link | 不遮蔽 | **89.2060%** | **91.2798%** |
| Cora_link | 最低度数 10% | 88.5409% | 88.7018% |
| Cora_link | 最高度数 10% | 70.3125% | 73.7306% |
| PubMed_link | 不遮蔽 | **97.7691%** | **97.9632%** |
| PubMed_link | 最低度数 10% | 96.3522% | 96.4657% |
| PubMed_link | 最高度数 10% | 95.1763% | 94.9952% |

#### 2.3.8 任务总耗时与日志核对

下表为日志 `COMPLETE` 行记录的任务总秒数。Cora_node 的七组方法在单个进程中运行；其余任务的 GPU0、GPU1 各自计时，包含的方法不同，不能将两列之和当作任务的墙钟耗时。

| 任务 | 单进程全部七组（秒） | GPU0 三组 A8W8（秒） | GPU1 FP32 与三组 A10W8（秒） |
| --- | ---: | ---: | ---: |
| Cora_node | 1050.88 | — | — |
| Cora_link | — | 5102.47 | 4136.06 |
| PubMed_node | — | 1403.89 | 1349.95 |
| PubMed_link | — | 45762.31 | 58356.24 |
| Arxiv | — | 83391.14 | 101585.06 |
| WN18RR | — | 39521.39 | 65577.27 |

可从仓库根目录重新提取原始结果和完成标记：

```bash
rg '^(FIG4|FIG12|ST theoretical|COMPLETE|FAILED|QUEUE FINISHED)' outputs/heat_frontend_full_20261017/run.log outputs/heat_frontend_parallel_20261017/logs/gpu{0,1}.log
```

`train_eval_seconds` 包含原训练函数内部的训练、验证、checkpoint 保存及最终评估，不含模型和数据集构建。`inference_seconds` 是额外统一评估的验证集与测试集合计时间。`COMPLETE` 是包含校准、编码、全部方法训练和评估的任务总秒数。

理论统计继续保留：权重压缩比计入高低两组量化权重、浮点保留参数及 scale/grid 元数据；激活压缩比按编码时记录的量化输入元素计算；`normalized_bitops` 以 8×8 位乘法为基准。这些是前端理论成本，不表示实际文件压缩比或 GPU 加速比。

### 2.4 保存与重载

每个任务输出目录中保存：

| 相对路径 | 内容 |
| --- | --- |
| `artifacts/vertices.pt` | 参数、划分、固定负边、度数及关键/校准顶点 ID |
| `artifacts/HEAT_<config>/quant_state.pt` | 对应候选高低位编码的冻结 scale 和位宽 |
| `artifacts/<method>/best_model.pt`、`last_model.pt` | 原训练函数保存的 checkpoint；含模型、优化器和调度器状态 |

#### 2.4.1 六任务权重清单

原六任务 × 七种配置保存 **42 份 best、42 份 last** 及 **36 份 HEAT `quant_state.pt`**；PubMed_node 续训额外保存三组 best/last、两份原量化状态副本和里程碑快照。以下按每种配置列出当前最新版本：PubMed_node 的 FP32、A10W8_A6W6、A8W8_A4W4 已切换到续训目录，`last` 为第 150 轮；其余配置仍为原 50 轮。轮次均读取 checkpoint 的 `epoch` 字段核对，原实验文件继续保留。

表中的配置指 **ST 前端文本编码配置**：`FP32` 表示不量化，HEAT 的前一组 A/W 用于关键顶点，后一组用于普通顶点；**所有配置对应的 GNN 权重均为 `torch.float32`**。HEAT 方法的目录名带 `HEAT_` 前缀。

- `best`：按验证指标严格提升时保存；Cora_link、PubMed_link 使用验证 AUC，其余任务使用验证 Accuracy，并列时保留首次达到该值的轮次。
- `last`：对应实验最后一轮训练结束时保存；原实验为第 50 轮，PubMed_node 三组续训为第 150 轮。
- 两种模式均保存 `epoch`、`model`、`optimizer`、`scheduler`；`best` 另保存选模时的 `valid_acc` 或 `valid_auc`。

各表先列出相对仓库根目录的权重目录，路径列直接链接到对应 checkpoint。HEAT 同一方法目录下另有 `quant_state.pt`，保存冻结的位宽、scale 等量化状态。它与 GNN checkpoint 配合原始预训练 ST 使用，不包含独立打包的完整低位 ST 权重。

指标均为百分比，来源与空值含义如下：

- `best` 的验证/测试 Accuracy 以及 Link AUC 均为固定采样种子的统一评估：原实验取 `FIG12`，PubMed_node 续训取 `RESUMED` 和 `metrics.json`，与 2.3 节对应版本一致。
- 原 50 轮 `last` 的验证指标取第 50 轮训练日志：节点/关系分类记录 Accuracy，Link 只记录 AUC，属于训练内验证口径。PubMed_node 续训 `last` 的验证/测试 Accuracy 均取训练结束后的统一评估。
- `—` 表示原日志未记录该模式的该项指标。原 50 轮实验未单独对 `last` 做统一验证/测试评估；PubMed_node 续训已评估 best 和 last。原 `best` 与 `last` 同为第 50 轮时，也仅在 `best` 行列出原 `FIG12` 结果。
- 各任务在相同训练预算、相同 `best`/`last` 模式内比较配置，加粗各指标列的最高值，并列全部加粗。PubMed_node 的 150 次更新与原 50 轮配置分表展示。指标来源链接指向相应日志行；统一评估不参与选模。

##### Cora_node（`cora_node`）

权重目录（相对仓库根目录）：

- `outputs/heat_frontend_full_20261017/cora_node/artifacts/`：全部七种配置。

| ST 前端配置 | 模式 | 轮次 | 验证 Accuracy | 测试 Accuracy | 权重路径 | 指标来源 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| FP32 | best | 48 | **64.4000%** | **66.3926%** | [FP32/best_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/FP32/best_model.pt) | [FIG12](../../outputs/heat_frontend_full_20261017/run.log#L93) |
| FP32 | last | 50 | **61.4000%** | — | [FP32/last_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/FP32/last_model.pt) | [epoch 50](../../outputs/heat_frontend_full_20261017/run.log#L72) |
| A8W8_A6W6 | best | 43 | 61.0000% | 60.9768% | [HEAT_A8W8_A6W6/best_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A8W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_full_20261017/run.log#L185) |
| A8W8_A6W6 | last | 50 | 60.8000% | — | [HEAT_A8W8_A6W6/last_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A8W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_full_20261017/run.log#L164) |
| A8W8_A4W4 | best | 42 | 43.0000% | 42.0213% | [HEAT_A8W8_A4W4/best_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A8W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_full_20261017/run.log#L270) |
| A8W8_A4W4 | last | 50 | 41.8000% | — | [HEAT_A8W8_A4W4/last_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A8W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_full_20261017/run.log#L249) |
| A8W8_A2W4 | best | 48 | 52.6000% | 47.7273% | [HEAT_A8W8_A2W4/best_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A8W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_full_20261017/run.log#L355) |
| A8W8_A2W4 | last | 50 | 51.8000% | — | [HEAT_A8W8_A2W4/last_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A8W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_full_20261017/run.log#L334) |
| A10W8_A6W6 | best | 43 | 61.8000% | 61.0251% | [HEAT_A10W8_A6W6/best_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A10W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_full_20261017/run.log#L440) |
| A10W8_A6W6 | last | 50 | 59.6000% | — | [HEAT_A10W8_A6W6/last_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A10W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_full_20261017/run.log#L419) |
| A10W8_A4W4 | best | 47 | 41.4000% | 40.7640% | [HEAT_A10W8_A4W4/best_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A10W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_full_20261017/run.log#L525) |
| A10W8_A4W4 | last | 50 | 40.0000% | — | [HEAT_A10W8_A4W4/last_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A10W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_full_20261017/run.log#L504) |
| A10W8_A2W4 | best | 42 | 48.2000% | 43.1335% | [HEAT_A10W8_A2W4/best_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A10W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_full_20261017/run.log#L610) |
| A10W8_A2W4 | last | 50 | 43.6000% | — | [HEAT_A10W8_A2W4/last_model.pt](../../outputs/heat_frontend_full_20261017/cora_node/artifacts/HEAT_A10W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_full_20261017/run.log#L589) |

##### Cora_link（`cora_link`）

权重目录（相对仓库根目录）：

- `outputs/heat_frontend_parallel_20261017/gpu0/cora_link/artifacts/`：A8W8 三种配置。
- `outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/`：FP32 与 A10W8 三种配置。

| ST 前端配置 | 模式 | 轮次 | 验证 Accuracy | 测试 Accuracy | 验证 AUC | 测试 AUC | 权重路径 | 指标来源 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| FP32 | best | 21 | 79.9242% | **81.8182%** | 89.2060% | **91.2798%** | [FP32/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/FP32/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log#L92) |
| FP32 | last | 50 | — | — | 88.3186% | — | [FP32/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/FP32/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log#L71) |
| A8W8_A6W6 | best | 16 | **82.5758%** | 81.2500% | **89.2885%** | 89.3882% | [HEAT_A8W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/artifacts/HEAT_A8W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/run.log#L97) |
| A8W8_A6W6 | last | 50 | — | — | **88.8925%** | — | [HEAT_A8W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/artifacts/HEAT_A8W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/run.log#L76) |
| A8W8_A4W4 | best | 16 | 77.2727% | 77.6515% | 86.0638% | 87.1244% | [HEAT_A8W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/artifacts/HEAT_A8W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/run.log#L182) |
| A8W8_A4W4 | last | 50 | — | — | 83.5321% | — | [HEAT_A8W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/artifacts/HEAT_A8W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/run.log#L161) |
| A8W8_A2W4 | best | 17 | 75.5682% | 75.5682% | 87.5861% | 89.2784% | [HEAT_A8W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/artifacts/HEAT_A8W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/run.log#L267) |
| A8W8_A2W4 | last | 50 | — | — | 87.3558% | — | [HEAT_A8W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/artifacts/HEAT_A8W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/cora_link/run.log#L246) |
| A10W8_A6W6 | best | 21 | 80.3030% | 79.8295% | 88.9334% | 89.6655% | [HEAT_A10W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/HEAT_A10W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log#L184) |
| A10W8_A6W6 | last | 50 | — | — | 87.6915% | — | [HEAT_A10W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/HEAT_A10W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log#L163) |
| A10W8_A4W4 | best | 18 | 79.3561% | 80.5871% | 87.6464% | 88.6190% | [HEAT_A10W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/HEAT_A10W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log#L269) |
| A10W8_A4W4 | last | 50 | — | — | 85.0953% | — | [HEAT_A10W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/HEAT_A10W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log#L248) |
| A10W8_A2W4 | best | 17 | 71.4015% | 72.0644% | 87.2590% | 89.4847% | [HEAT_A10W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/HEAT_A10W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log#L354) |
| A10W8_A2W4 | last | 50 | — | — | 86.6298% | — | [HEAT_A10W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/HEAT_A10W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/run.log#L333) |

##### PubMed_node（`pubmed_node`）

权重目录（相对仓库根目录）：

- **最新三组，150 次更新**：`outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/`，包含 FP32、HEAT_A10W8_A6W6、HEAT_A8W8_A4W4。
- 原 A8W8 组的 50 轮目录：`outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/artifacts/`；A8W8_A6W6、A8W8_A2W4 尚未续训。
- 原 FP32/A10W8 组的 50 轮目录：`outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/artifacts/`；A10W8_A4W4、A10W8_A2W4 尚未续训。

已续训三组的原 50 轮版本仍在相应旧目录；下方三组的 best/last 链接均指向新的续训目录。

**最新三组：150 次更新预算，验证/测试均为统一评估。** A8W8_A4W4 在第 79 轮选模时验证 Accuracy 为 66.2%，固定采样种子重评为 66.0%，表中列出后者。

| ST 前端配置 | 模式 | 轮次 | 验证 Accuracy | 测试 Accuracy | 权重路径 | 指标来源 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| FP32 | best | 87 | **72.4000%** | **73.1691%** | [FP32/best_model.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/best_model.pt) | [RESUMED](../../outputs/heat_pubmed_resume150_20261107_122357/logs/FP32.log#L142) |
| FP32 | last | 150 | **71.0000%** | **73.2265%** | [FP32/last_model.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/last_model.pt) | [RESUMED](../../outputs/heat_pubmed_resume150_20261107_122357/logs/FP32.log#L143) |
| A10W8_A6W6 | best | 78 | 68.0000% | 66.7902% | [HEAT_A10W8_A6W6/best_model.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/best_model.pt) | [RESUMED](../../outputs/heat_pubmed_resume150_20261107_122357/logs/HEAT_A10W8_A6W6.log#L139) |
| A10W8_A6W6 | last | 150 | 67.2000% | 66.7589% | [HEAT_A10W8_A6W6/last_model.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/last_model.pt) | [RESUMED](../../outputs/heat_pubmed_resume150_20261107_122357/logs/HEAT_A10W8_A6W6.log#L140) |
| A8W8_A4W4 | best | 79 | 66.0000% | 63.7783% | [HEAT_A8W8_A4W4/best_model.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/best_model.pt) | [RESUMED](../../outputs/heat_pubmed_resume150_20261107_122357/logs/HEAT_A8W8_A4W4.log#L139) |
| A8W8_A4W4 | last | 150 | 64.0000% | 63.1675% | [HEAT_A8W8_A4W4/last_model.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/last_model.pt) | [RESUMED](../../outputs/heat_pubmed_resume150_20261107_122357/logs/HEAT_A8W8_A4W4.log#L140) |

**其余四组：原 50 轮版本。**

| ST 前端配置 | 模式 | 轮次 | 验证 Accuracy | 测试 Accuracy | 权重路径 | 指标来源 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| A8W8_A6W6 | best | 1 | 45.4000% | 41.0033% | [HEAT_A8W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/artifacts/HEAT_A8W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/run.log#L98) |
| A8W8_A6W6 | last | 50 | 40.4000% | — | [HEAT_A8W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/artifacts/HEAT_A8W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/run.log#L77) |
| A8W8_A2W4 | best | 13 | 45.2000% | 41.9168% | [HEAT_A8W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/artifacts/HEAT_A8W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/run.log#L268) |
| A8W8_A2W4 | last | 50 | 43.0000% | — | [HEAT_A8W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/artifacts/HEAT_A8W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_node/run.log#L247) |
| A10W8_A4W4 | best | 46 | **49.6000%** | **47.8050%** | [HEAT_A10W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/artifacts/HEAT_A10W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/run.log#L270) |
| A10W8_A4W4 | last | 50 | **49.4000%** | — | [HEAT_A10W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/artifacts/HEAT_A10W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/run.log#L249) |
| A10W8_A2W4 | best | 32 | 44.6000% | 41.2956% | [HEAT_A10W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/artifacts/HEAT_A10W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/run.log#L355) |
| A10W8_A2W4 | last | 50 | 43.0000% | — | [HEAT_A10W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/artifacts/HEAT_A10W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_node/run.log#L334) |

**续训快照与逐轮数据。** 下列路径均属于新实验目录；`epoch_100.pt`、`epoch_150.pt` 分别包含第 100、150 次更新后的模型、优化器和调度器状态。三组的 100 次更新预算 best 与 150 次更新预算 best 分别为第 87、78、79 轮。

| 配置 | 第 100 轮完整权重 | 第 150 轮完整权重 | 截至第 100 轮 best | 截至第 150 轮 best | 逐轮数据 |
| --- | --- | --- | --- | --- | --- |
| FP32 | [epoch_100.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/epoch_100.pt) | [epoch_150.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/epoch_150.pt) | [best_through_epoch_100.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/best_through_epoch_100.pt) | [best_through_epoch_150.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/best_through_epoch_150.pt) | [epochs_51_150.csv](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/epochs_51_150.csv) |
| A10W8_A6W6 | [epoch_100.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/epoch_100.pt) | [epoch_150.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/epoch_150.pt) | [best_through_epoch_100.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/best_through_epoch_100.pt) | [best_through_epoch_150.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/best_through_epoch_150.pt) | [epochs_51_150.csv](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/epochs_51_150.csv) |
| A8W8_A4W4 | [epoch_100.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/epoch_100.pt) | [epoch_150.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/epoch_150.pt) | [best_through_epoch_100.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/best_through_epoch_100.pt) | [best_through_epoch_150.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/best_through_epoch_150.pt) | [epochs_51_150.csv](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/epochs_51_150.csv) |

冻结量化状态：[A10W8_A6W6 quant_state.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A10W8_A6W6/quant_state.pt)、[A8W8_A4W4 quant_state.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/HEAT_A8W8_A4W4/quant_state.pt)；重载参数与划分：[vertices.pt](../../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/vertices.pt)。FP32 无量化状态文件。

##### PubMed_link（`pubmed_link`）

权重目录（相对仓库根目录）：

- `outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/artifacts/`：A8W8 三种配置。
- `outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/`：FP32 与 A10W8 三种配置。

| ST 前端配置 | 模式 | 轮次 | 验证 Accuracy | 测试 Accuracy | 验证 AUC | 测试 AUC | 权重路径 | 指标来源 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| FP32 | best | 16 | 93.0280% | 93.0859% | **97.7691%** | 97.9632% | [FP32/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/FP32/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log#L93) |
| FP32 | last | 50 | — | — | **96.9192%** | — | [FP32/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/FP32/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log#L72) |
| A8W8_A6W6 | best | 16 | 92.3962% | 92.6799% | 97.5856% | 97.8418% | [HEAT_A8W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/artifacts/HEAT_A8W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/run.log#L98) |
| A8W8_A6W6 | last | 50 | — | — | 96.4591% | — | [HEAT_A8W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/artifacts/HEAT_A8W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/run.log#L77) |
| A8W8_A4W4 | best | 10 | 90.9070% | 91.1911% | 97.2786% | 97.8248% | [HEAT_A8W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/artifacts/HEAT_A8W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/run.log#L183) |
| A8W8_A4W4 | last | 50 | — | — | 96.3035% | — | [HEAT_A8W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/artifacts/HEAT_A8W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/run.log#L162) |
| A8W8_A2W4 | best | 25 | 90.4332% | 90.1421% | 97.0698% | 97.1930% | [HEAT_A8W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/artifacts/HEAT_A8W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/run.log#L268) |
| A8W8_A2W4 | last | 50 | — | — | 96.8014% | — | [HEAT_A8W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/artifacts/HEAT_A8W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/pubmed_link/run.log#L247) |
| A10W8_A6W6 | best | 10 | **93.2085%** | **93.4243%** | 97.6543% | **98.0670%** | [HEAT_A10W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/HEAT_A10W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log#L185) |
| A10W8_A6W6 | last | 50 | — | — | 96.5642% | — | [HEAT_A10W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/HEAT_A10W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log#L164) |
| A10W8_A4W4 | best | 15 | 92.2383% | 92.0708% | 97.0838% | 97.4789% | [HEAT_A10W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/HEAT_A10W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log#L270) |
| A10W8_A4W4 | last | 50 | — | — | 96.1774% | — | [HEAT_A10W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/HEAT_A10W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log#L249) |
| A10W8_A2W4 | best | 32 | 91.7870% | 91.6873% | 97.0368% | 96.9757% | [HEAT_A10W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/HEAT_A10W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log#L355) |
| A10W8_A2W4 | last | 50 | — | — | 96.6901% | — | [HEAT_A10W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/HEAT_A10W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/run.log#L334) |

##### Arxiv（`arxiv`）

权重目录（相对仓库根目录）：

- `outputs/heat_frontend_parallel_20261017/gpu0/arxiv/artifacts/`：A8W8 三种配置。
- `outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/`：FP32 与 A10W8 三种配置。

| ST 前端配置 | 模式 | 轮次 | 验证 Accuracy | 测试 Accuracy | 权重路径 | 指标来源 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| FP32 | best | 7 | **73.7743%** | **71.9235%** | [FP32/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/FP32/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log#L93) |
| FP32 | last | 50 | **70.7742%** | — | [FP32/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/FP32/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log#L72) |
| A8W8_A6W6 | best | 7 | 72.5360% | 71.1479% | [HEAT_A8W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/artifacts/HEAT_A8W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/run.log#L98) |
| A8W8_A6W6 | last | 50 | 70.5527% | — | [HEAT_A8W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/artifacts/HEAT_A8W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/run.log#L77) |
| A8W8_A4W4 | best | 7 | 70.2540% | 68.6563% | [HEAT_A8W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/artifacts/HEAT_A8W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/run.log#L183) |
| A8W8_A4W4 | last | 50 | 68.1499% | — | [HEAT_A8W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/artifacts/HEAT_A8W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/run.log#L162) |
| A8W8_A2W4 | best | 17 | 71.2037% | 69.6150% | [HEAT_A8W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/artifacts/HEAT_A8W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/run.log#L268) |
| A8W8_A2W4 | last | 50 | 69.4990% | — | [HEAT_A8W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/artifacts/HEAT_A8W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/arxiv/run.log#L247) |
| A10W8_A6W6 | best | 7 | 72.5125% | 70.6397% | [HEAT_A10W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/HEAT_A10W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log#L185) |
| A10W8_A6W6 | last | 50 | 69.9419% | — | [HEAT_A10W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/HEAT_A10W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log#L164) |
| A10W8_A4W4 | best | 7 | 70.3715% | 69.5142% | [HEAT_A10W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/HEAT_A10W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log#L270) |
| A10W8_A4W4 | last | 50 | 68.5526% | — | [HEAT_A10W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/HEAT_A10W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log#L249) |
| A10W8_A2W4 | best | 31 | 70.5158% | 68.6295% | [HEAT_A10W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/HEAT_A10W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log#L355) |
| A10W8_A2W4 | last | 50 | 69.0426% | — | [HEAT_A10W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/HEAT_A10W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/run.log#L334) |

##### WN18RR（`wn18rr`）

权重目录（相对仓库根目录）：

- `outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/artifacts/`：A8W8 三种配置。
- `outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/`：FP32 与 A10W8 三种配置。

| ST 前端配置 | 模式 | 轮次 | 验证 Accuracy | 测试 Accuracy | 权重路径 | 指标来源 |
| --- | --- | ---: | ---: | ---: | --- | --- |
| FP32 | best | 16 | **97.7917%** | **97.4793%** | [FP32/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/FP32/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log#L94) |
| FP32 | last | 50 | 97.5610% | — | [FP32/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/FP32/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log#L73) |
| A8W8_A6W6 | best | 36 | 97.3303% | **97.4793%** | [HEAT_A8W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/artifacts/HEAT_A8W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/run.log#L99) |
| A8W8_A6W6 | last | 50 | 97.1984% | — | [HEAT_A8W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/artifacts/HEAT_A8W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/run.log#L78) |
| A8W8_A4W4 | best | 21 | 97.2973% | 96.7454% | [HEAT_A8W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/artifacts/HEAT_A8W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/run.log#L184) |
| A8W8_A4W4 | last | 50 | 97.0666% | — | [HEAT_A8W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/artifacts/HEAT_A8W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/run.log#L163) |
| A8W8_A2W4 | best | 18 | 97.5280% | 97.1602% | [HEAT_A8W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/artifacts/HEAT_A8W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/run.log#L269) |
| A8W8_A2W4 | last | 50 | 97.4621% | — | [HEAT_A8W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/artifacts/HEAT_A8W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu0/wn18rr/run.log#L248) |
| A10W8_A6W6 | best | 48 | 97.3632% | 97.2240% | [HEAT_A10W8_A6W6/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/HEAT_A10W8_A6W6/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log#L186) |
| A10W8_A6W6 | last | 50 | 97.2973% | — | [HEAT_A10W8_A6W6/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/HEAT_A10W8_A6W6/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log#L165) |
| A10W8_A4W4 | best | 50 | 97.2314% | 97.1283% | [HEAT_A10W8_A4W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/HEAT_A10W8_A4W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log#L271) |
| A10W8_A4W4 | last | 50 | 97.2973% | — | [HEAT_A10W8_A4W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/HEAT_A10W8_A4W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log#L250) |
| A10W8_A2W4 | best | 44 | 97.6928% | 97.4474% | [HEAT_A10W8_A2W4/best_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/HEAT_A10W8_A2W4/best_model.pt) | [FIG12](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log#L356) |
| A10W8_A2W4 | last | 50 | **97.6269%** | — | [HEAT_A10W8_A2W4/last_model.pt](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/HEAT_A10W8_A2W4/last_model.pt) | [epoch 50](../../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/run.log#L335) |

#### 2.4.2 重载推理

指标直接打印到日志；原训练函数的离线 WandB 日志继续保留。推理读取参数和冻结量化状态，重新编码全部文本，再加载指定候选的最佳 GNN，不重新校准。以下命令已指向 PubMed_node 最新续训目录；`--output` 必须包含末尾的 `pubmed_node`。同一目录可用 `--evaluate FP32` 或 `--evaluate HEAT_A8W8_A4W4` 重载另外两组，当前入口加载 `best_model.pt`：

```bash
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /data1/xxr_data/new_conda/ofa/bin/python \
  run/qat/experiment.py --task pubmed_node \
  --output outputs/heat_pubmed_resume150_20261107_122357/pubmed_node \
  --evaluate HEAT_A10W8_A6W6
```

现有八项 CPU 检查覆盖量化数值、ST 接入与状态重载、数据划分、文本加载及六任务原训练函数复用：

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /data1/xxr_data/new_conda/ofa/bin/python -m unittest discover -s tests/quant -v
```

## 第三章：执行时序

### 3.1 双卡任务分配

每张卡按自己的进度推进。两卡之间没有训练同步，也不共享内存中的校准统计或特征。

```mermaid
flowchart TD
    S["run_gpu_queue.sh：相同 TASK_LIST 与实验参数"]
    S --> G0["GPU0：当前任务"]
    S --> G1["GPU1：当前任务"]
    G0 --> C0["校准一次"]
    C0 --> H0["依次运行三个 A8W8 高位候选<br/>每项：编码 → 原函数完整训练 → 评估"]
    G1 --> F["FP32 编码、完整训练与评估<br/>固定模型执行 Fig.4"]
    F --> C1["校准一次"]
    C1 --> H1["依次运行三个 A10W8 高位候选<br/>每项：编码 → 原函数完整训练 → 评估"]
    H0 --> N0["记录状态；进入本卡下一任务"]
    H1 --> N1["记录状态；进入本卡下一任务"]
```

### 3.2 单任务：文本加载、量化编码与训练

```mermaid
sequenceDiagram
    participant E as experiment.main
    participant D as TaskData
    participant S as ST / STQuantizer
    participant T as experiment.train_method

    E->>D: load_texts=True，gen_data() 加载原图与全部文本
    D-->>E: 图、texts、划分、负边、度数
    E->>E: 确定关键顶点和校准顶点，保存 vertices.pt
    E->>S: 创建冻结的预训练 ST，接入量化组件
    opt 未设置 skip_fp32
        E->>S: 关闭量化，encode_features() 编码全部文本
        S-->>E: 数值特征，顶点部分为 [N,768]
        E->>T: FP32：初始化 GNN，完整训练并评估
        T-->>E: 最佳验证模型与 prompt 数据集
        E->>E: 固定模型，分别评估三种 Fig.4 遮蔽条件
    end
    E->>S: calibrate()：两遍 FP32 前向，收集范围和直方图
    S-->>E: 当前进程候选共用的校准统计
    loop 当前进程分配到的每个 HEAT 配置
        E->>S: make_state()：按位宽分别确定高低组 scale
        E->>S: encode_features()：关键顶点高位、普通顶点低位、辅助文本高位
        S-->>E: 数值特征，顶点部分为 [N,768]
        E->>D: prepare() 将数值特征写入图副本
        E->>E: 保存本配置 quant_state.pt
        E->>T: 重设 seed，重新初始化 GNN，完整训练并评估
        T-->>E: 本配置最佳模型与数据集
        E->>E: 释放当前配置模型与特征，进入下一配置
    end
```

`encode_features()` 在 FP32 与 HEAT 两条路径都调用 `TaskData.prepare()`；图中展开了 HEAT 路径。训练开始前全部文本已编码完成，DataLoader 只采样和拼接数值特征，不调用 ST。

### 3.3 单候选：复用原 train_cora_node 的训练时序

以 Cora_node 为例，B 个 prompt graph 各有 7 个类别节点。其他任务按各自类别数和原验证指标执行。

```mermaid
sequenceDiagram
    participant E as experiment.train_method
    participant D as TaskData / DataLoader
    participant T as train_cora_node
    participant G as FP32 GNN
    participant C as checkpoint

    E->>E: 重设相同 seed，build_model() 初始化 GNN
    E->>D: TaskData.build() → cora_node_train.build_data()
    D-->>E: train / val / test prompt 数据集
    E->>T: 调用原训练函数，开始 train_eval_seconds 计时
    T->>T: 建立 DataLoader、BCE、Adam、StepLR 和离线日志
    loop epoch 1 到 num_epochs
        T->>G: model.train()
        loop 每个训练 batch
            T->>D: 取样，采样邻域并拼接 prompt graph
            D-->>T: B 个样本；bin_labels 与 true_nodes_mask
            T->>G: 清空梯度，前向计算
            G-->>T: 类别节点 logits [7B,1]
            T->>T: 展平为 [7B]，与选中类别节点的 bin_labels 计算 BCE
            T->>G: loss.backward()，Adam 更新 GNN
        end
        T->>T: StepLR.step()
        opt 到达 val_interval
            T->>G: eval + no_grad，验证 Accuracy
            opt 验证指标改善
                T->>C: 保存 best_model.pt
            end
        end
        T->>C: 保存 last_model.pt，记录本轮日志
    end
    T->>C: load_best=True，读取最佳验证 checkpoint
    C-->>G: 加载最佳模型权重
    T->>G: 验证和测试各评估 test_rep 次
    T-->>E: 返回原生指标，结束 train_eval_seconds 计时
    E->>G: training.evaluate()：固定采样，额外评估验证集与测试集
    E->>E: 打印 FIG12 指标与 inference_seconds
```

上述图按实验入口设置的 `save_model=True`、`load_best=True` 绘制。后处理评估把 logits 恢复为 `[B,C]`，取 argmax 与 `batch.y` 比较得到 Accuracy。Link 另将整个集合的 `softmax(logits)[:,1]` 与真实标签一起计算 AUC，不平均各 batch 的 AUC。

### 3.4 与论文的边界

本地实现采用论文的按拓扑分组及高低位编码思路。六组候选、校准规则、原 50-epoch 预算以及后续 PubMed_node 三组 150 次更新的续训预算均属于本地实验设定；六组候选并未穷举论文允许的全部位宽组合。论文第 6.1 节采用 SH，本阶段按要求让每个候选完整训练。

论文第 6.2.1 节的 HEAT 比较使用 8-bit GNN，本阶段固定 FP32 GNN 以观察前端影响。当前 Fig.12 实验只比较 FP32/HEAT，尚未覆盖论文全部比较条件；也未实现其从高位权重派生低位权重的存储优化或专用硬件执行。原文依据见 [HEAT_en.md](../../HEAT_md/HEAT_en.md) 第 4 节及第 6 节。
