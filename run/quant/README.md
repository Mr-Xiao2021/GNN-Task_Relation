# HEAT 前端量化：代码审查说明

本实现比较 FP32 与六组 HEAT 前端配置。每种方法先用冻结的 Sentence Transformer（ST）离线编码全部文本，再从相同种子初始化 FP32 GNN，调用对应任务原有的 `train_<task>()` 完整训练。ST 不接收训练梯度。

当前采用逐候选完整训练，默认每项 50 epoch；没有 SH 淘汰、分阶段续训或 GNN 量化。每次实验重新校准、编码，特征只保存在当前进程内存中。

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

`run/quant` 只保留上述四个运行文件和本 README。现有数值与数据检查放在 [tests/quant](../../tests/quant/)；旧 JSON 汇总、旧缓存预检、重复策略文档和重复启动脚本已移除。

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

在仓库根目录运行。以下是不重复已完成 Cora_node 的当前后台启动命令；会话已存在时直接 attach。重跑须更换输出目录。

```bash
tmux new-session -d -s heat-gpu0 \
  -c /data1/xxr_data/GNN/GNN-Task_Relation \
  'OUTPUT_ROOT=outputs/heat_frontend_parallel_20261017 TASK_LIST="cora_link pubmed_node pubmed_link arxiv wn18rr" bash run/quant/run_gpu_queue.sh 0'
tmux new-session -d -s heat-gpu1 \
  -c /data1/xxr_data/GNN/GNN-Task_Relation \
  'OUTPUT_ROOT=outputs/heat_frontend_parallel_20261017 TASK_LIST="cora_link pubmed_node pubmed_link arxiv wn18rr" bash run/quant/run_gpu_queue.sh 1'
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
  /data1/xxr_data/new_conda/ofa/bin/python -u run/quant/experiment.py \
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

Cora_node 的本轮完整结果见 [原运行日志](../../outputs/heat_frontend_full_20261017/run.log)，完成时间为 2026-10-17 20:55（Asia/Shanghai）。下表使用日志中的 `FIG12` 行，均为 seed=1 的单次实验：

| 配置 | 验证 Accuracy | 测试 Accuracy | 原训练函数耗时（秒） |
| --- | ---: | ---: | ---: |
| FP32 | 64.4000% | 66.3926% | 156.55 |
| A8W8_A6W6 | 61.0000% | 60.9768% | 147.02 |
| A8W8_A4W4 | 43.0000% | 42.0213% | 134.47 |
| A8W8_A2W4 | 52.6000% | 47.7273% | 122.21 |
| A10W8_A6W6 | 61.8000% | 61.0251% | 121.15 |
| A10W8_A4W4 | 41.4000% | 40.7640% | 125.43 |
| A10W8_A2W4 | 48.2000% | 43.1335% | 119.02 |

Cora_node 的 Fig.4 测试 Accuracy：不遮蔽 66.3926%，遮蔽最低度数 10% 为 63.9265%，遮蔽最高度数 10% 为 59.4294%；后两项各遮蔽 271 个顶点。整个任务耗时 1050.88 秒。

剩余五任务由上述双卡队列运行。队列总日志在 `outputs/heat_frontend_parallel_20261017/logs/gpu0.log`、`gpu1.log`，任务日志在 `gpu0/<task>/run.log`、`gpu1/<task>/run.log`。本表是已完成结果快照；进度与新增结果查日志：

```bash
rg '^(FIG4|FIG12|ST theoretical|COMPLETE|FAILED)' outputs/heat_frontend_parallel_20261017/logs/gpu{0,1}.log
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

指标直接打印到日志；原训练函数的离线 WandB 日志继续保留。推理读取参数和冻结量化状态，重新编码全部文本，再加载指定候选的最佳 GNN，不重新校准：

```bash
CUDA_VISIBLE_DEVICES=1 /data1/xxr_data/new_conda/ofa/bin/python \
  run/quant/experiment.py --task cora_node \
  --output outputs/heat_frontend_full_20261017/cora_node \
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

本地实现采用论文的按拓扑分组及高低位编码思路。六组候选、校准规则和 50-epoch 预算属于本地实验设定；六组候选并未穷举论文允许的全部位宽组合。论文第 6.1 节采用 SH，本阶段按要求让每个候选完整训练。

论文第 6.2.1 节的 HEAT 比较使用 8-bit GNN，本阶段固定 FP32 GNN 以观察前端影响。当前 Fig.12 实验只比较 FP32/HEAT，尚未覆盖论文全部比较条件；也未实现其从高位权重派生低位权重的存储优化或专用硬件执行。原文依据见 [HEAT_en.md](../../HEAT_md/HEAT_en.md) 第 4 节及第 6 节。
