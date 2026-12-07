Transformer–GNN耗时分析：文件、结果与复现命令

11 月 27–28 日复测了六任务全量 Encode 和真实在线图批的分词、padding 与组批策略。测量方法、分项耗时、加速比及脚本见[复测报告](results/20261127_balance_validation/REPORT.md)。以下历史系统计时口径于 11 月 21 日核对。所有命令从仓库根目录执行。

```bash
cd /data1/xxr_data/GNN/GNN-Task_Relation
```

**1. 当前流程与计时口径**

六任务名称为 `cora_node`、`cora_link`、`pubmed_node`、`pubmed_link`、`arxiv`、`WN18RR`。

当前使用离线流程：从基础数据集的 `texts.pkl` 全量编码一次，另用已缓存的文本embedding跑完整test loader。文本按原有嵌套分组重放，每组内按文本batch分批。

```text
Encode Total
├─ CPU tokenize：文本分词、padding/truncation、CPU token tensor构造
├─ token H2D
├─ Transformer：QKV + Attention + FFN + backbone其余部分
├─ pooling
├─ embedding D2H
└─ CPU拼接、调度等

GNN pipeline
├─ GNN forward：完整model(batch)，含特征投影、PyGRGCNEdge和预测头
└─ GNN Other：loader等待、采样/collate、H2D、host/runtime等残差

系统阶段总时间 = Encode Total + GNN forward + GNN Other
```

Encode内部表的百分比分母为Encode Total；Encode vs GNN表的分母为系统阶段总时间。Attention定义为完整Attention模块减QKV，包含O输出投影。

| 入口/输出 | Encode字段及口径 |
|---|---|
| 当前主脚本 `offline_encode_gnn_time.py`，report v5 | 默认 `encode_seconds` 扣除embedding D2H；CPU tokenize仍包含在内 |
| 主脚本加 `--include-embedding-transfer` | `encode_seconds` 恢复含D2H的口径，与当前讨论的Encode Total一致 |
| v5的 `encode_wall_seconds_including_transfer` | 无论上述开关如何，均保留含D2H的完整墙钟 |
| 历史2026-09-23日志，report v4 | `encode_seconds` 包含D2H |
| Encode单独补测及speedup lab | `summary.encode_total_seconds` 包含CPU tokenize、H2D、Transformer、pooling、D2H及CPU整理 |

每阶段采用5轮中位数。磁盘读入、模型/checkpoint加载、数据准备、预热和metric pass在正式阶段计时外。

**2. 文件与目录索引**

| 位置 | 用途 |
|---|---|
| [`exp/time_pipe/encode-gnn/offline_encode_gnn_time.py`](../../exp/time_pipe/encode-gnn/offline_encode_gnn_time.py) | 完整离线Encode/GNN/Other主入口；另做一次Transformer组件诊断replay |
| [`exp/time_pipe/encode-gnn/timing_utils.py`](../../exp/time_pipe/encode-gnn/timing_utils.py) | 参数、数据集、GNN模型、checkpoint、loader与metric共用逻辑 |
| [`exp/time_pipe/encode-gnn/offline_readme.md`](../../exp/time_pipe/encode-gnn/offline_readme.md) | 主脚本字段、统计范围及历史实验记录 |
| [`models/transformer_profiler.py`](../../models/transformer_profiler.py) | 主脚本的Transformer模块CUDA Event hook与聚合 |
| [`exp/encode/tf_profile/README.md`](../../exp/encode/tf_profile/README.md) | Transformer聚合计时定义与2026-09-23组件结果 |
| [`exp/encode/tf_profile/profile_encode_cpu.py`](../../exp/encode/tf_profile/profile_encode_cpu.py) | 单独重放Encode，统计CPU tokenize和embedding D2H |
| [`exp/encode/tf_profile/run_encode_cpu_six.sh`](../../exp/encode/tf_profile/run_encode_cpu_six.sh) | 上一版Encode六任务runner；通过环境变量选择串行/并行分词，逐任务等待GPU空闲 |
| [`exp/encode/tf_profile/encode_cpu_readme.md`](../../exp/encode/tf_profile/encode_cpu_readme.md) | 上一版CPU细分计时与串并行对照说明 |
| [`profile_encode_cpu.py`](profile_encode_cpu.py) | 最新Encode主入口：同轮统计tokenize/QKV/Attention/FFN/H2D/D2H/Other/Total |
| [`transformer_profiler.py`](transformer_profiler.py) | lab内部使用的组件profiler副本 |
| [`run_encode_cpu_six.sh`](run_encode_cpu_six.sh) | 最新Encode六任务runner，随后执行Roofline校准、采样和分析 |
| [`launch.sh`](launch.sh) | 2026-11-19那次实验的固定GPU/目录启动记录 |
| [`run_offline_six.sh`](run_offline_six.sh) | 本次整理新增：六任务完整主脚本runner，8线程分词、含D2H、读取历史checkpoint表 |
| [`summarize_encode_gnn.py`](summarize_encode_gnn.py) | 本次整理新增：只读JSON/log，生成Encode Total vs GNN pipeline的CSV/Markdown |
| [`calibrate.py`](calibrate.py) / [`roofline_probe.py`](roofline_probe.py) | GPU GEMM/copy参考性能、真实常见B/L形状的算子采样与CUDA trace |
| [`collect_roofline.sh`](collect_roofline.sh) / [`analyze.py`](analyze.py) | Nsight采样/trace后备路径，以及Roofline、传输、padding与优化上限分析 |
| [`provenance/manifest.json`](provenance/manifest.json) | 复制代码的原始路径与SHA256；provenance中的两个helper副本被lab重放脚本使用 |
| [`run/eval/gnn_breakdown/`](../eval/gnn_breakdown/) | 独立GNN算子拆分，随机权重/特征，输出ms/batch |
| [`exp/time_pipe/encode-gnn/eager_encode_gnn_time.py`](../../exp/time_pipe/encode-gnn/eager_encode_gnn_time.py) | 每个GNN batch重新编码文本的eager实验入口 |

底层数据与模型依赖：[`data/ofa_data.py`](../../data/ofa_data.py) 的 `text2feature/data2vec` → [`utils.py`](../../utils.py) 的 `SentenceEncoder.encode` → [`models/model.py`](../../models/model.py) 的 `LLMModel`；GNN也是在 `models/model.py` 中定义。基础配置位于 [`configs/default_config.yaml`](../../configs/default_config.yaml)。

文本与离线embedding位于 `cache_data/{Cora,Pubmed,arxiv,WN18RR}/ST/processed/`，包含 `texts.pkl`、`geometric_data_processed.pt` 等。六任务checkpoint映射在历史 [`run_status.csv`](../../exp/encode/tf_profile/results/offline_tf_profile_260923005943/run_status.csv) 中，2026-11-21核对六个路径均存在。

**3. 直接查看已有结果**

| 结果目录 | 内容 |
|---|---|
| [`exp/encode/tf_profile/results/offline_tf_profile_260923005943/`](../../exp/encode/tf_profile/results/offline_tf_profile_260923005943/) | 六任务历史完整Encode/GNN/Other及Transformer组件诊断；每任务`.log`末尾有JSON |
| [`exp/encode/tf_profile/results/encode_cpu_20261110_132600/`](../../exp/encode/tf_profile/results/encode_cpu_20261110_132600/) | 串行tokenize补测；`summary.md/csv`、每任务JSON及Encode_pure对比 |
| [`exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500/`](../../exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500/) | 8线程补测；`summary.md`、`comparison_vs_serial.md`、`encode_total_vs_gnn.md` |
| [`results/20261119_parallel8/`](results/20261119_parallel8/) | 最新8线程Encode完整细分；`summary.md/csv`、每任务`.json/.log`、`analysis/report.md`及图表 |
| [`results/20261119_parallel8/system_timing/encode_vs_gnn.md`](results/20261119_parallel8/system_timing/encode_vs_gnn.md) | 本次整理生成：11月19日Encode Total＋9月23日GNN pipeline的系统阶段对比 |

历史GNN配置为 `PyGRGCNEdge`、6层、维度768、JK=last、rwpe=null、graph batch=128、2-hop、num_workers=0，遍历完整test loader。
最新Encode配置为ST `sentence-transformers/multi-qa-distilbert-cos-v1`、6层DistilBERT、D=768、12头、FFN=3072、文本batch=100、max_length=500、批内padding到最长序列、Rayon=8；参数为FP32，矩阵乘法precision=high。

**4. 推荐：重跑六任务完整系统阶段计时**

下面的runner依次执行六任务主脚本，沿用上述checkpoint，设置 `--include-embedding-transfer`，随后生成系统阶段对比表。

```bash
RUN_STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
OUT_PIPELINE="$PWD/run/transformer-speedup-lab/results/offline_${RUN_STAMP}"
mkdir -p "$OUT_PIPELINE"
tmux new-session -d -s "tf-gnn-${RUN_STAMP}" -c "$PWD" \
  "GPU=1 bash run/transformer-speedup-lab/run_offline_six.sh '$OUT_PIPELINE' > '$OUT_PIPELINE/launcher.log' 2>&1"
```

`GPU`选择物理卡；runner内为逻辑 `cuda:0`。解释器默认 `/data1/xxr_data/new_conda/ofa/bin/python`，可通过 `PYTHON_BIN` 覆盖。

输出：`<task>.log`、`checkpoints.tsv`、`run_status.csv`、`runner.state`、`system_timing/encode_vs_gnn.md/csv`。

主脚本的核心参数如下，单任务调用时所有 `--...` 参数放在 `task_names` 配置覆盖项之前：

```text
--checkpoint <该任务checkpoint>
--split test --loader-index 0 --batch-num -1
--warmup-batches 5 --encode-warmup-batches 1 --repeats 5
--sampling-hops 2 --include-embedding-transfer --device cuda:0
task_names <任务名> llm_name ST llm_max_length 500
batch_size 128 llm_b_size 100 num_workers 0 train_sample_size -1
emb_dim 768 num_layers 6 JK last dropout 0.0
```

最终JSON主要读取：`encode_seconds`、`gnn_seconds`、`other_seconds`、`profiled_total_seconds`和各阶段百分比。`gnn_core_seconds`是纯消息传递子项，`runs`中另有 `pipeline_wall_seconds`、`loader_wait_seconds`、`device_transfer_seconds`。`transformer_profile`保存独立诊断replay的QKV/Attention/FFN聚合时间；加 `--skip-transformer-profile` 可跳过该额外replay。

**5. 推荐：重跑最新Encode细分及Roofline**

该入口只重放文本Encode，统计同轮的CPU tokenize、QKV、Attention、FFN、token H2D、embedding D2H和Other，再进行校准/算子采样。每任务1批预热、1轮无细分对照、5轮正式细分计时。

```bash
RUN_STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
OUT_ENCODE="$PWD/run/transformer-speedup-lab/results/encode_${RUN_STAMP}"
mkdir -p "$OUT_ENCODE"
tmux new-session -d -s "tf-encode-${RUN_STAMP}" -c "$PWD" \
  "GPU=1 MPLCONFIGDIR=/tmp/transformer-speedup-mpl bash run/transformer-speedup-lab/run_encode_cpu_six.sh '$OUT_ENCODE' > '$OUT_ENCODE/launcher.log' 2>&1"
```

`summary.md/csv`输出各项秒数及占Encode Total的比例；`<task>.json`保留各repeat、median/IQR、B/L分布、token数、传输字节数和正确性核对。`analysis/report.md`、`roofline.png/pdf`、`timing_breakdown.png/pdf`给出分析和图表。

这套重放从历史9月日志读取任务和文本配置，从11月10日并行补测JSON读取文本SHA256与模型版本，并调用根目录的文本/模型代码；这两个历史目录也是运行依赖。

上一版只统计tokenize/D2H的8线程对照入口如下，设置 `TOKENIZERS_PARALLELISM=false` 即可测串行版本：

```bash
RUN_STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
OUT_CPU="$PWD/run/transformer-speedup-lab/results/cpu_${RUN_STAMP}"
mkdir -p "$OUT_CPU"
tmux new-session -d -s "tf-cpu-${RUN_STAMP}" -c "$PWD" \
  "GPU=1 TOKENIZERS_PARALLELISM=true RAYON_NUM_THREADS=8 ENCODE_COMPARE_DIR='$PWD/exp/encode/tf_profile/results/encode_cpu_20261110_132600' bash exp/encode/tf_profile/run_encode_cpu_six.sh '$OUT_CPU' > '$OUT_CPU/launcher.log' 2>&1"
```

**6. 只重新汇总已有结果**

下面仅操作已有JSON/log，不执行模型或采样。

将最新Encode与历史GNN pipeline合并：

```bash
python3 -B run/transformer-speedup-lab/summarize_encode_gnn.py \
  --encode-dir run/transformer-speedup-lab/results/20261119_parallel8 \
  --gnn-dir exp/encode/tf_profile/results/offline_tf_profile_260923005943 \
  --output-dir run/transformer-speedup-lab/results/20261119_parallel8/system_timing
```

如果完整系统新测目录为 `$OUT_PIPELINE`，可把上面两个输入目录都设为 `"$OUT_PIPELINE"`。汇总器同时支持Encode补测JSON和主脚本log，统一使用含D2H的完整Encode时间；输出CSV保留每任务源文件路径。

重新生成Encode内部表：

```bash
python3 -B run/transformer-speedup-lab/profile_encode_cpu.py \
  --summarize --output-dir run/transformer-speedup-lab/results/20261119_parallel8
```

从已有校准和trace重新生成Roofline报告/图：

```bash
MPLCONFIGDIR=/tmp/transformer-speedup-mpl \
/data1/xxr_data/new_conda/ofa/bin/python -B run/transformer-speedup-lab/analyze.py \
  --results run/transformer-speedup-lab/results/20261119_parallel8
```

`finish_analysis.sh`是2026-11-19的固定目录GPU补测记录，会重新执行校准与算子probe；可重用分析脚本是 `analyze.py --results ...`。

**7. 进度与独立GNN算子诊断**

把 `$OUT_ENCODE` 替换为正在运行的输出目录即可查看：

```bash
cat "$OUT_ENCODE/runner.state"
cat "$OUT_ENCODE/run_status.csv"
tail -n 30 "$OUT_ENCODE/launcher.log"
tmux list-sessions
```

独立GNN算子诊断入口为 `run/eval/gnn_breakdown/{cora_node,cora_link,pubmed_node,pubmed_link,arxiv,wn18rr}.py`；共用 `model.py`与`dataset.py`。其中入口文件名是小写 `wn18rr.py`，主计时脚本的任务参数则是 `WN18RR`。

例如在tmux测完整Cora Node测试批次的forward内部拆分：

```bash
RUN_STAMP=$(TZ=Asia/Shanghai date +%Y%m%d_%H%M%S)
OUT_GNN="$PWD/run/transformer-speedup-lab/results/gnn_ops_${RUN_STAMP}"
mkdir -p "$OUT_GNN"
tmux new-session -d -s "gnn-ops-${RUN_STAMP}" -c "$PWD" \
  "CUDA_VISIBLE_DEVICES=1 /data1/xxr_data/new_conda/ofa/bin/python -B run/eval/gnn_breakdown/cora_node.py --device cuda:0 --batch-size 128 --batches 0 --warmup 2 --repeats 5 > '$OUT_GNN/cora_node.log' 2>&1"
```

边界说明：系统表为独立测量阶段的中位数相加，混合历史GNN时保留两边来源；全局Encode生成的新embedding未连续传入GNN。两个Other范围不同：lab的Other是Encode内部剩余项，主脚本的Other是GNN pipeline残差。上述命令按手动选择的物理GPU执行；lab最新runner和完整系统runner不自动等待GPU空闲。原始历史`launch.sh`及六任务runner含固定输出目录，复测使用本文的新目录命令；本次新增完整runner只做了语法/参数与checkpoint核对，未重新执行六任务推理。独立GNN诊断使用随机权重/特征、strict FP32并排除采样/collate和传输，不能替代系统表中的GNN forward+Other。当前Nsight硬件计数器受权限限制，已有Roofline使用操作数流量模型加实际CUDA trace；校准、probe和完整推理均应通过tmux运行。
