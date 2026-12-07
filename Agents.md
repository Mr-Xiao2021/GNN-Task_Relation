# 图数据、模型权重与实验索引

在仓库根目录用 `codegraph query <符号名>` 定位定义，用 `codegraph callers <符号名>` 查调用方。代码更新后可用 `codegraph sync` 增量刷新索引。查找 Shell 启动脚本可用 `rg --files -g '*.sh'`。

仓库根目录为 `/data1/xxr_data/GNN/GNN-Task_Relation`。以下路径均相对于仓库根目录。六项推理任务使用四张底图，Cora 和 PubMed 各自的节点任务与链接任务共享底图，分别使用各任务的测试查询、子图和模型权重。[任务配置](configs/task_config.yaml)

## 换机时到哪里取文件

2026-12-07 核对的原机为 `H100`，仓库绝对路径为 `/data1/xxr_data/GNN/GNN-Task_Relation/`。下面各项均接在这个根目录后。例如，Arxiv 的 A8W8 特征表在原机的 `/data1/xxr_data/GNN/GNN-Task_Relation/run/mix_precision_exp/a8w8/arxiv/arxiv.pt`。从原机复制到新仓库时保留相同的相对路径。

### Git 忽略的原机文件

| 要找的文件 | 原机仓库内的位置 |
|---|---|
| 处理后的图、原始文本和下载的编码器 | `cache_data/`。各任务的 PyG 图见下节，编码器在 `cache_data/model/`。 |
| 六任务顶点文本特征表 | `run/mix_precision_exp/<精度>/<数据集>/<任务>.pt`。精度目录为 `fp32`、`a8w8`、`a8w4`、`a4w4`。数据集目录为 `cora`、`pubmed`、`arxiv`、`wn18rr`。三档量化状态与特征表同目录，文件名为 `<任务>_quant_state.pt`。 |
| 校准张量 | `run/mix_precision_exp/calibration/<数据集>/<任务>.pt`。 |
| RGCN 和 RGAT 权重 | RGCN 按任务分散在 `outputs/`，六个最佳权重的精确路径见下方「六个任务的 FP32 文本向量与最佳权重」。RGAT 在 `run/rgat_train/runs/rgat-six-20261119-234941/<任务>/`，含 `best_model.pt`、`last_model.pt`、`data_metadata.pt`。其他训练存档在 `saved_exp/`。 |
| 固定测试子图 | `run/mix_precision_exp/lab1/select_quant/inputs/<任务>/graphs/shard_*.pt`。Lab 2 的抽样记录在 `run/mix_precision_exp/lab2/sampled_subgraphs.csv`，导出的子图和采样输入在该目录的 `TestSubgraph/*_subgraph.txt` 与 `TestSubgraph/inputs/`。 |
| 顶点度数、拓扑和测速输入 | 逐顶点度数在 `run/mix_precision_exp/lab2/VertexDegree_Distribute/vertex_degrees.csv` 和同目录的 `csv/*_vertices.csv`。重复访问实验的样本在 `run/mix_precision_exp/lab2/cora_node_revisit/*_seed_*.npz`，紧凑拓扑在 `PROFILE/compact_topo_cache/*.npz`，固定测速输入在 `run/transformer-speedup-lab/results/20261127_balance_validation/online/*_fixed_inputs.pt`。 |

## Git

当前实验分支为 `feat/quant_v2`。`heat/HEAT_opt` 是独立的 Git 子模块，主仓库记录使用的提交。克隆后在仓库根目录运行 `git submodule update --init --recursive` 可取回该版本。

### 超过普通 Git 推送上限的 H100 文件

GitHub 对超过 50 MiB 的文件给出警告，超过 100 MiB 的单个文件会被普通 Git 推送拒绝。2026-12-07 在 H100 仓库工作树中核对到 184 个超过 100 MiB 的常规文件，按文件长度合计 62.46 GiB。它们均命中 Git 忽略规则。下表数量和大小只统计超过上限的文件，路径相对于上方的 H100 仓库根目录。[GitHub 单文件大小限制](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

| 原机目录 | 超限文件 | 合计 | 内容或定位示例 |
|---|---:|---:|---|
| `outputs/` | 137 | 44.38 GiB | 实验输出的 PyTorch 张量与检查点，最大的是 `our_qat_cora_nodewise_200e_20261110/train/last.pt`（1.04 GiB） |
| `cache_data/` | 9 | 7.03 GiB | 处理后的图、Arxiv 文本和编码器权重。最大的是 `wikics/raw/processed/geometric_data_processed.pt`（5.08 GiB） |
| `saved_exp/` | 18 | 4.87 GiB | 历次训练保存的 `*.ckpt` |
| `run/rgat_train/runs/rgat-six-20261119-234941/` | 12 | 3.73 GiB | 六个任务各一份 `best_model.pt` 和 `last_model.pt`，每份约 318 MiB |
| `run/mix_precision_exp/` | 8 | 2.45 GiB | `fp32`、`a8w8`、`a8w4`、`a4w4` 各有一份 `arxiv/arxiv.pt`（约 507 MiB）和一份 `wn18rr/wn18rr.pt`（约 120 MiB） |

在 H100 仓库根目录运行以下命令，可按当前磁盘内容列出每个超限文件的相对路径及字节数。

```bash
find . -name .git -prune -o -type f -size +104857600c -printf '%s\t%p\n' | sort -nr
```

### 随仓库提交的三份大结果

| 实验结果 | 原机仓库内的精确路径 | 大小 |
|---|---|---:|
| Lab 3 Arxiv 预测（RGCN） | `run/mix_precision_exp/lab3/results/main/tasks/arxiv/predictions.pt` | 15.21 MiB |
| Lab 3 Arxiv 预测（RGAT） | `run/mix_precision_exp/lab3/results/rgat_main/tasks/arxiv/predictions.pt` | 15.21 MiB |
| Transformer 逐批测速 | `run/transformer-speedup-lab/results/20261127_balance_validation/outer/batch_metrics.csv` | 14.54 MiB |

### 可以从 Git 取回的原始数据

在提交 `bb80232` 中，三个超过 10 MiB 的数据文件为 `data/single_graph/Pubmed/pubmed.pt`、`data/single_graph/wikics/metadata.json`、`data/KG/FB15K237/train.txt`。旧版 FB15K237 训练集在历史提交的另一条路径上，可用 `git show cafa096:data/FB15K237/train.txt > FB15K237-train-original.txt` 单独导出。

## 图数据与节点特征大小

`graph.x` 是处理后 PyG 图文件中保存的节点特征。混合精度实验使用 Sentence Transformer 编码顶点文本，推理时按测试子图的节点 ID 查表，将 768 维向量填入 `batch.x`。表中两种大小均按整张图的原生节点计算，单位为 MiB（节点数 × 维数 × 4 字节 ÷ 2²⁰）。边、辅助节点和文件元数据另计。[推理时填充节点和边特征的实现](run/mix_precision_exp/lab1/select_quant/code/multitask/evaluate.py)

| 任务 | 处理后图文件 | 数据集总边数 | 任务采样底图边数 | 原图 `graph.x` 形状（FP32） | 原图 `graph.x` | 768 维文本向量（FP32） |
|---|---|---:|---:|---:|---:|---:|
| Cora Node | [Cora 图](cache_data/Cora/ST/processed/geometric_data_processed.pt) | 5,278 | 5,278 | 2,708 × 384 | 3.97 MiB | 7.93 MiB |
| Cora Link | [Cora 图](cache_data/Cora/ST/processed/geometric_data_processed.pt) | 5,278 | 4,486 | 2,708 × 384 | 3.97 MiB | 7.93 MiB |
| PubMed Node | [PubMed 图](cache_data/Pubmed/ST/processed/geometric_data_processed.pt) | 44,324 | 44,324 | 19,717 × 384 | 28.88 MiB | 57.76 MiB |
| PubMed Link | [PubMed 图](cache_data/Pubmed/ST/processed/geometric_data_processed.pt) | 44,324 | 37,675 | 19,717 × 384 | 28.88 MiB | 57.76 MiB |
| Arxiv | [Arxiv 图](cache_data/arxiv/ST/processed/geometric_data_processed.pt) | 1,166,243 | 1,166,243 | 169,343 × 128 | 82.69 MiB | 496.12 MiB |
| WN18RR | [WN18RR 图](cache_data/WN18RR/ST/processed/geometric_data_processed.pt) | 93,003 | 86,835 | 40,943 × 1 | 0.156 MiB | 119.95 MiB |

边数按原始边记录计，每条存储的关系计一次。任务采样底图指构造 2-hop 子图前的拓扑，Cora Link 和 PubMed Link 使用训练划分中的正边。WN18RR 的 93,003 条三元组包括训练集 86,835 条、验证集 3,034 条、测试集 3,134 条，其处理后图文件的 `edge_index` 仅存训练边。[各数据集与任务的边数统计](run/mix_precision_exp/lab2/VertexDegree_Distribute/summary.csv) · [任务底图构造](run/mix_precision_exp/lab1/select_quant/code/tasks.py)

WN18RR 构图时给每个实体分配一个 FP32 零值占位。GNN 使用的 768 维向量来自该实体的文本描述。[WN18RR 构图代码](data/KG/gen_data.py)

## 六个任务的 FP32 文本向量与最佳权重

下表给出混合精度评估实际加载的文件。文本向量列位于 `run/mix_precision_exp/fp32/`，原生节点向量对应缓存的 `features[0]`（`node_text_feat`）。RGCN 列位于 `outputs/`，RGAT 列位于 `run/rgat_train/runs/rgat-six-20261119-234941/`。

| 任务 | FP32 文本向量 | RGCN 最佳权重 | RGAT 最佳权重 |
|---|---|---|---|
| `cora_node` | [cora/cora_node.pt](run/mix_precision_exp/fp32/cora/cora_node.pt) | [heat_frontend_full_20261017/cora_node/artifacts/FP32/best_model.pt](outputs/heat_frontend_full_20261017/cora_node/artifacts/FP32/best_model.pt) | [cora_node/best_model.pt](run/rgat_train/runs/rgat-six-20261119-234941/cora_node/best_model.pt) |
| `cora_link` | [cora/cora_link.pt](run/mix_precision_exp/fp32/cora/cora_link.pt) | [heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/FP32/best_model.pt](outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/FP32/best_model.pt) | [cora_link/best_model.pt](run/rgat_train/runs/rgat-six-20261119-234941/cora_link/best_model.pt) |
| `pubmed_node` | [pubmed/pubmed_node.pt](run/mix_precision_exp/fp32/pubmed/pubmed_node.pt) | [heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/best_model.pt](outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/best_model.pt) | [pubmed_node/best_model.pt](run/rgat_train/runs/rgat-six-20261119-234941/pubmed_node/best_model.pt) |
| `pubmed_link` | [pubmed/pubmed_link.pt](run/mix_precision_exp/fp32/pubmed/pubmed_link.pt) | [heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/FP32/best_model.pt](outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/FP32/best_model.pt) | [pubmed_link/best_model.pt](run/rgat_train/runs/rgat-six-20261119-234941/pubmed_link/best_model.pt) |
| `arxiv` | [arxiv/arxiv.pt](run/mix_precision_exp/fp32/arxiv/arxiv.pt) | [heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/FP32/best_model.pt](outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/FP32/best_model.pt) | [arxiv/best_model.pt](run/rgat_train/runs/rgat-six-20261119-234941/arxiv/best_model.pt) |
| `wn18rr` | [wn18rr/wn18rr.pt](run/mix_precision_exp/fp32/wn18rr/wn18rr.pt) | [heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/FP32/best_model.pt](outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/FP32/best_model.pt) | [wn18rr/best_model.pt](run/rgat_train/runs/rgat-six-20261119-234941/wn18rr/best_model.pt) |

## 目前开展的实验

### 顶点文本混合精度推理 · `run/mix_precision_exp/`

Lab 1 在固定测试子图上切换原生顶点（目标与邻居）的离线文本向量，评估 FP32 RGCN / RGAT 的任务准确率。NOI、类别、提示和边特征使用 FP32。两项 Link 任务的准确率对照表使用 Accuracy，原始结果另有 AUC 字段。HEAT 各次评估使用的缓存路径与校验值记录在 `results/<后端>/<任务>/alpha<α>/manifest.json`。[Lab 1 目录](run/mix_precision_exp/lab1/) · [HEAT 结果与清单](run/mix_precision_exp/lab1/heat_quant/results/)

| 策略 | 原生顶点的编码选择 | 入口或结果 |
|---|---|---|
| `all_a8w8` | 全部原生顶点使用 2026-11-26 更新的 balanced A8W8 缓存，与重新推理的全 FP32 基线比较 | [RGCN](run/mix_precision_exp/lab1/all_a8w8/) · [RGAT](run/mix_precision_exp/lab1/all_a8w8/rgat/) |
| `all_a4w4` | 全部原生顶点使用同批更新的 balanced A4W4 缓存，与相同 FP32 基线比较；与 `all_a8w8` 联合运行 | [RGCN](run/mix_precision_exp/lab1/all_a4w4/) · [RGAT](run/mix_precision_exp/lab1/all_a4w4/rgat/) |
| `select_quant` | 按度数降序将原图节点近似等分十组，每次仅对一组使用新版 A8W8、A8W4 或 A4W4 | [运行说明](run/mix_precision_exp/lab1/select_quant/README.md) · [RGCN](run/mix_precision_exp/lab1/select_quant/results/rgcn/) · [RGAT](run/mix_precision_exp/lab1/select_quant/results/rgat/) |
| `escape_quant` | 选中度数组保留 FP32，其余原生节点分别使用当前 A8W8、A8W4、A4W4 | [Escape](run/mix_precision_exp/lab1/escape_quant/README.md) |
| `heat_quant` | 全图节点按度数划分十组，按 α 取较高精度，其余取较低精度，组合来自当前 A8W8、A8W4 和 A4W4 缓存 | [HEAT 入口与结果](run/mix_precision_exp/lab1/heat_quant/README.md) |
| `topotask_quant` | 每个测试子图按拓扑分数给不同原生节点 ID 排名。前 `ceil(αU)` 个用公共 A8W8 表，后 `floor(αU)` 个用 A4W4，其余用 A8W4；两种 GNN 后端使用同一组缓存 | [TopoTask 入口与结果](run/mix_precision_exp/lab1/topotask_quant/debug_threshold/README.md) · [Transformer 编码与发布](run/mix_precision_exp/node-llm-quant/README.md) |

HEAT 的 10% 按全图不同原生顶点 ID 划分。下表的高精度占比按固定测试子图中的原生顶点出现次数计算，同一 ID 跨子图重复出现时分别计数。节点任务的全局度取自原图，Cora Link、PubMed Link 和 WN18RR 的全局度取自训练底图。

| 后端 | 六任务 Accuracy 对照 | 高精度顶点出现次数占比 |
|---|---|---|
| RGCN | [精度 CSV](run/mix_precision_exp/lab1/heat_quant/figures/rgcn_heat_topotask_accuracy_pct.csv) | [占比 CSV](run/mix_precision_exp/lab1/heat_quant/figures/rgcn_heat_topotask_high_precision_occurrence_pct.csv) |
| RGAT | [精度 CSV](run/mix_precision_exp/lab1/heat_quant/rgat/figures/rgat_heat_topotask_accuracy_pct.csv) | [占比 CSV](run/mix_precision_exp/lab1/heat_quant/rgat/figures/rgat_heat_topotask_high_precision_occurrence_pct.csv) |

Lab 2 保存解释上述现象所用的采样统计，包括测试子图规模、顶点度数分布、Cora Node 重复访问次数，以及输入特征与权重的大小比。[测试子图](run/mix_precision_exp/lab2/TestSubgraph/README.md) · [度数分布](run/mix_precision_exp/lab2/VertexDegree_Distribute/README.md) · [重复访问](run/mix_precision_exp/lab2/cora_node_revisit/README.md) · [全图输入与权重大小比](run/mix_precision_exp/lab2/input_weight_ratio_full_graph.csv)

### Transformer 编码时延 · `exp/encode/`

| 实验 | 测量范围 | 入口与已有结果 |
|---|---|---|
| 在线 Transformer–GNN 前向 | 对同一个已搬到设备上的 PyG batch，比较定宽 NumPy、object NumPy、Python 字典三种文本去重路径。记录完整前向 `total`、文本编码 `encode` 和同次前向的 `gnn_and_head = total - encode`。采样和组 batch 在计时开始前完成 | [benchmark_loaded_g.py](exp/encode/benchmark_loaded_g.py) · [命令、计时边界与结果](exp/encode/README.md) |
| 离线 Transformer 分项计时 | 在基础 Encode 测量后额外复放全量文本，用 CUDA Event 汇总 QKV、Attention、FFN 等组件。历史六任务记录的 Encode 含 embedding 的 GPU 到 CPU 回传（D2H），v5 默认单列并扣除这段回传 | [指标说明](exp/encode/tf_profile/README.md) · [历史六任务脚本与日志](exp/encode/tf_profile/results/offline_tf_profile_260923005943/) |
| 离线分词与回传计时 | 从各任务的 `texts.pkl` 读取文本，以 ST/FP32 编码。文本 batch 为 100，最大长度为 500。比较串行与 8 线程 tokenizer，汇总 5 次全量测量的中位数。这里的 `encode_total_seconds` 含 CPU 分词与 embedding D2H，单位为秒 | [运行脚本](exp/encode/tf_profile/run_encode_cpu_six.sh) · [串行 CSV](exp/encode/tf_profile/results/encode_cpu_20261110_132600/summary.csv) · [8 线程 CSV](exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500/summary.csv) |

六任务的 Encode/GNN 耗时占比表把 8 线程离线 Encode 中位数与历史 GNN 流程中位数相加。引用该表时使用其阶段测量口径。单个在线 batch 的端到端延迟见上表第一项。[Encode/GNN 阶段汇总](exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500/encode_total_vs_gnn.md)
