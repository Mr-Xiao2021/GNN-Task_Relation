# 六任务 Encode 复测和分批实验

在固定的 192 个真实测试查询上，图 batch 内按字符数排序、仍每 100 条分词的方案使六任务 Encode 中位时间之和从 7.621 秒降到 5.517 秒（1.38×）。进一步将整个图 batch 一次分词，合计为 6.449 秒（1.18×）。[无逐块插桩的墙钟对照](clean/summary.md)

模型为 `sentence-transformers/multi-qa-distilbert-cos-v1`。六个在线任务均打印了 `DistilBertTokenizerFast` 和 `is_fast=True`。Tokenize 计时从 CPU 调 tokenizer 到拿到 IDs 和 mask 张量，含截断、padding 和张量构造。历史关闭分词并行时，这一项占离线 Encode 的 42.8%–54.4%。[历史串行结果](../../../../exp/encode/tf_profile/results/encode_cpu_20261110_132600/summary.md)

## 顶点文本有多长

下表来自已有的全图逐顶点统计，包含文本模板和特殊 token。Cora、PubMed 的 node/link 任务各自共用同一份顶点语料。[逐顶点长度统计](../../../../outputs/vertex_text_lengths_20261112/report.md)

| 数据集 | 顶点数 | 原始 token 中位数 | 原始 P95 | 原始最大值 | 超过 500 的顶点 |
|---|---:|---:|---:|---:|---:|
| Cora | 2,708 | 174 | 368 | 1,170 | 1.44% |
| PubMed | 19,717 | 398 | 614 | 1,335 | 18.80% |
| arxiv | 169,343 | 232 | 387 | 2,351 | 0.83% |
| WN18RR | 40,943 | 28 | 50 | 153 | 0.00% |

`max_length=500` 控制截断。每个 GPU 文本批使用 `padding='longest'`。例如一批最长 400，40-token 的短文本也占 400 个输入位置。mask 会屏蔽补位对语义的影响，当前稠密 Transformer 的投影和 FFN 仍按这个宽度计算，注意力矩阵随宽度平方增长。先将长度相近的文本放在一起可以减少这些计算，最终每条文本仍提供 768 维向量，按原节点、边的位置回填。

## 全量离线 Encode 与 11 月 19 日对照

物理 GPU 1 为 H100 PCIe。复用同一 profiler、文本 SHA256、模型 revision 和文本分组，文本 batch=100、max_length=500、Rust Fast Tokenizer 的 Rayon 线程为 8，PyTorch CPU 线程为 64，FP32 权重、矩阵乘法精度 high。每任务预热一个文本批，做一次无插桩对照和五次全量细分，以下取五轮中位数。为隔离并发实验，本轮将进程绑至 16–47、80–111 号逻辑 CPU。

| 任务 | 旧 Encode (s) | 本轮 Encode (s) | 差异 | 旧 Tokenize (s) | 本轮 Tokenize (s) | 本轮 Tokenize 占比 |
|---|---:|---:|---:|---:|---:|---:|
| cora_node | 2.865 | 2.837 | -1.0% | 0.940 | 0.913 | 32.2% |
| cora_link | 2.854 | 2.844 | -0.3% | 0.925 | 0.919 | 32.3% |
| pubmed_node | 24.990 | 23.874 | -4.5% | 10.681 | 9.564 | 40.1% |
| pubmed_link | 24.480 | 24.432 | -0.2% | 10.081 | 9.969 | 40.8% |
| arxiv | 182.831 | 185.058 | +1.2% | 61.974 | 63.814 | 34.5% |
| WN18RR | 6.383 | 6.175 | -3.3% | 3.006 | 2.909 | 47.1% |

QKV、Attention（含 O）、FFN、H2D、D2H、Other 和 Total 的秒数与百分比见[细分表](offline/summary.md)，前后两次的每项差值及 IQR 见[比较 CSV](offline/vs_1119.csv)。离线 Encode 包含 embedding 回传 CPU。

## 真实在线图 batch 的四种处理方法

GPU 0 为 H100 PCIe。每任务从真实测试集均匀选择四个起始位置，各取连续 8 个查询，用项目 loader 的采样和 collate 固定 4 个图 batch。每批把节点、边和提示文本按内容去重。固定原始语料和模型 checkpoint，2-hop，每跳上限 100。GPU 文本批最多 100 条，截断上限 500，各批补到批内最长。排序键为 Python 字符数，获取排序键、排序和逆映射均在 Encode 墙钟内。CPU 固定 0–7，Rayon/PyTorch 各 8 线程。各方案预热，轮换顺序测 3 轮，以每轮 4 批合计的中位数汇总。

| 方法 | CPU 与 GPU 的处理方式 |
|---|---|
| 原顺序 PT | 去重后按首现顺序，每 100 条分词并直接构造 Torch 张量 |
| 排序 PT | 去重后按字符数稳定排序，仍每 100 条分词并构造 Torch 张量 |
| 原顺序 NP | 保留原批次，每 100 条分词后由 NumPy 转 Torch |
| 排序＋批量 NP | 去重后排序，一次对当前图 batch 全部唯一文本分词，按每 100 条分别 padding 并由 NumPy 转 Torch |

之前 CPU 小样本的 1.53–2.38× 加速来自同一批 1,000 条一次分词、暂不 padding，随后按原顺序每 100 条补齐，用 NumPy 数组构造 Torch 张量。那次保留文本原顺序，分词加速倍数只覆盖 CPU 阶段。本次在线组合方案另加字符数排序，并将一次 CPU 分词的范围设为当前图 batch。[原始 CPU 探针](../tokenizer_cpu_probe_20261126/report.md)

四种方法的分项计时包含每个文本块的同步和 token 数统计。Encode 墙钟从去重到将 embedding 回填节点和边。图采样、collate、图搬至 GPU 和 GNN 分类单独处理。Padding 按所有文本块总槽位加权，分母为实际输入张量中的 token 槽位数。

| 任务 | 基线分词 / Encode (s) | 分词占比 | 基线→排序 padding | 排序 PT 加速 | 原顺序 NP 加速 | 排序＋批量 NP 加速 |
|---|---:|---:|---:|---:|---:|---:|
| cora_node | 0.257 / 0.953 | 26.9% | 64.1% → 41.8% | 1.58× | 1.07× | 1.74× |
| cora_link | 0.367 / 1.370 | 26.8% | 63.8% → 32.0% | 1.88× | 1.06× | 2.04× |
| pubmed_node | 0.537 / 1.653 | 32.5% | 21.3% → 17.3% | 1.04× | 1.12× | 1.19× |
| pubmed_link | 0.799 / 2.556 | 31.3% | 24.1% → 16.8% | 1.10× | 1.05× | 1.20× |
| arxiv | 0.758 / 2.766 | 27.4% | 45.9% → 25.6% | 1.39× | 1.07× | 1.52× |
| WN18RR | 0.100 / 0.281 | 35.5% | 60.3% → 33.4% | 1.45× | 1.10× | 1.62× |

Cora Link 的四批从基线切到排序＋批量 NP，CPU 分词从 0.367 降到 0.199 秒，GPU 编码从 0.993 降到 0.459 秒。PubMed Node 的 CPU 分词从 0.537 降到 0.312 秒，GPU 编码从 1.103 降到 1.049 秒。两者都节省了 CPU 时间，Cora Link 因 padding 降幅更大，另有较大的 GPU 收益。

每任务的 32 个查询在四种方法下预测类别一致，覆盖 192 个测试样本。样本上的项目指标（两项 Link 为 AUC，其余为 accuracy）也一致，logits 最大绝对差约 0.035。所有阶段秒数、padding 和预测校验见[在线比较 CSV](online/phase_comparison.csv)。

## 在线 Encode 实际墙钟

在相同图 batch 上再测三种策略。基线直接调用生产 `_encode_texts`，每种方法预热四批，再按 ABC、BCA、CAB 顺序轮换三轮。每个图 batch 仅在计时起止显式同步 GPU，范围从文本去重到 embedding 回填。表内为每轮四批合计的中位数，包含排序和还原顺序的开销。

| 任务 | 原顺序 (s) | 仅排序 (s) | 排序＋整批分词 (s) | 仅排序加速 | 排序＋整批分词加速 |
|---|---:|---:|---:|---:|---:|
| cora_node | 0.832 | 0.492 | 0.529 | 1.69× | 1.57× |
| cora_link | 1.131 | 0.558 | 0.624 | 2.03× | 1.81× |
| pubmed_node | 1.296 | 1.179 | 1.381 | 1.10× | 0.94× |
| pubmed_link | 1.966 | 1.689 | 2.020 | 1.16× | 0.97× |
| arxiv | 2.173 | 1.421 | 1.729 | 1.53× | 1.26× |
| WN18RR | 0.223 | 0.178 | 0.166 | 1.25× | 1.34× |

逐块同步的分项实验会在每个 GPU 文本块完成后才开始下一块 CPU 分词。生产路径允许 CPU 开始为下一块准备输入，而整批先分词会推迟首块交给 GPU 的时间。时间线重叠量未单独测量。策略选型以上表墙钟为准，分项表用于解释 CPU 与 GPU 工作量的变化。两种候选在 192 个查询上三轮预测类别均与同轮基线一致，logits 最大绝对差为 0.0321。[逐任务墙钟及数值比较](clean/summary.csv)

## 外层图 batch 均衡

在 Cora Node 和 arxiv 的同一批 32 个固定测试子图上，用原生模型比较两种组批，第一种沿用原顺序，第二种按子图顶点数降序，将每个图放入顶点数最少且有空位的批，两组都生成四个 8 图批。交替测四轮。Cora Node 总 Encode 从 824.64 到 804.22 ms，arxiv 从 2163.08 到 2152.17 ms。arxiv 的最慢批从 611.35 到 562.71 ms，批时延变异系数从 13.29% 到 3.34%。两项任务逐查询预测一致。按顶点数组批主要改善了这个 arxiv 窗口内的时延波动。[外层 GPU 对照](outer_gpu/summary.md) · [82,884 个已存测试子图的负载与 padding 推算](outer/report.md)

## 文件及复现

| 内容 | 文件 |
|---|---|
| 生产在线 Encode 入口及特征回填 | [EagerSentenceEncoder](../../../../models/model.py) |
| 离线原始 profiler、复测入口、与旧结果的比较 | [profiler](../../profile_encode_cpu.py) · [启动脚本](offline/start.sh) · [汇总代码](compare_offline.py) |
| 真实测试 mini-batch、四种策略、记录及分项 | [在线实验脚本](online/benchmark_online.py) · [启动脚本](online/launch.sh) · [逐任务状态](online/run_status.csv) · [Cora 原始 JSON](online/cora_node.json) |
| 原生基线与两种候选的完整 Encode 墙钟 | [在线墙钟脚本](clean/benchmark_clean.py) · [启动脚本](clean/launch.sh) · [单实例运行记录](clean/single_instance.log) · [结果](clean/summary.md) |
| 完整图流工作量和两任务 GPU 图批均衡 | [全流模拟](outer/simulate_outer.mjs) · [GPU 对照](outer_gpu/tools/benchmark.py) · [图批构成](outer_gpu/inputs/) |

全部任务通过后台 tmux 运行。离线、在线分项、在线墙钟、外层 GPU 与全流统计会话分别为 enc-recheck-1127、enc-online-balance-1127、enc-clean-1128、enc-outergpu-1127、enc-static-1127。在线脚本在各任务文件名前缀下保存 fixed_inputs.pt、outputs.pt、每轮 JSON 和日志。
