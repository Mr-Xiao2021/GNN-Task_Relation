# HEAT 复现、算子算术强度与混合硬件映射

HEAT 图 3 用一张阶段级 A100 Roofline 支撑“Transformer 放 NPU、GNN 放 NDP”。对当前 OFA 工作流，更有区分力的量是每个关系有多少个活跃目标、每批有多少 token 复用一块权重，以及聚合结果跨 DIMM 时需保留几位。下文用真实软件 batch 算算子强度，用独立的模拟器 workload 检查论文配置。前者保留 OFA 提示图；后者保留复现仓库自己的工作量定义。所有加速比均指明对照项。

## 本次 Cora Node 完整测试划分重跑

在提交 `a438216` 上用 GCC 13.3、CMake Release 编译。以默认预处理参数、seed=1、真实本地 cora.pt 生成 2,068 个测试查询，517 个四图组，实际编码 2,705 个唯一原生顶点。4 项 CTest 全部通过。以下时长是模拟周期除以 500 MHz。原始报告、配置开关和 workload 校验值一并保存。[17 次模拟原始结果](HEAT_opt_cora_a438216.json) · [预处理入口](HEAT_opt/heat_baseline/preprocess/preprocess_heat.py) · [实验记录](HEAT_opt/Agents.md)

| 骨干，位串行、五关系 | base | v1 混合精度 | v2 增加调度 | v3 增加解耦 | base/v3 |
|---|---:|---:|---:|---:|---:|
| RGCN | 102.96 s | 56.14 s | 55.12 s | 49.56 s | 2.08× |
| RGAT | 105.96 s | 59.14 s | 57.97 s | 50.00 s | 2.12× |

与历史表 A 同趋势，当前提交的 Cora RGCN base 为 102.96 s，历史记录为 103.66 s，约差 0.7%。历史运行缺少逐项可对齐的配置及原始事务文件。以本次重跑作以下比较的共同分母。

| RGCN base，同一批查询与 SFU | NPU 忙 s | NDP 忙 s | 系统 s |
|---|---:|---:|---:|
| 位串行，R=5 | 96.38 | 6.58 | 102.96 |
| 全宽 MAC 诊断，R=5 | 1.77 | 6.58 | 8.34 |
| 位串行，R=1 | 96.38 | 2.20 | 98.58 |
| 全宽 MAC 诊断，R=1 | 1.77 | 2.20 | 3.97 |

严格五关系档中 NPU 忙时约为 NDP 的 14.65 倍。只切换 PE 后变为 0.27 倍，瓶颈转到 NDP。再把 R 降至 1，估算后端从 6.58 s 降至 2.20 s。R 是模拟器的全局矩阵计数；此档只用于敏感性。把两项都改后与图 17 拟合，无法据此判定作者用了哪个配置。严格档 RGCN 的 v1→v2 仅 1.019×，图 17 标注 2.1×；工作负载未对齐，两者只适合用来寻找差异来源。

复跑方法：从 `HEAT_opt/heat_baseline` 配置 CMake Release 并构建。运行 `preprocess/preprocess_heat.py --dataset cora --pt-path ../../../data/single_graph/Cora/cora.pt --out-workload workloads/cora_test_workload.json --out-summary workloads/cora_summary.json`。在该目录调用生成的 `heat_sim --mode base --gnn rgcn --npu-bit-serial 1 --num-relations 5 --out-json report.json`；其余各行的开关见原始结果，使用默认 `max_sgs=0` 跑完整输入。

当前流式 SFU 版本的同负载补跑如下。相同五关系设置的对照隔离了 PE 开关；1R 仅用于估算关系计算量变化的影响。历史 full-MAC/1R 的 Cora v3 为 2.6353 s，当前值下降约 12.5%，两次测量跨版本。

| RGCN 配置 | base (s) | v1 (s) | v2 (s) | v3 (s) | base/v3 | v2/v3 |
|---|---:|---:|---:|---:|---:|---:|
| bit_serial=1，R=5 | 102.959 | 56.143 | 55.116 | 49.565 | 2.077× | 1.112× |
| bit_serial=0，R=5 | 8.343 | 7.681 | 6.656 | 5.823 | 1.433× | 1.143× |
| bit_serial=0，R=1 | 3.966 | 3.298 | 2.956 | 2.306 | 1.720× | 1.282× |

## 复现现在测到了什么

克隆的 `main` 提交为 `a438216a061f4b8c433c086b9df6900a80e2d2fc`。仓库根目录的 `Agents.md` 汇总历史测量。C++ 实现已有 bit-serial PE 的尺寸/占用公式、DRAMsim3 访存调用、前后端时钟对齐、SG 构造、Encode Table 与四种执行模式。可用它研究指定协议下的敏感性。历史表 A 的 Cora Node 测试集 RGCN 顺序为 103.66、56.84、55.81、50.26 s，所以总加速 2.06×，但调度一步仅 1.02×，解耦一步 1.11×。`overlap_ratio` 为重叠周期除以 NDP 忙周期，故同一行 99.9% overlap 可以和 1.11× 加速同时出现。表 B 同时打开 full-MAC、把全图关系数降到 1，且来自 SFU 融合补丁之前的版本。要归因给单因素，需要固定 workload 和 SFU，以严格模式做基线逐个切换。[历史表 A/B](HEAT_opt/Agents.md#L265) · [overlap 分母](HEAT_opt/heat_baseline/src/system/heat_system.h#L40)

| 缺口 | 在当前 `main` 确认的行为 | 对比较的影响 |
|---|---|---|
| GNN 的图、算子与监督输出 | workload 只存原生节点和 `(src,dst)`。没有每图的 NOI、候选类、边种类及边文本 ID。邻居截断用无放回，原版 OFA 有放回且先将全部候选加入 visited。NDP 模型给每层所有节点计 `(R+1)D²`，末层再计 `N·D·C`，遗漏 `llm_proj` 和类别节点的 `D→2D→D→1` MLP。RGAT 用 `E·D²` 和按边线性项代替真实头、关系、指数与分段规约。 | 应从真实 PyG batch 导出每图局部 ID、typed edges、类别 mask，并记录每关系活跃目的数和唯一边向量数。直接将 R 改成 1 会删去任务提示信息，不能作为等价的稀疏算法。Cora Node 的平均图从 31.03 个原生点变成约 39.03 个节点，另有 16 条提示边。 [预处理](HEAT_opt/heat_baseline/preprocess/preprocess_heat.py#L77) · [NDP MACs](HEAT_opt/heat_baseline/src/ndp/ndp.cc#L203) · [实际子图统计](../run/mix_precision_exp/lab2/TestSubgraph/subgraph_size_variation.csv) |
| 打包后错误地跨图减少 GNN 计算 | `MakeBundledSgTask` 用各图原生 ID 并集，合并边列表，`ComputeLayerSimdCycles` 与 spill 全按 `unique_cnt` 记行。 | `h0` 原始嵌入可共享读取，但同一全局 ID 在各图的邻居和 prompt 可以不同，聚合/新隐藏状态需按每张图的局部实例保留。该差异从第一次聚合起就影响计算量、后续层缓冲容量，可能夸大 V2 的计算收益。应保持总局部行数恒定，仅对可共享的初始向量/权重去重。 [SG 打包](HEAT_opt/heat_baseline/src/system/heat_system.cc#L44) · [NDP 行数](HEAT_opt/heat_baseline/src/ndp/ndp.cc#L225) |
| Transformer 的 DRAM 字节 | 所有节点使用同一 `avg_seq_len`。NPU 只为 token IDs（4·S 字节取整到 cache line）发读请求，并写回最终 768 B。QKV、FFN、embedding 查表、残差及 attention 溢写不向 DRAM 发流量，512 KiB 的 NPU buffer 参数没有驱动具体 tile 的驻留/替换。 | INT8 一层线性权重 `12·768²` = **6.75 MiB**，一份 FFN-up 就 **2.25 MiB**。除非规定多句共享权重、跨 token/batch 分块、寄存/片上存储方式，无法从当前 NPU stall 占比判定 attention、GEMM 访存或计算受限。固定平均 S 还压低逐句 `E[S²]`，不能还原真实 padded batch。 [NPU 请求](HEAT_opt/heat_baseline/src/npu/npu.cc#L90) · [平均长度](HEAT_opt/heat_baseline/src/system/heat_system.cc#L63) · [融合假设](HEAT_opt/heat_baseline/src/npu/systolic_pe.cc#L105) |
| DRAM 和容量 | 超过 48 KiB 时对每层仅发 64 条权重探测请求，将其余权重和特征溢出按稳态速率外推。spill 只计读，并用 8-bit 特征宽度确定容量。输入只逐图组读取一次邻接。12 KiB AdjBuf、128 KiB AggBuf 未限制执行流，分关系 INT32 累加器、临时写回和部分和缺少事务。典型 RGCN 层需读取 55,296 条 64 B 权重行，64 条探测占 0.116%。 | 不能把外推的权重/溢出延迟等同所有真实突发与 NPU 争用的结果。固定 128 KiB 可放 170 个 768 B 向量，若聚合暂存 INT32 仅能放 42 行。近两 rank 用两个 64-bit 通道模拟，约 51 GB/s 的 rank 侧合计需与单个 DIMM 的 host 带宽分列。 [权重/溢出](HEAT_opt/heat_baseline/src/ndp/ndp.cc#L249) · [按探测速率外推](HEAT_opt/heat_baseline/src/ndp/ndp.cc#L483) · [内存配置](HEAT_opt/heat_baseline/configs/DDR4_8Gb_x4_3200_ndp_2rank.ini#L53) |
| 原论文图19/20的归因 | V1→V2 同时改变单图/四图打包、权重分摊、FIFO/按 bank 轮询、顺序、热缓冲。run_ablation 用同一个 V1→V2 差值作为两图对照，图19只统计首层 feature DRAM 服务延迟，图20只统计这些 feature 读。 | 论文图19描述 intra，图20描述 inter。至少分出相同打包大小的随机、仅 intra、仅 inter、Hot Buffer 打开/关闭，issue policy 固定；并列服务时间、轨迹完成时间、全部权重/特征/输出事务与端到端时延。允许提速小于 1，现有脚本会在非单调结果时断言失败。 [指标/断言](HEAT_opt/heat_baseline/tests/run_ablation.py#L153) · [数据流](HEAT_opt/heat_baseline/src/system/heat_system.cc#L86) |
| 任务覆盖、训练与外部基线 | 预处理 CLI 限 Cora/PubMed。严谨模式已登记 CN 两骨干、CL RGCN 和 PN RGCN 小子集（1,024 图）。表 B 记录 PL RGCN 全量，但属于同时更改假设的诊断配置。仓库只保存两套 node 预处理摘要和文字表格，workloads、运行报告与原始日志不随 clone。独立 A100、FACT、MEGA 实例/迹线、论文 SH 搜索记录、作者 RTL/面积缩放参数缺失。 | 复现剩余 6×2 单元时可用本机 Arxiv、WN18RR、固定测试子图和独立权重，保存 git 提交/config、覆盖的 query、实际 token 数、事务、精度与输出校验。FP32 软件输出不等于 INT8 实现的精度验证，需要描述尺度、舍入、饱和和累加精度。 [CLI/记录](HEAT_opt/Agents.md#L265) · [原始输入与输出范围](HEAT_opt/.gitignore) · [六任务数据](../Agents.md) |

## HEAT 原文中的数值约束

- **Fig. 3 的 Roofline 依赖硬件和计量口径。** 图上斜线标 1.6 TB/s，平顶约 19.5 TFLOP/s，拐点约 12 FLOP/B。§6.1 的 GPU 是 A100 80GB，NVIDIA 的 HBM 标称为 PCIe 1.935 TB/s、SXM 2.039 TB/s。如果 1.6 TB/s 是持续带宽，需要交代测法。如果 19.5 取自 FP32 CUDA core 峰值，则密集 INT8 Tensor Core 是另外一条屋顶（624 TOPS，对应标称拐点 306–322 INT8 op/B）。也需注明实际内核走哪种执行单元，及所用 byte 是 HBM 实际读写、缓存流量还是模型大小。落在拐点某一侧只给出相应界限，无法据此确定某个内核已跑满带宽或算力。从不同点的未标注数据不能得出每个算子的结论。[图 3](asset/heat2.png) · [§6.1](heat_en.md#61-experiments-methodology) · [NVIDIA 规格](https://www.nvidia.com/en-us/data-center/a100/)
- **41.8 GFLOP 的计量单位或工作范围值得质疑。** 对六层 D=768、FFN=4D 的 DistilBERT，以 1 MAC=2 ops，单句的 GEMM 操作是 `6 × (24 S D² + 4 S² D)`。`S=175` 时约 15.43 Gop，2,708 篇 Cora 论文约 41.78 Top；使用带模板的 179 token 得到约 42.8 Top。严格统计应累加各句或实际 batch 补齐后的 `S` 及 `S²`。按工作区逐顶点截断后长度直接累加，四张底图分别为 Cora 43.200、PubMed 697.421、Arxiv 3648.210、WN18RR 105.076 Top。Cora 的均值代入公式得到 42.695 Top。如果按 ID 顺序每 16 篇补齐至批内最大长度，四者执行的 dense GEMM 量分别是未补齐有用量的 2.224、1.329、1.728、1.817 倍。[逐顶点 token 统计](../outputs/vertex_text_lengths_20261112/report.md)

  这个数量级强烈支持“若指全图，则 41.8 的单位应检查”，但原文缺少 41.8 的工作单位，不能唯一反推作者测了整张图。[论文 §3](heat_en.md#3-motivation) · [Cora 复现配置](HEAT_opt/heat_baseline/configs/datasets/cora_summary.json)
- **Fig. 8 与表 4 的有效整精度吞吐可以做反证。** 在一套 32 PE、每 PE 32×32 单 bit Cell、500 MHz、每个 Cell 每拍处理一对 bit、顺序调度所有位平面的条件下，`32×32×32×0.5GHz×2/(8×8)=0.512 TOPS` 等价 INT8 峰值。全图同负载的 41.78 Top 只计 GEMM 已至少 81.6 s。若明确按 CN 的 Fig.13 约 52% 位工作量换算、每句话确实只编码一次，前端最低约 42.4 s。全宽 MAC 给出 32.768 TOPS，64 倍差距是两个电路解释的区别。Fig.17 的 44.1→29.0→13.8→9.59 s 未标数据集、文本数、基准位宽或实例数，不能凭数值相近把它锁定在 PubMed Node，或直接认定使用了全宽模拟器。跨设备对照需有同一 trace 与实际 GPU wall time。[Fig. 8、§5.2.1、表 4](heat_en.md) · [消融图](asset/heat16.png) · [复现假设](HEAT_opt/Agents.md#5-forensic-deductions-on-the-original-heat-paper)
- **Fig. 14 的加法关系不能证明 Fig. 3 与它采用同一工作负载。** 串行混合基线共享部件且总时延可加时，`1/s_FACT + 1/s_MEGA − 1/s_(FACT+MEGA) ≈ 1` 本来就成立，与编码是否预缓存无关。反过来可用 Amdahl 上界核对相同工作量的假设。Fig.3(a) PubMed Node 的 GPU GNN 约占 34–35%，图14 RGCN 的 FACT 柱约 3.3×。如果同一 GPU 后端耗时不变，独立加速前端的极限约为 2.9×。Arxiv 后端约 40%，极限约 2.5×，对应图14 FACT 约 2.8×。图3未标骨干，精度、样本范围和计时边界也可能变化。图14 红柱按对数轴估出的十二配置几何均值约 20–21，算术均值约 23，报告的 20.65 应按跨任务汇总使用。[Fig. 3](asset/heat2.png) · [Fig. 14](asset/heat13.png) · [对比配置 §6.1](heat_en.md)
- **前端位宽需要按编码工作量计权。** Fig.13 在 CN 上约 52%，ANT 6/4-bit 的百分比与 `36/64`、`16/64` 的位乘积口径一致。若量化算法按顶点分组，而每句长度各异，分子的位工作量应为 `Σ_i OP_i a_i w_i`（其中 attention 的两个动态操作数各按其实际位宽；精确核算应细到每个算子），分母为统一 8-bit 工作量。按顶点数 `0.1/0.9` 加权隐含了高低度组平均文本成本相同；同一柱高亦可由多组位宽产生。§6.1 说明按训练损失 successive halving 搜索，没有逐任务高低位宽、量化尺度、校准和截断误差，故图13无法充当数值准确性验证。§6.2.1 后端为8-bit；工作区 Lab1 CSV 的 `gnn_precision=fp32` 与表2、Fig.12 对照时，应补同一训练划分、同一权重和真实/仿真 8-bit 后端的准确率差，Link 同时报 Accuracy / AUROC。[图 13](asset/heat12.png) · [表 2、§6.1–6.2](heat_en.md) · [Lab1 实验结果](../run/mix_precision_exp/lab1/heat_quant/results/summary.csv)
- **Fig. 19 与 Fig. 20 的分母和控制组均需复核。** Fig.19 是单独开关组内调度后的 memory access latency，RGCN 六任务平均下降 36.79%，CN 柱约 0.52（约 48% 下降）。Fig.20 开关组间调度后 DRAM access 数量平均下降 34.13%。`run_ablation.py` 两项都用 v1→v2，前者是 feature cache-line 的平均 DRAM service latency，后者只统计 feature read cache-lines，同时 v2 启用分组和重排。严格 CN RGCN 记录的约 14.36% 与 38.03% 分别属于这两个本地定义，既不能用六任务论文均值与单任务直接对照，也不能由它们推出全系统加速。固定 trace 单独开关 bundling、ordering、hot-buffer residency，并分别报告排队/服务/完成时间及特征、权重、写回总流量；同时列每任务 ratio 后再汇总。[图 19](asset/heat18.png) · [图 20](asset/heat19.png) · [本地指标](HEAT_opt/heat_baseline/tests/run_ablation.py#L157)
- **表 3 是原图统计。** CL/PL 的 7、3 与数据集论文类别吻合，本地 Link 读出为无边/有边两个类别节点。WN 的 93,003 是全部三元组，采样背景只应有 86,835 个训练三元组。仿真需记录每条 query 的真实原始/提示边和关系直方图，按数据集表中的类别或边数分配 MAC、权重流量会改变结果。[表 3](heat_en.md) · [六任务底图与权重](../Agents.md) · [任务构造](../run/qat/tasks.py)

- 图17标注总时长 `[44.1,29.0,13.8,9.59]` s。按 0–50 s 纵轴读色块，V1 与 V2 蓝段都是约 8.6 s，绿段约 20.4→5.2 s，因此**后端约 3.9×** 对应整机 2.10×。若这一阶段只消除内存等待且有用工作量相同，则至少约 `1−5.2/20.4=74.5%` 的 V1 后端时间此前可去除。应让模拟器给出同一 workload 的 stall/active 分解检验这个必要条件。图19/20是多数据集平均，指标分母不同，不能相乘判真伪。[图17](asset/heat16.png) · [图19/20讨论](heat_zh.md#L351)

- `Agents.md` 的 H100 表可以追到主仓库源表。它是 11 月 10 日离线 Encode 的中位数（含 CPU 分词和 D2H）加 9 月 23 日历史 GNN-forward 与 Other 的各自中位数。Cora Node 的 3.085 s 分解是 **0.195 s GNN forward + 2.890 s Other**。这组数可以说明系统级开销在哪；若拿 3.085 s 代替 GNN kernel 时间，就产生约 15.8 倍偏差。图3的 A100 数据点未给 task 标识，图中实际可见 7 个绿色点但使用 6 个数据集。按中位 throughput 给每个任务反推 GPU 绝对时间是情景估计。 [H100 阶段测量](../exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500/encode_total_vs_gnn.md) · [分项 CSV](../exp/encode/tf_profile/results/encode_cpu_parallel8_20261110_154500/encode_total_vs_gnn.csv) · [图3](asset/heat2.png)

## SentenceBERT 的算术强度

对每个算子分别指定计数接口。下式以“冷权重和输入各跨接口读一次，输出写一次”为理想操作数流量。实际 DRAM 字节受 cache、tile 重载、对齐、溢出和融合影响。记矩阵输入、权重、输出的每元素字节为 `bX,bW,bY`，则对于 `[M,K] × [K,N]`，`AI = 2MKN / (bX·MK + bW·KN + bY·MN)`。量化位宽只有实际紧凑存储时才按 bits/8 计字节。位串行计算的周期还取决于位平面对数。每个算子的计算侧上限应取该精度、该执行单元的吞吐，其 DRAM 拐点为 `P/BW`。模型级 AI 为总 ops 除以同一边界的总 bytes。跨算子的中间结果只在实际经过该边界时计入。[Roofline 原文](https://escholarship.org/uc/item/5tz795vq)

下表对前端选用统一 A8W8 作可复算的例子。隐藏维 768，12 头，每头 64，FFN 宽 3072，六层。表内线性投影的 INT32 累加驻片上，输出为 INT8。句长 S=179，批内同长。B 从 1 增到 100 时，投影矩阵的行数从 179 增到 17,900。HEAT 实际拓扑混合位宽应逐句、逐算子代入，前端与后端的量化尺度各自记录。[模型形状](HEAT_opt/heat_baseline/configs/models/multi_qa_distilbert.json)

| 算子 | 运算与数据流 | B=1 → B=100，理想 op/B |
|---|---|---|
| 词/位置嵌入与相加 | 每 token 读两行 D 维向量，写一行，做 D 次加。位置行驻留、相同词命中和融合 LayerNorm 都可改变流量。tokenizer 自身用 CPU 时间和 token/s 记录 | 冷流式约 0.33，另计索引 |
| Q/K/V 单独投影及输出投影 O | 每个投影 `M×768×768`。若 QKV 融成一张 `768×2304` 权重，X 可共读一次 | 单独 **244.18 → 751.87**，融合 QKV **273.12 → 1116.09** |
| FFN 上投影、下投影 | `768→3072→768`，两次 GEMM 各有一套权重和一次输出；单独 GELU 会再读写中间张量 | 每个 GEMM **277.23 → 1188.02** |
| QKᵀ、概率矩阵乘 V | 每头每句各做 `2S²d` ops。两个 D 侧张量各占 `Sd` 字节，注意力矩阵占 `bS²`。QKᵀ 存分数、AV 读概率，两者 b 可不同 | 逐头 `2Sd/(2d+bS)`；S=179 时 b=1 为 **74.63**，b=2 为 **47.14**。单独物化且句长不变时，增 B 对这两项的理想强度无影响 |
| mask、softmax、布局 | 单独 softmax 至少读写每个分数一次。FP32 读写、按约 5 次标量操作/分数，是 **0.625 op/B**；多次扫描会降低强度。exp/max/sum 应用各自的吞吐。纯布局拷贝只计流量 | 低 AI。按块做在线 softmax 可消除完整 S² 中间结果的片外读写；块大小影响 K/V 重读、行状态和重缩放 |
| GELU、残差、LayerNorm、均值池化及 L2 归一化 | 独立 GELU 按约 8 次标量操作、FP32 读写为 **1 op/B**；独立 INT8 残差加是 **1/3 op/B**（同尺度）。LayerNorm 需要行内均值与方差，若按约 7–9 次标量操作、FP32 输入输出各一次，为约 **0.9–1.1 op/B**，另计缩放参数和多趟读。INT8 输入的 masked mean pooling 约 SD 次加除以 SD 输入字节，即约 **1 op/B**，另计掩码和最终输出 | 残差/归一化可和投影的输出阶段融合。末端把均值和 L2 归一化在一行上完成，只回写一个最终嵌入 |

仓库已有可用于核对这一判断的 H100 PCIe 观测。在 B=100、S=500 的匹配形状微基准上，FP32 张量走 TF32 GEMM，QKV 为 190.54、FFN1 为 303.47、QKᵀ/AV 为 25.48 FLOP/B，softmax 为 0.625。Attention 含 O、不含 QKV 的核时间合计 6.288 ms，其中 mask 与 softmax 共 2.952 ms。这里时间来自 kernel trace，**字节来自操作数模型**，该次运行因硬件计数权限未取得 HBM 事务。用 FlashAttention 一类分块实现后，应把 QKᵀ、在线 softmax、AV 放在一起重新计算；仅将 softmax 转移至另一设备可能引入两次 S² 传输。[本地计时与限制](../run/transformer-speedup-lab/results/20261119_parallel8/analysis/report.md) · [FlashAttention 原论文](https://proceedings.neurips.cc/paper/2022/hash/67d57c32e20fd0a7a302cb81d36e40d5-Abstract.html)

## OFA 图后端的算术强度

取隐藏宽度 `D=768`，节点、边向量和权重在指定 DRAM 接口上的存储均为 INT8。GEMM 采用 INT32 累加。下面的独立 GEMM 假设输入和冷权重各读一次，累加留在片上，输出经重定标后只写一次 INT8。每个 MAC 算 2 个整数 op。偏置、scale、索引和对齐另计。这个模型给出冷权重、无重复搬运情形的理想强度。权重已驻留时，所选接口的强度可以更高。对 `m× k` 乘 `k× n`，有 `I=2mkn/(mk+kn+mn)`。若输出要跨接口保留 INT32，分母的 `mn` 应改为 `4mn`。两项输出再汇加时，应说明尺度转换和舍入位置，逐关系重定标可能改变推理结果。[点边投影与分类头](../models/model.py) · [消息传递与关系矩阵](../gp/nn/layer/pyg.py)

为保留真实图形状，取本仓库 Cora Node 测试集的第一个 batch，4 张独立带提示的子图共 `N=132,E=366`。五种关系按编号的边数为 `[302,4,28,4,28]`。在导出的前四行顶点上重建诱导子图，四张图的原生点数分别为 52、14、28、6，原生有向边数分别为 174、42、74、12，全部 100 个原生点都有原图入边。于是各关系至少有一条入边的目标行数为 `m_r=[100,4,28,4,4]`。这是本地固定 batch 的算例，论文的 SG 可能采用不同分组。[batch 形状](../run/mix_precision_exp/lab2/memory_batch_shapes.csv) · [四张子图原始 ID](../run/mix_precision_exp/lab2/TestSubgraph/cora_node_subgraph.txt) · [邻接快照及采样方式](../run/mix_precision_exp/lab2/TestSubgraph/README.md)

| 算子 | 此 batch 的工作量与 AI（op/B） | 如何改变映射判断 |
|---|---|---|
| 节点共享输入投影、每层 root GEMM | `m=N=132,k=n=D`，冷权重 AI 为 **196.47**。若将 INT32 输出写回，降至 **141.98** | 大批次或按层跨图打包可摊薄权重。点边共用输入投影权重，两者可用同一权重 tile。 |
| RGCN 或 RGAT 关系变换 | 原样对每种关系做 `N× D` 乘 `D× D`，每个 AI 为 196.47。只处理有入边的行后，`m=100,4,28,4,4`，各自冷权重 AI 为 **158.68、7.92、52.19、7.92、7.92**。含 root 的六矩阵计算从 **934.28 Mops** 降至 **320.86 Mops** | 跳过结构零行使此例关系变换加 root 的算术量降至原来的 **34.3%**，同时降低小关系的权重复用。每个关系仍被访问，冷权重总字节依然是 `6D^2`。跨图按关系打包的价值取决于有效行数、权重驻留和排队时间。 |
| RGCN 生成消息、按关系求均值 | `ReLU(x_src+e)`、目标求和和乘预存的逆入度。以 `r=0` 为例，按每元素一次加、一次 max 和一次归约加，再为每个目标元素计一次归一化乘，约 `(3E_r+m_r)D` 个标量 op。融合并流式逐边读源和边向量、目的地累加驻片上时，字节为 `2E_rD+8E_r+m_rD`，得 **1.42**。源特征每行只读一次、共用一条边向量时，字节降为 `(100+1+100)D+8E_r`，得 **4.93** | 这里假定 32 位源、目标索引和相容的量化尺度，图已按关系分开。若完整消息落盘，额外增加写和读共 `2E_rD` 字节（INT8 消息）；若每条边的 INT32 sum 要读改写，再增加约 `8E_rD`。该段宜测不规则读、访存延迟和归约冲突。 |
| RGAT 边投影 | 每层 `lin_edge` 原样用 `m=E=366` 行，**431.75 Mops、374.78 op/B**。Cora 只有 2 种边向量，固定权重与相同量化尺度允许按类型预计算，此时 `m=2` 仅 **2.36 Mops、3.98 op/B**。也可将两种投影结果随部署权重保存。WN18RR 最多有 25 种。 | 逐边大 GEMM 的高 AI 同时包含大量重复计算。部署时若输入 scale 或边向量随样本变化，应把变化的尺度/数值也纳入复用条件。 |
| RGAT 打分、分段 softmax 和 value 归约 | 每条边计算 `v=x_src+lin_edge(e)`，LeakyReLU、与按关系/头选择的注意力向量做点积、未激活的 `v` 乘权重再按目标求和。合计约 `6D` 个标量 op/边（LeakyReLU 暂作一次元素操作），另有每头 max、exp、sum、归一化。以 `r=0` 为例，两遍都逐边读源和已投影边向量、两遍索引、最后 INT8 输出时，单是这些就有 `4E_rD+16E_r+m_rD` 字节，**约 1.38 op/B**（只计 `6E_rD`）。中间 scores 或 alpha 额外一次写回读需要 `2bEH` 字节，`b` 为每标量字节数，`H=8`。 | 将同一 `(r,dst)` 的边连续存储可融合 max/sum/value 的在线归一化，代价包括更宽的中间状态、向量重缩放；单入边分组的 softmax 恰为 1，可直接传 `v`。本例 `r=0` 有 29 个单入边目标，`r=1,2,3` 在该单种子任务上全部为单入边。exp 与归约应使用相应吞吐上限独立估时。 |
| BN/ReLU、跨层 attention 和 MLP | 推理态 BN 可预存逐通道 scale 和 bias。独立读写 INT8 时，仿射加激活约 3 op/2 B，未计重定标。可结合上一层输出。在 `JK=none` 的跨层池化中，每节点读 `L` 个层输出做点积和加权和，约 `4LD` op，另计跨层 softmax 与保存各层激活。此 batch 有 28 个类别节点，MLP 的 `D→ 2D→ D→1` 三个 GEMM 理想 AI 依次为 **53.10、53.10、1.93**。 | 最后一层分类头即使采用规则矩阵指令，运算量也小。归一化、激活、重定标和读出若分别写回会放大搬运。 |

上表 RGCN 中的加和 max、RGAT 中的 exp 和 GEMM 的 MAC 占用不同执行单元，表中的数值只表达所列算术工作对指定接口字节数的比值。测延迟时分别使用向量 ALU、归约、SFU 和矩阵单元的持续吞吐，FP16 logits 可取 `b=2`，FP32 softmax 状态取 4 字节。INT8 点边输入相加以及跨关系累加需要明确 scale、符号扩展、饱和与舍入；ReLU 的零点随量化方案确定。各项与软件 FP32 参考实现的精度差异需要另外测量。

**表 4 的容量会具体改变算术强度。** 一个 `768×768` INT8 矩阵为 576 KiB，恰为 48 KiB Weight Buffer 的 12 倍。若每个 tile 跨全部行复用，12 个 tile 可用一遍矩阵字节完成一次计算。按图或按行重载相同 tile 才会重复读取。128 KiB Feature Buffer 最多容纳 170 行单份 INT8 特征，128 KiB Aggregation Buffer 最多容纳 42 行 INT32 累加向量（均未扣元数据）。本例的 132 行输入约 99 KiB，一份完整的 132 行 INT32 累加结果约 396 KiB。按目标顺序遍历和分块累加、双缓冲预留、缓存的权重轮换与 batch 大小共同决定实际字节数。[HEAT 表 4](heat_zh.md) · [复现硬件配置](HEAT_opt/heat_baseline/configs/heat_default.json)

**混合映射需要把跨接口传输计入同一批次。** 本例的五个关系共有 140 行活跃聚合向量。设近存端聚合、NPU 变换并合并同一节点的各关系结果，单层上送活跃行需要 `140×768=107{,}520` B（INT8）或 430,080 B（INT32），下送下一层使用的 INT8 节点状态另需 `132×768=101{,}376` B。若 root 的输入在 NPU 未驻留，要另载入；活动行 ID、对齐、跨 rank 访问和同步同样需要计数。可以同时测两种运行条件。一种只来一张小图、权重冷、提示关系只有 1 到数行，搬运成本可能盖过 NPU 计算节省；另一种同层跨图按关系打包、权重 tile 可复用，`m_r` 增大可能使 NPU 执行饱和并省时。图间可共用常数或初始文本，分属不同提示子图的同一原图 ID 在后续层可能已有不同状态，要保留每个子图的计算语义。

## 哪些算子值得跨端

按复现的执行能力，每个 NDP lane 每拍做一次 INT8 MAC，32×16 lane、500 MHz 得到 0.512 TOPS。严格位串行 NPU 同精度也为 0.512 TOPS。若近 rank 合计带宽取复现的 51.2 GB/s，外部单通道取 25.6 GB/s，理想拐点分别约为 **10 与 20 op/B**。把 NPU 改为全宽 MAC 后，外部接口上的拐点才会升到 **1280 op/B**。这些是该假设下的理论屋顶，阵列小矩阵利用率、活跃 rank 数、SFU 和不规则访存都能降低持续吞吐。论文从 A100 得到的拐点无法替代这三个数。严格档中，把同样一批 INT8 乘加搬去 NPU，峰值乘加能力本身没有增加；收益要来自原空闲执行资源、较好的实效吞吐、流量减少或更强的并行。[NDP 计拍](HEAT_opt/heat_baseline/src/ndp/ndp.cc#L225) · [PE 计拍](HEAT_opt/heat_baseline/src/npu/systolic_pe.cc#L22) · [两侧接口](HEAT_opt/Agents.md#L97)

**最适合作首个验证的是“近存聚合 + 按关系和形状决定 Combine 的位置”。** 稀疏读和分段归约留在持有图数据的一侧；在该侧临近的 SFU/向量单元完成 RGAT softmax 和加权求和。root 和原图关系有较多活跃行时，尝试在矩阵阵列上按层跨独立子图处理。提示关系行数少时优先本地融合或等待同关系成批，遵守单查询延迟预算。对于 RGAT 的常数边投影，先去重，再决定余下的少量投影放在哪一侧。前端优先在同一端融合 QKᵀ→softmax→AV、FFN-up→GELU；若把分数传到近存再传回，S² 中间结果很容易抵消收益。短文本应检验多句分桶与权重 tile 复用，长文本则检验 attention 分块和 SFU 利用率。

**跨端的第一道检验是传输预算。** 本文四图算例上，若把所有活跃关系部分和传给 NPU，再下传下一层的 INT8 状态，窄输出共 208,896 B，若部分和必须保留 INT32 则为 531,456 B。仅按单通道 25.6 GB/s 的顺序传输就分别要 **8.16 μs、20.76 μs/层**。小包、元数据、排队、root 输入和双向争用还会增加。设同一有用计算留在 NDP 需 t_local，移到 NPU 需 t_npu，应在依赖图上比较省下的 t_local 和新增的 t_npu、未被掩蔽的传输、同步及 NPU 排队；前端占满 NPU 时，空闲周期的预算尤其关键。若某段能与下一图的独立工作重叠，按关键路径计其暴露时长。给 NPU 的每份输入和返回结果都指定消费者、位宽及生命周期。

| 对照 | 固定项与变动项 | 决定是否值得继续的观测 |
|---|---|---|
| 数据与计算对齐 | 固定每条 query 的 prompt graph、局部节点实例、每关系目标行、真实文本长度、padding、同样的编解码和量化规则。为聚合、关系 GEMM、加 root 和读出留中间参考输出。 | 每条 query 的输出与同一整数参考一致或满足预登记容差，并同时报告任务指标。复现六任务时链接预测列 Accuracy 和 AUROC。 |
| 先隔离软件优化 | 同一设备上依次比较原样执行、跳过结构零行、相同边向量去重、按关系打包、融合中间写回。再把同一优化后的计算图用于两种放置。 | 各项分别报告有用/执行 MAC、实际事务、SRAM 占用、阵列占用。避免把删掉的计算量算成跨端映射的收益。 |
| 放置与强基线 | 相同面积、时钟、精度、缓存和 DIMM 数下比较整模型固定映射、同样可流水/复用的固定映射、按算子映射。扫单图/跨图、每关系有效行、文本长度桶、冷/热权重和带宽。full-MAC 另列面积与能耗成本。 | 以端到端吞吐、首查询与 p95 时延、能耗/查询、总线双向字节及两端空闲时间判断。先用离线已缓存文本隔离 GNN，再加入在线编码竞争，并报告各自 workload。 |
| 校准和消融 | GPU 用同次 trace 标明 kernel、实际精度、DRAM/L2/链路计数及 tokenization/采样范围；模拟器用矩阵、gather、分段 softmax 和双向传输微基准校准。固定 SG 成员做 intra、inter、hot buffer、bank issue 单因素对照，再测组合。 | 报告对尺寸和缓存命中的预测误差，以及映射反而变慢的区间；同步给出覆盖的查询、编码次数、位运算预算、实际内存事务。 |

在严格 PE 场景，Cora 的前端已经占去约 96.38 s，base 的后端只有约 6.58 s。即使将串行 base 的整个后端耗时消掉，对于这个模型的整机提升也仅约 **1.068×**。v3 中大部分后端活动本就与前端重叠，优化后端需要同时检查是否把前端推迟。反过来，特征已缓存、前端只编码增量节点、或者前端真实阵列更强时，GNN 计算和跨端传输会在关键路径上占更大份额。这些可切换的工作条件给混合映射提供了可检验的研究问题。
