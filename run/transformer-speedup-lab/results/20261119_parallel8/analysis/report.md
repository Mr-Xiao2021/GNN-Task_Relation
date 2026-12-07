# Transformer speedup lab: six-task timing and Roofline

本轮使用8线程Fast Tokenizer、FP32张量和high矩阵乘法精度，ST/DistilBERT为6层、768维、12头、FFN 3072维；文本batch=100、max_length=500。六任务均完整编码，预热1批，正式5轮，另测1轮原始无细分插桩路径。

# Parallel-8 Encode breakdown

Each cell is seconds / (percent of Encode total). All phases come from the same instrumented full replay; the table uses five-repeat medians.

| Task | CPU tokenize | QKV | Attention incl. O | FFN | Token H2D | Embedding D2H | Other | Encode total | Uninstrumented total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cora_node | 0.940301 / (32.82%) | 0.132035 / (4.61%) | 1.161601 / (40.54%) | 0.420784 / (14.69%) | 0.006000 / (0.21%) | 0.002953 / (0.10%) | 0.201574 / (7.04%) | 2.865249 | 2.887684 |
| cora_link | 0.924809 / (32.41%) | 0.132399 / (4.64%) | 1.162981 / (40.76%) | 0.422549 / (14.81%) | 0.005961 / (0.21%) | 0.002846 / (0.10%) | 0.202042 / (7.08%) | 2.853587 | 2.863040 |
| pubmed_node | 10.681152 / (42.74%) | 0.965770 / (3.86%) | 8.725031 / (34.91%) | 3.119612 / (12.48%) | 0.041288 / (0.17%) | 0.020928 / (0.08%) | 1.436250 / (5.75%) | 24.990030 | 24.437707 |
| pubmed_link | 10.081135 / (41.18%) | 0.983770 / (4.02%) | 8.777995 / (35.86%) | 3.155806 / (12.89%) | 0.038608 / (0.16%) | 0.018959 / (0.08%) | 1.424046 / (5.82%) | 24.480320 | 24.028413 |
| arxiv | 61.974148 / (33.90%) | 8.395253 / (4.59%) | 72.919213 / (39.88%) | 26.674894 / (14.59%) | 0.320280 / (0.18%) | 0.211763 / (0.12%) | 12.335055 / (6.75%) | 182.830606 | 181.585456 |
| WN18RR | 3.006225 / (47.10%) | 0.442688 / (6.94%) | 1.072921 / (16.81%) | 1.067319 / (16.72%) | 0.044713 / (0.70%) | 0.106954 / (1.68%) | 0.642327 / (10.06%) | 6.383147 | 6.244759 |

Other = total minus the six explicitly measured phases; includes backbone embeddings/norms/residuals, pooling, CPU concatenation and dispatch/synchronization.
Attention is the complete attention module minus Q/K/V Linear time. H2D and D2H are synchronized host wall times, including allocation and dispatch.
Model load, disk reads, warmup, validation, output destruction and report writing are outside total.
Completed: 6/6. Updated 2026-11-19T14:35:50+08:00.


![Timing breakdown](timing_breakdown.png)

Roofline使用 P=min(P_compute, BW×AI)，AI=FLOPs/bytes。一次乘加计2 FLOPs。

实测参考值：HBM copy **1.815 TB/s**；严格FP32 GEMM **38.21 TFLOP/s**；high/TF32 GEMM **222.65 TFLOP/s**。

Roofline主屋顶采用NVIDIA H100 PCIe标称上限：51.2 TFLOP/s FP32、378 TFLOP/s dense TF32、2 TB/s HBM；转折点分别为 **25.6** 和 **189 FLOP/byte**。计算与带宽屋顶相差不超过10%时标记为ridge/balanced。实测微基准以虚线参考曲线表示。
[NVIDIA规格来源](https://resources.nvidia.com/en-us-hopper-architecture)；[Nsight Compute Roofline方法](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

![Roofline](roofline.png)

下表按每批真实B/L累计6层FLOPs和操作数读写量，并使用本轮组件实测时间。

| 任务 | 组件 | TFLOPs | 操作数模型GB | AI FLOP/byte | 实测TFLOP/s | padding占比 |
|---|---|---:|---:|---:|---:|---:|
| cora_node | qkv | 28.462 | 149.644 | 190.20 | 215.57 | 61.62% |
| cora_node | attention | 21.631 | 1363.583 | 15.86 | 18.62 | 61.62% |
| cora_node | ffn | 76.098 | 448.464 | 169.69 | 180.85 | 61.62% |
| cora_link | qkv | 28.462 | 149.644 | 190.20 | 214.97 | 61.62% |
| cora_link | attention | 21.631 | 1363.583 | 15.86 | 18.60 | 61.62% |
| cora_link | ffn | 76.098 | 448.464 | 169.69 | 180.09 | 61.62% |
| pubmed_node | qkv | 209.349 | 1098.940 | 190.50 | 216.77 | 23.50% |
| pubmed_node | attention | 162.461 | 10338.079 | 15.71 | 18.62 | 23.50% |
| pubmed_node | ffn | 559.719 | 3293.960 | 169.92 | 179.42 | 23.50% |
| pubmed_link | qkv | 209.349 | 1098.940 | 190.50 | 212.80 | 23.50% |
| pubmed_link | attention | 162.461 | 10338.079 | 15.71 | 18.51 | 23.50% |
| pubmed_link | ffn | 559.719 | 3293.960 | 169.92 | 177.36 | 23.50% |
| arxiv | qkv | 1740.057 | 9136.265 | 190.46 | 207.27 | 49.93% |
| arxiv | attention | 1317.344 | 82894.459 | 15.89 | 18.07 | 49.93% |
| arxiv | ffn | 4652.236 | 27384.307 | 169.89 | 174.41 | 49.93% |
| WN18RR | qkv | 63.255 | 347.036 | 182.27 | 142.89 | 58.75% |
| WN18RR | attention | 25.338 | 944.799 | 26.82 | 23.62 | 58.75% |
| WN18RR | ffn | 169.120 | 1035.248 | 163.36 | 158.45 | 58.75% |

算子级模型按TF32矩阵乘法屋顶分析QKV、QKᵀ、AV、O、FFN Linear，按FP32屋顶分析GELU、softmax。

| 任务 | 算子 | AI FLOP/byte | 带宽屋顶TFLOP/s | 计算屋顶TFLOP/s | Roofline侧 |
|---|---|---:|---:|---:|---|
| cora_node | qkv | 190.20 | 380.40 | 378.00 | ridge/balanced |
| cora_node | qk | 25.28 | 50.57 | 378.00 | memory |
| cora_node | av | 25.28 | 50.57 | 378.00 | memory |
| cora_node | o | 190.20 | 380.40 | 378.00 | ridge/balanced |
| cora_node | ffn1 | 302.62 | 605.25 | 378.00 | compute |
| cora_node | ffn2 | 302.62 | 605.25 | 378.00 | compute |
| cora_node | gelu | 1.00 | 2.00 | 51.20 | memory |
| cora_node | softmax | 0.62 | 1.25 | 51.20 | memory |
| cora_node | mask | 0.00 | 0.00 | 51.20 | memory |
| cora_node | layout | 0.00 | 0.00 | 51.20 | memory |
| cora_node | q_scale | 0.12 | 0.25 | 51.20 | memory |
| WN18RR | qkv | 182.27 | 364.55 | 378.00 | ridge/balanced |
| WN18RR | qk | 11.90 | 23.79 | 378.00 | memory |
| WN18RR | av | 11.90 | 23.79 | 378.00 | memory |
| WN18RR | o | 182.27 | 364.55 | 378.00 | ridge/balanced |
| WN18RR | ffn1 | 283.03 | 566.07 | 378.00 | compute |
| WN18RR | ffn2 | 283.03 | 566.07 | 378.00 | compute |
| WN18RR | gelu | 1.00 | 2.00 | 51.20 | memory |
| WN18RR | softmax | 0.62 | 1.25 | 51.20 | memory |
| WN18RR | mask | 0.00 | 0.00 | 51.20 | memory |
| WN18RR | layout | 0.00 | 0.00 | 51.20 | memory |
| WN18RR | q_scale | 0.12 | 0.25 | 51.20 | memory |

CUDA trace按NVTX范围关联实际kernel路径，下表为B=100、L=500。

| 算子 | 实际路径 | AI FLOP/byte | kernel毫秒 | TFLOP/s | 计算屋顶 | 带宽屋顶 | Roofline侧 |
|---|---|---:|---:|---:|---:|---:|---|
| qkv | tf32 | 190.54 | 0.7960 | 222.30 | 378.00 | 381.07 | ridge/balanced |
| qk | tf32 | 25.48 | 1.7860 | 21.50 | 378.00 | 50.96 | memory |
| mask | copy | 0.00 | 1.5840 | 0.00 | 51.20 | 0.00 | memory |
| softmax | fp32_scalar | 0.62 | 1.3680 | 1.10 | 51.20 | 1.25 | memory |
| av | tf32 | 25.48 | 1.0820 | 35.49 | 378.00 | 50.96 | memory |
| layout | copy | 0.00 | 0.2070 | 0.00 | 51.20 | 0.00 | memory |
| o | tf32 | 190.54 | 0.2610 | 225.99 | 378.00 | 381.07 | ridge/balanced |
| ffn1 | tf32 | 303.47 | 0.9730 | 242.48 | 378.00 | 606.94 | compute |
| gelu | fp32_scalar | 1.00 | 0.6610 | 1.86 | 51.20 | 2.00 | memory |
| ffn2 | tf32 | 303.47 | 0.9670 | 243.98 | 378.00 | 606.94 | compute |

B=100、L=500的同形状算子采样中，QKV kernel合计 **0.796 ms**，Attention各算子kernel合计 **6.288 ms**（包含O、不含QKV）。其中mask与softmax合计 **2.952 ms，占46.95%**；QKᵀ/AV隐式布局拷贝加显式输出重排合计 **1.011 ms，占16.08%**。CUDA trace中QKᵀ前有两次direct_copy，AV前有一次direct_copy；这些数据搬运属于Attention的实际执行工作。

阶段加速对总时间的影响按 Amdahl 计算。下表给出把该阶段加速2倍后的总加速，以及将该阶段耗时降为0时的理论上限。

| 任务 | 阶段 | 阶段2倍时总加速 | 阶段耗时为0时总加速 |
|---|---|---:|---:|
| cora_node | tokenize | 1.196x | 1.488x |
| cora_node | attention | 1.254x | 1.682x |
| cora_link | tokenize | 1.193x | 1.479x |
| cora_link | attention | 1.256x | 1.688x |
| pubmed_node | tokenize | 1.272x | 1.746x |
| pubmed_node | attention | 1.211x | 1.536x |
| pubmed_link | tokenize | 1.259x | 1.700x |
| pubmed_link | attention | 1.218x | 1.559x |
| arxiv | tokenize | 1.204x | 1.513x |
| arxiv | attention | 1.249x | 1.663x |
| WN18RR | tokenize | 1.308x | 1.890x |
| WN18RR | attention | 1.092x | 1.202x |

数据传输按同步墙钟计算有效带宽，H2D和D2H分别列出。

| 任务 | 方向 | MB | 秒 | 有效GB/s | 总时间占比 |
|---|---|---:|---:|---:|---:|
| cora_node | token_h2d | 21.447 | 0.006000 | 3.574 | 0.209% |
| cora_node | embedding_d2h | 8.666 | 0.002953 | 2.934 | 0.103% |
| cora_link | token_h2d | 21.447 | 0.005961 | 3.598 | 0.209% |
| cora_link | embedding_d2h | 8.666 | 0.002846 | 3.045 | 0.100% |
| pubmed_node | token_h2d | 157.749 | 0.041288 | 3.821 | 0.165% |
| pubmed_node | embedding_d2h | 60.598 | 0.020928 | 2.896 | 0.084% |
| pubmed_link | token_h2d | 157.749 | 0.038608 | 4.086 | 0.158% |
| pubmed_link | embedding_d2h | 60.598 | 0.018959 | 3.196 | 0.077% |
| arxiv | token_h2d | 1311.169 | 0.320280 | 4.094 | 0.175% |
| arxiv | embedding_d2h | 530.190 | 0.211763 | 2.504 | 0.116% |
| WN18RR | token_h2d | 47.664 | 0.044713 | 1.066 | 0.700% |
| WN18RR | embedding_d2h | 125.897 | 0.106954 | 1.177 | 1.676% |

优化方向按组件定位：QKV/O处于计算与带宽转折附近，可同时优化融合投影、减少读写和GEMM吞吐；FFN Linear位于计算侧，GELU位于访存侧；Attention核心优先减少L×L矩阵的落地和重复读写，使用融合/分块实现；softmax、mask、GELU与布局转换优先融合并减少中间张量；缩短实际padding长度直接减少L²工作；CPU tokenize继续优化分词和token张量构造，并与GPU执行流水化；H2D/D2H按PCIe传输与小拷贝调度分析。

CPU tokenize是字符串、整数、分支和张量构造工作，记录在CPU前处理时间中；H2D/D2H走CPU–GPU链路，传输字节与有效带宽列于原始JSON。两者与GPU HBM屋顶分别建模。

测量说明：所有时间与百分比以本轮同步墙钟为基准；组件为模块CUDA Event区间，包含区间内等待；Other按总时间减组件中位数定义。操作数模型按每个算子完整读取输入、写入输出一次计字节，属于模型流量，HBM实测流量由Nsight Compute另列；聚合组件存在混合瓶颈，应以算子粒度判定。softmax按5次操作/元素、GELU按8次操作/元素计，特殊函数吞吐另有屋顶。TF32标称值采用dense值，未使用稀疏翻倍值；微基准是所选形状的性能参考，不作为所有kernel的绝对上限。实际kernel路径以Tensor计数与kernel名称核对，CUTLASS tensorop_s1688gemm按TF32 TensorOp识别。硬件计数器可用状态、原始日志、校准样本、插桩前后差异全部保留在结果目录。 本轮未取得DRAM硬件计数，Roofline字节使用操作数模型（ncu exit=255）；驱动RmProfilingAdminOnly=1，Nsight Compute报告ERR_NVGPUCTRPERM。独立算子采样使用真实常见B/L形状和合成数据；CUDA trace用于核对kernel路径与时间。
