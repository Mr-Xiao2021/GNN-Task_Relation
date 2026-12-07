# 外层图batch均衡：六任务全测试流静态模拟

本实验只读取已存子图ID和文本token长度，无GPU、无Transformer推理；全部结果为工作量/调度代理，不是耗时加速比。

输入是TestSubgraph的82,884个测试item（seed=10001，2-hop，每hop最多100）；原生顶点行保留采样重复ID。文本长度来自11月12日逐顶点CSV，含项目模板和特殊token，截断至500。

每个窗口至多8个graph batch；固定graph batch=4/16/128，保持窗口内每个query恰好出现一次。greedy_nodes按原生顶点行数降序，将图分配到未满且负载最小的批；greedy_tokens改用原生有效token总数。选定批内恢复原query顺序，避免把外层重排与内层长度排序混在一起。

node_budget保留窗口内图顺序，以全流平均原生顶点数×名义graph batch为预算，最多2倍名义图数；会改变实际图数和batch数，单列呈现。

每个图batch以原图ID去重（不是按字符串去重），首现顺序作为编码基线。对相同唯一ID集合，分别使用原顺序、64-token宽长度桶稳定排列、完整按长排序，再按encoder chunk=16/32/100切块，批内padding到最长。辅助文本、边、GNN特征行、跨batch Encode Table均未计入文本编码代理。

## 固定图数、按顶点数均衡：对完整图batch的影响

CV/P95排除末尾不足一个graph batch的尾批；唯一文本总量统计包含全部batch。唯一文本增加表示批间复用变差，是均衡的潜在代价。

| Task | graph B | 顶点CV 原→均衡 | 顶点P95 原→均衡 | 唯一ID编码量变化 | 唯一token量变化 |
|---|---:|---:|---:|---:|---:|
| cora_node | 4 | 0.551 → 0.214 | 251 → 161 | 7.49% | 7.26% |
| cora_node | 16 | 0.280 → 0.082 | 717 → 608 | 14.00% | 13.77% |
| cora_node | 128 | 0.082 → 0.030 | 4393 → 4085 | 10.47% | 10.40% |
| cora_link | 4 | 0.469 → 0.210 | 381 → 303 | 7.35% | 7.33% |
| cora_link | 16 | 0.268 → 0.137 | 1298 → 1065 | 8.74% | 8.81% |
| cora_link | 128 | 0.134 → 0.000 | 8251 → 6837 | 2.77% | 3.04% |
| pubmed_node | 4 | 0.419 → 0.153 | 317 → 227 | 0.22% | 0.21% |
| pubmed_node | 16 | 0.209 → 0.074 | 986 → 812 | 0.33% | 0.32% |
| pubmed_node | 128 | 0.074 → 0.027 | 6492 → 6016 | 0.20% | 0.19% |
| pubmed_link | 4 | 0.355 → 0.249 | 561 → 485 | 6.99% | 7.01% |
| pubmed_link | 16 | 0.266 → 0.230 | 1999 → 1841 | 8.47% | 8.52% |
| pubmed_link | 128 | 0.230 → 0.216 | 14696 → 14041 | 5.05% | 5.11% |
| arxiv | 4 | 0.220 → 0.103 | 488 → 453 | 0.06% | 0.05% |
| arxiv | 16 | 0.113 → 0.042 | 1761 → 1599 | 0.08% | 0.08% |
| arxiv | 128 | 0.042 → 0.016 | 12793 → 12255 | 0.10% | 0.09% |
| wn18rr | 4 | 0.331 → 0.121 | 516 → 390 | -0.03% | -0.04% |
| wn18rr | 16 | 0.164 → 0.073 | 1621 → 1450 | 0.39% | 0.39% |
| wn18rr | 128 | 0.073 → 0.026 | 11547 → 10744 | 0.18% | 0.26% |

## 相同图batch内长度排序的额外工作量变化（encoder chunk=32）

表中外层均衡本身已固定。这里只比较同一组唯一ID的原始顺序与按长排序，不改变图数、编码文本数或encoder调用次数。

| Task | graph B | 外层策略 | 原顺序padding | 排序padding | 线性B·L减少 | Attention B·L²减少 | 总GEMM FLOPs代理减少 |
|---|---:|---|---:|---:|---:|---:|---:|
| cora_node | 4 | original | 57.47% | 27.12% | 41.64% | 58.08% | 43.04% |
| cora_node | 4 | window_greedy_nodes | 57.48% | 27.01% | 41.74% | 58.30% | 43.15% |
| cora_node | 128 | original | 57.60% | 3.01% | 56.29% | 75.67% | 57.95% |
| cora_node | 128 | window_greedy_nodes | 57.57% | 2.68% | 56.40% | 75.86% | 58.07% |
| cora_link | 4 | original | 57.87% | 19.98% | 47.35% | 64.89% | 48.85% |
| cora_link | 4 | window_greedy_nodes | 57.81% | 19.10% | 47.85% | 65.64% | 49.37% |
| cora_link | 128 | original | 57.74% | 2.40% | 56.70% | 76.20% | 58.38% |
| cora_link | 128 | window_greedy_nodes | 58.03% | 2.37% | 57.01% | 76.46% | 58.70% |
| pubmed_node | 4 | original | 22.71% | 7.11% | 16.79% | 28.12% | 17.90% |
| pubmed_node | 4 | window_greedy_nodes | 22.72% | 7.21% | 16.71% | 28.05% | 17.82% |
| pubmed_node | 128 | original | 22.74% | 0.40% | 22.43% | 35.94% | 23.75% |
| pubmed_node | 128 | window_greedy_nodes | 22.75% | 0.40% | 22.44% | 35.95% | 23.76% |
| pubmed_link | 4 | original | 23.40% | 4.64% | 19.67% | 32.33% | 20.91% |
| pubmed_link | 4 | window_greedy_nodes | 23.38% | 4.39% | 19.86% | 32.60% | 21.11% |
| pubmed_link | 128 | original | 23.06% | 0.31% | 22.82% | 36.51% | 24.16% |
| pubmed_link | 128 | window_greedy_nodes | 23.02% | 0.29% | 22.79% | 36.48% | 24.13% |
| arxiv | 4 | original | 38.60% | 6.05% | 34.65% | 53.93% | 36.22% |
| arxiv | 4 | window_greedy_nodes | 38.61% | 6.06% | 34.65% | 53.92% | 36.21% |
| arxiv | 128 | original | 38.84% | 0.27% | 38.67% | 59.68% | 40.38% |
| arxiv | 128 | window_greedy_nodes | 38.83% | 0.27% | 38.66% | 59.67% | 40.38% |
| wn18rr | 4 | original | 50.08% | 10.82% | 44.02% | 63.29% | 44.29% |
| wn18rr | 4 | window_greedy_nodes | 50.16% | 10.94% | 44.04% | 63.21% | 44.31% |
| wn18rr | 128 | original | 50.01% | 0.92% | 49.55% | 72.06% | 49.86% |
| wn18rr | 128 | window_greedy_nodes | 49.95% | 0.87% | 49.51% | 72.08% | 49.82% |

## 文件和解释范围

- `outer_summary.csv`：全部72种任务×graph batch×外层策略，含P50/P95/CV、原生顶点数、唯一ID/token/字符量、去重收益变化及预算策略实际图数。
- `batch_metrics.csv`：每个批次的原生/辅助顶点行、唯一文本量、原始query索引，可复核组批；不保存或改写原图。
- `inner_padding_summary.csv`：全部648种外层配置×encoder chunk×内层策略，保留累计token/二次工作/编码调用次数。
- `subgraph_padding_summary.csv`：单子图、不去重、原顺序/长度桶/排序的54种静态对照。
- `provenance.json`和`validation.json`：输入/代码hash、参数、验证断言和每任务完成情况。

总GEMM代理为6×[(8D²+4DF)ΣB·Lmax +4DΣB·Lmax²]，D=768、F=3072；未计bias、norm、GELU、softmax、CPU排序/查表/分词或kernel效率。CV下降不等于总工作量下降，也不等于端到端加速。graph batch=128通常已经在统计上聚合了许多小图，有限窗口均衡能进一步压低波动，但若破坏跨图ID共现就可能多编码文本。

按节点预算策略可能增加batch数。没有测GPU墙钟，也没有测GNN，所以不能把此模拟替代线上固定图batch的实际复测。11月23日子图seed与历史9月计时seed不同。缓存只按ID去重，文本相同但ID不同的进一步去重不在本实验范围。

复跑：`bash run/transformer-speedup-lab/results/20261127_balance_validation/outer/launch.sh`（脚本本身由tmux后台调用，单核CPU8、nice19，无GPU）。
