# OFA_Profile：OneForAll 三段式在线推理与 GNN 细粒度瓶颈剖析套件

本项目基于 `OneForAll/TG-Pipeline.md`（第 0 ~ 6 节），剥离了原仓库复杂的多重继承、PyTorch Lightning 与离线全图预编码缓存逻辑，以**清晰直观的纯 PyTorch 代码**重构了六大任务（`cora_node`, `cora_link`, `pubmed_node`, `pubmed_link`, `arxiv`, `WN18RR`）的推理与性能剖析流程。

---

## 一、目录文件与归档结构说明

| 文件 / 目录 | 职责说明 |
| :--- | :--- |
| `config.py` | 六大任务结构规格表（类别数 $C$、跳数、特征库大小）与命令行参数解析 |
| `dataset_loader.py` | 加载真实数据集底图拓扑与句长分布（支持 `compact_topo_cache/*.npz`、`cache_data/*/ST/processed/` 与 `--synthetic`），并在计时外预生成 GPU HBM 随机张量池 |
| `export_compact_topo.py` | 从原始 OFA 缓存导出脱离 PyG 版本依赖的纯 NumPy 紧凑真实拓扑与句长包（`compact_topo_cache/*.npz`，共 4.2 MB） |
| `prompt_graph.py` | 第一段：2-hop 固定上限邻居采样与 5 关系（`r=0..4`）异构 Prompt 子图构建（多 Batch 时将各子图作为互不连通分量直接拼接） |
| `transformer_encoder.py` | 第二段：展开式 6 层 DistilBERT Sentence-BERT 在线顶点编码器 |
| `gnn_layers.py` | 第三段算子：展开式 `RGCNEdgeConv` 与 `RGATEdgeConv`（内置无中途同步阻塞的细粒度 CUDA Event 探针；忠实保留原版 `r=0..4` 全零稀疏行矩阵乘） |
| `ofa_model.py` | 第三段整网：`llm_proj` + $L=6$ 层按层执行 GNN（同 Batch 内子图共享复用各层关系权重） + `JK` + 类别节点 `MLP` 打分器 |
| `profiler.py` | 三段式独立计时器、GNN 细粒度拆解计时器与 Roofline 算术强度/算力/带宽诊断引擎 |
| `run_profile.py` | 单次配置运行入口（支持默认三段式在线推理，或通过 `--disable_transformer` 单独剖析 GNN） |
| `run_batch_sweep.py` | 关闭 Transformer 单独评测 GNN 的多批次（`Batch = 16, 32, 64, 128`）× 全任务自动化评测与报表生成脚本 |
| `eval_heat_fig3_modes.py` | 两阶段全局统计脚本：离线一次性编码全图所有唯一顶点 + 全图节点/无向边样本 GNN 推理，复现 HEAT `Fig. 3` 的时间占比 |
| `result/{rgcn,rgat}/{h100,v100}/` | `run_batch_sweep.py` 生成的跨批次（`16/32/64/128`）GNN 细粒度占比与 Roofline 明细（`result.txt` / `result.json`） |
| `result/heat_fig3_2hop_h100.*` | `eval_heat_fig3_modes.py` 在 H100 上生成的两阶段（离线全图编码 + 全图样本推理）`RGCN` 与 `RGAT` 耗时及占比报表 |

---

## 二、GNN 细粒度三阶段（`Message` / `Aggregation` / `Combination`）算子说明

在 `gnn_layers.py` 的单层关系图卷积核内部（每层遍历 $r \in \{0, 1, 2, 3, 4\}$ 共 5 种结构关系），三个细粒度阶段各自包含的具体运算与硬件属性如下：

| 细粒度阶段 | `RGCNEdgeConv` 具体包含的计算 | `RGATEdgeConv` 具体包含的计算（默认 8 头，$d=96$） | 算子硬件本质 |
| :--- | :--- | :--- | :--- |
| **`Message`**<br/>（边级消息生成） | 对每种关系 $r$：<br/>1. **Gather 源节点特征**：`x_nbr = x[src]`（`[E_r, 768]`）<br/>2. **融合边特征与激活**：`msg = ReLU(x_nbr + xe_r)`<br/>*(注：内部**无任何矩阵乘法**)* | 1. **本层边线性变换**：`eh = lin_edge(xe)`（**含 1 次 `[E,768]x[768,768]` GEMM**），拆分为 `[E, 8, 96]`<br/>2. **Gather 源点并相加**：`val = x_heads[src] + eh_r`<br/>3. **注意力内积打分**：`scores = (LeakyReLU(val, 0.01) * att[r]).sum(-1)`<br/>4. **按终点分组边级 Softmax**：`scatter_reduce(amax)` $\to$ `exp` $\to$ `index_add` 归一化得 $\alpha$<br/>5. **注意力加权消息**：`msg = val * alpha.unsqueeze(-1)` | **RGCN**：纯随机读 Gather + 逐元素运算（算术强度 `0.17 FLOP/B`，强访存受限）<br/>**RGAT**：1 次边 GEMM + 5 个关系的细碎边归约 Softmax（延迟 + 随机访存密集） |
| **`Aggregation`**<br/>（邻居消息聚合） | 对每种关系 $r$：<br/>1. 分配零缓冲 `aggr = zeros(N, 768)`<br/>2. **稀疏散射累加**：`aggr.index_add_(0, dst, msg)`<br/>3. **入度均值归一化**：`aggr = aggr / max(deg_r(dst), 1)` | 对每种关系 $r$：<br/>1. 分配零缓冲 `aggr = zeros(N, 8, 96)`<br/>2. **稀疏求和累加**：`aggr.index_add_(0, dst, msg)`（`aggr="sum"`），展平回 `[N, 768]` | **两者一致**：无矩阵乘法，核心是不规则随机写原子累加 Scatter-Add（算术强度 `< 0.1 FLOP/B`，强访存带宽 / Bank 冲突受限） |
| **`Combination`**<br/>（节点特征线性组合） | 1. **5 种关系专属矩阵乘与跨关系累加**：<br/>循环 $r=0..4$ 执行 `out += aggr @ W_r`（**5 次 `[N,768]x[768,768]` GEMM**）<br/>2. **自环 Root 矩阵乘与偏置**：<br/>`out += x @ W_root + bias`（**1 次 `[N,768]x[768,768]` GEMM**） | **与 RGCN 完全相同**：<br/>5 次关系专属矩阵乘 `out += aggr @ W_r` + 1 次自环矩阵乘 `out += x @ W_root + bias`（每层共 **6 次 `[N,768]x[768,768]` GEMM**） | **稠密矩阵乘 GEMM**（小 Batch 时因瘦矩阵权重复用率低受限于权重访存与启动延迟；大 Batch 按层复用权重后转为计算受限） |

> **外围算子与布尔掩码说明**：
> - 输入投影 `llm_proj`、层间 `BatchNorm1d + ReLU + JK`、以及类别节点 `MLP(768->1536->768->1)` 分别独立统计在 `Input_Proj`、`Norm_Act_JK`、`MLP_Readout` 中，不混入上述三项。
> - `keep_bool_mask=False`（默认）在构图时将 `r=0..4` 边按连续区间排好并记录起止下标切片，消除 PyG 原始写法（`keep_bool_mask=True`，每层执行 `edge_type == r` 布尔掩码索引）带来的 30 次 CPU-GPU 隐式同步阻塞。

---

## 三、性能指标、FLOPs、访存字节数与有效算术强度计算公式

`profiler.py` 与 `result/` 报表中的所有 Roofline 性能指标，统一基于 **“算子解析工作量（FLOPs / 逻辑读写字节数 Bytes）$\div$ 实测 CUDA Event 耗时”** 计算。以下首先给出通用符号约定与 `Comb算力` / `Aggr带宽` 的统计方法，随后分别给出 **`Transformer`**、**`RGCN`** 与 **`RGAT`** 的整网计算量、访存字节数、有效/稠密算术强度及实测算力公式。

### 3.1 通用符号约定
- **精度字节数**：$s$ 表示单元素字节数，`FP32` 下 $s = 4\text{ B}$（`FP16`/`BF16` 下 $s = 2\text{ B}$）；边索引 `edge_index` 为 `int64`（每元素 $8\text{ B}$）。
- **Transformer 参数**：层数 $L_{\text{tf}} = 6$，隐藏维度 $D = 768$，注意力头数 $H_{\text{tf}} = 12$（单头维度 $d_k = 64$），FFN 中间维度 $D_{\text{ff}} = 3072 = 4D$。设单批次编码顶点数为 $B_{\text{tf}}$，批次内按最长句 `padding="longest"` 对齐后的序列长度为 $S$，各顶点真实非 `[PAD]` 长度为 $\ell_1, \dots, \ell_{B_{\text{tf}}}$，则稠密填充总位置数 $T_{\text{pad}} = B_{\text{tf}} S$，真实有效总 Token 数 $T_{\text{eff}} = \sum_{i=1}^{B_{\text{tf}}} \ell_i$，有效注意力二次项之和 $Q_{\text{eff}} = \sum_{i=1}^{B_{\text{tf}}} \ell_i^2$。
- **GNN 参数与批次子图规模**：层数 $L = 6$，隐藏维度 $D = 768$，关系数 $R = 5$（$r \in \{0,1,2,3,4\}$），`RGAT` 头数 $H_{\text{gat}} = 8$（单头维度 $d = 96$）。设当前 Batch 含 $B$ 个子图，类别数为 $C$（候选类别节点总数 $M_{\text{cls}} = B \cdot C$），拼接后总顶点数为 $N = N_{\text{feat}} + B(1 + C)$，总边数为 $E = \sum_{r=0}^{4} E_r$。
- **GNN `Combination` 结构性非零有效行数 $N_{\text{active}}$**：
  单层 `Combination` 共执行 6 次 `[N, D] x [D, D]` 矩阵乘（`W_0..W_4` 关系权重 + `W_root` 自环权重），稠密执行总行数为 $6N$。但在 Prompt 异构子图中，$r=0..4$ 各关系的终点节点集合严格互斥，每层真实非零输入行总数仅为：
  $$N_{\text{active}} = \underbrace{N_{\text{feat}}}_{r=0} + \underbrace{B}_{r=1} + \underbrace{BC}_{r=2} + \underbrace{n_{\text{tgt}}}_{r=3} + \underbrace{B}_{r=4} + \underbrace{N}_{\text{root}} = 2N + B + n_{\text{tgt}} \quad (\approx 2.0N \sim 2.1N \ll 6N)$$
  其中节点分类任务 $n_{\text{tgt}} = B$，引文链路与知识图谱任务 $n_{\text{tgt}} = 2B$（约 `65%` 的关系矩阵乘输入行为结构性全零行）。

---

### 3.2 细粒度核心指标：`Comb算力` 与 `Aggr带宽`

1. **`Comb算力`（单位：`TFLOPS`，精确稠密 GEMM 浮点吞吐率）**
   $$\text{FLOPs}_{\text{comb}} = L \times \big( 6 \times 2 N D^2 + 6 N D \big), \qquad \text{Comb算力 (TFLOPS)} = \frac{\text{FLOPs}_{\text{comb}}}{t_{\text{comb}} \times 10^{12}}$$
   其中 $N$ 为当前 Batch 实测平均总顶点数（多子图拼接未跨图去重，按层同步执行以复用权重），$t_{\text{comb}}$ 为 6 层 `Combination` 实测 GPU 秒数。

2. **`Aggr带宽`（单位：`GB/s`，算子级逻辑等效带宽）**
   - **`RGCN`**：$\text{Bytes}_{\text{aggr, RGCN}} = L \times \big( (2 E D + 15 N D) \cdot s + 8 E \big)$（含 5 次 `zeros` 清零、稀疏 `index_add_` 原子累加及 5 次入度归一化读写）
   - **`RGAT`**：$\text{Bytes}_{\text{aggr, RGAT}} = L \times \big( (2 E D + 10 N D) \cdot s + 8 E \big)$（`aggr="sum"`，无入度除法）
   - **等效带宽**：$\text{Aggr带宽 (GB/s)} = \text{Bytes}_{\text{aggr}} / (t_{\text{aggr}} \times 10^{9})$。
   - **L2 Cache 效应说明**：该指标反映 GPU SM 与存储层次间的**逻辑总读写速率**。在拥有大容量 L2 Cache 的 GPU（如 H100 50MB L2）上，中等 Batch 的中间聚合矩阵可部分命中高带宽 L2 Cache，未全部穿透至片外 HBM DRAM。

---

### 3.3 `Transformer`（6 层 Sentence-BERT / DistilBERT）计算与 Roofline 公式

单层包含 `Q/K/V/Out` 4 个 `[T_pad, D] x [D, D]` 线性投影（$8 T_{\text{pad}} D^2$）、12 头自注意力 `QK^T` 与 `PV` 批量矩阵乘（$4 B_{\text{tf}} S^2 D$）及缩放掩码 Softmax（$7 H_{\text{tf}} B_{\text{tf}} S^2$）、两层 FFN `D -> 4D -> GELU -> D`（$16 T_{\text{pad}} D^2$）以及 2 次残差 `LayerNorm`（外加首尾词嵌入 `LayerNorm`、掩码均值池化与 L2 归一化）：

1. **稠密执行计算量 $\text{FLOPs}_{\text{TF, dense}}$（含 `[PAD]` 填充位，GPU 实际执行量）**
   $$\text{FLOPs}_{\text{TF, dense}} = L_{\text{tf}} \Big( \underbrace{24 T_{\text{pad}} D^2}_{\text{Q,K,V,O + FFN 线性层}} + \underbrace{4 B_{\text{tf}} S^2 D + 7 H_{\text{tf}} B_{\text{tf}} S^2}_{\text{MHA 注意力矩阵乘与 Softmax}} + \underbrace{49 T_{\text{pad}} D}_{\text{Bias / GELU / 2×LN / 残差}} \Big) + \underbrace{9 T_{\text{pad}} D + 3 B_{\text{tf}} D}_{\text{Emb LN + MeanPool + L2Norm}}$$

2. **有效计算量 $\text{FLOPs}_{\text{TF, eff}}$（剔除 `[PAD]` 冗余填充位，仅计真实 Token）**
   将 $T_{\text{pad}} \to T_{\text{eff}} = \sum_i \ell_i$、$B_{\text{tf}} S^2 \to Q_{\text{eff}} = \sum_i \ell_i^2$ 代入：
   $$\text{FLOPs}_{\text{TF, eff}} = L_{\text{tf}} \Big( 24 T_{\text{eff}} D^2 + 4 Q_{\text{eff}} D + 7 H_{\text{tf}} Q_{\text{eff}} + 49 T_{\text{eff}} D \Big) + 9 T_{\text{eff}} D + 3 B_{\text{tf}} D$$

3. **逻辑访存字节数 $\text{Bytes}_{\text{TF}}$**
   单层权重参数量为 $4D^2 + 2 D D_{\text{ff}} = 12 D^2$（`FP32` 下 6 层共 $72 D^2 s \approx 169.87\text{ MB}$，超出 L2 Cache 容量，每批次需从 HBM 读取），连同各层激活与注意力矩阵读写：
   $$\text{Bytes}_{\text{TF}} = \Big[ L_{\text{tf}} \big( \underbrace{12 D^2}_{\text{层权重}} + \underbrace{26 T_{\text{pad}} D}_{\text{线性层与 LN 激活读写}} + \underbrace{4 H_{\text{tf}} B_{\text{tf}} S^2}_{\text{注意力矩阵读写}} \big) + \underbrace{3 T_{\text{pad}} D + B_{\text{tf}} D}_{\text{Emb 与池化输出}} \Big] \cdot s + 16 T_{\text{pad}}$$

4. **算术强度与实测算力**
   $$\text{AI}_{\text{TF, eff}} = \frac{\text{FLOPs}_{\text{TF, eff}}}{\text{Bytes}_{\text{TF}}}, \qquad \text{AI}_{\text{TF, dense}} = \frac{\text{FLOPs}_{\text{TF, dense}}}{\text{Bytes}_{\text{TF}}}, \qquad \text{实测算力}_{\text{TF}}\text{ (TFLOPS)} = \frac{\text{FLOPs}_{\text{TF, dense}}}{t_{\text{TF}} \times 10^{12}}$$
   在 `B_tf = 64` 下，$T_{\text{pad}} \gtrsim 10^4$ 将 170MB 权重读取充分摊薄，$\text{AI}_{\text{TF}}$ 达 `130 ~ 240 FLOP/B`，处于典型的**计算受限区（Compute-Bound）**。

---

### 3.4 `RGCN` 整网计算与 Roofline 公式

整网由 `Input_Proj`（点边共享 `llm_proj`）、$L=6$ 层 `RGCNEdgeConv`（无矩阵乘的 `Message` + 度均值归一化 `Aggregation` + 6 次 GEMM 的 `Combination`）、层间 `BatchNorm1d + ReLU`（默认 `jk_mode="last"`；若启用 `jk_mode="none"` 跨层注意力则额外增加 $4LND\text{ FLOPs}$ 与 $3LNDs\text{ Bytes}$）及候选类别节点 `MLP_Readout`（`D -> 2D -> D -> 1`）组成：

1. **稠密执行总计算量 $\text{FLOPs}_{\text{RGCN, dense}}$（保留 `r=0..4` 全零行，GPU 实际执行量）**
   $$\text{FLOPs}_{\text{RGCN, dense}} = \underbrace{2(N+E)D^2}_{\text{Input\_Proj}} + L\Big(\underbrace{2ED}_{\text{Msg}} + \underbrace{ED + 5ND}_{\text{Aggr}} + \underbrace{12ND^2 + 6ND}_{\text{Comb (6N 行)}} + \underbrace{5ND}_{\text{BN+ReLU}}\Big) + \underbrace{2M_{\text{cls}}(4D^2 + D)}_{\text{MLP\_Readout}}$$

2. **有效总计算量 $\text{FLOPs}_{\text{RGCN, eff}}$（剔除 `Combination` 中结构性全零行）**
   将每层 `Combination` 的 $6N$ 行替换为真实非零有效行 $N_{\text{active}} = 2N + B + n_{\text{tgt}}$：
   $$\text{FLOPs}_{\text{RGCN, eff}} = 2(N+E)D^2 + L\Big(2 N_{\text{active}} D^2 + 3ED + 16ND\Big) + 2M_{\text{cls}}(4D^2 + D)$$

3. **整网逻辑访存总字节数 $\text{Bytes}_{\text{RGCN}}$**
   $$\text{Bytes}_{\text{RGCN}} = \underbrace{\big(2D^2 + 2(N+E)D\big)s}_{\text{Input\_Proj}} + L\Big(\underbrace{3EDs + 8E}_{\text{Msg}} + \underbrace{(2ED + 15ND)s + 8E}_{\text{Aggr}} + \underbrace{(6D^2 + 18ND)s}_{\text{Comb}} + \underbrace{4NDs}_{\text{BN}}\Big) + \underbrace{\big(4D^2 + D + 8M_{\text{cls}}D\big)s}_{\text{MLP\_Readout}}$$
   合并同类项即：
   $$\text{Bytes}_{\text{RGCN}} = \big(2D^2 + 2(N+E)D\big)s + L\Big(\big(6D^2 + 5ED + 37ND\big)s + 16E\Big) + \big(4D^2 + D + 8M_{\text{cls}}D\big)s$$

4. **有效算术强度、稠密算术强度与实测算力**
   $$\text{AI}_{\text{RGCN, eff}} = \frac{\text{FLOPs}_{\text{RGCN, eff}}}{\text{Bytes}_{\text{RGCN}}}, \qquad \text{AI}_{\text{RGCN, dense}} = \frac{\text{FLOPs}_{\text{RGCN, dense}}}{\text{Bytes}_{\text{RGCN}}}, \qquad \text{实测算力}_{\text{RGCN}}\text{ (TFLOPS)} = \frac{\text{FLOPs}_{\text{RGCN, dense}}}{t_{\text{GNN}} \times 10^{12}}$$
   *(注：因硬件在稠密 GEMM 中实际执行了全零行乘加，衡量硬件实测算力时分子取 $\text{FLOPs}_{\text{RGCN, dense}}$；在小粒度子图 `B=4` 下，$\text{AI}_{\text{RGCN, eff}} \approx 6.9 \sim 14.3\text{ FLOP/B}$，受 85MB 权重复用率低与不规则访存拖累，处于**访存/延迟受限区**。)*

---

### 3.5 `RGAT` 整网计算与 Roofline 公式

与 `RGCN` 相比，`RGAT`（8 头，$d=96$）在单层内有两个结构差异：① **`Message` 阶段新增边线性变换 GEMM `lin_edge(xe)`**（`[E, D] x [D, D]`，产生 $2ED^2$ 计算量与 $D^2 s$ 权重读取）以及多头 `LeakyReLU` 注意力内积与按终点分组的边级稀疏 Softmax（$8ED\text{ FLOPs}$，多读一次 `dst` 索引 $8E$ 及注意力中间张量）；② **`Aggregation` 阶段采用直接求和 `aggr="sum"`**，省去入度归一化（计算量降为 $ED$，访存减少 $5NDs$）；`Combination` 与外围模块则与 `RGCN` 完全一致：

1. **稠密执行总计算量 $\text{FLOPs}_{\text{RGAT, dense}}$**
   $$\text{FLOPs}_{\text{RGAT, dense}} = \underbrace{2(N+E)D^2}_{\text{Input\_Proj}} + L\Big(\underbrace{2ED^2 + 8ED}_{\text{Msg (含 lin\_edge GEMM)}} + \underbrace{ED}_{\text{Aggr}} + \underbrace{12ND^2 + 6ND}_{\text{Comb (6N 行)}} + \underbrace{5ND}_{\text{BN+ReLU}}\Big) + \underbrace{2M_{\text{cls}}(4D^2 + D)}_{\text{MLP\_Readout}}$$

2. **有效总计算量 $\text{FLOPs}_{\text{RGAT, eff}}$（剔除 `Combination` 中结构性全零行）**
   $$\text{FLOPs}_{\text{RGAT, eff}} = 2(N+E)D^2 + L\Big(2ED^2 + 2 N_{\text{active}} D^2 + 9ED + 11ND\Big) + 2M_{\text{cls}}(4D^2 + D)$$
   *(注：OFA 子图中 $E$ 条边的初始特征实际仅取自特征库中的 $U_{\text{edge}}$ 条唯一关系文本——引文网 $U_{\text{edge}}=2$、`WN18RR` $U_{\text{edge}}=25$；若进一步将重复边上的线性映射视为冗余，可将上式中的 $2ED^2$ 替换为 $2 U_{\text{edge}} D^2$。)*

3. **整网逻辑访存总字节数 $\text{Bytes}_{\text{RGAT}}$**
   $$\text{Bytes}_{\text{RGAT}} = \underbrace{\big(2D^2 + 2(N+E)D\big)s}_{\text{Input\_Proj}} + L\Big(\underbrace{(D^2 + 9ED)s + 16E}_{\text{Msg}} + \underbrace{(2ED + 10ND)s + 8E}_{\text{Aggr}} + \underbrace{(6D^2 + 18ND)s}_{\text{Comb}} + \underbrace{4NDs}_{\text{BN}}\Big) + \underbrace{\big(4D^2 + D + 8M_{\text{cls}}D\big)s}_{\text{MLP\_Readout}}$$
   合并同类项即：
   $$\text{Bytes}_{\text{RGAT}} = \big(2D^2 + 2(N+E)D\big)s + L\Big(\big(7D^2 + 11ED + 32ND\big)s + 24E\Big) + \big(4D^2 + D + 8M_{\text{cls}}D\big)s$$

4. **有效算术强度、稠密算术强度与实测算力**
   $$\text{AI}_{\text{RGAT, eff}} = \frac{\text{FLOPs}_{\text{RGAT, eff}}}{\text{Bytes}_{\text{RGAT}}}, \qquad \text{AI}_{\text{RGAT, dense}} = \frac{\text{FLOPs}_{\text{RGAT, dense}}}{\text{Bytes}_{\text{RGAT}}}, \qquad \text{实测算力}_{\text{RGAT}}\text{ (TFLOPS)} = \frac{\text{FLOPs}_{\text{RGAT, dense}}}{t_{\text{GNN}} \times 10^{12}}$$
   虽然 `lin_edge` 的边级稠密 GEMM（$2ED^2$）抬高了 `RGAT` 的理论算术强度，但其每层 5 个关系上的分组边级 Softmax（`scatter_reduce` + `index_add`）引入大量细碎不规则归约 Kernel，使其实际硬件吞吐率仍显著受限于访存与启动延迟。

---

## 四、已开展实验回顾与数据流确认

本项目围绕 **H100 (`GPU0: NVIDIA H100 PCIe`)** 与 **`n15` (`GPU3: Tesla V100-SXM2-32GB`)** 共开展了三组递进式实验，各实验的硬件数据流转与统计口径严格区分如下：

### 实验 1：即时在线三段式推理评测（`run_profile.py` 默认开启 Transformer）
- **数据流与存储设备**：
  1. **CPU 侧**仅负责在稀疏邻接矩阵上围绕待测 Item 采出 2-hop 邻居，并将轻量级整型拓扑索引（KB 级）经 PCIe 传至 GPU HBM 显存；
  2. **GPU 侧（Transformer 阶段）**：读取 HBM 显存中的顶点 Token 序列，即时在线执行 6 层 Sentence-BERT 编码，**编码产出的初始顶点特征向量 `[N, 768]` 直接驻留在 GPU HBM 显存中（无 CPU 回传）**；
  3. **GPU 侧（GNN 阶段）**：GNN 模型权重在初始化阶段已预加载于 GPU HBM 中；推理开始后，**GPU 计算核心（SM）直接从 HBM 读取刚生成的初始顶点向量与各层 GNN 权重矩阵**，原位完成子图（SG）GNN 推理。
- **核心发现**：由于无跨子图缓存（`Encode Table`）且子图内 `padding="longest"` 导致句长膨胀，单 Item 即时重编全部子图顶点时，前端 Transformer 耗时占 GPU 总时间的 `85% ~ 99%`。

### 实验 2：跨批次（`Batch = 16, 32, 64, 128`）GNN 细粒度瓶颈剖析（`run_batch_sweep.py`）
- **对应归档文件**：`result/{rgcn,rgat}/{h100,v100}/result.txt`（及同名 `.json`）。
- **数据流与口径说明**：
  - 为剥离前端漫长的编码耗时、纯粹测量后端 GNN 的微观瓶颈，该脚本**关闭了前端 Transformer 计算**，但**预分配在 GPU HBM 显存池中的随机归一化初始顶点向量在存储位置与数据形态上，与实验 1 中“即时 Transformer 编码后留在 HBM 上的初始顶点向量”完全物理等价**，随后同样由 GPU 从 HBM 加载 GNN 权重与顶点特征执行推理（默认 `keep_bool_mask=False`，按原始测试集顺序切片打包 Batch，子图间不跨图去重、按层同步执行复用关系权重，保留 `r=0..4` 全零行矩阵乘）。
- **核心发现**：
  - 单子图（`Batch=1`）受限于固定 CUDA Kernel 启动延迟与 85MB 权重低复用读取；
  - 当拼接后的总顶点数 $N_{\text{total}} = B \times \bar{N}_{\text{sub}} \gtrsim 2,500$（如 `arxiv` 在 `Batch>=16`，`Cora/PubMed` 在 `Batch>=64`）时开销被充分掩盖，`Combination` 跃迁为计算受限（且因 `r=1..4` 含大量全零行而占 `RGCN` 卷积层 ~70%），而 `Message` 与 `Aggregation` 始终锁死在随机访存（Gather / Scatter-Add）带宽瓶颈。

### 实验 3：离线一次性全图编码 + 全图样本 GNN 推理占比反演（`eval_heat_fig3_modes.py`）
- **对应归档文件**：`result/heat_fig3_2hop_h100.txt`、`result/heat_fig3_2hop_h100.json`。
- **统计口径**：复现 HEAT 原论文 `Fig. 3(a)/(b)` 的两阶段离线拼接统计方法——
  1. **第一阶段（Transformer 时间）**：以 `FP32 (batch_size=64)` **提前一次性编码全图所有 $V$ 个唯一顶点**，后续子图推理直接复用特征、不再重复编码；
  2. **第二阶段（GNN 时间）**：六大任务统一采用 `2-hop`、引文链路按去重无向边数（`Cora=5,278`、`PubMed=44,324`、`WN18RR=93,003`）、开启原版 PyG 行为 `keep_bool_mask=True`，以小粒度子图组 `GNN Batch=4`（`WN18RR` 额外测 `Batch=64`）测试全图样本的 `RGCN` 与 `RGAT` 累计总耗时。
- **核心发现**：在此两阶段拼接口径下，H100 上 `RGCN` 的 Transformer 占比呈现 `CN 52.8% / CL 35.0% / PN 52.5% / PL 32.3% / AR 45.3% / WN(B64) 24.8%`（且 `B=4` 下 GNN 算力落在 `1.1~3.5 TF/s`），在比例趋势与 Roofline 位置上均与 HEAT 原论文 `Fig. 3` 完全吻合。

---

## 五、各实验对应执行脚本与复现命令

### 1. 远程环境配置
- **H100 服务器 (`GPU0`)**：代码目录 `/data1/xxr_data/GNN/GNN-Task_Relation/PROFILE`，Python 路径 `/data1/xxr_data/new_conda/ofa/bin/python`
- **`n15` V100 服务器 (`GPU3`)**：代码目录 `/home/xianrongx/workspace/OFA_Profile`，Python 路径 `/mnt/2T/all_user/xxr/ENV/oneforall/bin/python`（自动读取同目录 `compact_topo_cache/*.npz`）

### 2. 实验复现命令速查

```bash
# [实验 1] 即时在线三段式推理 (Item -> Prompt子图 -> Transformer在线编码驻留HBM -> GNN推理)
CUDA_VISIBLE_DEVICES=0 python run_profile.py \
    --data_root /data1/xxr_data/GNN/GNN-Task_Relation \
    --task all --backbone both --batch_size 1 --num_items 100 --warmup 20

# [实验 1 变体] 关闭 Transformer 单独查看单次 Batch 下的 GNN 细粒度拆解与 Roofline 诊断
CUDA_VISIBLE_DEVICES=0 python run_profile.py \
    --data_root /data1/xxr_data/GNN/GNN-Task_Relation \
    --task all --backbone both --disable_transformer --batch_size 64 --num_items 40 --warmup 10

# [实验 2] 批量遍历 Batch = 16, 32, 64, 128 并自动归档至 result/{rgcn,rgat}/{h100,v100}/result.txt
# (在 n15 上将 CUDA_VISIBLE_DEVICES 改为 3，--gpu_tag 改为 v100)
CUDA_VISIBLE_DEVICES=0 python run_batch_sweep.py \
    --data_root /data1/xxr_data/GNN/GNN-Task_Relation \
    --batch_sizes 16 32 64 128 --num_items 30 --warmup 10 --gpu_tag h100

# [实验 3] 离线全图顶点一次性编码 (FP32 B=64) + 全图样本 2-hop GNN (B=4 及 WN18RR B=64, keep_bool_mask=True) 占比评测
# 输出归档至 result/heat_fig3_2hop_h100.txt 与 .json
CUDA_VISIBLE_DEVICES=0 python eval_heat_fig3_modes.py

# [工具脚本] 若需从原始 cache_data 重新导出 4.2MB 便携式真实图拓扑与句长包 (.npz)
python export_compact_topo.py \
    --data_root /data1/xxr_data/GNN/GNN-Task_Relation \
    --out_dir ./compact_topo_cache
```
