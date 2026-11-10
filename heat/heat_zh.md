# HEAT：面向 Transformer 赋能图神经网络的 NPU-NDP 异构架构

- **Ruiyang Chen** — 上海交通大学，中国上海 — chenruiyang@sjtu.edu.cn
- **Zhuoran Song\*** — 上海交通大学，中国上海 — songzhuoran@sjtu.edu.cn
- **Yicheng Zheng** — 上海交通大学，中国上海 — bhunterb@sjtu.edu.cn
- **Zeyu Zhu** — 中国科学院自动化研究所，中国北京 — zhuzeyu2021@ia.ac.cn
- **Gang Li** — 中国科学院自动化研究所，中国北京 — gang.li@ia.ac.cn
- **Naifeng Jing** — 上海交通大学，中国上海 — sjtuj@sjtu.edu.cn
- **Xiaoyao Liang** — 上海交通大学，中国上海 — liang-xy@cs.sjtu.edu.cn
- **Haibing Guan** — 上海交通大学，中国上海 — hbguan@sjtu.edu.cn

\* Zhuoran Song 为通信作者。

---

## 摘要

Transformer 赋能的图神经网络（TF-GNN）在人工智能研究中正受到广泛关注，因为它们既利用了前端 Transformer 处理文本数据的能力，又发挥了后端 GNN 分析图结构的能力。通常，TF-GNN 遵循顺序执行模式，即前端 Transformer 先对顶点特征进行编码，随后进行子图采样并由后端 GNN 进行后续处理。然而，由于 Transformer 庞大的计算量以及 GNN 不规则的访存模式，要实现 TF-GNN 的高效推理仍然是一项挑战。尽管已有 FACT 和 MEGA 等架构分别用于加速 Transformer 和 GNN，但它们忽略了 Transformer 与 GNN 耦合所带来的新机遇。

为实现高效的 TF-GNN，我们提出了 HEAT，一种由神经处理单元（NPU）和基于 DIMM 的近数据处理（NDP）组成的异构架构。这种异构架构能够同时利用 NPU 的高计算能力和 NDP 的高内部带宽。为了充分释放 NPU-NDP 架构的潜力，HEAT 做出了以下三点贡献：第一，HEAT 利用图拓扑来识别顶点的重要性，并在 Transformer 中相应地以不同精度对其特征进行编码。第二，HEAT 为 GNN 中子图的执行粒度和执行顺序提供了更大的灵活性，使它们的 DRAM 访问能够分散到不同的 bank 上，并增强子图之间的局部性。第三，HEAT 通过允许 Transformer 仅选择性地编码当前子图所需的顶点特征，解耦了前端 Transformer 与后端 GNN 之间固有的依赖关系，从而实现 NPU 与 NDP 的并发执行，充分挖掘异构架构的并行性。在广泛数据集上的综合评估表明，HEAT 在执行时间和能效方面均优于高性能 A100 GPU、最先进（SOTA）的 Transformer 加速器 FACT 以及 GNN 加速器 MEGA。

**关键词：** TF-GNN，图，异构架构，NPU，NDP

**ACM 引用格式：**
Ruiyang Chen、Zhuoran Song、Yicheng Zheng、Zeyu Zhu、Gang Li、Naifeng Jing、Xiaoyao Liang 和 Haibing Guan。2025。HEAT：面向 Transformer 赋能图神经网络的 NPU-NDP 异构架构。载于第 58 届 IEEE/ACM 国际微体系结构研讨会（MICRO ’25），2025 年 10 月 18–22 日，韩国首尔。ACM，美国纽约，14 页。https://doi.org/10.1145/3725843.3756117

---

允许免费为个人或课堂用途制作本文全部或部分内容的数字副本或纸质副本，条件是这些副本不得以营利或商业利益为目的制作或分发，且必须在首页保留本声明及完整引文。对于本文中由作者以外的其他方拥有版权的组成部分，必须尊重其版权。允许在注明出处的情况下摘编。如需以其他方式复制、再版、发布到服务器或向邮件列表再分发，必须事先获得明确许可和／或支付费用。许可申请请发送至 permissions@acm.org。

MICRO ’25，韩国首尔

© 2025 版权归所有者／作者所有。出版权授权给 ACM。

ACM ISBN 979-8-4007-1573-0/25/10

https://doi.org/10.1145/3725843.3756117

## 1 引言

近来，Transformer 赋能的图神经网络（TF-GNN[8, 18, 33, 36, 64]）已成为人工智能研究中的热门话题。通过结合 Transformer 处理文本数据的优势与图神经网络（GNN）处理图结构的分析能力，TF-GNN 在社交网络 [10, 28]、推荐系统 [23, 56] 和生物信息学 [32] 等多个领域都展现出了卓越的性能。TF-GNN 主要包含两个阶段：前端由 Transformer 将输入的文本属性图（TAG）中的 token 编码为顶点特征；后端则从 TAG 中采样子图，并将生成的顶点特征输入 GNN 以得到最终分类结果。由于后端 GNN 依赖前端 Transformer 生成的顶点特征，二者之间存在固有的算法依赖关系。

尽管 TF-GNN 在众多应用中相比传统 GNN 展现出显著的性能提升——在知识图谱领域准确率提升了 30.79%[36]——但其代价是延迟和能耗增加超过 1000 倍。这为在实际场景中部署 TF-GNN 带来了巨大挑战。通过对 TF-GNN 在 GPU 上性能的深入分析，我们发现主要瓶颈同时存在于计算受限（compute-bound）的 Transformer 和访存受限（memory-bound）的 GNN 中，二者共同在计算和内存两方面造成了挑战。

为解决传统 GNN 中访存受限的挑战，已有若干 GNN 加速器被提出 [5, 6, 11, 12, 22, 30, 34, 35, 44, 55, 57, 58, 60, 65]，其中大多数通过优化顶点特征的数据格式来降低访存开销。例如，SGCN [57] 提出了一种新颖的顶点特征存储格式，降低了存储成本并优化了片外流量。MEGA [65] 对非重要顶点特征采用低精度量化，从而缓解 DRAM 带宽压力。然而，由于这些加速器是专为传统 GNN 设计的，它们无法加速计算密集的 Transformer。此外，传统 GNN 中的顶点特征在 DRAM 中是连续存储的，而 TF-GNN 中的顶点特征由于子图的随机采样而在 DRAM 中呈不规则分布。因此，这些加速器既无法解决子图内的 bank 冲突，也无法捕捉子图之间的局部性。与这些方法不同，我们的方法考虑了图拓扑对 Transformer 的影响，并探索了 GNN 的执行模式，揭示了由 Transformer 与 GNN 结构耦合所产生的新机遇。

本文提出了 HEAT，一种用于高效 TF-GNN 推理的新型异构架构（HEterogeneous Architecture）。通过将 Transformer 部署在神经处理单元（NPU）上、将 GNN 部署在基于 DIMM 的近数据处理（NDP）加速器上，HEAT 有效利用了 NPU 的高计算能力和 NDP 的高内部带宽，从而提升整体性能。为使我们的方案高效且实用，HEAT 针对以下三个问题给出了解答：

**1. 如何降低前端 Transformer 的高计算复杂度？** 观察到度数更高的顶点被访问得更加频繁，例如社交网络中常被提及的名人，因此对它们的精确编码对最终分类结果至关重要。基于这一洞察，我们在前端 Transformer 上实现了一种拓扑感知编码算法，利用捕获到的顶点重要性来降低对不太重要顶点进行编码时所用 Transformer 的精度。此外，我们在 NPU 中集成了支持可变精度的处理单元（PE），以支持任意位宽的 Transformer 运算，确保理论收益能够转化为实际的性能提升。

**2. 如何提升后端 GNN 的内存效率？** 通过深入研究后端 GNN，我们发现子图内部的不规则性可以通过调整执行粒度和执行顺序而变得更加规整，从而避免 bank 冲突并增强局部性。首先，通过捆绑多个子图来增大执行粒度，为合并具有互补 bank 访问模式的子图提供了机会，从而减少 bank 冲突。此外，重排执行顺序为提升局部性提供了机会，因为相邻子图通常包含频繁访问的热顶点。为充分利用热顶点带来的局部性，我们还为 NDP 配备了一个热缓冲区（Hot Buffer），将这些热顶点驻留在片上，从而最小化内存开销。

**3. 如何利用 NPU 与 NDP 的并行性？** 通过研究 TF-GNN 的数据流，我们发现后端 GNN 与前端 Transformer 之间的依赖关系可以通过强制 Transformer 选择性地编码当前子图所需的顶点特征而被打破。解耦 TF-GNN 的数据流显著提升了异构架构中的硬件利用率，因为它允许 NDP 在前端 Transformer 完成处理之前就开始后端 GNN 的计算。

为了更好地理解 HEAT 的优势，我们在表 1 中将其与先前的 Transformer 和 GNN 加速器进行了比较。与仅考虑 Transformer 内部冗余计算的现有 Transformer 加速器相比，HEAT 联合考虑了 Transformer 与 GNN 之间的相互影响，因而根据 GNN 顶点的重要性在前端 Transformer 上采用不同精度。与仅通过压缩顶点特征来降低 DRAM 带宽消耗的先前 GNN 加速器不同，HEAT 通过捆绑和重排子图，考虑了子图内不规则顶点分布的影响，从而提升后端 GNN 的内存效率。在多个数据集上的综合评估表明，与高性能 A100 GPU、Transformer 加速器 FACT [40]、GNN 加速器 MEGA [65] 以及结合了 FACT 与 MEGA 优势的异构架构相比，HEAT 分别实现了 20.65×、11.1×、10.37× 和 2.36× 的加速，以及 36.8×、16.72×、18.40× 和 2.56× 的能效提升。HEAT 的性能提升证明了它是实际部署 TF-GNN 推理场景的一个有前景的选择。

**表 1：HEAT 与其他最先进加速器的对比。**

| 方案 | 优化 Transformer | 优化 GNN | 同时优化二者 | GNN 中的内存效率 ↑ |
| --- | :---: | :---: | :---: | :---: |
| SpAtten [53] | ✓ | ✗ | ✗ | 低 |
| FACT [40] | ✓ | ✗ | ✗ | 低 |
| SGCN [57] | ✗ | ✓ | ✗ | 中 |
| MEGA [65] | ✗ | ✓ | ✗ | 中 |
| HEAT | ✓ | ✓ | ✓ | 高 |

---

## 2 背景与相关工作

### 2.1 预备知识

**Transformer。** 一个 Transformer [51] 通常由多个 Transformer 层组成，每层包含三个关键计算阶段：QKV 投影、注意力（attention）和前馈网络（FFN）。给定输入文本 Token（$T$），QKV 投影通过通用矩阵乘法（GEMM）将其投影为查询（$Q$）、键（$K$）和值（$V$）：$Q = T\cdot W_Q$，$K = T\cdot W_K$，$V = T\cdot W_V$。接下来，注意力机制按如下方式计算注意力分数（$S$）：$S = \operatorname{softmax}(Q\cdot K^T)\cdot V$。最后，FFN 通过简单的线性层生成输出（$O$）：$O = W_2(W_1\cdot S + b_1) + b_2$。由于 Transformer 层中大量的 GEMM 运算，Transformer 通常被认为是计算受限的。

**图神经网络。** 一个图神经网络（GNN）[26, 45, 52] 通常由多个 GNN 层组成，每层包含两个主要阶段：聚合（aggregation）与组合（combination）。给定输入特征矩阵（$X$），聚合阶段通过邻接矩阵（$A$）聚合相邻顶点特征，可表示为稀疏矩阵乘法（SpMM）：$A\cdot X$。随后，组合阶段通过多层感知机（MLP）将聚合后的特征矩阵映射为新特征矩阵，可表示为特征矩阵与权重矩阵（$W$）的 GEMM：$X\cdot W$。最后，结果经过激活函数（$\sigma$）以生成下一层的特征矩阵（$X'$）：$X' = \sigma(A\cdot X\cdot W)$。由于 GNN 涉及大量访存，它们通常被认为是访存受限的。

**Transformer 赋能的 GNN。** 大多数 Transformer 赋能的 GNN（TF-GNN）[8, 18, 33, 36, 64] 遵循图 1 所示的框架。给定一个文本属性图（TAG），其中每个顶点都具有文本属性，前端 Transformer 首先将每个顶点的文本编码为顶点特征，生成特征图。该步骤通过 Transformer 增强了顶点特征的表示能力。随后，对于特征图中的每个顶点，以该顶点为起点采样一个 $K$ 跳子图。该步骤使顶点能够利用其 $K$ 跳邻居顶点的信息。最后，每个采样得到的子图被送入后端 GNN，由 GNN 聚合图数据以生成最终结果。与传统 GNN 相比，TF-GNN 的准确率可提升高达 30.79%，但代价是更高的延迟和能耗 [36]。

![图 1](asset/heat0.png)

**图 1：常见 TF-GNN 框架概览。**

### 2.2 Transformer 与 GNN 的硬件加速

**Transformer 加速器。** 目前已有系列加速器工作 [7, 9, 16, 17, 19, 29, 37, 40, 41, 49, 53, 54, 61] 专注于优化 Transformer，包括 ELSA [17]、Sanger [37]、SpAtten [53] 和 FACT [40]。它们通常跳过注意力分数 $S$ 中较小值的计算以降低计算开销。例如，FACT 引入了 Eager Prediction 算法，在 Transformer 层中提前识别重要的注意力分数并跳过 $S$ 中不太重要值的计算。尽管这些工作有效地优化了 Transformer，但它们主要针对以计算为中心的算子（如注意力和 FFN）设计，并不适用于涉及大量访存的 GNN。此外，这些工作并未考虑 TF-GNN 的特定特性，例如顶点度数对推理准确率的不同影响。相比之下，我们的方法利用拓扑感知编码算法为每个顶点确定前端 Transformer 的精度，从而在准确率与性能之间取得更好的权衡。

**GNN 加速器。** 近年来，涌现出一系列 GNN 加速器 [5, 6, 11, 12, 22, 30, 34, 35, 44, 55, 57, 58, 60, 65]，包括 I-GCN [12]、SGCN [57] 和 MEGA [65]。这些加速器旨在通过优化 $X$ 的存储格式来降低访存开销，从而缓解 GNN 中访存受限的挑战。例如，MEGA 观察到顶点特征的重要性在组合阶段会发生变化，它进一步提出对重要特征采用高精度、对不太重要的特征采用低精度，从而降低访存开销。然而，这些加速器是为传统 GNN 设计的，无法加速 TF-GNN 中高度计算受限的 Transformer 层。此外，由于 TF-GNN 中子图顶点在内存中的不规则分布，要避免 bank 冲突并提升数据局部性变得十分困难。与它们的方法相比，我们的方法通过在子图层面同时探索 GNN 的执行粒度和执行顺序，成功优化了这两个挑战。

**基于 DRAM 的近数据处理。** 如图 2 所示，DRAM 包含五个层级：channel、DIMM、rank、bank group（BG）和 bank。DRAM channel 通过内存总线连接到主机 CPU，通常一个 channel 的带宽小于所有 bank 可提供的总带宽。DRAM 中单个 bank 的访问延迟较高，当多个内存请求由单个 bank 处理时会产生 bank 冲突。因此，内存请求需要分散到不同的 bank，以利用 bank 间的并行性来隐藏延迟。近来，一系列工作 [24, 25, 27, 39, 50, 59, 63] 被提出，通过近数据处理（NDP）来降低 DRAM 中数据搬移的能耗。通过将加速器放置在 DIMM 的缓冲芯片上，并利用 bank-/BG-/rank 级并行性，基于 DIMM 的 NDP 能够以更低的开销实现更高的内存带宽，使其成为加速访存受限 GNN 的一个合理选择。例如，GraNDe [59] 优化了输入 $X$ 在 DRAM 中的排布以提升 rank 级并行性。然而，由于其独特的模型结构和更不规则的访存模式，它们仍不适用于 TF-GNN 加速。

![图 2](asset/heat1.png)

**图 2：DRAM 层级概览。**

---

## 3 动机

为识别 TF-GNN 推理中的性能瓶颈，我们在 A100 GPU 上进行了分解分析。如图 3(a) 所示，在大多数任务中，前端 Transformer 和后端 GNN 主导了执行时间。因此，主要的优化应同时聚焦于 Transformer 和 GNN。此外，为了更好地理解 Transformer 和 GNN 的计算特性，我们进行了 Roofline 分析。图 3(b) 展示了它们的算术强度（FLOP/byte）与性能（TFLOP/s）之间的关系。我们观察到，在所有数据集中，Transformer 都是计算受限的，而 GNN 是访存受限的。基于剖析结果，一个直接的方法是将前端 Transformer 卸载到 NPU、将后端 GNN 卸载到 NDP。因此，我们提出一种 NPU-NDP 异构架构来处理 TF-GNN 推理。通过对 TF-GNN 的详细分析，我们识别出三个主要挑战并给出三个相应的观察。

![图 3](asset/heat2.png)

**图 3：(a) TF-GNN 在不同数据集上的执行时间分解。(b) TF-GNN 中的 Roofline 模型。**

**挑战 1：Transformer 的计算复杂度极高，给 NPU 带来了巨大开销。** 我们量化了 Transformer 的计算量，发现全精度 Transformer 在 Cora_Node 数据集 [38] 上需要 41.8 GFLOP。为降低 Transformer 的计算量，一个直观的方法是通过量化降低模型精度。然而，如表 2 所示，使用 SOTA 的 ANT [14] 框架将精度降至 5-bit 会导致不可接受的准确率下降。其背后的原因是 ANT 仅考虑 Transformer 中的原始数据分布，而未考虑 TF-GNN 的独特结构。这促使我们探索一种能够在准确率与性能之间取得更好平衡的自适应量化算法。

**表 2：使用 ANT [14] 框架并在 Cora_Node 数据集 [38] 上采用不同量化位宽时，TF-GNN 推理的准确率。**

| | FP32 | 8-bit | 7-bit | 6-bit | 5-bit | 4-bit |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| 准确率 | 70.65% | 70.50% | 69.73% | 66.64% | 50.39% | 37.14% |

**观察 1：图拓扑蕴含了 Transformer 中输入顶点 token 的重要性。因此，可对 Transformer 中不太重要的顶点 token 采用低精度编码。** 我们发现后端 GNN 中有些顶点不太重要，因而可以用低精度 Transformer 进行编码。为验证这一假设，我们将由 Transformer 生成的、对应于度数最高 10% 和度数最低 10% 顶点的特征强制置零。如图 4 所示，将度数最低 10% 的顶点特征置零对准确率几乎没有影响，而将度数最高 10% 的顶点特征置零则会导致显著的准确率下降（超过 5%）。这是因为度数最高的顶点在子图中出现得更频繁，且通常具有更高的重要性。基于上述发现，我们提出了一种拓扑感知编码算法（第 4 节），它根据顶点在拓扑中的度数捕获其重要性，并对不同重要性的顶点施加不同的编码精度，从而降低 Transformer 的计算开销。

![图 4](asset/heat3.png)

**图 4：不同数据集上使用各种掩蔽方法的准确率对比。**

**挑战 2：子图内顶点的分布是不规则的，这给基于 DIMM 的 NDP 带来了内存压力。** 子图内不规则的顶点分布给基于 DIMM 的 NDP 带来了两个主要挑战：第一，子图内顶点访问过程中存在 bank 冲突问题，影响 DRAM bank 访问的效率。第二，不同子图之间存在重复的顶点，多次读取这些顶点会带来额外的内存开销。图 5(a) 可视化了十六个随机选取子图的 DRAM bank 访问频率，颜色越深表示访问越频繁。可以看出，子图的 bank 访问模式集中在少数几个 bank 上，因而遭遇严重的 bank 冲突。如图中示例，对于子图 1（$S_1$），它频繁多次访问 $Bank_5$，但从不访问 $Bank_1$。为了更好地理解冗余访存，我们分析了每个顶点在不同子图中出现的频率。例如，在 Cora_Node 数据集中，每个顶点会被重复访问 31 次，导致显著的内存压力。

![图 5](asset/heat4.png)

**图 5：bank 访问模式热力图：(a) 从 Cora_Node 数据集随机采样的子图，(b) 经过组内调度后的子图组（SG）。**

**观察 2：子图展现出 bank 并行性和重叠顶点，可以通过精心调度加以利用，以优化基于 DIMM 的 NDP 的内存开销。** 首先，我们观察到捆绑子图提供了平衡 bank 访问的灵活性。考虑图 5(a) 中的第一列和第四列（以红色高亮），尽管 $S_4$ 很少访问 $Bank_5$，但通过将它们捆绑在一起，对 $Bank_5$ 的访问将由 $S_1$ 来补足。这一观察使我们能够通过合并多个子图来增大执行粒度，从而将内存访问分散到不同 bank。图 5(b) 可视化了合并互补子图后的 bank 访问模式。与图 5(a) 相比，访问在不同 bank 之间分布得更加均匀，从而改善了 bank 并行性。其次，我们发现从相邻起点采样得到的子图往往比随机采样的子图拥有更多重叠顶点（称为热顶点）。以 Cora_Node 数据集为例，起点相邻的子图之间拥有 45.81% 的热顶点，而对于随机采样的子图，这一比例仅为 1.44%。这一差异启发我们改变子图的执行顺序，并将热顶点驻留在片上以减少冗余的 DRAM 读取。基于这两个观察，我们提出了一种子图调度策略（第 5.3 节），它捆绑在不同 bank 中进行聚合的子图以减少 bank 冲突（第 5.3.1 节的组内调度），同时通过为相邻顶点赋予更高优先级来提升热顶点的比例（第 5.3.2 节的组间调度）。

**挑战 3：GNN 与 Transformer 之间存在算法依赖，且 NPU 与 NDP 之间的并行性较差。** 由于子图中所有顶点特征都由 Transformer 生成，前端 Transformer 与后端 GNN 之间存在显著的数据依赖。由于子图中的顶点 ID 是不规则的，很难保证子图所需的顶点特征已由 Transformer 生成。因此，现有的数据流要求 GNN 计算只有在 Transformer 编码完所有特征之后才能开始。NPU 与基于 DIMM 的 NDP 之间这种串行计算降低了它们的并行性，增加了推理延迟。

**观察 3：单个子图并不需要所有顶点特征，解耦数据流为并行性提供了机会。** 由于一个子图在任意时刻只需要顶点特征的一个子集，一个直接的方法就是解耦原始 TF-GNN 的数据流，允许 Transformer 优先为当前子图生成所需的特征。一旦某个子图的所有顶点特征准备就绪，GNN 计算即可开始。基于上述观察，我们提出了一种解耦数据流（第 5.4 节），增强 NDP 与 NPU 之间的并行性。另一方面，我们观察到子图之间通常存在重叠顶点。为避免对相同顶点的冗余编码，我们引入了一个编码表（Encode Table，第 5.4 节），使 NPU 能够智能地跳过那些已经编码过的特征。

---

## 4 HEAT 算法

我们提出一种拓扑感知编码算法，以降低 TF-GNN 中 Transformer 高昂的计算开销。该算法的创新之处在于利用图的拓扑来指导施加于 Transformer 的量化过程。其基本理念是：高度数顶点——称为关键顶点（key vertices）——往往具有更强的表示重要性，因此应以高精度编码以保持准确率；反之，我们使用低精度 Transformer 编码其余顶点（称为非关键顶点，non-key vertices）以降低计算开销。在本工作中，高精度指 8-bit 至 10-bit 的位宽范围，而低精度对应 2-bit 至 7-bit 的范围。为 TF-GNN 确定最优位宽的详细方法将在第 6.1 节讨论。

我们算法的详细流程如算法 1 所述。为捕获关键顶点，我们需要以图的拓扑（$A$）作为输入。我们首先遍历 $A$ 的每条边并统计每个顶点的度数（第 1–4 行）。然后，我们按度数降序对顶点重新排序（第 5 行），并选择前 $\alpha$ 比例作为关键顶点（第 6–7 行），其余 $1-\alpha$ 比例作为非关键顶点（第 8–10 行）。其中，$\alpha$ 是介于 0 和 1 之间的超参数；$\alpha$ 值越大，准确率越高，但也会增加 Transformer 的计算量。因此，需要谨慎选择 $\alpha$ 以平衡准确率与计算量。我们将在第 6.4.2 节讨论 $\alpha$ 的选择。

在确定哪些顶点为关键顶点、哪些为非关键顶点之后，我们对 Transformer 的输入 token 和权重矩阵进行量化。如图 6 所示，对于关键顶点（以蓝色标记），token 和权重分别量化为 10-bit 和 8-bit。Transformer 中相应的计算阶段（QKV 投影、注意力、FFN）随后使用 10-bit×8-bit 运算执行，以保持推理准确率。对于非关键顶点（以绿色标记），token 和权重分别量化为 2-bit 和 4-bit，所有计算阶段均使用 2-bit×4-bit 运算执行以降低计算成本。我们的方法无需存储多套不同精度的权重矩阵。例如，一个 4-bit 权重矩阵可以通过缩放和裁剪从其 8-bit 权重矩阵推导而来，避免了冗余的存储开销。量化公式为：

$$Q_{4bit} = \operatorname{clip}\left(\left\lfloor \frac{X_{8bit}}{S} \right\rfloor, 0, 15\right) \tag{1}$$

其中 $Q_{4bit}$ 表示量化后的 4-bit 值，$X_{8bit}$ 是待量化的 8-bit 值，$S$ 是缩放因子，$\operatorname{clip}(X,min,max)$ 将 $X$ 裁剪到范围 $(min,max)$ 内。

![图 6](asset/heat5.png)

**图 6：拓扑感知编码示例。**

**算法 1：拓扑感知编码（Topology-aware Encoding）**

```text
输入   : 图的拓扑 A，关键顶点百分比 α
输出   : 关键顶点 K，非关键顶点 N
变量   : 每个顶点的累积度数 D
1  初始化 D;
2  for 图 A 中的每条边 (u, v) do
3      D_u ← D_u + 1;
4      D_v ← D_v + 1;
5  VertexIndices, VertexDegrees ← Sorted(D);
6  for i ← 0 to α · |D| do
7      K_i ← VertexIndices_i;
8  for i ← 0 to (1 − α) · |D| do
9      j ← i + α · |D|;
10     N_i ← VertexIndices_j;
```

---

## 5 HEAT 架构

### 5.1 概览

为加速 TF-GNN，我们协同设计了一款名为 HEAT 的硬件加速器。最初，主机处理器在主机内存中准备 TAG 以及 Transformer 和 GNN 的权重矩阵。HEAT 随后取回这些数据进行计算，并将最终结果返回主机内存。整体数据流将在第 5.4 节进一步讨论。

图 7 展示了 HEAT 的整体架构。该架构采用异构设计，由两个主要模块组成：NPU 和 NDP。NPU 与 NDP 通过内存总线与主机处理器通信。NPU 包含一个 PE 阵列、特殊功能单元（SFU）、片上缓冲区和控制器。PE 阵列负责 Transformer 涉及的 GEMM 运算，包括 QKV 投影、注意力和 FFN。为利用第 4 节所讨论的拓扑感知编码带来的理论计算收益，PE 阵列被设计为支持灵活位宽的 GEMM（第 5.2.1 节）。为处理 Transformer 中的非线性操作（如 softmax、层归一化和量化），我们设计了 SFU 来实现这些功能。NPU 中的片上缓冲区存储 Transformer 的 token 和权重，而控制器则管理 NPU、主机和 DRAM 之间的通信。

NDP 模块位于 DIMM 的缓冲芯片上，并由所有 rank 共享。我们的决策基于以下考虑：尽管将 NDP 放置在每个 bank 或 rank 内可以提供更高带宽，但会带来显著的 bank 间/rank 间通信开销 [13, 21]。NDP 模块包含若干片上缓冲区、SIMD 核和控制器。其片上缓冲区包含：存储顶点特征的 Feature Buffer（特征缓冲区）、保存邻接矩阵的 Adjacency Buffer（邻接缓冲区）、包含权重矩阵的 Weight Buffer（权重缓冲区）、存储聚合结果的 Aggregation Buffer（聚合缓冲区），以及驻留热顶点以减少冗余访存的 Hot Buffer（热缓冲区，第 5.3.2 节）。SIMD 核通过集成多个乘累加（MAC）单元，负责执行 GNN 的聚合与组合。控制器管理 NDP 模块对 DIMM 的读写操作，并协调其他子模块协同完成完整的 GNN 计算。

![图 7](asset/heat6.png)

**图 7：HEAT 采用 NPU-NDP 异构架构。绿色模块为 HEAT 新增。**

### 5.2 详细硬件设计

**5.2.1 NPU 设计。** 为支持第 4 节所讨论的拓扑感知编码算法，我们在 NPU 中引入了支持可变精度的 PE，使其能够进行任意位宽的 GEMM 运算。与 MEGA 和 FACT 中固定精度的 PE（它们固定权重 $W$ 的位宽，仅允许激活 $X$ 具有可变位宽）不同，每个可变精度 PE 能够为 $W$ 和 $X$ 同时支持灵活的位宽配置，满足在广泛精度范围内高效执行的需求。我们的关键洞察是：$m$-bit $W$ 与 $n$-bit $X$ 的 GEMM 等价于对 $m \times n$ 个 1-bit×1-bit 位图（bitmap）执行 GEMM。据此，我们设计了图 8 所示的 PE，它由四个主要部分组成：控制器、位分发器（Bit Dispatcher）、输出驻留的脉动阵列（SA）以及 $32 \times 32$ 个移位累加单元（SU）。每个 SA 由 $32 \times 32$ 个 Cell 组成，每个 Cell 包含一个 AND 门、一个寄存器和一个累加器。每个 Cell 对一个 1-bit 激活和一个 1-bit 权重执行按位 AND 运算，并将结果与寄存器中存储的部分和进行累加。此外，每个 Cell 连接到一个 SU，SU 配备一个移位器、一个寄存器和一个累加器。SU 负责根据控制信号将其所连 Cell 的结果移位 $K$ 位，并与 SU 寄存器中的值累加。具体而言，位分发器将 $X$ 和 $W$ 的每个位图按顺序路由到 SA 以执行 GEMM。以图 8 为例，给定 $2 \times 2$ 的 $W$ 和 $X$，在周期 $t_1$，$X$ 的第一个位图和 $W$ 的第一个位图被送入 SA。由于流水线填充和排空过程，SA 总共需要 3 个周期完成 GEMM，之后控制器触发 SU 同时对 Cell 执行移位与累加。上述过程重复四次以处理四种位图组合。请注意，SA 与 SU 以流水线方式组织以隐藏延迟。尽管位级处理增加了单个 PE 的延迟，但我们可以在相同的面积预算下部署更多 PE 以提升整体吞吐量。

![图 8](asset/heat7.png)

**图 8：所提出 PE 的硬件细节。**

**5.2.2 NDP 设计。** 利用采样得到的子图远小于整图这一特性，我们提出在 GNN 计算开始之前将每个子图的顶点特征容纳在片上。鉴于 TF-GNN 随机采样顶点，我们在 NDP 中引入一个特征缓冲区，以支持对非顺序存储顶点特征的高效索引。如图 7 所示，特征缓冲区中的每个条目包含两个字段：顶点 ID 及其对应的特征向量。当 NDP 开始 GNN 计算时，它首先根据存储在邻接缓冲区中的邻接信息从 DRAM 取回所需的顶点 ID。SIMD 核随后将传入的顶点 ID 与特征缓冲区中存储的 ID 进行比较。一旦匹配，相应的顶点特征便从缓冲区行中取出并用于聚合。之后，SIMD 核从权重缓冲区访问相应的权重矩阵并执行特征组合操作。结果被写回特征缓冲区，作为下一 GNN 层的更新顶点特征。此过程迭代重复，直至 GNN 计算完成。对于跨越多个 rank 的大图，我们通过以下示例说明 NDP 的机制。假设 $SG_1$ 需要聚合 $v_1$ 和 $v_2$ 的特征，而它们位于不同的 rank，NDP 同时向两个 rank 发出读请求。一旦 $v_1$ 或 $v_2$ 中任意一个返回，NDP 便将其存入特征缓冲区并触发 SIMD 核开始累积顶点特征。

### 5.3 子图调度策略

为优化 NDP 中的访存效率，我们提出一种子图调度策略，在离线预处理阶段减少 bank 冲突并提升子图间的数据局部性。该策略分两个阶段运行。第一阶段称为 组内调度，我们将多个子图打包为子图组（SG），以将其访问分散到不同 bank，从而缓解 bank 冲突。第二阶段称为 组间调度，我们改变 SG 的执行顺序，以最大化连续 SG 之间重叠顶点的数量，从而提升时间局部性并减少冗余访存。

**5.3.1 组内调度。** 为确定哪些子图应被分组到一个 SG 中，一个直接的方法是分析所有子图的访存模式，然后将倾向于访问不同 bank 的子图捆绑在一起。这确保每个 SG 都展现出良好平衡的 bank 访问模式，从而最小化组内 bank 冲突。然而，实现这一想法并不简单，因为通过遍历所有子图组合来寻找最优解是一个 NP-hard 问题。为解决这一问题，我们提出一种基于 bank 访问模式的贪心调度方法。其基本思想是合并具有互补访问特性的子图：如果某个子图对特定 bank 的访问稀疏，则将其与另一个频繁访问该 bank 的子图配对。总体而言，该算法包含两个阶段：第一阶段计算 bank 访问模式，第二阶段使用贪心算法获得 SG。

在第一阶段，考虑到子图的顶点特征在 DRAM 中是连续存储的，我们可以通过计算地址偏移来获得顶点特征的分布。具体而言，给定顶点 ID（$V_{ID}$）、特征维度（$Dim$）、特征位宽（$Bit$）、DRAM 行大小（$Row_{size}$）以及 DRAM bank 数量（$Bank_{num}$），我们可以通过下式计算 bank 交织下每个顶点特征对应的 bank ID（$Bank_{ID}$）：

$$
Bank_{ID} = \left\lfloor \frac{V_{ID} \times Dim \times Bit}{Row_{size}} \right\rfloor \bmod Bank_{num} \tag{2}
$$

此外，给定每个 bank 的行数（$Row_{num}$），我们可以类似地计算行交织下每个顶点特征的 $Bank_{ID}$：

$$
Bank_{ID} = \left\lfloor \frac{V_{ID} \times Dim \times Bit}{Row_{size} \times Row_{num}} \right\rfloor \tag{3}
$$

在第二阶段，我们的算法为每个子图识别访问最频繁的 bank（$Bank_{MAX}$）和访问最不频繁的 bank（$Bank_{MIN}$）。如果一个子图的 $Bank_{MAX}$ 与另一个子图的 $Bank_{MIN}$ 相匹配，则它们合并后的 bank 访问模式将更加平衡。我们将每个子图 $Bank_{MAX}$ 和 $Bank_{MIN}$ 的 $Bank_{ID}$ 依次记录在一个子图列表（Subgraph List）中，如图 9(a) 所示。对于 $S_1$，它三次访问 $Bank_3$ 且从不访问 $Bank_1$。因此，在子图列表的第一行，我们将 $Bank_{MAX}$ 记为 $Bank_3$，将 $Bank_{MIN}$ 记为 $Bank_1$。为实现贪心调度方法，我们使用两个指针 $ptr_1$ 和 $ptr_2$，分别指向当前子图和子图列表中等待合并的候选子图。如图 9(b) 所示，算法开始时，$ptr_1$ 和 $ptr_2$ 被初始化为指向子图列表中的第一个和第二个条目。对于 $ptr_1$ 指向的子图，我们将其 $Bank_{MIN}$ 与 $ptr_2$ 指向子图的 $Bank_{MAX}$ 进行比较。如果它们的 $Bank_{ID}$ 匹配，则将它们捆绑为一个 SG；否则，将 $ptr_2$ 移到下一个子图并重复比较。在图中，在时刻 $t+2$，$S_1$ 的 $Bank_{MIN}$ 与 $S_4$ 的 $Bank_{MAX}$ 匹配，因此 $S_1$ 和 $S_4$ 被捆绑为 $SG_1$。随后，在时刻 $t+3$，$ptr_1$ 指向 $S_2$，$ptr_2$ 指向 $S_3$，再次发现 $S_2$ 与 $S_3$ 成功匹配。因此，$S_2$ 和 $S_3$ 被捆绑为 $SG_2$。

此外，为防止某个子图重复出现在多个 SG 中，我们在子图列表中引入一个有效位（$Vis$）来跟踪该子图是否已被分配到另一个 SG。$ptr_1$ 和 $ptr_2$ 持续指向 $Vis$ 为 0（False）的行，直到所有子图都被分配到 SG。

![图 9](asset/heat8.png)

**图 9：示例：(a) 如何在子图列表中记录 $S_1$，(b) 组内调度如何使用子图列表将子图捆绑为 SG。**

**5.3.2 组间调度与热缓冲区设计。** 在通过 组内调度获得 SG 后，下一步是确定这些 SG 的执行顺序，主要目标是最大化 SG 之间的热顶点数量。我们观察到，当下一个子图的起点与当前子图的起点相邻时，通常会发生更高程度的重叠。基于这一观察，我们遍历当前 SG 内的邻居，并选择与当前 SG 重叠顶点数最多的下一个执行 SG。

如图 10 所示，我们首先维护一个邻居列表（Neighbor List），记录当前 SG $SG_1$ 的邻居。对于该列表中的每个顶点，我们确定其对应的 SG，并统计其他 SG 与 $SG_1$ 之间重叠顶点的数量。在所示示例中，$SG_2$ 被选为下一个执行目标，因为它与 $SG_1$ 的重叠顶点数最多。此外，为避免选择已访问过的 SG，我们还使用一个访问列表（Visit List） 来跟踪某个 SG 是否已被访问。该过程迭代进行，直到所有 SG 都被分配了访问顺序。

![图 10](asset/heat9.png)

**图 10：组间调度如何选择下一个候选 SG 的示例。**

与随机的 SG 执行顺序相比，通过 组间调度重排后的 SG 包含更高比例的热顶点。为避免冗余 DRAM 访问并提高数据复用，我们将这些热顶点的特征驻留在片上内存中。为此，我们协同设计了一个称为热缓冲区的硬件组件，它临时存储 SG 之间共享的热顶点特征。为确定哪些顶点应被存储在热缓冲区中，我们在离线 SG 生成过程中记录 SG 之间的重叠顶点，并将这些顶点的 ID 标记为热 ID。如图 7 所示，热缓冲区中的每个条目存储一个热顶点 ID 及其对应特征。在 GNN 计算期间，NDP 控制器会检查取回顶点的 ID 是否与热缓冲区中任一条目匹配。如果匹配（即命中），则直接从热缓冲区取回顶点特征。否则，NDP 从 DRAM 取回顶点特征并将其存入特征缓冲区以供后续使用。

### 5.4 解耦数据流

如第 2.1 节所讨论，TF-GNN 的朴素数据流遵循顺序执行模式。具体而言，顶点特征首先由 NPU 上的 Transformer 编码。一旦所有顶点特征编码完成，由第 5.3 节所述子图调度策略生成的 SG 和热 ID 便被传输到 NDP 以启动 GNN 计算。然而，当 NPU 编码顶点特征时，NDP 会遭遇严重的硬件利用率低下。因此，我们提出一种解耦数据流，打破 Transformer 与 GNN 之间固有的依赖关系。它强制 Transformer 直接生成 SG 所需的顶点特征，使得 GNN 计算可以在所需顶点特征就绪后立即开始。这一方法实现了 NPU 与 NDP 之间的流水线并行。图 11(b)-(c) 展示了朴素数据流与解耦数据流的对比。在朴素数据流中，NDP 中 $SG_1$ 的 GNN 计算必须等到 NPU 生成 $v_1$ 到 $v_6$ 的所有顶点后才能开始，导致 6 个周期的空闲时间。相比之下，解耦数据流允许 NPU 先对 $SG_1$ 的顶点 $v_1$、$v_3$ 和 $v_6$ 开始计算。当 $SG_1$ 中这些顶点的计算完成后，NDP 可以无延迟地开始 $SG_1$ 的 GNN 计算，将空闲时间减少了 3 个周期。

为避免在不同 SG 之间重复编码相同的顶点特征，NPU 维护一个编码表（Encode Table），记录某个顶点是否已被编码。当一个新顶点从主机发送到 NPU 时，NPU 的控制器首先访问编码表。如果编码表中的条目已为 True，则 NPU 跳过对该顶点的编码。否则，NPU 触发 PE 进行 Transformer 编码并更新相关条目。

![图 11](asset/heat10.png)

**图 11：(a) 包含两个 SG 的 TF-GNN 推理任务。(b) 朴素数据流。(c) 所提出的解耦数据流。**

---

## 6 评估

### 6.1 实验方法

**模型与数据集。** 我们遵循最先进的 TF-GNN 框架 [8, 18, 33, 36, 64]，采用 SentenceBert [42] 作为前端 Transformer 模型，采用 RGCN [46] 和 RGAT [4] 作为后端 GNN 模型，并进行 2 跳子图采样。对于每个模型，我们使用开源代码[^1]中推荐的参数设置。在评估中，我们使用六个数据集，包括三个节点预测数据集（Cora_Node (CN)、PubMed_Node (PN)、Arxiv (AR)）和三个链接预测数据集（Cora_Link (CL)、PubMed_Link (PL)、WN18RR (WN)）。这些数据集的详情如表 3 所示。

[^1]: https://github.com/LechengKong/OneForAll

**表 3：本工作所用数据集的统计信息。**

| 数据集 | 任务 | 顶点数 | 边数 | 类别数 |
| --- | :---: | ---: | ---: | ---: |
| Cora_Node (CN) [38] | 顶点 | 2708 | 10556 | 7 |
| Cora_Link (CL) [38] | 链接 | 2708 | 10556 | 7 |
| PubMed_Node (PN) [47] | 顶点 | 19717 | 44338 | 3 |
| PubMed_Link (PL) [47] | 链接 | 19717 | 44338 | 3 |
| ARxiv (AR) [20] | 顶点 | 169343 | 1166243 | 40 |
| WN18RR (WN) [3] | 链接 | 40943 | 93003 | 11 |

**实验设置。** 为对 HEAT 的行为进行建模，我们用 C++ 构建了一个周期精确模拟器。为支持 HEAT 的异构架构，我们基于 ONNXim [15] 的脉动阵列设计开发了一个 NPU 模块，并基于 DRAMsim3 [31] 中的 DDR4_8Gb_x4_3200 模块实现了一个靠近 rank 的 NDP 模块。我们使用 Synopsys Design Compiler，在 28nm 工艺节点、500MHz 频率下实现并综合每个模块的数字逻辑电路，以获得面积和功耗。片上缓冲区使用 CACTI 7.0 [2] 在 32nm 工艺节点下进行评估，并使用 DeepScaleTool [43] 将结果缩放至 28nm。在 GPU 对比方面，我们以配备 80GB 显存的 A100 GPU 作为基线。为将 HEAT 与先前的加速器进行比较，我们选择最先进的 Transformer 加速器 FACT [40] 和 GNN 加速器 MEGA [65] 作为基线。由于它们分别专为 Transformer 和 GNN 设计，我们指定 FACT 处理 Transformer，MEGA 处理 GNN。更具体地，我们采用三种配置：

- (i) FACT 处理 Transformer，GPU 处理 GNN（FACT）。
- (ii) GPU 处理 Transformer，MEGA 处理 GNN（MEGA）。
- (iii) FACT 处理 Transformer，MEGA 处理 GNN（FACT+MEGA）。

为进行公平比较，我们对 FACT 和 MEGA 使用相同的 DDR4_8Gb_x4_3200 模块，并在与 HEAT 相同的面积预算下缩放它们的计算单元和缓冲区。

**算法细节。** 在第 4 节中，我们未解释 HEAT 算法中高/低精度位宽的确定方法。这里我们将详细说明如何确定这些位宽。遵循 [40, 48, 62]，我们在训练过程中采用逐次减半（successive halving，SH）方法，基于训练损失为 Transformer 确定最优位宽。注意，训练损失受训练准确率和 Transformer 精度的共同影响，并且因数据集而异。具体而言，我们首先对所有可能的位宽组合开始训练。在每个训练轮次中，丢弃训练损失最高的一半组合，该过程迭代进行，直到只剩一个组合。随后，HEAT 算法将这个剩余位宽组合作为 Transformer 的精度。

**表 4：HEAT 的配置与分项统计。**

| 模块 | 组件 | 面积 ($\mathrm{mm}^{2}$) | 功耗 ($\mathrm{mW}$) | 配置 |
| --- | --- | ---: | ---: | :---: |
| NPU | PE 阵列 | 0.88 | 200.70 | 32 × PE |
| NPU | 特殊功能单元（SFU） | 0.28 | 11.98 | - |
| NPU | NPU 缓冲区 | 1.28 | 114.25 | 512KB |
| NPU | **NPU 合计** | **2.44(65.95%)** | **326.93(70.57%)** | - |
| NDP | SIMD 核 | 0.13 | 38.69 | 32 × 16 路 |
| NDP | 邻接缓冲区 | 0.09 | 3.34 | 12KB |
| NDP | 权重缓冲区 | 0.15 | 11.44 | 48KB |
| NDP | 特征缓冲区 | 0.36 | 31.60 | 128KB |
| NDP | 聚合缓冲区 | 0.29 | 29.16 | 128KB |
| NDP | 热缓冲区 | 0.24 | 22.08 | 96KB |
| NDP | **NDP 合计** | **1.26(34.05%)** | **136.31(29.43%)** | - |
| HEAT | **HEAT 合计 (28nm)** | **3.70** | **463.24** | - |

*DRAM 时序参数：tRP = 22，tRCD = 22，tRAS = 52，tCCD_S = 4，tCCD_L = 8，tREFI = 12480，tRFC = 560。*

### 6.2 算法结果

**6.2.1 准确率。** 我们首先评估 HEAT 算法对 TF-GNN 准确率的影响。为更好地理解 HEAT 的优势，我们选择最先进的 ANT 框架进行比较。使用 ANT 进行量化时，我们选取三个精度级别：8-bit、6-bit 和 4-bit，分别称为 ANT 8-bit、ANT 6-bit 和 ANT 4-bit。注意，HEAT 和 ANT 都仅对前端 Transformer 进行量化，而后端 GNN 保持 8-bit 精度。图 12 展示了 HEAT 与 ANT 的准确率对比。大量实验表明，与 ANT 8-bit 相比，HEAT 几乎没有准确率损失；与 ANT 6-bit 相比，HEAT 的准确率略高；与 ANT 4-bit 相比，HEAT 的准确率显著更高。同时，我们还在图 13 中比较了它们在 Transformer 上的归一化计算量。对照两幅图中的 ANT 6-bit，HEAT 不仅准确率更高，而且归一化计算量也比 ANT 6-bit 更小。这是因为 ANT 仅考虑 Transformer 的原始数据分布，而 HEAT 算法利用拓扑捕获顶点特征的重要性，从而在准确率与性能之间取得更好的权衡。

我们还观察到，ANT 4-bit 在不同数据集上的性能存在显著差异，这一现象由模型架构和任务复杂度共同导致。对于参数规模更大的模型（如 RGAT）或相对简单的任务（如 PL），4-bit 量化下的准确率下降明显更小，因为模型固有的鲁棒性有助于缓解低精度量化引入的误差。

![图 12](asset/heat11.png)

**图 12：在使用 RGCN 和 RGAT 的不同数据集上，HEAT 与 ANT 框架的准确率对比。**

![图 13](asset/heat12.png)

**图 13：前端 Transformer 计算量的对比，结果以 ANT 8-bit 归一化。尽管 ANT 4-bit 的准确率显著下降，但为了便于理解，我们仍将其纳入比较。**

**6.2.2 算法开销。** 为更好地理解 HEAT 中各算法的开销，表 5 列出了各算法在不同数据集上所需的时间。可以看出，拓扑感知编码和组内/组间调度所需的时间随数据集规模增大而增加，但与 TF-GNN 的训练时间相比仍可忽略不计。

**表 5：HEAT 离线算法所需时间与 TF-GNN 训练时间的对比。**

| 时间 (s) | CN | CL | PN | PL | AR | WM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 拓扑感知编码 | 0.04 | 0.04 | 0.18 | 0.18 | 0.98 | 0.23 |
| 组内调度 | 0.16 | 0.32 | 1.14 | 3.94 | 14.92 | 7.53 |
| 组间调度 | 0.11 | 0.28 | 1.02 | 4.39 | 16.45 | 7.26 |
| TF-GNN 训练 | 112.57 | 646.90 | 109.74 | 2205.87 | 12028.22 | 1693.15 |

> 译者注：原文表 5 的最后一列表头为“WM”，而文中其他位置使用的数据集简称为“WN”。此处保留原表写法。

### 6.3 硬件结果

**6.3.1 加速比。** 如图 14 所示，与 GPU、FACT、MEGA 和 FACT+MEGA 相比，HEAT 分别实现了 20.65×、11.1×、10.37× 和 2.36× 的平均加速。相比 GPU 的加速非常显著，因为 HEAT 采用专用架构，使用支持可变精度的 PE 降低前端 Transformer 的计算开销，并采用基于 DIMM 的 NDP 设计提升后端 GNN 的内存效率。与 FACT 相比，HEAT 的性能提升来自两个主要原因。第一，FACT 是为前端 Transformer 设计的，因此无法加速访存受限的后端 GNN。例如，在 RGCN 下的访存密集型数据集 WN18RR 上，HEAT 相比 FACT 实现了高达 21.81× 的加速。第二，HEAT 在后端 GNN 中利用图拓扑来捕获不太重要的顶点，并用低精度 Transformer 编码它们的特征，从而进一步优化前端 Transformer 的成本。对于 MEGA，HEAT 同样因两个因素而优于它。第一个因素与 FACT 类似：MEGA 是为加速后端 GNN 设计的，因此无法缓解前端 Transformer 中庞大的计算开销。第二个因素是 HEAT 进一步挖掘了后端 Transformer 中子图带来的新机遇。通过捆绑和重排子图，HEAT 显著减少了 DRAM 中的 bank 冲突，并提升了子图间的局部性，从而最小化冗余访存。最后，HEAT 仍然优于 FACT+MEGA 架构。这是因为 HEAT 利用解耦数据流提升了 NPU 和 NDP 两者的硬件利用率，而 FACT+MEGA 受 TF-GNN 中固有算法依赖关系的约束，导致 MEGA 的硬件在 FACT 计算期间处于空闲状态。总之，FACT 和 MEGA 都无法在 TF-GNN 这一新场景中充分发挥其能力。相比之下，HEAT 利用前端 Transformer 与后端 GNN 耦合所带来的新机遇，实现了显著的性能提升，并展示了其在实际 TF-GNN 部署中的潜在价值。

> 译者注：本段原文写作“后端 Transformer”，而论文所述架构的后端为 GNN。此处忠实保留原文表述。

![图 14](asset/heat13.png)

**图 14：在使用 RGCN 和 RGAT 的不同数据集上，HEAT 与 GPU、FACT、MEGA 和 FACT+MEGA 的加速比对比，结果以 GPU 归一化。**

**6.3.2 能效。** 图 15 展示了 HEAT 与各基线的能效。HEAT 的平均能效分别为 GPU、FACT、MEGA 和 FACT+MEGA 的 36.8×、16.72×、18.40× 和 2.56×。为更好地理解节能的来源，我们在图 16 中给出了能耗分项分析。HEAT 的能耗收益来自计算能耗和内存能耗的双重降低。计算能耗的节省源于前端 Transformer 计算量的减少（见图 13），并且我们采用支持可变精度的 PE 将理论收益转化为实际收益。此外，通过组间调度并在热缓冲区中驻留热顶点，我们显著减少了冗余 DRAM 访问，进一步降低了能耗。需要指出的是，与 FACT+MEGA 相比，HEAT 仍实现了显著的能效收益，因为 HEAT 使用近数据处理，降低了从 bank 访问数据所产生的能耗。

![图 15](asset/heat14.png)

**图 15：在使用 RGCN 和 RGAT 的不同数据集上，HEAT 与 GPU、FACT、MEGA 和 FACT+MEGA 的能效对比，结果以 GPU 归一化。**

![图 16](asset/heat15.png)

**图 16：在使用 RGCN 的不同数据集上，HEAT (H) 与基础 NPU-NDP 架构 (B) 的归一化能耗对比。**

**6.3.3 面积与功耗。** HEAT 的面积和功耗汇总于表 4。NPU 占据了大部分功耗，因为前端 Transformer 是以计算为中心的任务，需要大量计算资源。此外，NDP 模块的面积为 $1.26\,\mathrm{mm}^{2}$，相当于 DIMM 中缓冲芯片面积的近 1.3% [1]。同时，NDP 模块的功耗为 136.31 mW，与缓冲芯片的功耗相比同样可以忽略。因此，这样的 NDP 模块可以很容易地集成到商用 DRAM 设计中。

### 6.4 详细结果

**6.4.1 消融研究。** 为分析我们的收益来源并证明所提技术的有效性，我们对 Transformer 和 GNN 的执行时间进行了消融研究。图 17 可视化了每种所提方法的贡献：朴素 NPU-NDP 架构（base）、加入拓扑感知编码的 base（v1）、加入子图调度策略的 v1（v2）、加入解耦数据流的 v2（v3）。从 base 到 v1，拓扑感知编码有效降低了前端 Transformer 的开销，带来 1.5× 的加速。然而，在此阶段，后端 GNN 成为主要瓶颈。因此，从 v1 到 v2，我们引入子图调度策略以减少 bank 冲突并提升局部性，显著缓解了后端 GNN 的内存压力，进一步提供了 2.1× 的加速。最后，通过解耦数据流，我们提升了前端 Transformer 与后端 GNN 之间的并行性，带来额外的 1.4× 加速。此外，我们可视化了 FACT+MEGA 的性能，并观察到 v2 在 Transformer 和 GNN 两个组件上均优于它，从而证明了 HEAT 的优越性。

![图 17](asset/heat16.png)

**图 17：每种方法对执行时间节省的贡献。我们还纳入了 FACT+MEGA 的性能以提供更全面的比较。**

**6.4.2 参数权衡。** 在 HEAT 中，我们需要谨慎确定拓扑感知编码中的超参数 $\alpha$，因为它同时影响 TF-GNN 的准确率和计算量的减少程度。为找到最优 $\alpha$，我们以 Pubmed_Node 数据集为例，将 $\alpha$ 从 0 变化到 1，以探索 Transformer 中计算量减少与模型准确率之间的良好平衡。在图 18 中，我们观察到随着 $\alpha$ 增大，由于更多顶点被选为关键顶点，准确率更高。此外，计算量的减少程度随 $\alpha$ 减小而增大，这得益于更多顶点特征由低精度 Transformer 编码。因此，为在保持高准确率的同时最大化计算量减少，我们选择 0.1 作为 $\alpha$，因为它在将准确率损失控制在 1.5% 阈值以内的同时实现了最大的计算量减少。

![图 18](asset/heat17.png)

**图 18：在采用 RGCN 的 PubMed_Node 数据集上，不同 $\alpha$ 下 Transformer 的计算量减少程度（越高越好）以及 TF-GNN 的推理准确率（越高越好）。**

**6.4.3 子图调度策略的影响。** 为更好地理解第 5.3 节提出的访存高效子图调度策略，我们将在下文对组内调度和组间调度进行更详细的讨论。

**组内调度。** 组内调度通过将具有互补 bank 访问模式的子图捆绑到单个子图组中来减少 bank 冲突，从而降低访存延迟。图 19 展示了在采用 RGCN 的不同数据集上应用组内调度后访存延迟的变化。如图所示，组内调度将平均访存延迟降低了 36.79%。这主要归因于它能够有效减少 bank 冲突，进而更好地利用多 bank 并行性来隐藏延迟。

**组间调度。** 组间调度通过为相邻子图组分配更高优先级来调整子图组的执行顺序，从而增加相邻子图组之间的热顶点数量，并减少冗余 DRAM 访问。在图 20 中，我们展示了在采用 RGCN 的不同数据集上应用组间调度后 DRAM 访问量的变化。可以看出，组间调度有效减少了冗余访存，平均减少了 34.13%。

通过结合组内调度和组间调度，我们既降低了访存延迟，又减少了总体访存量，从而获得了显著的性能提升。

![图 19](asset/heat18.png)

**图 19：在采用 RGCN 的不同数据集上，组内调度对访存延迟的影响（越低越好）。**

![图 20](asset/heat19.png)

**图 20：在采用 RGCN 的不同数据集上，组间调度对访存量的影响（越低越好）。**

---

## 7 结论

本文提出了 HEAT，一种为高效 TF-GNN 推理而设计的新型异构架构。通过将 Transformer 部署在 NPU 上、将 GNN 部署在基于 DIMM 的 NDP 上，HEAT 同时利用了 NPU 的高计算吞吐和 NDP 的高内部带宽。HEAT 首先利用图拓扑来衡量顶点重要性，并对 Transformer 应用重要性感知的量化。此外，它引入了一种灵活的子图调度机制，重新组织 GNN 子图的执行粒度和执行顺序，有效减少 bank 冲突并增强数据局部性。最后，HEAT 解耦了前端 Transformer 与后端 GNN 之间固有的依赖关系，使它们能够在 NPU 和 NDP 上并行执行。大量实验表明，HEAT 在不牺牲模型准确率的前提下带来了显著的性能提升。

## 致谢

我们感谢匿名审稿人提供的宝贵反馈。本工作部分受国家自然科学基金资助（资助号：62202288）。

---

## 参考文献

[1] Mohammad Alian, Seung Won Min, Hadi Asgharimoghaddam, Ashutosh Dhar, Dong Kai Wang, Thomas Roewer, Adam McPadden, Oliver O'Halloran, Deming Chen, Jinjun Xiong, Daehoon Kim, Wen-mei Hwu, and Nam Sung Kim. 2018. Application-Transparent Near-Memory Processing Architecture with Memory Channel Network. In *2018 51st Annual IEEE/ACM International Symposium on Microarchitecture (MICRO)*. 802–814. https://doi.org/10.1109/MICRO.2018.00070

[2] Rajeev Balasubramonian, Andrew B. Kahng, Naveen Muralimanohar, Ali Shafiee, and Vaishnav Srinivas. 2017. CACTI 7: New Tools for Interconnect Exploration in Innovative Off-Chip Memories. *ACM Trans. Archit. Code Optim.* 14, 2, Article 14 (June 2017), 25 pages. https://doi.org/10.1145/3085572

[3] Antoine Bordes, Nicolas Usunier, Alberto Garcia-Duran, Jason Weston, and Oksana Yakhnenko. 2013. Translating Embeddings for Modeling Multi-relational Data. In *Advances in Neural Information Processing Systems*, C.J. Burges, L. Bottou, M. Welling, Z. Ghahramani, and K.Q. Weinberger (Eds.), Vol. 26. Curran Associates, Inc. https://proceedings.neurips.cc/paper_files/paper/2013/file/1cecc7a77928ca8133fa24680a88d2f9-Paper.pdf

[4] Dan Busbridge, Dane Sherburn, Pietro Cavallo, and Nils Y Hammerla. 2019. Relational graph attention networks. *arXiv preprint arXiv:1904.05811* (2019).

[5] Cen Chen, Kenli Li, Yangfan Li, and Xiaofeng Zou. 2022. ReGNN: A Redundancy-Eliminated Graph Neural Networks Accelerator. In *2022 IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. 429–443. https://doi.org/10.1109/HPCA53966.2022.00039

[6] Cen Chen, Kenli Li, Xiaofeng Zou, and Yangfan Li. 2021. DyGNN: Algorithm and Architecture Support of Dynamic Pruning for Graph Neural Networks. In *2021 58th ACM/IEEE Design Automation Conference (DAC)*. 1201–1206. https://doi.org/10.1109/DAC18074.2021.9586298

[7] Hongzheng Chen, Jiahao Zhang, Yixiao Du, Shaojie Xiang, Zichao Yue, Niansong Zhang, Yaohui Cai, and Zhiru Zhang. 2024. Understanding the Potential of FPGA-based Spatial Acceleration for Large Language Model Inference. *ACM Trans. Reconfigurable Technol. Syst.* 18, 1, Article 5 (Dec. 2024), 29 pages. https://doi.org/10.1145/3656177

[8] Eli Chien, Wei-Cheng Chang, Cho-Jui Hsieh, Hsiang-Fu Yu, Jiong Zhang, Olgica Milenkovic, and Inderjit S Dhillon. 2021. Node feature extraction by self-supervised multi-scale neighborhood prediction. *arXiv preprint arXiv:2111.00064* (2021).

[9] Hongxiang Fan, Thomas Chau, Stylianos I. Venieris, Royson Lee, Alexandros Kouris, Wayne Luk, Nicholas D. Lane, and Mohamed S. Abdelfattah. 2022. Adaptable Butterfly Accelerator for Attention-based NNs via Hardware and Algorithm Co-design. In *2022 55th IEEE/ACM International Symposium on Microarchitecture (MICRO)*. 599–615. https://doi.org/10.1109/MICRO56248.2022.00050

[10] Wenqi Fan, Yao Ma, Qing Li, Yuan He, Eric Zhao, Jiliang Tang, and Dawei Yin. 2019. Graph Neural Networks for Social Recommendation. In *The World Wide Web Conference (San Francisco, CA, USA) (WWW '19)*. Association for Computing Machinery, New York, NY, USA, 417–426. https://doi.org/10.1145/3308558.3313488

[11] Tong Geng, Ang Li, Runbin Shi, Chunshu Wu, Tianqi Wang, Yanfei Li, Pouya Haghi, Antonino Tumeo, Shuai Che, Steve Reinhardt, and Martin C. Herbordt. 2020. AWB-GCN: A Graph Convolutional Network Accelerator with Runtime Workload Rebalancing. In *2020 53rd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO)*. 922–936. https://doi.org/10.1109/MICRO50266.2020.00079

[12] Tong Geng, Chunshu Wu, Yongan Zhang, Cheng Tan, Chenhao Xie, Haoran You, Martin Herbordt, Yingyan Lin, and Ang Li. 2021. I-GCN: A Graph Convolutional Network Accelerator with Runtime Locality Enhancement through Islandization. In *MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture (Virtual Event, Greece) (MICRO '21)*. Association for Computing Machinery, New York, NY, USA, 1051–1063. https://doi.org/10.1145/3466752.3480113

[13] Christina Giannoula, Peiming Yang, Ivan Fernandez, Jiacheng Yang, Sankeerth Durvasula, Yu Xin Li, Mohammad Sadrosadati, Juan Gomez Luna, Onur Mutlu, and Gennady Pekhimenko. 2025. PyGim: An Efficient Graph Neural Network Library for Real Processing-In-Memory Architectures. arXiv:2402.16731 [cs.AR] https://arxiv.org/abs/2402.16731

[14] Cong Guo, Chen Zhang, Jingwen Leng, Zihan Liu, Fan Yang, Yunxin Liu, Minyi Guo, and Yuhao Zhu. 2022. ANT: Exploiting Adaptive Numerical Data Type for Low-bit Deep Neural Network Quantization. In *2022 55th IEEE/ACM International Symposium on Microarchitecture (MICRO)*. 1414–1433. https://doi.org/10.1109/MICRO56248.2022.00095

[15] Hyungkyu Ham, Wonhyuk Yang, Yunseon Shin, Okkyun Woo, Guseul Heo, Sangyeop Lee, Jongse Park, and Gwangsun Kim. 2024. ONNXim: A Fast, Cycle-Level Multi-Core NPU Simulator. *IEEE Computer Architecture Letters* 23, 2 (2024), 219–222. https://doi.org/10.1109/LCA.2024.3484648

[16] Tae Jun Ham, Sung Jun Jung, Seonghak Kim, Young H. Oh, Yeonhong Park, Yoonho Song, Jung-Hun Park, Sanghee Lee, Kyoung Park, Jae W. Lee, and Deog-Kyoon Jeong. 2020. 𝐴³: Accelerating Attention Mechanisms in Neural Networks with Approximation. In *2020 IEEE International Symposium on High Performance Computer Architecture (HPCA)*. 328–341. https://doi.org/10.1109/HPCA47549.2020.00035

[17] Tae Jun Ham, Yejin Lee, Seong Hoon Seo, Soosung Kim, Hyunji Choi, Sung Jun Jung, and Jae W. Lee. 2021. ELSA: Hardware-Software Co-design for Efficient, Lightweight Self-Attention Mechanism in Neural Networks. In *2021 ACM/IEEE 48th Annual International Symposium on Computer Architecture (ISCA)*. 692–705. https://doi.org/10.1109/ISCA52012.2021.00060

[18] Xiaoxin He, Xavier Bresson, Thomas Laurent, Adam Perold, Yann LeCun, and Bryan Hooi. 2023. Harnessing explanations: Llm-to-lm interpreter for enhanced text-attributed graph representation learning. *arXiv preprint arXiv:2305.19523* (2023).

[19] Seongmin Hong, Seungjae Moon, Junsoo Kim, Sungjae Lee, Minsub Kim, Dongsoo Lee, and Joo-Young Kim. 2022. DFX: A Low-latency Multi-FPGA Appliance for Accelerating Transformer-based Text Generation. In *2022 55th IEEE/ACM International Symposium on Microarchitecture (MICRO)*. 616–630. https://doi.org/10.1109/MICRO56248.2022.00051

[20] Weihua Hu, Matthias Fey, Marinka Zitnik, Yuxiao Dong, Hongyu Ren, Bowen Liu, Michele Catasta, and Jure Leskovec. 2021. Open Graph Benchmark: Datasets for Machine Learning on Graphs. arXiv:2005.00687 [cs.LG] https://arxiv.org/abs/2005.00687

[21] Wenqin Huangfu, Xueqi Li, Shuangchen Li, Xing Hu, Peng Gu, and Yuan Xie. 2019. MEDAL: Scalable DIMM based Near Data Processing Accelerator for DNA Seeding Algorithm. In *Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture (Columbus, OH, USA) (MICRO '52)*. Association for Computing Machinery, New York, NY, USA, 587–599. https://doi.org/10.1145/3352460.3358329

[22] Ranggi Hwang, Minhoo Kang, Jiwon Lee, Dongyun Kam, Youngjoo Lee, and Minsoo Rhu. 2023. GROW: A Row-Stationary Sparse-Dense GEMM Accelerator for Memory-Efficient Graph Convolutional Neural Networks. In *2023 IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. 42–55. https://doi.org/10.1109/HPCA56546.2023.10070983

[23] Bowen Jin, Chen Gao, Xiangnan He, Depeng Jin, and Yong Li. 2020. Multi-behavior Recommendation with Graph Convolutional Networks. In *Proceedings of the 43rd International ACM SIGIR Conference on Research and Development in Information Retrieval (Virtual Event, China) (SIGIR '20)*. Association for Computing Machinery, New York, NY, USA, 659–668. https://doi.org/10.1145/3397271.3401072

[24] Liu Ke, Udit Gupta, Benjamin Youngjae Cho, David Brooks, Vikas Chandra, Utku Diril, Amin Firoozshahian, Kim Hazelwood, Bill Jia, Hsien-Hsin S. Lee, Meng Li, Bert Maher, Dheevatsa Mudigere, Maxim Naumov, Martin Schatz, Mikhail Smelyanskiy, Xiaodong Wang, Brandon Reagen, Carole-Jean Wu, Mark Hempstead, and Xuan Zhang. 2020. RecNMP: Accelerating Personalized Recommendation with Near-Memory Processing. In *2020 ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA)*. 790–803. https://doi.org/10.1109/ISCA45697.2020.00070

[25] Liu Ke, Xuan Zhang, Jinin So, Jong-Geon Lee, Shin-Haeng Kang, Sukhan Lee, Songyi Han, YeonGon Cho, Jin Hyun Kim, Yongsuk Kwon, KyungSoo Kim, Jin Jung, Ilkwon Yun, Sung Joo Park, Hyunsun Park, Joonho Song, Jeonghyeon Cho, Kyomin Sohn, Nam Sung Kim, and Hsien-Hsin S. Lee. 2022. Near-Memory Processing in Action: Accelerating Personalized Recommendation With AxDIMM. *IEEE Micro* 42, 1 (2022), 116–127. https://doi.org/10.1109/MM.2021.3097700

[26] Thomas N Kipf and Max Welling. 2016. Semi-supervised classification with graph convolutional networks. *arXiv preprint arXiv:1609.02907* (2016).

[27] Youngeun Kwon, Yunjae Lee, and Minsoo Rhu. 2019. TensorDIMM: A Practical Near-Memory Processing Architecture for Embeddings and Tensor Operations in Deep Learning. In *Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture (Columbus, OH, USA) (MICRO '52)*. Association for Computing Machinery, New York, NY, USA, 740–753. https://doi.org/10.1145/3352460.3358284

[28] Adam Lerer, Ledell Wu, Jiajun Shen, Timothee Lacroix, Luca Wehrstedt, Abhijit Bose, and Alex Peysakhovich. 2019. Pytorch-BigGraph: A Large Scale Graph Embedding System. In *Proceedings of Machine Learning and Systems*, A. Talwalkar, V. Smith, and M. Zaharia (Eds.), Vol. 1. 120–131. https://proceedings.mlsys.org/paper_files/paper/2019/file/1eb34d662b67a14e3511d0dfd78669be-Paper.pdf

[29] Bingbing Li, Santosh Pandey, Haowen Fang, Yanjun Lyv, Ji Li, Jieyang Chen, Mimi Xie, Lipeng Wan, Hang Liu, and Caiwen Ding. 2020. FTRANS: energy-efficient acceleration of transformers using FPGA. In *Proceedings of the ACM/IEEE International Symposium on Low Power Electronics and Design (Boston, Massachusetts) (ISLPED '20)*. Association for Computing Machinery, New York, NY, USA, 175–180. https://doi.org/10.1145/3370748.3406567

[30] Jiajun Li, Ahmed Louri, Avinash Karanth, and Razvan Bunescu. 2021. GCNAX: A Flexible and Energy-efficient Accelerator for Graph Convolutional Neural Networks. In *2021 IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. 775–788. https://doi.org/10.1109/HPCA51647.2021.00070

[31] Shang Li, Zhiyuan Yang, Dhiraj Reddy, Ankur Srivastava, and Bruce Jacob. 2020. DRAMsim3: A Cycle-Accurate, Thermal-Capable DRAM Simulator. *IEEE Computer Architecture Letters* 19, 2 (2020), 106–109. https://doi.org/10.1109/LCA.2020.2973991

[32] Yuquan Li, Chang-Yu Hsieh, Ruiqiang Lu, Xiaoqing Gong, Xiaorui Wang, Pengyong Li, Shuo Liu, Yanan Tian, Dejun Jiang, Jiaxian Yan, et al. 2022. An adaptive graph learning method for automated molecular interactions and properties predictions. *nature machine intelligence* 4, 7 (2022), 645–651.

[33] Yuhan Li, Peisong Wang, Zhixun Li, Jeffrey Xu Yu, and Jia Li. 2024. ZeroG: Investigating Cross-dataset Zero-shot Transferability in Graphs. In *Proceedings of the 30th ACM SIGKDD Conference on Knowledge Discovery and Data Mining (Barcelona, Spain) (KDD '24)*. Association for Computing Machinery, New York, NY, USA, 1725–1735. https://doi.org/10.1145/3637528.3671982

[34] Shengwen Liang, Ying Wang, Cheng Liu, Lei He, Huawei LI, Dawen Xu, and Xiaowei Li. 2021. EnGN: A High-Throughput and Energy-Efficient Accelerator for Large Graph Neural Networks. *IEEE Trans. Comput.* 70, 9 (2021), 1511–1525. https://doi.org/10.1109/TC.2020.3014632

[35] Yi-Chien Lin, Bingyi Zhang, and Viktor Prasanna. 2022. HP-GNN: Generating High Throughput GNN Training Implementation on CPU-FPGA Heterogeneous Platform. In *Proceedings of the 2022 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays (Virtual Event, USA) (FPGA '22)*. Association for Computing Machinery, New York, NY, USA, 123–133. https://doi.org/10.1145/3490422.3502359

[36] Hao Liu, Jiarui Feng, Lecheng Kong, Ningyue Liang, Dacheng Tao, Yixin Chen, and Muhan Zhang. 2023. One for all: Towards training one graph model for all classification tasks. *arXiv preprint arXiv:2310.00149* (2023).

[37] Liqiang Lu, Yicheng Jin, Hangrui Bi, Zizhang Luo, Peng Li, Tao Wang, and Yun Liang. 2021. Sanger: A Co-Design Framework for Enabling Sparse Attention using Reconfigurable Architecture. In *MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture (Virtual Event, Greece) (MICRO '21)*. Association for Computing Machinery, New York, NY, USA, 977–991. https://doi.org/10.1145/3466752.3480125

[38] Andrew Kachites McCallum, Kamal Nigam, Jason Rennie, and Kristie Seymore. 2000. Automating the construction of internet portals with machine learning. *Information Retrieval* 3 (2000), 127–163.

[39] Jaehyun Park, Byeongho Kim, Sungmin Yun, Eojin Lee, Minsoo Rhu, and Jung Ho Ahn. 2021. TRiM: Enhancing Processor-Memory Interfaces with Scalable Tensor Reduction in Memory. In *MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture (Virtual Event, Greece) (MICRO '21)*. Association for Computing Machinery, New York, NY, USA, 268–281. https://doi.org/10.1145/3466752.3480080

[40] Yubin Qin, Yang Wang, Dazheng Deng, Zhiren Zhao, Xiaolong Yang, Leibo Liu, Shaojun Wei, Yang Hu, and Shouyi Yin. 2023. FACT: FFN-Attention Co-optimized Transformer Architecture with Eager Correlation Prediction. In *Proceedings of the 50th Annual International Symposium on Computer Architecture (Orlando, FL, USA) (ISCA '23)*. Association for Computing Machinery, New York, NY, USA, Article 22, 14 pages. https://doi.org/10.1145/3579371.3589057

[41] Zheng Qu, Liu Liu, Fengbin Tu, Zhaodong Chen, Yufei Ding, and Yuan Xie. 2022. DOTA: detect and omit weak attentions for scalable transformer acceleration. In *Proceedings of the 27th ACM International Conference on Architectural Support for Programming Languages and Operating Systems (Lausanne, Switzerland) (ASPLOS '22)*. Association for Computing Machinery, New York, NY, USA, 14–26. https://doi.org/10.1145/3503222.3507738

[42] Nils Reimers and Iryna Gurevych. 2019. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. In *Proceedings of the 2019 Conference on Empirical Methods in Natural Language Processing and the 9th International Joint Conference on Natural Language Processing (EMNLP-IJCNLP)*, Kentaro Inui, Jing Jiang, Vincent Ng, and Xiaojun Wan (Eds.). Association for Computational Linguistics, Hong Kong, China, 3982–3992. https://doi.org/10.18653/v1/D19-1410

[43] Satyabrata Sarangi and Bevan Baas. 2021. DeepScaleTool: A Tool for the Accurate Estimation of Technology Scaling in the Deep-Submicron Era. In *2021 IEEE International Symposium on Circuits and Systems (ISCAS)*. 1–5. https://doi.org/10.1109/ISCAS51556.2021.9401196

[44] Rishov Sarkar, Stefan Abi-Karam, Yuqi He, Lakshmi Sathidevi, and Cong Hao. 2023. FlowGNN: A Dataflow Architecture for Real-Time Workload-Agnostic Graph Neural Network Inference. In *2023 IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. 1099–1112. https://doi.org/10.1109/HPCA56546.2023.10071015

[45] Franco Scarselli, Marco Gori, Ah Chung Tsoi, Markus Hagenbuchner, and Gabriele Monfardini. 2009. The Graph Neural Network Model. *IEEE Transactions on Neural Networks* 20, 1 (2009), 61–80. https://doi.org/10.1109/TNN.2008.2005605

[46] Michael Schlichtkrull, Thomas N. Kipf, Peter Bloem, Rianne van den Berg, Ivan Titov, and Max Welling. 2018. Modeling Relational Data with Graph Convolutional Networks. In *The Semantic Web*, Aldo Gangemi, Roberto Navigli, Maria-Esther Vidal, Pascal Hitzler, Raphaël Troncy, Laura Hollink, Anna Tordai, and Mehwish Alam (Eds.). Springer International Publishing, Cham, 593–607.

[47] Prithviraj Sen, Galileo Namata, Mustafa Bilgic, Lise Getoor, Brian Galligher, and Tina Eliassi-Rad. 2008. Collective Classification in Network Data. *AI Magazine* 29, 3 (Sep. 2008), 93. https://doi.org/10.1609/aimag.v29i3.2157

[48] Daniel S. Soper. 2023. Hyperparameter Optimization Using Successive Halving with Greedy Cross Validation. *Algorithms* 16, 1 (2023). https://doi.org/10.3390/a16010017

[49] Thierry Tambe, Coleman Hooper, Lillian Pentecost, Tianyu Jia, En-Yu Yang, Marco Donato, Victor Sanh, Paul Whatmough, Alexander M. Rush, David Brooks, and Gu-Yeon Wei. 2021. EdgeBERT: Sentence-Level Energy Optimizations for Latency-Aware Multi-Task NLP Inference. In *MICRO-54: 54th Annual IEEE/ACM International Symposium on Microarchitecture (Virtual Event, Greece) (MICRO '21)*. Association for Computing Machinery, New York, NY, USA, 830–844. https://doi.org/10.1145/3466752.3480095

[50] Teng Tian, Xiaotian Wang, Letian Zhao, Wei Wu, Xuecang Zhang, Fangmin Lu, Tianqi Wang, and Xi Jin. 2022. G-NMP: Accelerating Graph Neural Networks with DIMM-based Near-Memory Processing. *Journal of Systems Architecture* 129 (2022), 102602. https://doi.org/10.1016/j.sysarc.2022.102602

[51] Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N Gomez, Ł ukasz Kaiser, and Illia Polosukhin. 2017. Attention is All you Need. In *Advances in Neural Information Processing Systems*, I. Guyon, U. Von Luxburg, S. Bengio, H. Wallach, R. Fergus, S. Vishwanathan, and R. Garnett (Eds.), Vol. 30. Curran Associates, Inc. https://proceedings.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf

[52] Petar Velickovic, Guillem Cucurull, Arantxa Casanova, Adriana Romero, Pietro Lio, Yoshua Bengio, et al. 2017. Graph attention networks. *stat* 1050, 20 (2017), 10–48550.

[53] Hanrui Wang, Zhekai Zhang, and Song Han. 2021. SpAtten: Efficient Sparse Attention Architecture with Cascade Token and Head Pruning. In *2021 IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. 97–110. https://doi.org/10.1109/HPCA51647.2021.00018

[54] Yang Wang, Yubin Qin, Dazheng Deng, Jingchuan Wei, Yang Zhou, Yuanqi Fan, Tianbao Chen, Hao Sun, Leibo Liu, Shaojun Wei, and Shouyi Yin. 2023. An Energy-Efficient Transformer Processor Exploiting Dynamic Weak Relevances in Global Attention. *IEEE Journal of Solid-State Circuits* 58, 1 (2023), 227–242. https://doi.org/10.1109/JSSC.2022.3213521

[55] Mingyu Yan, Lei Deng, Xing Hu, Ling Liang, Yujing Feng, Xiaochun Ye, Zhimin Zhang, Dongrui Fan, and Yuan Xie. 2020. HyGCN: A GCN Accelerator with Hybrid Architecture. In *2020 IEEE International Symposium on High Performance Computer Architecture (HPCA)*. 15–29. https://doi.org/10.1109/HPCA47549.2020.00012

[56] Zuoxi Yang and Shoubin Dong. 2020. HAGERec: Hierarchical Attention Graph Convolutional Network Incorporating Knowledge Graph for Explainable Recommendation. *Knowledge-Based Systems* 204 (2020), 106194. https://doi.org/10.1016/j.knosys.2020.106194

[57] Mingi Yoo, Jaeyong Song, Jounghoo Lee, Namhyung Kim, Youngsok Kim, and Jinho Lee. 2023. SGCN: Exploiting Compressed-Sparse Features in Deep Graph Convolutional Network Accelerators. In *2023 IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. 1–14. https://doi.org/10.1109/HPCA56546.2023.10071102

[58] Haoran You, Tong Geng, Yongan Zhang, Ang Li, and Yingyan Lin. 2022. GCoD: Graph Convolutional Network Acceleration via Dedicated Algorithm and Accelerator Co-Design. In *2022 IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. 460–474. https://doi.org/10.1109/HPCA53966.2022.00041

[59] Sungmin Yun, Hwayong Nam, Jaehyun Park, Byeongho Kim, Jung Ho Ahn, and Eojin Lee. 2024. GraNDe: Efficient Near-Data Processing Architecture for Graph Neural Networks. *IEEE Trans. Comput.* 73, 10 (2024), 2391–2404. https://doi.org/10.1109/TC.2023.3283677

[60] Hanqing Zeng and Viktor Prasanna. 2020. GraphACT: Accelerating GCN Training on CPU-FPGA Heterogeneous Platforms. In *Proceedings of the 2020 ACM/SIGDA International Symposium on Field-Programmable Gate Arrays (Seaside, CA, USA) (FPGA '20)*. Association for Computing Machinery, New York, NY, USA, 255–265. https://doi.org/10.1145/3373087.3375312

[61] Shulin Zeng, Jun Liu, Guohao Dai, Xinhao Yang, Tianyu Fu, Hongyi Wang, Wenheng Ma, Hanbo Sun, Shiyao Li, Zixiao Huang, Yadong Dai, Jintao Li, Zehao Wang, Ruoyu Zhang, Kairui Wen, Xuefei Ning, and Yu Wang. 2024. FlightLLM: Efficient Large Language Model Inference with a Complete Mapping Flow on FPGAs. In *Proceedings of the 2024 ACM/SIGDA International Symposium on Field Programmable Gate Arrays (Monterey, CA, USA) (FPGA '24)*. Association for Computing Machinery, New York, NY, USA, 223–234. https://doi.org/10.1145/3626202.3637562

[62] Xuan Zhang and Kevin Duh. 2024. Best Practices of Successive Halving on Neural Machine Translation and Large Language Models. In *Proceedings of the 16th biennial conference of the Association for Machine Translation in the Americas (Volume 1: Research Track)*.

[63] Zhe Zhou, Cong Li, Xuechao Wei, Xiaoyang Wang, and Guangyu Sun. 2023. GNNear: Accelerating Full-Batch Training of Graph Neural Networks with near-Memory Processing. In *Proceedings of the International Conference on Parallel Architectures and Compilation Techniques (Chicago, Illinois) (PACT '22)*. Association for Computing Machinery, New York, NY, USA, 54–68. https://doi.org/10.1145/3559009.3569670

[64] Yun Zhu, Yaoke Wang, Haizhou Shi, and Siliang Tang. 2024. Efficient tuning and inference for large language models on textual graphs. *arXiv preprint arXiv:2401.15569* (2024).

[65] Zeyu Zhu, Fanrong Li, Gang Li, Zejian Liu, Zitao Mo, Qinghao Hu, Xiaoyao Liang, and Jian Cheng. 2024. MEGA: A Memory-Efficient GNN Accelerator Exploiting Degree-Aware Mixed-Precision Quantization. In *2024 IEEE International Symposium on High-Performance Computer Architecture (HPCA)*. 124–138. https://doi.org/10.1109/HPCA57654.2024.00020

<!-- Repeated page headers and printed page numbers, preserved from source PDF:
Page 1: 263

Page 2: MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea
Zhuoran Song, et al.

Page 2: 264

Page 3: HEAT: NPU-NDP HEterogeneous Architecture for
Transformer-Empowered Graph Neural Networks
MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea

Page 3: 265

Page 4: MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea
Zhuoran Song, et al.

Page 4: 266

Page 5: HEAT: NPU-NDP HEterogeneous Architecture for
Transformer-Empowered Graph Neural Networks
MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea

Page 5: 267

Page 6: MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea
Zhuoran Song, et al.

Page 6: 268

Page 7: HEAT: NPU-NDP HEterogeneous Architecture for
Transformer-Empowered Graph Neural Networks
MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea

Page 7: 269

Page 8: MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea
Zhuoran Song, et al.

Page 8: 270

Page 9: HEAT: NPU-NDP HEterogeneous Architecture for
Transformer-Empowered Graph Neural Networks
MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea

Page 9: 271

Page 10: MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea
Zhuoran Song, et al.

Page 10: 272

Page 11: HEAT: NPU-NDP HEterogeneous Architecture for
Transformer-Empowered Graph Neural Networks
MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea

Page 11: 273

Page 12: MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea
Zhuoran Song, et al.

Page 12: 274

Page 13: HEAT: NPU-NDP HEterogeneous Architecture for
Transformer-Empowered Graph Neural Networks
MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea

Page 13: 275

Page 14: MICRO ’25, October 18–22, 2025, Seoul, Republic of Korea
Zhuoran Song, et al.

Page 14: 276
-->
