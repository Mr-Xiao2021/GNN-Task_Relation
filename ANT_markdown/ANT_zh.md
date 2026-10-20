# ANT：面向低比特深度神经网络量化的自适应数值数据类型

（ANT: Exploiting Adaptive Numerical Data Type for Low-bit Deep Neural Network Quantization）

**作者：** 顾 Cong（Guo Cong，上海交通大学\*、上海期智研究院†，本工作始于其在微软研究院实习期间）、张 Chen（Zhang Chen，微软研究院‡）、冷静文（Jingwen Leng，上海交通大学\*、上海期智研究院†，通讯作者\*）、刘子翰（Zihan Liu，上海交通大学\*、上海期智研究院†）、杨凡（Fan Yang，微软研究院）、刘云新（Yunxin Liu，清华大学智能产业研究院（AIR）§）、郭敏仪（Minyi Guo，上海交通大学\*、上海期智研究院†，通讯作者\*）、朱宇皓（Yuhao Zhu，罗切斯特大学¶）

> 译者注：为忠实原文，作者姓名英文名保持原样；参考文献保留英文原文。

\* 上海交通大学（Shanghai Jiao Tong University），† 上海期智研究院（Shanghai Qi Zhi Institute）— {guocong, altair.liu}@sjtu.edu.cn, {leng-jw, guo-my}@cs.sjtu.edu.cn
‡ 微软研究院（Microsoft Research），§ 清华大学智能产业研究院（AIR）— chzhang1990@gmail.com, fanyang@microsoft.com, liuyunxin@air.tsinghua.edu.cn
¶ 罗切斯特大学（University of Rochester）— yzhu@rochester.edu

> arXiv:2208.14286v1 [cs.LG] 2022年8月30日

---

## 摘要

量化（Quantization）是一种降低 DNN 模型计算与内存开销的技术，而 DNN 模型正变得日益庞大。现有量化方案采用定点整数或浮点数类型，其收益有限，因为两者都需要更多比特才能维持原始模型的精度。另一方面，变长量化对常规数值采用低比特量化、仅对少部分离群值（outlier）采用高精度表示。尽管这一类工作带来了算法层面的收益，但由于变长编解码，它也引入了显著的硬件开销。

在本工作中，我们提出一种定长的自适应数值数据类型 `ANT`（Adaptive Numerical daTa type），以极小的硬件开销实现低比特量化。我们的数据类型 `ANT` 利用两项关键创新来发掘 DNN 模型中张量内（intra-tensor）与张量间（inter-tensor）的自适应机会。第一，我们提出一种特殊的数据类型 `flint`，它结合了 `float` 与 `int` 的优点，以适应张量内不同数值的重要性差异。第二，我们提出一个自适应框架，依据每个张量的分布特征为其选择最佳类型。我们为 `ANT` 设计了统一的处理单元（PE）架构，并展示了它与现有 DNN 加速器集成的便利性。我们的设计相比最先进的量化加速器取得了 2.8× 的加速和 2.5× 的能效提升。

---

## I. 引言

深度神经网络（DNN）已经在包括计算机视觉 [21] 和自然语言处理 [18] 在内的众多应用领域取得了巨大成功。随着基于张量的计算成为主导模式，面向 DNN 推理 [8], [14], [26], [30], [37], [68], [88] 与训练 [46], [64], [69] 的专用张量加速器相继问世。然而，DNN 模型的规模每两年增长 240×，远超硬件性能的提升速度（每两年 3.1×）[29]。例如，近期基于 Transformer 的大型模型 GPT-3 [5] 拥有 1750 亿参数，单次推理约需 740 TOPs（万亿次运算）。

通过算法与硬件协同设计来发掘 DNN 模型的稀疏性与冗余性，是弥合模型与硬件之间日益扩大的计算鸿沟的一种有前景的途径。降低 DNN 模型计算与内存开销的方法总体上有两类：模型剪枝与模型量化。第一，剪除不重要的元素可以得到参数量更少的稀疏 DNN 模型。例如，NVIDIA 自 Ampere 架构起引入了稀疏张量核（sparse tensor core）[64]。第二，模型量化使用更窄的比特长度来表示数值，以节省内存和计算。例如，谷歌第一代 TPU [46] 使用 8 比特整数类型进行推理，而其他商用加速器使用降低精度的浮点类型（如 FP16 [64]、TF32 [64]、BF16 [46]）来加速 DNN 训练。

上述所有面向 DNN 模型的算法—硬件协同设计工作都使用 `int`、`float` 等传统数值数据类型，而这些类型对 DNN 模型而言是低效的。原因在于 DNN 张量中的数值既具有非均匀的分布，又具有非均匀的重要性。例如，DNN 中的许多权重张量服从类高斯分布，大量数值集中在零附近；根据诸多 DNN 剪枝工作 [40], [47]，这些数值并不重要，因此可以被剪枝。然而，`float` 类型对这些小数值拥有最高分辨率（称为"刚性分辨率"（rigid resolution）[52]），浪费了其比特长度。另一方面，类高斯分布还存在长尾，而长尾的取值范围对 DNN 模型精度至关重要 [66], [86]。`int` 类型则需要很长的比特长度来表示大数值。鉴于上述原因，`int` 与 `float` 数据类型通常都需要更多比特来维持原始模型的精度 [61], [78]。

为了获得更高的量化收益（即更低的比特长度），先前工作提出了离群值感知（outlier-aware）量化方法并设计了专门的硬件支持 [66], [86]。其基本思想是：对出现频率高的小数值采用低精度 4 比特 `int`，对出现频率极低的大数值采用高精度 32/16 比特 `float` 或 `int`。然而，这种方法会导致变长编码，进而造成非对齐的内存访问，与现有 DNN 加速器不兼容，并且需要复杂而高昂的硬件设计。

在本工作中，我们提出自适应数值数据类型 `ANT`，它能适应张量内不同数值区间的重要性差异（即**张量内自适应性**，intra-tensor adaptivity），以及不同张量的分布差异（即**张量间自适应性**，inter-tensor adaptivity）。更重要的是，`ANT` 具有对齐的内存访问和高效的低比特计算，从而带来巨大的量化收益和较低的硬件开销。我们首先提出一种新颖的数据类型原语 `flint`，它结合了 `float` 的大表示范围与 `int` 对重要数值区间的高精度。我们利用变长的"首个 1"（first-one）编码技术来编码指数字段，使得整体编码具有固定长度，便于硬件解码。

随后，我们设计了一个能适应权重张量与激活张量不同分布的通用框架，这些分布不仅包括上述高斯分布，还包括拉普拉斯分布和类均匀分布。我们基于先前的工作（如 PoT（二的幂）类型 [58], [94]），展示如何将它们整合进 `ANT` 框架中，由框架选择最合适的数值类型以最小化量化误差。所有这些原始类型都是定长的，且一个张量只能拥有一种固定的原始类型。相比仅利用张量内自适应性 [66], [73], [86] 或张量间自适应性 [73], [78] 的先前工作，`ANT` 框架能够以较高的硬件效率同时实现两者。

我们进一步提出统一的 TypeFusion 处理单元（PE）设计，以处理输入张量与权重张量具有不同原始类型的情况。TypeFusion PE 可以实现在原有 `float` 或 `int` 乘加（MAC）单元之上。所需的修改只是一个简单的类型译码器，它将 `ANT` 中不同的原始类型译码为统一格式，从而在底层 `float` 或 `int` MAC 单元上进行计算。

所提出的 `ANT` 框架旨在解决低比特（即 4 比特）量化仍可能降低原始模型精度的问题。我们证明 `ANT` 与混合精度量化 [6], [7], [23], [24], [57], [64], [66], [73], [74], [81], [86], [95] 兼容。具体而言，我们的 4 比特 `ANT` PE 设计只需少量修改即可自然支持 8 比特 `int` PE。得益于混合精度支持，`ANT` 可以对超过 90% 的张量使用 4 比特表示，同时仍保持与原始全精度模型相同的精度水平。

我们描述了如何将上述 ANT PE 集成到现有 DNN 加速器架构（如脉动阵列和张量核 [46], [64]）中。我们提出了若干优化以最小化使用 ANT TypeFusion PE 的开销。特别地，我们表明 ANT 只需对乘加指令做简单的类型扩展，原有编程模型无需修改。我们的评估结果显示，基于 ANT 的加速器在性能上超越现有混合精度加速器 BitFusion [73] 2.8×，能耗降低 2.5×。

本文做出如下贡献：

- 我们展示了张量内与张量间两个层面的自适应量化机会，并为此提出一个统一的定性框架，用以分析以往低比特量化工作引入的硬件开销。
- 我们提出了复合自适应数值数据类型框架 `ANT`，能够以硬件友好的方式同时发掘张量内与张量间两个层面的自适应机会。
- 我们提出了统一的 TypeFusion 处理单元（PE）设计，可处理输入张量与权重张量具有不同原始类型的情况。
- 我们描述了如何将上述 ANT PE 集成到现有 DNN 加速器架构（如脉动阵列）中，在相同面积下达到与原始全精度模型相同的精度水平，并显著优于现有量化加速器。

---

## II. 背景

本节介绍 DNN 量化的相关背景。DNN 量化已被广泛研究，用于降低 DNN 模型的内存与计算开销。

### A. 量化度量

许多先前研究 [2], [17], [60], [89] 表明，量化的优化目标是减小原始模型与量化模型之间的 MSE（均方误差）。在数字图像处理领域 [45]，MSE 指标由如下等式形式化定义：

$$\text{MSE} = E[(x - \hat{x})^2] = \int (x - \hat{x})^2 p(x)\,dx,$$

其中 $x$ 与 $\hat{x}$ 分别为原始值与量化值，$p(x)$ 为概率密度函数。

为降低量化 MSE，一种自然做法是选择一种量化分辨率分布与张量分布相近的数值类型 [2], [17], [60], [89]。许多研究者提出了面向非均匀分布的分布感知量化方法，例如哈夫曼编码 [39] 与离群值感知量化 [66], [86]。

### B. 定长量化

定长量化通常使用基于 `int` 类型或 `float` 类型的窄比特表示。例如，有工作使用 4 比特或 8 比特的 `int` 类型（分别称为 `int4` 与 `int8`）来量化 DNN 模型中的权重张量或激活张量。基于 `float` 的类型可由如下等式表示，其指数与尾数域可变：

$$\text{实值} = \text{符号} \times 2^{\text{exponent} - \text{bias}} \times 1.\text{mantissa} \tag{1}$$

例如，FP16 [48] 使用 5 位指数和 10 位尾数（5E10M），而 BF16 [46] 与 TF32 [64] 分别使用 8E7M 与 8E10M 的配置。此外还有其他更激进的数值类型如下。

`PoT` 类型 [58], [94]（power of two，二的幂）可视为 `float` 类型的一种特殊格式：只保留指数字段而没有尾数字段。因此，它能表示很大的数值范围，且其乘法可简化为加法。

`AdaptiveFloat` 类型 [78] 对基本 `float` 类型进行扩展，以降低非均匀分布（如类高斯分布）张量的量化误差。其量化框架自适应地为每个张量设置指数偏置（exponent bias），以匹配类高斯分布并降低 MSE。

量化元素的量化与反量化函数可推广为如下等式：

$$\hat{w} = s \cdot \text{Dequant}[\text{Clamp}(\text{Quant}(\frac{w}{s}),\ min,\ max)] \tag{2}$$

其中 $s$ 为量化缩放因子，min 与 max 为截断函数 Clamp(·) 的下阈值与上阈值。算子 Quant 表示量化函数。例如，`int` 的量化函数就是一个简单的四舍五入（rounding-to-nearest）函数。随后，反量化算子 Dequant 可将量化数值解码回原始类型（如 32 位 `float` 即 FP32），这是量化感知训练所需要的 [42]。

对于内存对齐的量化，我们遵循常见的逐通道（per-channel）权重量化实践 [61]，为每个输出通道使用独立的缩放因子且不引入额外硬件开销。对于输入激活，我们使用逐张量（per-tensor）缩放因子，因为逐通道的激活量化难以实现 [53], [61]。这些量化粒度被广泛使用，并得到 TensorRT [63] 等 DNN 量化框架的支持。此外，我们使用无符号类型来高效量化 ReLU 之后的激活张量 [52], [66], [73], [78]，因为其输出均为非负值。不过请注意，如后文所述，我们的框架同时支持有符号与无符号数值类型。

### C. 混合精度量化

混合精度 DNN 量化方法对给定数据类型使用不同数量的比特来表示 DNN 张量中的数值。许多工作 [6], [7], [23], [24], [57], [64], [66], [73], [74], [81], [86], [95] 表明，混合精度方法对量化那些对比特长度具有不同重要性与敏感度的 DNN 层十分高效。

最广泛使用的方法是张量级（tensor-wise）混合精度，例如 Bit Fusion [73] 与 NVIDIA 最新的张量核 [64]。在张量级量化中，每个张量中的所有元素使用相同的定长数值类型。因此，张量级混合精度是硬件友好的，不会引入太多开销。它有两种实现方式，即时域（temporal）或空域（spatial）混合精度。例如，时域设计使用一个 4 比特 PE 执行一次 8 比特 × 8 比特乘法需要四个周期 [76]，而空域设计使用四个 4 比特 PE 只需一个周期 [73]。

### D. 离群值感知量化

离群值感知量化（OLAccel）[66] 面向 DNN 模型中常见的类高斯（非均匀）分布。它将张量中的数值划分为两个区域，即离群值与非离群值（或称正常值）。低概率出现的离群值可用高精度表示（如 FP32 或 FP16），而高概率出现的正常值可用更少的比特压缩。GOBO [86] 与 OLAccel 类似，但离群值更少。然而，它们采用变长数据编码，导致内存子系统的非对齐访问。因此，这类设计增加了硬件复杂度，并带来不可忽视的面积开销，后文将予以展示。

---

## III. 动机：自适应数据类型

本节首先分析现有 DNN 模型中权重张量与激活张量的数值分布。先前工作提出了采用自适应比特长度的加速器微架构来实现低比特量化 [66], [86]，这需要大量硬件资源来处理变长问题。相比之下，我们的工作提出自适应数值数据类型（`ANT`）的理念，以释放低比特量化的潜力。我们提出一个定性框架来展示 `ANT` 的优势——它对硬件极为友好。

### A. 自适应类型的机会

我们识别出两个机会：面向每个张量特定分布的**张量间自适应性**（inter-tensor adaptivity），以及面向每个张量内数值重要性的**张量内自适应性**（intra-tensor adaptivity）。这两个机会为构建硬件友好的自适应量化方案奠定了基础。

我们首先分析流行 DNN 模型中不同张量数值分布的多样性。以往大多数工作聚焦于类高斯分布，并提出不同技术来缓解量化造成的精度损失 [52], [66], [86]。然而，如图 1 所示，DNN 模型中的张量呈现出不同的分布。例如，ResNet18 [41] 第一层的激活张量更接近均匀分布，而 BERT [22] 的某个激活张量则具有接近拉普拉斯分布的长尾 [2], [4]。

![图 1：张量内与张量间自适应性。](assets/ant_fig0.png)

*图 1：张量内（Intra-tensor）与张量间（Inter-tensor）自适应性。*

**张量间自适应性（Inter-tensor Adaptivity）** 鉴于 DNN 模型中各种张量分布的多样性，自然存在被称为*张量间自适应性*的机会。直观地说，受数字图像处理中非均匀量化 [45] 的启发，如果我们根据张量的分布自适应地为其选择最合适的数值类型，就可能获得更低的量化误差（如 MSE，均方误差）。例如，在图 1 左侧，对于范围较窄的类均匀分布，4 比特 `int` 类型会比 4 比特 `float` 类型产生更小的量化误差；相反，对于如图右侧所示具有长尾的拉普拉斯分布，在相同比特长度下能表示更大动态范围的 PoT 类型比 `int` 和 `float` 更合适。

**张量内自适应性（Intra-tensor Adaptivity）** 与张量间自适应性互补，降低量化误差的机会同样存在于张量内部。具体而言，张量中极小与极大的数值并不需要高精度。第一，DNN 模型剪枝的关键前提是 [40], [47]：接近零的小数值不太重要，可以剪除。第二，许多量化工作表明，大数值可以被截断（clip）到某个阈值 [15]，但该阈值应当足够大。换言之，只要捕获了极大数值大致的数值范围，其精确数值同样不重要。为利用这种张量内自适应机会，量化方案应当为极小与极大的数值分配更少的精度，同时捕获足够大的范围。

在下一部分中，我们将展示现有工作无法利用上述机会，从而导致边缘化的量化收益或显著的硬件开销。

### B. 量化架构分析

我们首先在图 2 中给出一个统一的定性框架，以分析以往量化工作引入的硬件开销。我们考虑基线 DNN 加速器的三个主要部件：片外存储器（off-chip memory）、片上存储器（on-chip memory）与计算单元。例如，谷歌 TPU 架构 [46] 具有片外 HBM、大容量统一片上缓冲区，以及作为计算单元的权重驻留式（weight-stationary）脉动阵列。在基线架构之上，量化方案通常会引入三个额外部件：片外数据译码器、片上数据译码器和计算控制器。

![图 2：描述 DNN 量化硬件开销的定性框架。](assets/ant_fig1.png)

*图 2：描述利用 DNN 量化所需硬件开销的定性框架。*

我们分析五种最先进的量化方案：`int`、AdaptiveFloat [78]、BitFusion [73]、BiScaled [43]、OLAccel [66] 与 GOBO [86]。表 I 从平均片外数据位宽、平均片上数据位宽与平均计算数据位宽等指标比较了它们的面积开销与量化收益。为公平比较，我们从十余个模型收集统计数据，包括 CNN [41], [75], [77]、ViT（vision transformer）[25] 与 BERT [22]。除 BiScaled 外，我们报告所有方案在所有模型都接近其原始 FP32 精度时的数据（CNN 精度损失 < 0.1%，Transformer 精度损失 < 1%）。BiScaled 的结果取自其论文 [43]。第 VII 节提供更多实验细节。

**表 I：量化架构比较。** 我们统计了包括 CNN 与 Transformer 在内的 13 个负载上每种量化方法单次内存访问的平均比特数与计算精度，并统计了译码器与控制器的面积占比。\* GOBO 仅有权重量化，其统计仅涉及权重张量。\*\* 我们仅综合了 BiScaled 的 BPE 面积。

| 架构 | 片外/片上存储 对齐 | 片外/片上存储 位宽 | 计算位宽 | 开销 面积占比 |
|:---:|:---:|:---:|:---:|:---:|
| `Int` | ✓ | 8 | 8 | 0 |
| AdaFloat [78] | ✓ | 8 | 8 | 14.5% |
| BitFusion [73] | ✓ | 7.07 | 7.07 | ~0 |
| BiScaled [43] | ✓ | 6.16 | 6.16 | 7.1%\*\* |
| OLAccel [66] | ✗ | 5.81 | 4.36 | 71% |
| GOBO\* [86] | ✗ | 4.04 / 6.81 | 16 | 55% |
| `ANT`（本文） | ✓ | 4.23 | 4.23 | 0.2% |

传统基于 `int` 的量化在片外与片上存储器中以相同位宽存储张量，使所有访问保持对齐。因此它不需要任何额外的译码器逻辑与计算控制器（即面积开销为零）。但另一方面，它没有发掘张量间与张量内自适应性。低比特 `int` 只能表示狭窄的范围，可能截掉少量但重要的大数值 [15]。因此，它通常需要 8 比特 `int` 类型来保持原始模型精度，其量化收益在片外存储、片上存储和计算资源上都局限于 8 比特。

AdaptiveFloat [78]（简称 AdaFloat）通过张量级指数偏置扩展 `float` 类型。它的片外与片上内存访问是对齐的，但需要一个指数偏置译码器来控制偏移，其面积比定点（`int`）大 14.5%。尽管浮点使 AdaFloat 能表示更大的数值范围，但随着数值大小按对数规律减小，其量化分辨率逐渐升高，对更小的数值产生过高的分辨率（称为"刚性分辨率"[52]）。由于较小的数值通常不那么重要，刚性分辨率浪费了大量数值表示空间，使其整体量化收益停留在 8 比特。

BitFusion [73] 通过为不同张量选择不同比特长度（或精度）来发掘张量间自适应性。它的硬件开销几乎为零，因为高精度数据类型（如 8 比特 `int`）可以复用所有低精度数据类型（如 4 比特 `int`）的部件而无额外开销。然而，其底层数据类型仍是 `int` 类型，这使其量化收益平均局限于 7.07 个存储比特与 7.07 个计算比特。

OLAccel [66] 与 GOBO [86] 采用离群值感知量化方案。它们以变长压缩形式存储张量（如正常值 4 比特、具有较大数值的离群值 16 比特）到片外存储器，这需要专门的数据译码器。它们还需要额外的离群值控制器来协调正常值与离群值之间的计算。注意 GOBO [86] 仅支持权重量化，其激活张量需要高精度（即 16 比特）浮点计算。尽管两种设计都以较少的存储比特获得了较大的量化收益，但相关的硬件复杂度与开销也十分可观。

BiScaled [43] 同样采用离群值感知量化，但采用定长压缩形式。然而，它需要一个额外的位掩码（bit mask）来指示不同的缩放因子，导致更大的面积开销。此外，它的张量内自适应只考虑两个数值区间，收益为 6.16 个存储比特与计算比特。

为平衡硬件开销与量化收益，我们提出自适应数值数据类型（`ANT`）框架，同时发掘张量间与张量内自适应性。ANT 还支持混合精度。如表 I 最后一行所示，ANT 以可忽略的面积开销，在激活与权重张量的存储与计算上取得了最低的平均比特数。

---

## IV. 自适应数值数据类型

本节提出自适应数值数据类型 ANT，它以硬件友好的方式同时发掘张量内与张量间自适应机会。我们首先提出一种新颖的原始数据类型 `flint`，它结合 `float` 与 `int` 的优点，适应张量内不同数值的重要性。随后，我们提出一个通用框架，通过选择不同原始类型（包括 `int`、`float`、`flint` 与 PoT）来适应每个张量的分布。由此，ANT 具有对齐的内存访问与高效的低比特计算，转化为低硬件开销下的显著收益。

### A. 张量内 ANT：Flint

**核心思想** 如第 III-A 节所示，张量中极小与极大的数值不需要高精度。一种朴素方法是将数值范围划分为多个区间，并为大值或小值区间分配更少的比特。然而，这会导致张量内不同元素的长度可变，需要昂贵的硬件逻辑来处理由此产生的非对齐访问（如第 III-B 节所述）。

为了在发掘张量内自适应性的同时提供定长数据类型，我们提出一种新的原始数据类型 `flint`。我们的主要思想是：以固定长度为基础，为极小与极大的数值分配更少的尾数比特（即更多的指数比特，因为它们不需要高精度），而为中间区间的数值分配更多的尾数比特（即更少的指数比特）以保持其精度。为较大数值使用更多指数比特也使我们能够覆盖极大数值的范围。

为了标记指数域与尾数域的边界，我们使用最高有效位（或符号位）之后首次出现比特 '1' 的位置。我们称这种编码为*首一编码*（first-one encoding）。虽然存在其他切分指数与尾数字段的策略，但这种编码具有简单性的关键优势：其译码器只需要一个简单的前导零检测器（leading zero detector），后文将予以展示。

**示例** 我们以图 3 中的 4 比特 `flint` 为例说明设计。不失一般性，我们假设无符号数值已按第 II-B 节所述以逐通道（或逐张量）粒度对权重（激活）张量进行了缩放。

图 3 左侧展示了采用 `flint` 编码的 4 比特无符号二进制数，它可以表示 16 个不同的二进制值，最大值为 64。我们将该值域划分为八个区间，对应图 3 左侧的八列，并以绿色高亮指数字段。前四个区间的编码指数字段为 0000₂、0001₂、001₂ 与 01₂。在 4 比特定长编码下，这些区间的尾数比特数分别为 0、0、1、2。这种尾数比特分配方案自适应于数值重要性：前两个区间更接近零，因此精度最少。后四个区间的指数—尾数比特分配与前四个区间相反。具体地，最大区间 1000₂ 没有尾数比特，这同样是理想的，因为对大数值而言范围比精度更重要。

![图 3：4 比特无符号 flint 类型，其中 "x" 为 0 或 1。指数与尾数比特分别以绿色和蓝色标出。](assets/ant_fig2.png)

*图 3：4 比特无符号 `flint` 类型，其中 "x" 为 0 或 1。指数与尾数比特分别以绿色和蓝色标出。*

**表 II：指数偏置为 −1 的 4 比特无符号 `flint` 值表。** 蓝色数字为"首一编码"的指数，"x" 表示取值为 0 或 1 的尾数。

| 比特 | 指数值 | 分数值 | 十进制值 |
|:---:|:---:|:---:|:---:|
| 0000 | - | 0 | 0 |
| 0001 | 1−1 = 0 | 1 | 2⁰ × 1 = 1 |
| 001x | 2−1 = 1 | 1, 1.5 | 2, 3 |
| 01xx | 3−1 = 2 | 1, 1.25, 1.5, 1.75 | 4, 5, 6, 7 |
| 11xx | 4−1 = 3 | 1, 1.25, 1.5, 1.75 | 8, 10, 12, 14 |
| 101x | 5−1 = 4 | 1, 1.5 | 16, 24 |
| 1001 | 6−1 = 5 | 1 | 32 |
| 1000 | 7−1 = 6 | 1 | 2⁶ × 1 = 64 |

表 II 展示了上述指数偏置为 −1 的 4 比特无符号 `flint` 的值表。每行对应图 3 左侧的一个划分区间（即列）。给定 `flint` 编码的等效指数值等于区间编号加偏置。最终十进制值等于分数值乘以 2 的指数值次幂（如等式 1）。例如，`flint` 编码数 1110₂ 的指数值为 4 − 1 = 3，尾数位为 10₂，对应分数值 1.5；因此其十进制值为 2³ × 1.5 = 12₁₀。

本质上，我们提出的 `flint` 是 `int`、`float`（及其变体）与 PoT 在不同区间的混合体。表 II 中前四个区间（即行）的二进制编码为 0000₂、0001₂、...、0111₂，分别表示整数值 0, 1, ..., 7。换言之，4 比特 `flint` 类型在前四个区间等价于 `int`。第 5、6 个区间分别有 2 个和 1 个尾数比特，使它们等价于拥有 2 个和 1 个尾数比特（即 2 个和 3 个指数比特）的 `float`。最后两个区间没有尾数比特，等价于 PoT 类型。

基于上述认识，我们将所提出的类型称为 `flint`，它能够结合 `float` 与 `int` 的优点。注意，在图 3 右侧，划分的八个区间可以按类型等价性合并为四个区间。可以看到，`flint` 中的尾数精度分配与高斯分布高度吻合，即出现频率更高的值拥有更多尾数比特。

**Flint 编码算法** 为恢复精度损失，通常需要在训练循环中结合量化进行微调。为此，`flint` 需要一个编码算法将原始高精度值（如 FP32）转换为低精度 `flint`。软件可在微调期间使用该编码算法来模拟 `flint` 的行为。同时，由于我们同时针对权重与激活量化，编码需要在推理期间动态执行，这要求一个轻量且硬件高效的编码算法。

算法 1 给出了针对每个张量元素的硬件高效 `flint` 编码算法。首先，一个 *b* 比特 `flint` 数有 2 × *b* 种可能的"首一"指数编码（第 2 行），因此其值域为 $[0, 2^{2b-2}]$。我们首先使用缩放因子为 *s* 的 `int` 量化将输入值 *e* 量化到值域 $[0, 2^{2b-2}]$ 内的整数值（第 3 行）。随后根据表 II 中的区间边界计算其值区间索引（第 7 行），并相应地导出指数与尾数字段（第 8 - 12 行）。

**算法 1：逐元素 `flint` 编码算法。**

```
输入：元素 e；位宽 b；缩放因子 s。
输出：量化元素 q。
1  def FlintQuant(e, b, s):
2      en = 2 × b;                    // 指数个数。
3      e = IntQuantization(e, s, 0, 2^en − 2);
4      if e == 0 then
5          return 0;
6      else
7          i   = ⌊log2(e)⌋ + 1;
8          exp = GetExponent(b, i);   // 首一指数。
9          mb  = b − len(exp);        // 尾数比特。
10         m   = Round[(e/2^(i−1) − 1) × 2^mb];
11         m   = Binary(m);
12         q   = Concat(exp, m);
13         return q;
```

例如，4 比特无符号 `flint` 类型的值域为 $[0, 2^{2\times4-2} = 64]$（第 2 行）。对于十进制数 11₁₀，先以缩放因子为 *s* 的 `int` 量化进行量化（第 3 行）。然后计算其值区间索引 *i* = 4（第 7 行），其编码指数为 11₂（第 8 行）。导出指数字段后，可知其尾数位宽为 *mb* = 4 − 2 = 2（第 9 行），值为 *m* = (11/8 − 1) × 2² = 1.5₁₀，舍入为 *m* = 2₁₀（第 10 行）。2₁₀ 的二进制码为 10₂（第 11 行），与指数 *exp* 拼接得到最终的 `flint` 编码数 *q* = 1110₂（第 12 行）。注意，经过上述量化过程，原始值 11₁₀ 在 `flint` 表示中被舍入为 12₁₀。

上述 `flint` 编码算法是一个逐元素函数，可在硬件与软件中高效实现。当量化位宽给定时，指数与尾数位设置均为常量。权重张量的量化可以离线完成，而激活量化需要硬件支持。得益于编码算法的简单性，我们可以通过扩展硬件的逐元素计算单元（如激活单元）在硬件中实现它。

### B. 张量间 ANT

为发掘张量间自适应性并平衡硬件复杂度，我们提出根据张量的分布为其选择数据类型。如前所述，`flint` 在某些数值区间等价于 `int`、`float` 与 PoT。ANT 自然地支持这四种原始数据类型以实现张量间自适应性。

如图 1 右侧与图 3 所示，`int` 最适合类均匀分布；`float` 或 PoT 最适合拉普拉斯类分布；`flint` 数据类型最适合高斯分布，因为 `flint` 对出现频率最高的值拥有最高分辨率（最多尾数比特）。在本工作中，我们提出一个自动算法来确定训练好的 DNN 模型中各张量的数据类型，后文将予以描述。同时，支持上述四种数据类型在硬件上是高效的。即使数据类型不同，张量仍以定长格式存储。因此，ANT 的内存访问是对齐且高效的。

### C. 基于 ANT 的量化框架

要将 ANT 应用于 DNN 模型量化，首先需要为给定张量选择具体类型，因为 ANT 包含多种原始数据类型。之后，我们执行微调以恢复精度损失。下面描述每个步骤的细节，并最后说明如何使用 ANT 量化后的模型进行推理。

**类型选择** 算法 2 展示了 ANT 的类型选择算法，它从候选列表 *L*（如 `flint/int/float/PoT`）中选择均方误差（MSE）最小的原始数据类型。我们首先获取每种候选类型的量化函数（第 3-4 行）。`flint` 编码算法已在第 IV-A 节描述，反量化算法可通过逆过程导出。其他原始类型使用其原始量化函数。对于给定数据类型，还需要确定其范围（即缩放因子）。我们采用广泛使用的范围截断方法 [6], [17]，通过最小化 MSE 来确定截断范围（第 5 行）。然后从候选列表中为每个张量确定 MSE 最小的最合适的数据类型（第 6-7 行）。

**算法 2：ANT 数据类型选择算法。**

```
输入：张量 T；数值类型候选列表 L。
输出：量化函数 FQ。
1  def ANT(T, L):
2      minMSE = 10^9;
3      foreach l ∈ L do
4          F = GetQuantFunc(l);   // 获取 l 的量化方法。
5          m = ArgminMSE(T, F);   // 通过范围截断搜索最小 MSE。
6          if m < minMSE then
7              FQ = F;
8      return FQ
```

我们只在微调之前对每个张量执行一次上述类型选择算法。原因在于，训练良好的模型其张量分布在微调阶段仍大致相似 [2]，这一点已被许多其他量化方法利用 [52], [66], [73]。对于权重张量量化，我们不需要任何训练样本，直接使用原始训练好的 DNN 模型中的权重张量来确定每个权重张量的数据类型。对于激活张量量化，我们需要约 100 个训练样本来收集统计信息以确定类型。

**混合精度** ANT 还与混合精度量化方法兼容，以达到与原始 DNN 模型相同的精度水平。我们采用逐层精度选择方法 [73]。一开始，我们对所有层使用 4 比特 ANT 类型并执行微调。然后收集并按降序排序所有层的 MSE。将具有最大 MSE 的层的位宽扩大到 8 比特，再进行一次微调。重复上述过程，直到量化模型的精度与原始模型的差距在预设阈值之内。

**基于 ANT 的推理** 图 4 展示了基于 ANT 的推理框架。对于卷积层与全连接层，我们使用低比特量化的权重与输入激活，但保持输出激活为高精度。原因有二：第一，这些层中的累加需要保持高精度 [42]；第二，它们的后继层通常是 SoftMax、GeLU 等激活层，同样需要高精度数值 [87]。激活层的输出张量可以量化为低比特数值，这可以通过扩展激活单元（或其等价物）在硬件中完成。

![图 4：基于 ANT 的量化推理。](assets/ant_fig3.png)

*图 4：基于 ANT 的量化推理。*

---

## V. Type-Fusion 处理单元

ANT 数据类型给处理单元设计带来了独特挑战，因为 PE 现在需要处理不同的原始类型（`flint/int/float/PoT`）。此外，同一层的输入激活张量与权重张量可能具有不同的数据类型。为应对这些挑战，我们提出 TypeFusion 处理单元架构，支持不同原始类型之间的乘加（MAC）运算。我们描述两种情形：在原有基于 `float` 的 PE 之上，以及在原有基于 `int` 的 PE 之上构建 TypeFusion PE。为方便起见，下面的描述以无符号数为主，所述设计可以直接扩展以支持有符号数。

### A. 基于 Float 的 PE

我们首先描述如何扩展原有基于 `float` 的 MAC 单元以支持 `int`、PoT 与 `flint`。如第 IV-C 节所述，累加需要以高精度执行，这足以覆盖低精度 ANT 的范围。因此，我们聚焦于如何扩展乘法部件。

**乘法器** 对于 `int` 与 PoT，我们可以将其视为两种特殊的浮点格式。Int 没有指数，全部位都是尾数（含次正规数）；PoT 没有尾数，全部位都是指数，具有极大的动态范围。对于每种类型，我们需要识别其指数位长与尾数位长，并分别送入指数译码器与尾数译码器。因此，对于 *n* 比特的 `int` 与 PoT，我们需要一个具有 *n* 位指数与 *n* 位尾数的浮点乘法器。同时，这些指数与尾数比特对于 *n* 比特 `flint` 也已足够，因为 `flint` 在不同数值区间分别等价于 `float`、`int` 与 PoT。

**译码器** 将 `int`（PoT）译码为 `float` 时，可将指数（尾数）置零，并将所有比特复制到尾数（指数）。`flint` 的译码更为复杂，因为其译码依赖于数值本身。为此，我们设计了高效的基于 `float` 的 `flint` 译码器来解决这一问题。

基于 `float` 的 4 比特无符号 `flint` 设计如图 5 所示，任意 *n* 比特的 `flint` 译码器可以用类似方式设计。该译码器使用前导零检测器（LZD）[65] 与移位器，二者都是众所周知的硬件部件且实现轻量。我们使用如下等式从 `flint` 类型中提取指数与尾数字段：

$$\text{Exponent} = \begin{cases} 3 - \text{LZD}(b_2 b_1 b_0), & b_3 = 0 \\ 4 + \text{LZD}(b_2 b_1 b_0), & b_3 = 1 \end{cases} \tag{3}$$

$$\text{Mantissa} = b_2 b_1 b_0 \ll (\text{LZD}(b_2 b_1 b_0) + 1) \tag{4}$$

其中 LZD 为前导零数目函数，`<<` 表示左移。我们可以将 `flint` 译码为原始的指数与尾数。最后，如表 II 所示，float 译码器会继续将它们转换为实值。例如，`flint` 数 1110₂ 即 12₁₀。其指数为 4+LZD(110) = 4，其尾数为 110 << (0+1) = 100₂ = 0.5₁₀。因此 1110₂ 为 2^(4−1) × 1.5 = 12₁₀。

![图 5：4 比特基于 float 的无符号 flint 译码器。](assets/ant_fig4.png)

*图 5：4 比特基于 `float` 的无符号 `flint` 译码器。*

### B. 基于 Integer 的 PE

对 DNN 推理而言，基于 `int` 的 PE 更常见，它比基于 `float` 的 PE 更简单、面积效率更高。由于 `int` 与 `float` 的不兼容性，我们将后者从 ANT 原始数据类型中移除，此时类型包括 `flint`、`int` 与 PoT。为了在整数 PE 上支持 ANT，我们首先引入一种基于两个 `int` 值的统一表示及其相应的译码器设计。随后，我们展示对原始 `int` MAC 的轻量修改，以支持 ANT 中的其他原始类型（如 `flint` 与 PoT）。

**译码器** 对于给定整数 *i*，我们将其分解为基整数（base integer）$b_i$ 与指数整数 *e*，使得 $i = b_i \ll e$。表 III 展示了 4 比特 `flint` 类型的这种分解。当 `flint` 的最高有效位（MSB）为 0 时，基整数值与 `int` 格式的值相同，且指数为零。当最高有效位为 1 时，基整数值等于其余比特按 `int` 格式左移一位的值，指数可通过前导零检测函数/逻辑导出。

**表 III：基于 Int 的 `flint` 4 比特值表。** 蓝色数字为"首一编码"的指数，"x" 为 0/1。

| 二进制 | 指数 | 基整数 | 整数值 |
|:---:|:---:|:---:|:---:|
| 0xxx | 0 | 0, 1, 2, ..., 7 | 0, 1, 2, ..., 7 |
| 11xx | 0 | 8, 10, 12, 14 | 8, 10, 12, 14 |
| 101x | 2 | 4, 6 | 4 << 2 = 16, 6 << 2 = 24 |
| 1001 | 4 | 2 | 2 << 4 = 32 |
| 1000 | 6 | 1 | 1 << 6 = 64 |

如下等式描述了 `flint` 数 $x = b_3 b_2 b_1 b_0$ 的基整数与指数整数。图 6 展示了相应的译码器设计。

$$\text{Base Integer} = \begin{cases} b_2 b_1 b_0, & b_3 = 0 \\ b_2 b_1 b_0 \ll 1, & b_3 = 1 \\ 1, & x = 1000_2 \end{cases} \tag{5}$$

$$\text{Exponent} = \begin{cases} 0, & b_3 = 0 \\ 2 \times \text{LZD}(b_2 b_1 b_0), & b_3 = 1 \end{cases} \tag{6}$$

该表示同样适用于 `int` 与 PoT。`int` 类型的指数值为零，而 PoT 类型的基整数为 1，指数值来自其二进制。

总之，`flint` 类型通过简单的左移器（而非 `float` 类型中复杂的硬件逻辑）扩展了 `int` 类型的值域。它可以被译码为两个整数而非一个分数。结合合适的缩放因子，`flint` 可与 `int` 量化耦合而无需额外开销。任意位宽的 `flint` 译码器都可用类似方式生成。符号位可以轻松地与译码结果结合以适配 `int` 乘法。

![图 6：4 比特基于 int 的 flint 译码器。](assets/ant_fig5.png)

*图 6：4 比特基于 `int` 的 `flint` 译码器。*

**乘法器与累加器** 由于额外的指数与移位操作，译码后的 `flint` 与原有基于 `int` 的 MAC 并不直接兼容。因此，如图 7 所示，`flint` 计算需要一个加法器与移位器。假设有两个 `flint` 数 $f_a$ 与 $f_b$，指数分别为 $e_a$、$e_b$，基整数分别为 $i_a$、$i_b$。整数乘法与原始 `int` 相同（包括符号位），即 $i_c = i_a \times i_b$。指数需要一次加法 $e_c = e_a + e_b$。然后得到最终结果 $i_d = i_c \ll e_c$，它可以表示为一个 16 比特 `int` 数。如第 IV-C 节所述，低比特 `int` MAC 通常采用高精度累加器以获得精确的累加结果 [42], [64]。`flint` 类型产生 16 比特 `int` 结果，并通过 $i_f = i_e + i_d$ 与原有 16 比特累加器兼容。

![图 7：4 比特基于 int 的 flint MAC 单元。"IF Decoder" 为基于 int 的 flint 译码器。](assets/ant_fig6.png)

*图 7：4 比特基于 `int` 的 `flint` MAC 单元。"IF Decoder" 为基于 `int` 的 `flint` 译码器。*

### C. 有符号数支持

`flint` 译码器函数与硬件设计一般可通过特定的常量设置扩展到任意位宽。特别地，我们表明有符号数译码器可以复用无符号数译码器中的大部分部件，且不影响其关键路径。

例如，假设我们有一个 4 比特有符号 `flint` 数。最高有效位 $b_3$ 为符号位，最后三个比特为 $b_2 b_1 b_0$。对于基于 `int` 的 `flint`，如下等式即为 3 比特 `flint` 的基整数与指数译码器。显然，我们可以轻松复用等式 (5) 与 (6) 所示的 4 比特无符号 `flint` 译码器函数。

$$\text{Base Integer} = \begin{cases} b_1 b_0, & b_2 = 0 \\ b_1 b_0 \ll 1, & b_2 = 1 \\ 1, & x = 100_2 \end{cases} \tag{7}$$

$$\text{Exponent} = \begin{cases} 0, & b_2 = 0 \\ 2 \times \text{LZD}(b_1 b_0), & b_2 = 1 \end{cases} \tag{8}$$

为保持与有符号整数 MAC 单元的兼容性，需要将基整数转换为其二进制补码形式，如图 6 所示。不过，该转换过程不影响无符号 `flint` 译码器的关键路径，因为关键路径仍位于前导零检测单元。对于基于 `float` 的 `flint`，可以在原有无符号 `float` 译码器的基础上，将符号位附加到译码出的指数与尾数上。

### D. 混合精度支持

在本工作中，我们提出将 ANT 与混合精度量化耦合，以达到与原始高精度 DNN 模型相同的精度。根据许多先前工作 [6], [57], [81], [95]，8 比特 `int` 足以保持原始模型精度。我们说明 4 比特 ANT PE 设计如何自然支持 8 比特 `int` PE。

图 8 展示了如何用四个 4 比特 ANT PE 计算两个 8 比特 `int` 数的乘法。首先，我们将两个 8 比特数 < a, b > 与 < c, d > 译码为基整数与指数表示下的四个数：< a, 4 >、< b, 0 >、< c, 4 > 与 < d, 0 >。然后，如图 8 所示，使用四个 4 比特 ANT PE 对这四个数执行四次并行乘法。最后，用一个额外的加法树对四个乘法结果求和。总之，我们的 ANT PE 非常适合支持混合精度 DNN 推理。在后文评估中，我们将展示大多数张量（最高 91%）会使用 4 比特 ANT，只有一小部分张量使用 8 比特 `int`。

![图 8：通过四个 4 比特 ANT MAC 实现 8 比特 int MAC，除加法器外复用大部分部件。](assets/ant_fig7.png)

*图 8：通过四个 4 比特 ANT MAC 实现 8 比特 `int` MAC，除加法器外复用大部分部件。*

---

## VI. 架构集成

本节描述如何将上述 ANT 处理单元集成到现有 DNN 加速器架构（如脉动阵列与张量核 [64]）中。我们提出若干优化以最小化使用 ANT TypeFusion PE 的开销。最后，我们描述本设计在扩展指令集方面的便利性。

### A. ANT 与数据流的协同设计

我们首先描述将 ANT 应用于脉动阵列的架构优化，脉动阵列也被谷歌 TPU [46] 等商用 DNN 加速器采用。如第 IV-C 节所述，我们的设计遵循常见实践：输入与权重张量为低比特量化，输出张量为高比特量化。因此，我们发现本设计在采用输出驻留（output-stationary）数据流的脉动阵列上获得最佳收益 [73]。评估结果表明，权重驻留（weight-stationary）脉动阵列也有相近的收益。图 9 描绘了带 ANT 译码器的输出驻留脉动阵列。

**译码器放置** 我们将 ANT 译码器放置在片上存储缓冲区与脉动阵列之间。这意味着量化张量在片外与片上缓冲区中均以低比特精度存储。同时，片外内存访问没有特殊的硬件要求，因为 ANT 数值在进入脉动阵列之前已被译码。这一设计决策同时提升了性能与能效：因为类 BERT 模型受片外内存带宽限制 [80]，而 CNN 模型的能耗主要花费在片上缓冲区访问 [13]。

如图 9 所示，脉动阵列中只有边界 PE 访问片上缓冲区。因此，我们只沿边界放置译码器以缓解面积开销。对于输出驻留脉动阵列，输入与权重元素分别从上方与左侧送入 PE（处理单元）阵列。假设阵列规模为 *n* × *n*，我们只需要 2*n* 个而非 *n*² 个译码器，从而摊薄了设计的硬件面积开销。权重驻留脉动阵列的输出张量以高精度存储，因此输入张量只需 *n* 个译码器。

**PE 连接** 要在脉动阵列中使用 ANT PE，需要额外的连线连接相邻 PE。原因在于译码后，一个 *n* 比特 ANT 类型具有两个 *n* 比特二进制数。例如，基于 `float` 的 ANT 类型有一个 *n* 位指数数和一个 *n* 位尾数数，而基于 `int` 的 ANT 类型有一个 *n* 位指数数和一个 *n* 位基整数。不过，我们的评估结果表明，由于 PE 间距离极短，这些额外连线的开销可以忽略不计。

**部件复用** 4 比特基于 `int` 的 ANT MAC 单元使用一个 4 比特加法器和一个移位器分别用于指数相加与乘积移位。这些额外硬件开销可以在混合精度设计中得到缓解。如第 V-D 节所述，8 比特 `int` MAC 需要四个 4 比特 ANT PE 和一个 16 比特加法器。在 8 比特模式下，配备 4 比特 ANT PE 的 *n* × *n* 脉动阵列会转换为配备 8 比特 `int` PE 的 *n*/2 × *n*/2 脉动阵列。从这个意义上讲，我们主张除了脉动阵列之外的译码器外，ANT 不会为混合精度脉动阵列的 PE 引入新部件。

**权重驻留** 与输出驻留类似，我们将输入译码器移到顶部而非内部 PE，如图 9 所示。由于权重元素被预加载到 PE 中，权重可以在预加载之前完成译码。因此，权重译码器只需在每个 PE 内译码并存储译码后的指数与整数。输出驻留的其他优化同样可以类似地使用。

**张量核** 张量核已经支持混合精度。例如，采用 Ampere 架构的 A100 GPU [64] 为 8 比特 `int` 与 4 比特 `int` 分别提供 624 与 1248 TOPS（每秒万亿次运算）。同时，这些 MAC 单元的累加器位宽为 32 比特 `int`。因此，现有张量核只需扩展其 MAC 单元并为两个乘法操作数添加译码器，即可轻松采用 ANT 类型。此外，基于张量核的 ANT 具有对齐的内存访问，不需要对 GPU 的内存层次结构做任何修改。

![图 9：将 ANT 数据类型集成到输出驻留脉动阵列的架构优化。](assets/ant_fig8.png)

*图 9：将 ANT 数据类型集成到输出驻留脉动阵列的架构优化。*

### B. 指令集扩展

ANT 框架为乘加指令引入了新的数据类型。对于基于 `int` 的 ANT，我们有两个新数据类型，即 PoT 与 `flint`。它们具有固定位宽，因此原有的加载/存储指令仍然适用并保持不变。因此，内存子系统无需任何修改。

显然，ANT 也不会破坏卷积（CONV）与全连接（FC）层的原有编程模型。每个 CONV 与 FC 层的具体类型在量化后确定，我们可以用 `flint` 或 PoT 替换原有基于 `int` 的版本来生成相应代码。因此，得益于集成的便利性，我们的 ANT 框架具有广泛的适用性。

---

## VII. 评估

本节从模型精度、性能、面积开销与能效几个方面对 ANT 进行评估。

### A. 方法论

**基线** 我们在 PyTorch [67] 中实现 ANT 量化框架。我们评估了与 ANT 对比的四个基线，包括 BitFusion [73]、OLAccel [66]、BiScaled [43]、AdaFloat [78] 与 GOBO [86]。BitFusion [73] 使用 4 比特与 8 比特 `int` 类型的混合精度。BiScaled [43] 使用两个缩放因子量化张量以覆盖不同范围。我们采用 BiScaled 论文的精度结果，仅综合 6 比特 BiScaled BPE。AdaFloat [78] 需要 8 比特 `float` 来保持原始模型精度。OLAccel 与 GOBO 都属于离群值感知量化。我们将 OLAccel [66] 扩展到基于 Transformer 的模型并进行权重与激活量化。注意，根据原论文，正常值的首层与末层需要 8 比特而非 4 比特。GOBO [86] 仅量化权重，因此我们只在面积与精度指标上与其比较。

**基准测试** 我们同时使用 CNN 与基于 Transformer 的模型，包括表 IV 所列的计算机视觉与自然语言处理任务。我们使用 PyTorch 官方仓库 [67] 的 SOTA 检查点。我们在表 IV 中报告 FP32 的 top-1 精度。使用 ImageNet 数据集 [21] 评估的 CNN 模型包括 VGG-16 [75]、ResNet-18 [41]、ResNet-50 [41] 与 Inception-V3 [77]。对于基于 Transformer 的模型，我们使用 GLUE 数据集套件 [79] 的八个数据集评估 BERT-Base [22]。受篇幅限制，我们仅展示三个数据集（MNLI、CoLA 与 SST-2）的结果，其他数据集结果相近。我们还评估了 ViT（vision transformer）[25]，它是近期出现的 Transformer 模型，在视觉任务上取得了卓越成果。

**微调** 除 BiScaled [43] 外，我们的 ANT 与其他基线均兼容量化感知训练以获得更高精度。为公平比较，我们为所有类型严格设置相同的超参数，包括微调轮数与学习率。所有变量均使用 32 位浮点（FP32）算术运算来模拟量化效果 [42]。我们生成并向计算图中注入可训练的权重与激活量化参数，以微调量化后的权重与激活。为优化截断范围（即等式 (2) 中的缩放因子），我们在反向传播中基于量化框架 PACT [15], [52] 采用直通估计器（STE）[3] 方法。

**加速器实现** 我们用 Verilog RTL 实现第 V 节所述的 ANT 译码器与 PE。我们使用 Synopsys Design Compiler [50] 以 28 nm TSMC 工艺综合这些部件，获得面积与静态/动态功耗估计。我们使用 CACTI [59] 估计存储结构的面积、延迟与功耗。为对 ANT 与其他基线进行端到端性能评估，我们基于 DnnWeaver [72] 开发了周期精确的模拟器。我们使用 DeepScaleTool [71] 将所有设计缩放到 28 nm 工艺以进行等面积（iso-area）比较。

**表 IV：评估模型与数据集详情。**

| | 类型 | CNN | | | Transformer | |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| 模型 | | VGG16 [41] | Res.18 / 50 [41] | Incep.V3 [77] | ViT [25] | BERT [22] |
| 数据集 | | ImageNet [21] | ImageNet [21] | ImageNet [21] | GLUE [79] | GLUE [79] |
| 精度 (%) | | 73.48 | 69.59 / 75.97 | 77.34 | 80.99 | 84.42 (MNLI) |

### B. 量化精度

由于 ANT 使用多种原始数据类型（`flint/int/float/PoT`），我们首先研究每种原始类型对提升量化精度的贡献。

**原始类型组合** 我们研究四种原始数据类型的六种组合。Int 是仅含单一数据类型的组合。两种组合 `int-PoT`（IP）与 `float-int-PoT`（FIP）不含 `flint`，因此只发掘*张量间*自适应性。相应地，我们评估加入 `flint` 并同时发掘*张量内与张量间*自适应性的两种组合：`int-PoT-flint`（IP-F）与 `float-int-PoT-flint`（FIP-F）。`ANT4-8` 使用基于 4 比特 `int` 的 ANT（即 IP-F）与 8 比特 `int` 的混合精度进行精度比较。除 `ANT4-8` 外，所有类型均使用 4 比特量化。在量化指标上，我们使用相对原始 FP32 模型的 MSE 与模型精度损失。图 10 绘制了这些组合在八个 DNN 模型上的量化 MSE；图 11 与图 12 分别展示了它们在微调前、后相对原始高精度模型的精度损失。

![图 10：四种不同原始类型组合（均为 4 比特）的量化 MSE。](assets/ant_fig9.png)

*图 10：四种不同原始类型组合（均为 4 比特）的量化 MSE。*

![图 11：不进行微调时的精度损失。](assets/ant_fig10.png)

*图 11：不进行微调时的精度损失。*

![图 12：微调后的精度损失。](assets/ant_fig11.png)

*图 12：微调后的精度损失。*

**量化 MSE** 对 DNN 模型中的每个张量进行量化时，我们采用第 IV-C 节描述的 ANT 算法选择 MSE 最小的原始数据类型。从图 10 的结果来看，加入更多原始数据类型通常能降低由量化误差造成的精度损失。具体而言，加入 PoT 类型对 NLP 数据集（MNLI、CoLA 与 SST2）上基于 Transformer 的模型至关重要，因为它们具有较大的激活值。而对包括 ViT 在内的视觉任务，PoT 类型的收益较小。加入 `flint` 类型对视觉与 NLP 任务都很重要。最后，我们观察到加入 `float` 对量化误差的影响最小，其作用已被其他原始类型取代。

**精度** 对比图 10、图 11 与图 12，我们发现模型精度损失与量化 MSE 高度相关，且微调在将精度恢复到量化前原始值方面起着关键作用。4 比特 IP-F 与 FIP-F 提供了更多可选数值类型，二者都达到最小精度损失。前者只需要基于 `int` 的 PE，而后者需要基于 `float` 的 PE。我们稍后会展示，ANT 的基于 `float` 的 PE 面积几乎是基于 `int` PE 的 3×。因此，我们选择 IP-F 配置（即 `int-PoT-flint`）作为后续评估的最终 ANT。注意，4 比特 ANT 类型仍无法保持原始模型精度，这印证了我们工作中混合精度的必要性。混合精度 `ANT4-8` 类型在 CNN 模型上可达到原始模型精度，在 ViT 与 BERT 上精度损失小于 1%。我们还观察到，我们提出的 `flint` 数据类型对视觉与 NLP 任务的精度都很重要。同时，PoT 类型对 NLP 任务上基于 Transformer 的模型比视觉任务更重要。

**与 BiScaled 的比较** 我们首先在无微调的情况下，将 ANT 的 IP-F 配置（即 `int-PoT-flint`）的精度与 BiScaled [73] 比较。表 V 展示了 ANT 与 BiScaled 在 6 比特量化、无微调下的结果。我们发现 ANT 的精度远优于 BiScaled，因为 ANT 能够以更多指数域发掘张量间与张量内自适应性。

**表 V：6 比特量化、无微调下 ANT 与 BiScaled 的精度比较。**

| 模型 | ANT | BiScaled | Source |
|:---:|:---:|:---:|:---:|
| AlexNet [49] | **55.85%** | 54.90% | 56.56% |
| VGG16 | **72.80%** | 66.56% | 73.48% |
| ResNet50 | **75.08%** | 70.46% | 75.97% |
| ResNet152 | **77.30%** | 73.41% | 78.25% |

**与 GOBO 的比较** 我们将 ANT 的精度与先前的离群值感知量化工作 GOBO [86] 比较。与同时执行权重和激活量化的 ANT 不同，GOBO 只执行权重量化。为公平比较，表 VI 显示使用 ANT 的仅权重量化达到了相近的精度，而 ANT 的定长特性比 GOBO 的变长编码方案对硬件更友好。

**表 VI：在 MNLI 数据集上对 BERT 使用 ANT 与 GOBO 进行仅权重量化的精度比较。**

| 位宽 | ANT | GOBO | Source |
|:---:|:---:|:---:|:---:|
| 3 比特 | **83.86%** | 83.76%（3.04 比特） | 84.42% |
| 4 比特 | 84.39% | **84.45%**（4.04 比特） | 84.42% |

### C. 面积

根据我们的评估，基于 `float` 的 PE 面积约为基于 `int` PE 的 3×。鉴于二者精度相近，我们为 ANT 加速器选择基于 `int` 的译码器与 PE。我们在表 VII 中比较加速器的面积构成。总体而言，int 译码器对脉动阵列的开销约为 0.2%。在后续评估中，我们将其他加速器缩放到 28 nm 并进行等面积比较。所有加速器具有相同的片上缓冲区配置。

**表 VII：28 nm 工艺下 ANT 与其他基线的配置与面积构成。**

| 架构 | 部件 | 数量 | 核心面积 (mm²) | 缓冲区 |
|:---:|:---|:---:|:---:|:---:|
| ANT | 译码器 (4.9µm²) | 128 | 0.327 | 512 KB / 4.2 mm² |
| ANT | 4 比特 PE (79.57µm²) | 4096 | 0.327 | 512 KB / 4.2 mm² |
| BitFusion | 4 比特 PE | 4096 | 0.326 | 512 KB / 4.2 mm² |
| OLAccel8 | 4 比特与 8 比特 PE | 1152 | 0.320 | 512 KB / 4.2 mm² |
| BiScaled | 6 比特 BPE | 2560 | 0.328 | 512 KB / 4.2 mm² |
| AdaFloat | 8 比特 PE | 896 | 0.327 | 512 KB / 4.2 mm² |

### D. 性能与能耗

我们实现了输出驻留（`ANT-OS`）与权重驻留（`ANT-WS`）两种 ANT。除 BiScaled 外，我们调整混合精度比例，使所有模型在等精度与等面积比较中都接近其原始精度（CNN 损失 < 0.1%，Transformer 损失 < 1%）。我们仅在精度损失不可忽略（> 5%）的 VGG16 与 ResNet50 上比较 BiScaled（如表 V 所示）。由于 AdaFloat [78] 不支持混合精度，我们仅基于 AdaFloat 进行 8 比特量化。图 13 从张量类型比例、归一化延迟与能耗等指标将 ANT 设计与各种基线比较。所有实验的批大小为 64。

**张量类型比例** 图 13 顶部子图比较了不同设计中 4 比特（`flint`、PoT 与 `int`）与 8 比特（`int`）张量的比例。ANT-OS 与 ANT-WS 使用相同的量化算法但不同的微架构，因此它们拥有相同的数据类型比例。通过观察张量比例，我们发现 CNN 模型与视觉 transformer 模型 ViT 选择使用相当比例的 4 比特 `flint` 类型，而 NLP Transformer 模型使用的 4 比特 `flint` 与 PoT 类型比例大致相当。

与先前的混合精度工作 BitFusion [73] 相比，ANT 的 4 比特张量比例大得多，因为其张量间与张量内自适应性使 4 比特 ANT 实现了低得多的量化误差。尤其对 SST-2 上的 BERT，ANT 能以 100% 的 4 比特量化获得原始精度。OLAccel [66] 不是张量级量化，它对张量内不同数值使用变长编码。我们在图中展示其 4 比特与 8 比特数值的逐元素比例。由于其细粒度的逐元素量化，其 4 比特数值比例略高于 ANT，但也带来了大得多的硬件开销且端到端延迟较低。

**性能** 图 13 中部子图比较了不同设计的归一化执行时间，表明 ANT 取得了最佳的延迟性能。我们还发现 ANT-OS 与 ANT-WS 性能非常接近，因为二者的架构差异可以通过分块（tiling）优化缓解 [73]。BitFusion 的 8 比特张量更多，导致其性能更差。尽管 OLAccel 的 4 比特张量比例更高，但它需要额外的离群值控制器（开销显著）来协调正常值与离群值之间的计算。最终，ANT 相对 BitFusion [73]、OLAccel [66]、BiScaled [73] 与 AdaFloat [78] 分别取得平均 2.8×、3.24×、1.48× 与 4× 的加速。

**能耗** 图 13 底部子图比较了不同设计的归一化能耗，包括静态能耗与动态能耗（DRAM、片上缓冲区与核心）。ANT-OS 与 ANT-WS 分别拥有最低与次低能耗。尽管 ANT-WS 性能与 ANT-OS 相近，但 ANT-WS 需要为高精度输出激活进行更多缓冲区访问。因此，ANT-WS 在访问片上缓冲区上花费更多能耗。OLAccel 的能耗低于 BitFusion，因为其 4 比特数值更多，降低了 DRAM 与片上缓冲区的能耗。最终，ANT-OS 相对 BitFusion、OLAccel、BiScaled 与 AdaFloat 分别取得平均 2.53×、1.93×、1.6× 与 3.33× 的能耗降低。

![图 13：不同设计在张量类型比例（上）、归一化延迟（中）与能耗（下）上的比较。](assets/ant_fig12.png)

*图 13：不同设计在张量类型比例（上）、归一化延迟（中）与能耗（下）上的比较。*

### E. ANT 类型选择分析

本小节研究 ANT 中数据类型选择算法（见第 IV-C 节）的有效性。具体而言，我们展示具有多样分布的 DNN 模型中所有权重与激活张量的 MSE。

我们从 ImageNet 上的 ResNet-18（CNN 模型）与 MNLI 数据集上的 BERT-Base（Transformer 模型）收集权重与激活张量。图 14 展示了不同 4 比特数据类型的 MSE 值，全部以 `flint` 归一化。由于 ReLU 函数的作用，我们对 ResNet-18 激活张量采用无符号数值类型，这是 CNN 量化的常见实践 [52], [66], [73], [78]。我们对 ResNet-18 权重张量与 BERT 的所有张量使用有符号类型。图 14 表明 ANT 总是选择最合适的数据类型，即 MSE 最小的类型。注意，有符号 4 比特 `float` 与 PoT 是相同的，因此它们在 ResNet-18 权重 MSE 以及 BERT-Base 权重与激活 MSE 中相互重叠。

我们还通过检查不同张量的分布来验证数据类型选择的合理性。回顾第 II-A 节，选择量化分辨率分布与张量分布相似的数值类型以降低量化误差是自然的做法。对于 CNN 模型，`int` 在第一个卷积层的 MSE 相当低。我们的人工检查显示，第一层更像均匀分布而非高斯分布；对激活张量尤其如此，因为它是原始图像而非特征图。第一层之后，CNN 模型中的张量更接近高斯分布，因此 `flint` 几乎主导了这些层，并具有非常低的 MSE 值。

对于 BERT，我们只收集前两个 Transformer 块作为代表，它们与其余 Transformer 块的趋势相似。BERT 模型的张量分布相对更复杂。其权重张量同时呈现类均匀与类高斯分布，因此 `int` 与 `flint` 都被选中。另一方面，激活张量存在显著离群值，因此更偏好 PoT 或 `float`。

![图 14：以 flint 归一化的数值类型（4 比特）均方误差（MSE）结果。](assets/ant_fig13.png)

*图 14：以 `flint` 归一化的数值类型（4 比特）均方误差（MSE）结果。*

---

## VIII. 相关工作

本节介绍 DNN 加速、稀疏加速器与低比特量化加速器方面的相关工作。

**DNN 加速** 为高效加速 DNN 模型，研究者提出了多种硬件与软件方案。在硬件加速方面，所提出的架构为适配 DNN 模型的计算特征而量身定制，利用规则的访问模式、高数据复用与巨大的并行性来节省控制逻辑的面积与延迟 [12], [14], [27], [28], [30], [36], [37], [51], [68], [69], [88], [97]。在这些硬件加速器中，权重或数据流经多个阶段以最大化复用，例如脉动阵列 [26], [46] 及其他空间架构 [13], [62], [85], [91]。现代 GPU 已经部署了对 SIMD 友好的矩阵-矩阵乘法（GEMM）加速器，如张量核 [64]。

在软件加速方面，工作主要集中于编译与调度优化。为充分利用硬件资源，研究者提出了各种自动化编译器或图优化器，以在不同硬件上寻找最优实现 [11], [44], [92], [93], [98]。研究者还提出了各种调度技术 [9], [10], [16], [19], [20], [54], [55], [56], [84] 来管理资源使用、任务排队、运行时批处理等。

**稀疏 DNN 加速器** 面对 DNN 模型不断增长的计算需求，利用算法与硬件协同设计至关重要。研究者提出了剪枝与量化方法来利用 DNN 的冗余特性。剪枝指移除 DNN 层的部分权重、输入甚至输出，得到模型规模缩减的稀疏模型。然而，稀疏模型包含不规则的内存访问，可能抵消稀疏性的收益。为克服这一挑战，设计面向稀疏性优化的算法与硬件架构十分重要 [1], [31], [32], [33], [34], [39], [69], [70], [82], [90], [96], [99]。

**量化加速器** DNN 模型量化利用了如下洞见：DNN 推理不需要 FP32 等高精度表示，且与模型剪枝正交。它使用较窄的位宽来降低内存与计算需求。定长数值编码便于架构集成，因为它只需要处理单元设计，例如 FP16、INT8 甚至 INT4 [46], [64], [66], [73], [76], [86]，以及 BF16 [46]、TF32 [64] 与 Posit [38]。Posit 是一种通用数据类型，是 IEEE 754 [48] 的潜在替代品。它对 regime 位使用变长编码以扩展指数范围。我们提出的 `flint` 与 Posit 的不同之处在于：`flint` 没有 regime 位，并具有基于 `float` 或 `int` 类型的高效编解码过程。

BitFusion [73] 与 DRQ [76] 分别通过低比特 PE 的空域与时域组合支持不同位宽。还有离群值感知量化加速器设计，如 OLAccel [66]、DRQ [76] 与 GOBO [86]，它们更为激进，需要大量的架构修改。此外，这些离群值感知量化加速器的计算与内存访问不对齐，导致收益受限。相比之下，我们的工作提供了自适应数值数据类型，提供低比特定长数值表示，因而也易于架构集成。

**量化方法** 在本工作中，我们使用两种流行的量化方法，即量化感知训练（QAT）[37], [42], [83], [100] 与训练后量化（PTQ）[35], [37], [42], [83], [100]。QAT 需要微调以恢复模型精度，而 PTQ 利用约束优化等启发式方法避免微调。

---

## IX. 结论

在本工作中，我们提出了一种新颖的复合数据类型 ANT，用于实现加速 DNN 模型的低比特量化。其关键洞见是：使数据类型适应张量内数值的重要性以及不同张量的数值分布。对于张量内自适应性，我们提出 `flint`——一种结合 `int`（为重要数值区间保持高精度）与 `float`（保持大数值范围）优点的新数据类型。对于张量间自适应性，我们提出复合的 ANT 类型，根据每个张量的分布为其选择数据类型（如 `int/flint/PoT`）。我们为 ANT 设计了统一的处理单元架构，并展示了它与现有 DNN 加速器集成的便利性。我们的设计相比最先进的量化加速器实现了 2.8× 的延迟降低与 2.5× 的能效提升。

---

## 致谢

本工作受国家重点研发计划（Grant 2021ZD0110104）与国家自然科学基金（NSFC，U21B2017、62072297、61832006）资助。作者感谢匿名评审者为改进本工作提出的建设性意见。同时感谢 Tailong Wangliu、Weiming Hu 与 Yuxian Qiu 的技术支持与有益讨论。

---

## 附录

### A. 摘要

我们的实验包含两大部分：DNN 模型精度的评估与 ANT 模拟器的性能评估。

我们使用图像分类与 NLP 模型评估结果。图像分类任务包括五个模型：VGG16、ResNet18、ResNet50、Inception-V3 与 ViT。NLP 任务采用 BERT 模型及三个数据集：MNLI、CoLA 与 SST-2。我们提供所有模型的微调源代码以测量精度。然而，完成微调过程可能需要数十小时。因此，我们提供检查点（checkpoint）用于图像分类模型的快速评估，可在一小时内完成。在性能测量方面，我们使用六种模拟器配置评估所有模型。在所有实验中，我们在配备 NVIDIA A100 GPU 的 Ubuntu 服务器以及多台配备四块 NVIDIA A10 GPU 的服务器上按实验设置运行这些模型，用于分布式微调。

### B. 产物检查清单（元信息）

- **编译：** NVCC 11.3、GCC 7.5.0。
- **模型：** VGG-16、ResNet-18、ResNet-50、Inception-V3、ViT 与 BERT-Base。
- **数据集：** ImageNet 与 GLUE 数据集。
- **运行环境：** Ubuntu 18.04.5 LTS、CUDA 11.3 与 PyTorch 1.11。
- **硬件：** 一台配备 x86 处理器与 NVIDIA A100 GPU 的服务器，以及一台配备四块 NVIDIA A10 GPU 的服务器。
- **输出：** 模型精度、模拟器能耗与性能。
- **所需磁盘空间（约）？：** 20GB。
- **准备工作流所需时间（约）？：** 准备环境约需 30 分钟。
- **完成实验所需时间（约）？：** 在配备 GPU 的服务器上执行所有实验约需 50 小时。使用检查点的快速评估只需一小时。
- **公开可用：** 我们的框架在 GitHub 上公开：<https://github.com/clevercool/ANT_Micro22>。
- **代码许可证：** Apache-2.0。
- **数据许可证：** 数据集通过其原始许可条款公开提供。
- **存档：** <https://doi.org/10.5281/zenodo.7002114>。

### C. 描述

1. **获取方式：** 源代码存档于 <https://doi.org/10.5281/zenodo.7002114>。建议访问我们的 GitHub 仓库获取最新版本：<https://github.com/clevercool/ANT_Micro22>。
2. **硬件依赖：** 我们使用两类服务器配置微调 DNN 模型：一台服务器配备单块 NVIDIA A100（40GB）GPU；另一台服务器配备四块 NVIDIA A10（24GB）GPU 用于分布式微调。
3. **软件依赖：** 实验依赖以下软件组件。
   - Ubuntu 18.04.5 LTS
   - Python 3.8
   - PyTorch 1.11
   - Andconda 4.10.1
   - GCC 7.5.0
   - CUDA 11.3
   - Cacti 7.0
4. **数据集与模型：** 使用 ImageNet 数据集 [21] 评估的图像分类模型包括 VGG16 [75]、ResNet-18 [41]、ResNet-50 [41]、Inception-V3 [77] 与 ViT（vision transformer）[25]。对于 NLP 模型，我们使用 GLUE 数据集套件 [79] 评估 BERT-Base [22]。受篇幅限制，我们仅展示三个数据集（MNLI、CoLA 与 SST-2）的结果。

### D. 安装

我们提供文档完善的 README 文件，详细介绍每个实验的安装说明：<https://github.com/clevercool/ANT_Micro22>。

### E. 评估与预期结果

我们的实验包含两大部分：DNN 模型精度的评估与 ANT 模拟器的性能评估。

- 目录 `ant_quantization` 包含基于 PyTorch 的 ANT 框架，用于 DNN 模型精度评估。
- 目录 `ant_simulator` 包含 ANT 模拟器的性能与能耗评估。

要运行实验，你可以按照 README 文件使用各目录中的脚本。我们还在 README 文件中发布了图 12、图 13 与表 V 的所有预期结果。

### F. 方法论

提交、评审与认证方法论：

- <https://www.acm.org/publications/policies/artifact-review-badging>
- <http://cTuning.org/ae/submission-20201122.html>
- <http://cTuning.org/ae/reviewing-20201122.html>

---

## 参考文献

> 注：按照学术惯例，参考文献保留英文原文，与原论文一致。

[1] J. Albericio, P. Judd, T. Hetherington, T. Aamodt, N. E. Jerger, and A. Moshovos, “Cnvlutin: Ineffectual-neuron-free deep neural network computing,” ACM SIGARCH Computer Architecture News, vol. 44, no. 3, pp. 1–13, 2016.
[2] R. Banner, Y. Nahshan, and D. Soudry, “Post training 4-bit quantization of convolutional networks for rapid-deployment,” Advances in Neural Information Processing Systems, vol. 32, 2019.
[3] Y. Bengio, N. Léonard, and A. Courville, “Estimating or propagating gradients through stochastic neurons for conditional computation,” arXiv preprint arXiv:1308.3432, 2013.
[4] A. Bhandare, V. Sripathi, D. Karkada, V. Menon, S. Choi, K. Datta, and V. Saletore, “Efficient 8-bit quantization of transformer neural machine language translation model,” arXiv preprint arXiv:1906.00532, 2019.
[5] T. Brown, B. Mann, N. Ryder, M. Subbiah, J. D. Kaplan, P. Dhariwal, A. Neelakantan, P. Shyam, G. Sastry, A. Askell et al., “Language models are few-shot learners,” Advances in neural information processing systems, vol. 33, pp. 1877– 1901, 2020.
[6] Y. Cai, Z. Yao, Z. Dong, A. Gholami, M. W. Mahoney, and K. Keutzer, “Zeroq: A novel zero shot quantization framework,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2020, pp. 13 169– 13 178.
[7] Z. Cai and N. Vasconcelos, “Rethinking differentiable search for mixed-precision neural networks,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2020, pp. 2349–2358.
[8] S. Chakradhar, M. Sankaradas, V. Jakkula, and S. Cadambi, “A dynamically configurable coprocessor for convolutional neural networks,” in Proceedings of the 37th annual international symposium on Computer architecture, 2010, pp. 247–257.
[9] Q. Chen, H. Yang, M. Guo, R. S. Kannan, J. Mars, and L. Tang, “Prophet: Precise qos prediction on non-preemptive accelerators to improve utilization in warehouse-scale computers,” in Proceedings of the Twenty-Second International Conference on Architectural Support for Programming Languages and Operating Systems, ASPLOS 2017, Xi’an, China, April 8-12, 2017. ACM, 2017, pp. 17–32.
[10] Q. Chen, H. Yang, J. Mars, and L. Tang, “Baymax: Qos awareness and increased utilization for non-preemptive accelerators in warehouse scale computers,” in Proceedings of the Twenty-First International Conference on Architectural Support for Programming Languages and Operating Systems, ASPLOS 2016, Atlanta, GA, USA, April 2-6, 2016. ACM, 2016, pp. 681–696.
[11] T. Chen, T. Moreau, Z. Jiang, L. Zheng, E. Q. Yan, H. Shen, M. Cowan, L. Wang, Y. Hu, L. Ceze, C. Guestrin, and A. Krishnamurthy, “TVM: an automated end-to-end optimizing compiler for deep learning,” in 13th USENIX Symposium on Operating Systems Design and Implementation, OSDI 2018, Carlsbad, CA, USA, October 8-10, 2018. USENIX Association, 2018, pp. 578–594.
[12] T. Chen, Z. Du, N. Sun, J. Wang, C. Wu, Y. Chen, and O. Temam, “Diannao: A small-footprint high-throughput accelerator for ubiquitous machine-learning,” ACM SIGARCH Computer Architecture News, vol. 42, no. 1, pp. 269–284, 2014.
[13] Y.-H. Chen, T. Krishna, J. S. Emer, and V. Sze, “Eyeriss: An energy-efficient reconfigurable accelerator for deep convolutional neural networks,” IEEE journal of solid-state circuits, vol. 52, no. 1, pp. 127–138, 2016.
[14] Y. Chen, T. Luo, S. Liu, S. Zhang, L. He, J. Wang, L. Li, T. Chen, Z. Xu, N. Sun et al., “Dadiannao: A machinelearning supercomputer,” in 2014 47th Annual IEEE/ACM International Symposium on Microarchitecture. IEEE, 2014, pp. 609–622.
[15] J. Choi, Z. Wang, S. Venkataramani, P. I.-J. Chuang, V. Srinivasan, and K. Gopalakrishnan, “Pact: Parameterized clipping activation for quantized neural networks,” arXiv preprint arXiv:1805.06085, 2018.
[16] Y. Choi, Y. Kim, and M. Rhu, “Lazy batching: An slaaware batching system for cloud machine learning inference,” in IEEE International Symposium on High-Performance Computer Architecture, HPCA 2021, Seoul, South Korea, February 27 - March 3, 2021. IEEE, 2021, pp. 493–506.
[17] Y. Choukroun, E. Kravchik, F. Yang, and P. Kisilev, “Lowbit quantization of neural networks for efficient inference,” in 2019 IEEE/CVF International Conference on Computer Vision Workshop (ICCVW). IEEE, 2019, pp. 3009–3018.
[18] K. Chowdhary, “Natural language processing,” Fundamentals of artificial intelligence, pp. 603–649, 2020.
[19] W. Cui, M. Wei, Q. Chen, X. Tang, J. Leng, L. Li, and M. Guo, “Ebird: Elastic batch for improving responsiveness and throughput of deep learning services,” in 37th IEEE International Conference on Computer Design, ICCD 2019, Abu Dhabi, United Arab Emirates, November 17-20, 2019. IEEE, 2019, pp. 497–505. [Online]. Available: https://doi.org/10.1109/ICCD46524.2019.00075
[20] W. Cui, H. Zhao, Q. Chen, H. Wei, Z. Li, D. Zeng, C. Li, and M. Guo, “DVABatch: Diversity-aware Multi-Entry Multi-Exit batching for efficient processing of DNN services on GPUs,” in 2022 USENIX Annual Technical Conference (USENIX ATC 22), 2022, pp. 183–198.
[21] J. Deng, W. Dong, R. Socher, L.-J. Li, K. Li, and L. FeiFei, “Imagenet: A large-scale hierarchical image database,” in 2009 IEEE conference on computer vision and pattern recognition. Ieee, 2009, pp. 248–255.
[22] J. Devlin, M.-W. Chang, K. Lee, and K. Toutanova, “Bert: Pre-training of deep bidirectional transformers for language understanding,” arXiv preprint arXiv:1810.04805, 2018.
[23] Z. Dong, Z. Yao, D. Arfeen, A. Gholami, M. W. Mahoney, and K. Keutzer, “Hawq-v2: Hessian aware trace-weighted quantization of neural networks,” Advances in neural information processing systems, vol. 33, pp. 18 518–18 529, 2020.
[24] Z. Dong, Z. Yao, A. Gholami, M. W. Mahoney, and K. Keutzer, “Hawq: Hessian aware quantization of neural networks with mixed-precision,” in Proceedings of the IEEE/CVF International Conference on Computer Vision, 2019, pp. 293–302.
[25] A. Dosovitskiy, L. Beyer, A. Kolesnikov, D. Weissenborn, X. Zhai, T. Unterthiner, M. Dehghani, M. Minderer, G. Heigold, S. Gelly et al., “An image is worth 16x16 words: Transformers for image recognition at scale,” arXiv preprint arXiv:2010.11929, 2020.
[26] Z. Du, R. Fasthuber, T. Chen, P. Ienne, L. Li, T. Luo, X. Feng, Y. Chen, and O. Temam, “Shidiannao: Shifting vision processing closer to the sensor,” in Proceedings of the 42nd Annual International Symposium on Computer Architecture, 2015, pp. 92–104.
[27] Y. Gan, Y. Qiu, L. Chen, J. Leng, and Y. Zhu, “Lowlatency proactive continuous vision,” in Proceedings of the ACM International Conference on Parallel Architectures and Compilation Techniques, 2020, pp. 329–342.
[28] Y. Gan, Y. Qiu, J. Leng, M. Guo, and Y. Zhu, “Ptolemy: Architecture support for robust deep learning,” in 2020 53rd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO). IEEE, 2020, pp. 241–255.
[29] A. Gholami, Z. Yao, S. Kim, M. W. Mahoney, and K. Keutzer, “Ai and memory wall,” RiseLab Medium Post, 2021.
[30] V. Gokhale, J. Jin, A. Dundar, B. Martini, and E. Culurciello, “A 240 g-ops/s mobile coprocessor for deep neural networks,” in Proceedings of the IEEE conference on computer vision and pattern recognition workshops, 2014, pp. 682–687.
[31] Y. Guan, J. Leng, C. Li, Q. Chen, and M. Guo, “How far does bert look at: Distance-based clustering and analysis of bert 0 s attention,” arXiv preprint arXiv:2011.00943, 2020.
[32] Y. Guan, Z. Li, J. Leng, Z. Lin, and M. Guo, “Transkimmer: Transformer learns to layer-wise skim,” arXiv preprint arXiv:2205.07324, 2022.
[33] Y. Guan, Z. Li, Z. Lin, Y. Zhu, J. Leng, and M. Guo, “Block-skim: Efficient question answering for transformer,” in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 36, no. 10, 2022, pp. 10 710–10 719.
[34] C. Guo, B. Y. Hsueh, J. Leng, Y. Qiu, Y. Guan, Z. Wang, X. Jia, X. Li, M. Guo, and Y. Zhu, “Accelerating sparse dnn models without hardware-support via tile-wise sparsity,” in SC20: International Conference for High Performance Computing, Networking, Storage and Analysis. IEEE, 2020, pp. 1–15.
[35] C. Guo, Y. Qiu, J. Leng, X. Gao, C. Zhang, Y. Liu, F. Yang, Y. Zhu, and M. Guo, “SQuant: On-the-fly data-free quantization via diagonal hessian approximation,” in International Conference on Learning Representations, 2022. [Online]. Available: https://openreview.net/forum?id= JXhROKNZzOc
[36] C. Guo, Y. Zhou, J. Leng, Y. Zhu, Z. Du, Q. Chen, C. Li, B. Yao, and M. Guo, “Balancing Efficiency and Flexibility for DNN Acceleration via Temporal GPU-Systolic Array Integration,” in 2020 57th ACM/IEEE Design Automation Conference (DAC), 2020, pp. 1–6.
[37] S. Gupta, A. Agrawal, K. Gopalakrishnan, and P. Narayanan, “Deep learning with limited numerical precision,” in International conference on machine learning. PMLR, 2015, pp. 1737–1746.
[38] J. L. Gustafson and I. T. Yonemoto, “Beating floating point at its own game: Posit arithmetic,” Supercomputing frontiers and innovations, vol. 4, no. 2, pp. 71–86, 2017.
[39] S. Han, H. Mao, and W. J. Dally, “Deep compression: Compressing deep neural networks with pruning, trained quantization and huffman coding,” arXiv preprint arXiv:1510.00149, 2015.
[40] S. Han, J. Pool, J. Tran, and W. J. Dally, “Learning both weights and connections for efficient neural networks,” arXiv preprint arXiv:1506.02626, 2015.
[41] K. He, X. Zhang, S. Ren, and J. Sun, “Deep residual learning for image recognition,” in Proceedings of the IEEE conference on computer vision and pattern recognition, 2016, pp. 770–778.
[42] B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko, “Quantization and training of neural networks for efficient integer-arithmetic-only inference,” in Proceedings of the IEEE conference on computer vision and pattern recognition, 2018, pp. 2704–2713.
[43] S. Jain, S. Venkataramani, V. Srinivasan, J. Choi, K. Gopalakrishnan, and L. Chang, “Biscaled-dnn: Quantizing longtailed datastructures with two scale factors for deep neural networks,” in 2019 56th ACM/IEEE Design Automation Conference (DAC). IEEE, 2019, pp. 1–6.
[44] Z. Jia, O. Padon, J. J. Thomas, T. Warszawski, M. Zaharia, and A. Aiken, “TASO: optimizing deep learning computation with automatic generation of graph substitutions,” in Proceedings of the 27th ACM Symposium on Operating Systems Principles (SOSP). ACM, 2019, pp. 47–62.
[45] M. A. Joshi, Digital image processing: An algorithmic approach. PHI Learning Pvt. Ltd., 2018.
[46] N. P. Jouppi, C. Young, N. Patil, D. Patterson, G. Agrawal, R. Bajwa, S. Bates, S. Bhatia, N. Boden, A. Borchers et al., “In-datacenter performance analysis of a tensor processing unit,” in Proceedings of the 44th annual international symposium on computer architecture, 2017, pp. 1–12.
[47] S. Jung, C. Son, S. Lee, J. Son, J.-J. Han, Y. Kwak, S. J. Hwang, and C. Choi, “Learning to quantize deep networks by optimizing quantization intervals with task loss,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2019, pp. 4350–4359.
[48] W. Kahan, “Ieee standard 754 for binary floating-point arithmetic,” Lecture Notes on the Status of IEEE, vol. 754, no. 94720-1776, p. 11, 1996.
[49] A. Krizhevsky, I. Sutskever, and G. E. Hinton, “Imagenet classification with deep convolutional neural networks,” Advances in neural information processing systems, vol. 25, pp. 1097–1105, 2012.
[50] P. Kurup and T. Abbasi, Logic synthesis using Synopsys®. Springer Science & Business Media, 2012.
[51] J. Leng, A. Buyuktosunoglu, R. Bertran, P. Bose, Q. Chen, M. Guo, and V. J. Reddi, “Asymmetric resilience: Exploiting task-level idempotency for transient error recovery in accelerator-based systems,” in 2020 IEEE International Symposium on High Performance Computer Architecture (HPCA). IEEE, 2020, pp. 44–57.
[52] Y. Li, X. Dong, and W. Wang, “Additive powers-of-two quantization: An efficient non-uniform discretization for neural networks,” arXiv preprint arXiv:1909.13144, 2019.
[53] Y. Li, M. Shen, J. Ma, Y. Ren, M. Zhao, Q. Zhang, R. Gong, F. Yu, and J. Yan, “Mqbench: Towards reproducible and deployable model quantization benchmark,” arXiv preprint arXiv:2111.03759, 2021.
[54] Z. Liu, J. Leng, Z. Zhang, Q. Chen, C. Li, and M. Guo, “VELTAIR: towards high-performance multi-tenant deep learning services via adaptive compilation and scheduling,” in ASPLOS ’22: 27th ACM International Conference on Architectural Support for Programming Languages and Operating Systems, Lausanne, Switzerland, 28 February 2022 - 4 March 2022, B. Falsafi, M. Ferdman, S. Lu, and T. F. Wenisch, Eds. ACM, 2022, pp. 388–401. [Online]. Available: https://doi.org/10.1145/3503222.3507752
[55] D. Lo, L. Cheng, R. Govindaraju, P. Ranganathan, and C. Kozyrakis, “Heracles: improving resource efficiency at scale,” in Proceedings of the 42nd Annual International Symposium on Computer Architecture (ISCA), 2015.
[56] J. Mars, L. Tang, R. Hundt, K. Skadron, and M. L. Soffa, “Bubble-up: increasing utilization in modern warehouse scale computers via sensible co-locations,” in IEEE/ACM International Symposium on Microarchitecture (MICRO), 2011.
[57] P. Micikevicius, S. Narang, J. Alben, G. Diamos, E. Elsen, D. Garcia, B. Ginsburg, M. Houston, O. Kuchaiev, G. Venkatesh, and H. Wu, “Mixed precision training,” in International Conference on Learning Representations, 2018.
[58] D. Miyashita, E. H. Lee, and B. Murmann, “Convolutional neural networks using logarithmic data representation,” arXiv preprint arXiv:1603.01025, 2016.
[59] N. Muralimanohar, R. Balasubramonian, and N. P. Jouppi, “Cacti 6.0: A tool to model large caches,” HP laboratories, vol. 27, p. 28, 2009.
[60] M. Nagel, R. A. Amjad, M. Van Baalen, C. Louizos, and T. Blankevoort, “Up or down? adaptive rounding for post-training quantization,” in International Conference on Machine Learning. PMLR, 2020, pp. 7197–7206.
[61] M. Nagel, M. Fournarakis, R. A. Amjad, Y. Bondarenko, M. van Baalen, and T. Blankevoort, “A white paper on neural network quantization,” arXiv preprint arXiv:2106.08295, 2021.
[62] A. V. Nori, R. Bera, S. Balachandran, J. Rakshit, O. J. Omer, A. Abuhatzera, B. Kuttanna, and S. Subramoney, “Reduct: Keep it close, keep it cool!: Efficient scaling of dnn inference on multi-core cpus with near-cache compute,” in 2021 ACM/IEEE 48th Annual International Symposium on Computer Architecture (ISCA). IEEE, 2021, pp. 167–180.
[63] NVIDIA, “Tensorrt: A c++ library for high performance inference on nvidia gpus and deep learning accelerators,” https://github.com/NVIDIA/TensorRT, accessed: 2021-04-27.
[64] Nvidia, “Nvidia a100 tensor core architecture,” in Technical report. NVIDIA, 2020.
[65] V. G. Oklobdzija, “An algorithmic and novel design of a leading zero detector circuit: Comparison with logic synthesis,” IEEE Transactions on Very Large Scale Integration (VLSI) Systems, vol. 2, no. 1, pp. 124–128, 1994.
[66] E. Park, D. Kim, and S. Yoo, “Energy-efficient neural network accelerator based on outlier-aware low-precision computation,” in 2018 ACM/IEEE 45th Annual International Symposium on Computer Architecture (ISCA). IEEE, 2018, pp. 688–698.
[67] A. Paszke, S. Gross, F. Massa, A. Lerer, J. Bradbury, G. Chanan, T. Killeen, Z. Lin, N. Gimelshein, L. Antiga et al., “Pytorch: An imperative style, high-performance deep learning library,” Advances in neural information processing systems, vol. 32, pp. 8026–8037, 2019.
[68] M. Peemen, A. A. Setio, B. Mesman, and H. Corporaal, “Memory-centric accelerator design for convolutional neural networks,” in 2013 IEEE 31st International Conference on Computer Design (ICCD). IEEE, 2013, pp. 13–19.
[69] E. Qin, A. Samajdar, H. Kwon, V. Nadella, S. Srinivasan, D. Das, B. Kaul, and T. Krishna, “Sigma: A sparse and irregular gemm accelerator with flexible interconnects for dnn training,” in 2020 IEEE International Symposium on High Performance Computer Architecture (HPCA). IEEE, 2020, pp. 58–70.
[70] Y. Qiu, J. Leng, C. Guo, Q. Chen, C. Li, M. Guo, and Y. Zhu, “Adversarial defense through network profiling based path extraction,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), June 2019.
[71] S. Sarangi and B. Baas, “Deepscaletool: A tool for the accurate estimation of technology scaling in the deepsubmicron era,” in 2021 IEEE International Symposium on Circuits and Systems (ISCAS). IEEE, 2021, pp. 1–5.
[72] H. Sharma, J. Park, D. Mahajan, E. Amaro, J. K. Kim, C. Shao, A. Mishra, and H. Esmaeilzadeh, “From highlevel deep neural models to fpgas,” in 2016 49th Annual IEEE/ACM International Symposium on Microarchitecture (MICRO). IEEE, 2016, pp. 1–12.
[73] H. Sharma, J. Park, N. Suda, L. Lai, B. Chau, V. Chandra, and H. Esmaeilzadeh, “Bit fusion: Bit-level dynamically composable architecture for accelerating deep neural network,” in 2018 ACM/IEEE 45th Annual International Symposium on Computer Architecture (ISCA). IEEE, 2018, pp. 764–775.
[74] S. Shen, Z. Dong, J. Ye, L. Ma, Z. Yao, A. Gholami, M. W. Mahoney, and K. Keutzer, “Q-bert: Hessian based ultra low precision quantization of bert,” in Proceedings of the AAAI Conference on Artificial Intelligence, vol. 34, no. 05, 2020, pp. 8815–8821.
[75] K. Simonyan and A. Zisserman, “Very deep convolutional networks for large-scale image recognition,” arXiv preprint arXiv:1409.1556, 2014.
[76] Z. Song, B. Fu, F. Wu, Z. Jiang, L. Jiang, N. Jing, and X. Liang, “Drq: dynamic region-based quantization for deep neural network acceleration,” in 2020 ACM/IEEE 47th Annual International Symposium on Computer Architecture (ISCA). IEEE, 2020, pp. 1010–1021.
[77] C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, “Rethinking the inception architecture for computer vision,” in Proceedings of the IEEE conference on computer vision and pattern recognition, 2016, pp. 2818–2826.
[78] T. Tambe, E.-Y. Yang, Z. Wan, Y. Deng, V. J. Reddi, A. Rush, D. Brooks, and G.-Y. Wei, “Algorithm-hardware co-design of adaptive floating-point encodings for resilient deep learning inference,” in 2020 57th ACM/IEEE Design Automation Conference (DAC). IEEE, 2020, pp. 1–6.
[79] A. Wang, A. Singh, J. Michael, F. Hill, O. Levy, and S. R. Bowman, “Glue: A multi-task benchmark and analysis platform for natural language understanding,” arXiv preprint arXiv:1804.07461, 2018.
[80] H. Wang, Z. Zhang, and S. Han, “Spatten: Efficient sparse attention architecture with cascade token and head pruning,” in 2021 IEEE International Symposium on High-Performance Computer Architecture (HPCA). IEEE, 2021, pp. 97–110.
[81] K. Wang, Z. Liu, Y. Lin, J. Lin, and S. Han, “Haq: Hardwareaware automated quantization with mixed precision,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2019, pp. 8612–8620.
[82] Y. Wang, C. Zhang, Z. Xie, C. Guo, Y. Liu, and J. Leng, “Dual-side sparse tensor core,” in 2021 ACM/IEEE 48th Annual International Symposium on Computer Architecture (ISCA). IEEE, 2021, pp. 1083–1095.
[83] Z. Wang, J. Lu, C. Tao, J. Zhou, and Q. Tian, “Learning channel-wise interactions for binary convolutional neural networks,” in Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2019, pp. 568– 577.
[84] H. Yang, A. D. Breslow, J. Mars, and L. Tang, “Bubble-flux: precise online qos management for increased utilization in warehouse scale computers,” in The 40th Annual International Symposium on Computer Architecture (ISCA), 2013.
[85] G. Yuan, P. Behnam, Z. Li, A. Shafiee, S. Lin, X. Ma, H. Liu, X. Qian, M. N. Bojnordi, Y. Wang et al., “Forms: finegrained polarized reram-based in-situ computation for mixedsignal dnn accelerator,” in 2021 ACM/IEEE 48th Annual International Symposium on Computer Architecture (ISCA). IEEE, 2021, pp. 265–278.
[86] A. H. Zadeh, I. Edo, O. M. Awad, and A. Moshovos, “Gobo: Quantizing attention-based nlp models for low latency and energy efficient inference,” in 2020 53rd Annual IEEE/ACM International Symposium on Microarchitecture (MICRO). IEEE, 2020, pp. 811–824.
[87] O. Zafrir, G. Boudoukh, P. Izsak, and M. Wasserblat, “Q8bert: Quantized 8bit bert,” in 2019 Fifth Workshop on Energy Efficient Machine Learning and Cognitive ComputingNeurIPS Edition (EMC2-NIPS). IEEE, 2019, pp. 36–39.
[88] C. Zhang, P. Li, G. Sun, Y. Guan, B. Xiao, and J. Cong, “Optimizing fpga-based accelerator design for deep convolutional neural networks,” in Proceedings of the 2015 ACM/SIGDA international symposium on field-programmable gate arrays, 2015, pp. 161–170.
[89] D. Zhang, J. Yang, D. Ye, and G. Hua, “Lq-nets: Learned quantization for highly accurate and compact deep neural networks,” in Proceedings of the European conference on computer vision (ECCV), 2018, pp. 365–382.
[90] S. Zhang, Z. Du, L. Zhang, H. Lan, S. Liu, L. Li, Q. Guo, T. Chen, and Y. Chen, “Cambricon-x: An accelerator for sparse neural networks,” in 2016 49th Annual IEEE/ACM International Symposium on Microarchitecture (MICRO). IEEE, 2016, pp. 1–12.
[91] Y. Zhao, Z. Du, Q. Guo, S. Liu, L. Li, Z. Xu, T. Chen, and Y. Chen, “Cambricon-f: machine learning computers with
[92] L. Zheng, C. Jia, M. Sun, Z. Wu, C. H. Yu, A. HajAli, Y. Wang, J. Yang, D. Zhuo, K. Sen, J. E. Gonzalez, and I. Stoica, “Ansor: Generating high-performance tensor programs for deep learning,” in 14th USENIX Symposium on Operating Systems Design and Implementation (OSDI), 2020.
[93] S. Zheng, Y. Liang, S. Wang, R. Chen, and K. Sheng, “Flextensor: An automatic schedule exploration and optimization framework for tensor computation on heterogeneous system,” in Architectural Support for Programming Languages and Operating Systems, Lausanne (ASPLOS), 2020. fractal von neumann architecture,” in Proceedings of the 46th International Symposium on Computer Architecture, 2019, pp. 788–801.
[94] A. Zhou, A. Yao, Y. Guo, L. Xu, and Y. Chen, “Incremental network quantization: Towards lossless cnns with lowprecision weights,” arXiv preprint arXiv:1702.03044, 2017.
[95] S. Zhou, Y. Wu, Z. Ni, X. Zhou, H. Wen, and Y. Zou, “Dorefanet: Training low bitwidth convolutional neural networks with low bitwidth gradients,” arXiv preprint arXiv:1606.06160, 2016.
[96] X. Zhou, Z. Du, Q. Guo, S. Liu, C. Liu, C. Wang, X. Zhou, L. Li, T. Chen, and Y. Chen, “Cambricon-s: Addressing irregularity in sparse neural networks through a cooperative software/hardware approach,” in 2018 51st Annual IEEE/ACM International Symposium on Microarchitecture (MICRO). IEEE, 2018, pp. 15–28.
[97] Y. Zhou, M. Yang, C. Guo, J. Leng, Y. Liang, Q. Chen, M. Guo, and Y. Zhu, “Characterizing and demystifying the implicit convolution algorithm on commercial matrixmultiplication accelerators,” in 2021 IEEE International Symposium on Workload Characterization (IISWC). IEEE, 2021, pp. 214–225.
[98] H. Zhu, R. Wu, Y. Diao, S. Ke, H. Li, C. Zhang, J. Xue, L. Ma, Y. Xia, W. Cui, F. Yang, M. Yang, L. Zhou, A. Cidon, and G. Pekhimenko, “ROLLER: Fast and efficient tensor compilation for deep learning,” in 16th USENIX Symposium on Operating Systems Design and Implementation (OSDI 22), 2022, pp. 233–248.
[99] M. Zhu, T. Zhang, Z. Gu, and Y. Xie, “Sparse tensor core: Algorithm and hardware co-design for vector-wise sparse neural networks on modern gpus,” in Proceedings of the 52nd Annual IEEE/ACM International Symposium on Microarchitecture, 2019, pp. 359–371.
[100] B. Zhuang, M. Tan, J. Liu, L. Liu, I. Reid, and C. Shen, “Effective training of convolutional neural networks with low-bitwidth weights and activations,” IEEE Transactions on Pattern Analysis and Machine Intelligence, 2021.
