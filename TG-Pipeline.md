# OneForAll (OFA) 六大任务推理计算全流程解析

> **适用范围**：`Cora Node`、`Cora Link`、`PubMed Node`、`PubMed Link`、`Arxiv`、`WN18RR` 六大端到端（E2E）任务的**推理（Inference）**全流程。  
> **默认配置**：文本编码器采用 **Sentence-BERT**（`multi-qa-distilbert-cos-v1`，768 维），图主干网络采用 **RGCN**（`RGCNEdgeConv`）或 **RGAT**（`RGATEdgeConv`）。  
> **文档目标**：剥离仓库中高度耦合的多重继承与动态字典分发，以**论文引言级的直白语言 + 一眼看懂的展开式算子伪代码**，完整还原从原始数据到最终预测结果的每一步计算。

---

## 0. 核心思想总览：如何用一个模型推理六种不同任务？

传统图神经网络面临两大壁垒：**特征空间不统一**（Cora 是词袋向量、Arxiv 是 Word2Vec、WN18RR 没有节点特征但有多关系边）以及**任务头不统一**（节点分类读单点、链路预测读点对、不同数据集类别数 $C$ 各异）。

OneForAll (OFA) 在推理时用三个朴素的设计抹平了所有差异：

1. **万物皆文本，统一由 Sentence-BERT 编码为 768 维向量**：无论是论文摘要、知识图谱实体释义、边的语义关系，还是“我们要预测什么任务”、“有哪些候选类别”，全部写成自然语言句子，预先通过冻结的 Sentence-BERT 编码到同一个 $\mathbb{R}^{768}$ 语义空间。
2. **万物皆子图，外挂“任务提示子图（Prompt Graph）”**：对任意待预测目标（一个待分类节点 $u$，或一对待测节点 $(u, v)$），先从底图采样出它的 $K$-hop 局部邻居子图（称为 **Feature Graph**）；随后在子图旁外挂 **1 个任务汇聚节点（NOI Prompt Node）** 和 **$C$ 个候选类别节点（Class Nodes）**，并用 **4 种固定编号的结构提示边**将它们与待测目标节点相连。这样，原图内部连边是第 `0` 号关系，提示连边是第 `1~4` 号关系，任何任务都变成了**含 5 种结构关系、带边特征的异构小图**。
3. **统一在“类别节点”上做二分类打分（Readout）**：经过 $L$ 层 RGCN 或 RGAT 消息传递后，待测目标周围的局部图结构与语义信息顺着提示边流入 $C$ 个类别节点。最后**完全丢弃原图节点**，只取出这 $C$ 个类别节点的最终向量，逐个送入同一个共享的 `MLP(D -> 1)` 打分器，每个类别节点输出 1 个标量 Logit（即“目标属于我这个类别的匹配度”），拼成长度为 $C$ 的向量即可完成任意类别数的分类或链路预测。

```mermaid
flowchart LR
    A["原始图与文本 (离线处理)"] -->|"Sentence-BERT MeanPool+L2Norm"| B["五类768维特征库 ①点/②边/③NOI/④类别/⑤提示边"]
    B -->|"按待测目标采样 2-hop局部子图"| C["Feature Subgraph (原图关系 r=0)"]
    C -->|"外挂1个NOI点+C个类别点 连上提示边(r=1,2,3,4)"| D["Prompted Graph (N = N_feat + 1 + C)"]
    D -->|"Linear投影 + L层RGCN/RGAT (边特征每层复用)"| E["更新后的全图节点表示 [N, D]"]
    E -->|"只取最后C个类别节点 共享MLP(D→2D→D→1)"| F["类别打分 [C] Argmax / Softmax"]
```

### 六大任务推理关键参数速查表

| 任务名称 | 任务本质 | 底图节点数 | 推理采样的底图来源 | 待测种子节点 | 采样跳数 $K$ | 每跳上限 | 候选类别节点数 $C$ | 提示边特征是否区分头尾 | 最终推理输出与指标 |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Cora Node** | 论文节点 7 分类 | 2,708 | 全图转无向图 | 单节点 `[u]` | `2` | `100` | `7` | 否（全共用 1 条提示边向量） | `argmax(logits)` $\rightarrow$ Accuracy |
| **PubMed Node** | 论文节点 3 分类 | 19,717 | 全图转无向图 | 单节点 `[u]` | `2` | `100` | `3` | 否（全共用 1 条提示边向量） | `argmax(logits)` $\rightarrow$ Accuracy |
| **Arxiv** | 论文节点 40 分类 | 169,343 | 全图转无向图 | 单节点 `[u]` | `2` | `100` | `40` | 否（全共用 1 条提示边向量） | `argmax(logits)` $\rightarrow$ Accuracy |
| **Cora Link** | 共引存在性二分类 | 2,708 | **仅 85% 训练边**转无向图 | 节点对 `[u, v]` | **`2`** * | `100` | `2` (无/有共引) | 否（无向共引对称） | `softmax(logits)[1]` $\rightarrow$ AUROC |
| **PubMed Link** | 共引存在性二分类 | 19,717 | **仅 85% 训练边**转无向图 | 节点对 `[u, v]` | **`2`** * | `100` | `2` (无/有共引) | 否（无向共引对称） | `softmax(logits)[1]` $\rightarrow$ AUROC |
| **WN18RR** | 实体对间 **11 种关系分类** | 40,943 | **仅训练集三元组**构建底图 | 头尾对 `[h, t]` | `2` | `100` | `11` (11种关系) | **是**（区分连向源点 $h$ 与汇点 $t$） | `argmax(logits)` $\rightarrow$ Accuracy |

*\* 注：在 **HEAT 论文（MICRO '25 第 6.1 节）** 及实验设置中，六大任务**统一采用 `2-hop` 子图采样**（`hop = 2`）；仅上游 OFA 原始仓库 `task_constructor.py` 的 `ConstructLinkCls` 函数中曾硬编码了 `hop=3`，对齐 HEAT 基准时统一取 `hop = 2`。*

> [!IMPORTANT]
> **两个极易混淆的实现细节**：
> 1. **WN18RR 不是判断边存不存在，而是 11 分类问题**：给定测试集三元组 $(h, r, t)$ 中的头尾实体 $(h, t)$，挂上全部 11 种关系的类别节点，预测 $(h, t)$ 之间属于哪一种语义关系。
> 2. **GNN 的 `edge_type`（0~4）不代表知识图谱的 11 种语义关系**：在 WN18RR 子图内部，无论是哪一种知识图谱关系（或它的逆关系），其结构 `edge_type` **统统等于 `0`**！不同 KG 关系之间的区别完全体现在每条边的 768 维文本向量 `edge_attr` 上；`edge_type` 的 `0, 1, 2, 3, 4` 严格只用来区分“原图内部边”和“4 种方向的提示边”。

---

## 1. 阶段一：数据集处理与自然语言模板构建（离线预处理）

在进入推理前，OFA 会把每个数据集的原始图结构整理好，并为每类图元素生成标准化的英文描述字符串。

### 1.1 底图构建与推理集划分

1. **引文节点分类（`Cora Node`、`PubMed Node`、`Arxiv`）**
   - **底图**：保留完整图的所有节点与连边，在采样器初始化时统一转为**无向图**（即若存在 $(i, j)$ 则同时保留 $(i, j)$ 与 $(j, i)$），构造稀疏邻接矩阵 `adj`。
   - **推理样本**：按标准掩码（Cora/PubMed 的 `test_mask`，Arxiv 的 OGB 按年份划分 `split["test"]`）取出所有待测节点编号 `u`。

2. **引文链路预测（`Cora Link`、`PubMed Link`，推理使用 `*_eval` 配置）**
   - **底图防泄漏**：将原图所有边随机打乱，按 `85% : 5% : 10%` 划分为 `train / valid / test`。**推理时的底图 `train_graph` 仅由 85% 的训练边构成**（并转为无向邻接矩阵 `adj`），测试集真边天然不在底图中，因此在推理配置 `link-eval-args` 中 `remove_edge=False`（无需额外删边）。
   - **推理正负样本构造**：若 `test` 划分有 $P$ 条真实正边，则在底图 `adj == 0`（无连边）的节点对中随机均匀采样等量的 $P$ 条负边，拼成共 $2P$ 个待测节点对 `(u, v)`，前 $P$ 个标签为 `1`，后 $P$ 个标签为 `0`。

3. **知识图谱关系预测（`WN18RR`，推理使用 `WN18RR_eval` 配置）—— 逐步拆解**
   - **实体与关系词表**：从 `entity2text.txt` 读取 40,943 个 WordNet 实体的名称与释义；扫描三元组文件共得到 **11 种语义关系**（编号 `0..10`，如 `0: _hypernym` 上位词、`1: _derivationally_related_form` 派生词等）。
   - **推理时的输入题目是什么？** 遍历 `test.txt` 中的每条测试三元组 $(h, r_{\text{true}}, t)$。注意：**推理时真值关系 $r_{\text{true}}$ 是保密答案，绝不会出现在输入图里**！模型拿到的输入仅仅是**一对实体编号 `[h, t]`**（例如 `h = "柯基犬"`, `t = "哺乳动物"`），任务是像做单选题一样，从 11 个候选关系里选出 $h \to t$ 属于哪一种。
   - **2-hop 邻居是怎么采的？** 背景已知图**仅由 `train.txt` 中的 86,835 条训练三元组构成**。采样顶点时先忽略训练边的方向和关系种类，把 `train.txt` 看作普通无向图 `adj`，以待测对 `[h, t]` 为两个起点向外采 2-hop 邻居，得到局部实体集合 `sub_nodes`（例如采出了 `[h(柯基犬), t(哺乳动物), e2(犬科), e3(牧羊犬), ...]`）。
   - **子图内部的边怎么连？命中哪一种关系才保留？**
     - 回到 `train.txt` 已知事实库里检索：**只要某条已知训练三元组 $(h', r', t')$ 的头实体 $h'$ 和尾实体 $t'$ 同时落在 `sub_nodes` 集合内——无论它的关系 $r'$ 是 11 种关系里的哪一种（任意 $r' \in \{0,\dots,10\}$ 统统保留，完全不要求等于未知的 $r_{\text{true}}$！）——就把它提取为子图的已知背景边**。
     - **为什么每条命中的背景三元组要拆成“正向 + 逆向”两条边？** 因为 GNN 消息只能顺着有向边 `src -> dst` 传递。假设 `train.txt` 里有一条已知事实 `(柯基犬, r'=0 [_hypernym], 犬科)`，如果只连 `柯基犬 -> 犬科`，信息就传不回 `柯基犬`。因此代码对每条命中的训练三元组 $(h', r', t')$ 同时生成两条结构类型均为 `edge_type = 0` 的有向边，并从 **`② 原图边特征库 edge_text_feat`（共 22 条，写入边的 `edge_attr` 属性）** 中查表挂载特征：
       - **正向边 `(h' -> t')`**：边的 `edge_attr` 放 `edge_text_feat[r']`，即 `"feature edge. relation between two entities. _hypernym"`；
       - **逆向边 `(t' -> h')`**：边的 `edge_attr` 放 `edge_text_feat[r' + 11]`，即 `"feature edge. relation between two entities. the inverse relation of _hypernym"`。
   - **区分 `② edge_text_feat` 与 `④ class_node_text_feat`（千万别混！）**：
     - 上面的 `② edge_text_feat`（22 条，前缀 `"feature edge..."`）是**边特征（`edge_attr`）**，挂在子图内部已知背景边上充当推理线索；
     - 而 `④ class_node_text_feat`（11 条，前缀 `"prompt node..."`）是**顶点特征（`x` 的最后 11 行）**，挂在外挂的 **11 个候选类别顶点**上充当单选题的 `A~K` 11 个选项！

### 1.2 五类元素的自然语言文本模板

每个数据集在离线阶段生成以下 5 组字符串列表（记为 **模板 ① ~ ⑤**），供 Sentence-BERT 一次性编码为 768 维向量库：

| 模板编号与库名 | 挂载在 Prompt Graph 的什么位置？ | 适用任务 | 文本拼接模板（英文原文） | 库内向量条数 |
| :--- | :--- | :--- | :--- | :--- |
| **① 原图节点库**<br/>`node_text_feat` | **节点特征 `x`** 的前 `N_feat` 行<br/>（待测种子点 + 采出的 2-hop 邻居点） | Cora / PubMed / Arxiv | `"feature node. paper title and abstract: " + 论文标题与摘要` | 总节点数 $V$ |
| | | WN18RR | `"feature node. entity and entity description: " + 实体名及释义` | 40,943 |
| **② 原图边特征库**<br/>`edge_text_feat` | **边特征 `edge_attr`** 中所有 `r=0` 的原图子图内部边 | Cora / PubMed / Arxiv | `"feature edge. connected papers are cited together by other papers."` | **仅 1 条**（所有 `r=0` 边共用） |
| | | WN18RR | `0..10` 正向：`"feature edge. relation between two entities. " + 关系名`<br/>`11..21` 逆向：`"feature edge. relation between two entities. the inverse relation of " + 关系名` | **22 条**（按训练边关系查表） |
| **③ 任务提示点 (NOI)**<br/>`noi_node_text_feat` | **节点特征 `x`** 的第 `N_feat` 行<br/>（全图唯一起桥梁作用的 1 个虚拟汇点） | Cora Node / PubMed Node | `"prompt node. node classification on the paper's category"` | 1 条 |
| | | Arxiv | `"prompt node. node classification of literature category"` | 1 条 |
| | | Cora Link / PubMed Link | `"prompt node. link prediction on the papers that are cited together"` | 1 条 |
| | | WN18RR | `"prompt node. relation type prediction between the connected entities."` | 1 条 |
| **④ 候选类别点库**<br/>`class_node_text_feat` | **节点特征 `x`** 的最后 `C` 行<br/>（代表 `C` 个候选项的虚拟点，最后只读它们打分！） | Cora Node ($C=7$) | `"prompt node. literature category and description: " + 类别名 + "." + 类别长描述` | 7 条 |
| | | PubMed Node ($C=3$) | `"prompt node. literature category and description: " + 糖尿病分型长描述` | 3 条 |
| | | Arxiv ($C=40$) | `"prompt node. literature category and description: " + CS子领域名 + ". " + 领域描述` | 40 条 |
| | | Cora / PubMed Link ($C=2$) | 选项 0：`"prompt node. two papers do not have co-citation"`<br/>选项 1：`"prompt node. two papers have co-citation"` | 2 条 |
| | | WN18RR ($C=11$) | 选项 `0..10`：`"prompt node. relation between two entities. " + 关系名` | 11 条 |
| **⑤ 提示边特征库**<br/>`prompt_edge_text_feat` | **边特征 `edge_attr`** 中所有 `r=1,2,3,4` 的外挂提示连边 | Cora / PubMed / Arxiv | `0`: `"prompt edge"`（或 `"prompt edge."`，所有 `r=1..4` 提示边全部共用它） | 1 条 |
| | | WN18RR | `0`: `"prompt edge."`（挂在 `NOI <-> 11个Class点` 的 `r=2,4` 边上）<br/>`1`: `"prompt edge connected with source node."`（挂在 `头实体h <-> NOI` 的 `r=1,3` 边上）<br/>`2`: `"prompt edge connected with target node."`（挂在 `尾实体t <-> NOI` 的 `r=1,3` 边上） | **3 条**（区分头 $h$ 与尾 $t$） |

---

### 1.3 六大任务的 `Prompt Graph` 挂载全景图（一眼看清 ①~⑤ 放在哪）

把上面 **①~⑤ 五类向量** 真正组装成一张送入 GNN 的 `Prompt Graph` 时，六个任务按拓扑结构恰好分为三组。下面三张图直接标出了**每个圆圈（节点 `x`）和每条箭头（边 `edge_attr` + 关系号 `r`）具体取自 ①~⑤ 哪个特征库的哪一行**：

#### （A）三大论文节点分类任务：`Cora Node` ($C=7$) / `PubMed Node` ($C=3$) / `Arxiv` ($C=40$)

三者的 `Prompt Graph` 连线完全一致，仅外挂的**候选类别节点个数 $C$** 和具体学科文本不同（每次推理只针对 **1 篇待测论文 `u`** 构图）：

```mermaid
flowchart LR
    subgraph FG_A["原图 2-hop 采样子图 (共 N_feat 个顶点)"]
        nbr_A["2-hop 邻居论文点 1..N_feat-1 (特征: ① node_text_feat[nbr])"]
        u_A["待测目标论文点 0 (u) (特征: ① node_text_feat[u])"]
        nbr_A <-->|"r=0 双向无向边 · 边特征: ② edge_text_feat[0]"| u_A
    end

    subgraph PG_A["外挂 Prompt 节点与提示边 (1 + C 个顶点)"]
        noi_A["NOI 任务提示点 N_feat (特征: ③ noi_node_text_feat[0])"]
        c0_A["类别点 0 (特征: ④ class_node_text_feat[0])"]
        c1_A["类别点 ..."]
        cC_A["类别点 C-1 (特征: ④ class_node_text_feat[C-1], C=7/3/40)"]
    end

    u_A -->|"r=1 (f2n) · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_A
    noi_A -->|"r=3 (n2f) · 边特征: ⑤ prompt_edge_text_feat[0]"| u_A

    noi_A -->|"r=2 (n2c) · 边特征: ⑤ prompt_edge_text_feat[0]"| c0_A
    c0_A -->|"r=4 (c2n) · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_A

    noi_A -->|"r=2 (n2c) · 边特征: ⑤ prompt_edge_text_feat[0]"| c1_A
    c1_A -->|"r=4 (c2n) · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_A

    noi_A -->|"r=2 (n2c) · 边特征: ⑤ prompt_edge_text_feat[0]"| cC_A
    cC_A -->|"r=4 (c2n) · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_A
```

- **注意谁连 NOI**：整个子图里**只有待测论文点 `0 (u)` 与 `NOI` 相连**（`r=1` 去、`r=3` 回，各 1 条），其他 `2-hop` 邻居点**不连** `NOI`，只能先通过 `r=0` 把信息传给 `u`，再由 `u` 传向 `NOI` 和 `C` 个类别点。
- **三个数据集的区别仅在 `④` 的条数**：`Cora Node` 挂 7 个类别点（Theory, RL 等）、`PubMed Node` 挂 3 个类别点（三种糖尿病文献）、`Arxiv` 挂 40 个类别点（40 个 CS 子方向）。
- **子图内边向量 `②` 长啥样（前五个论文任务通用）**：因为论文之间只有“共引”这一种关系，固定只有一句话 `"feature edge. connected papers are cited together by other papers."`，过一遍 Sentence-BERT 得到 **1 个固定的 768 维向量**。子图里不管采出多少条边（比如 200 条），这 200 条边的初始边向量全都是它（直接复制 200 份）。

---

#### （B）两大引文链路预测任务：`Cora Link` ($C=2$) / `PubMed Link` ($C=2$)

每次推理针对**一对待测论文 `[u, v]`**（在 85% 训练边底图上绕 `u` 和 `v` 采 2-hop 子图），因为无向共引是对称的（`u-v` 等价于 `v-u`），所以 `u` 和 `v` 连向 `NOI` 的提示边共用同一个 `⑤ prompt_edge_text_feat[0]`，子图内部所有 `r=0` 边同样全部复用上面那 **1 个固定的共引边向量 `② edge_text_feat[0]`**：

```mermaid
flowchart LR
    subgraph FG_B["85%训练底图 2-hop 采样子图 (共 N_feat 个顶点)"]
        nbr_B["公共/各自 2-hop 邻居论文 2..N_feat-1 (特征: ① node_text_feat[nbr])"]
        u_B["待测论文点 0 (u) (特征: ① node_text_feat[u])"]
        v_B["待测论文点 1 (v) (特征: ① node_text_feat[v])"]
        nbr_B <-->|"r=0 · 边特征: ② edge_text_feat[0]"| u_B
        nbr_B <-->|"r=0 · 边特征: ② edge_text_feat[0]"| v_B
    end

    subgraph PG_B["外挂二分类 Prompt 子图 (1 + 2 个顶点)"]
        noi_B["NOI 任务提示点 N_feat (特征: ③ noi_node_text_feat[1])"]
        c0_B["类别点 0 无共引 (特征: ④ class_node_text_feat[0])"]
        c1_B["类别点 1 有共引 (特征: ④ class_node_text_feat[1])"]
    end

    u_B -->|"r=1 · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_B
    noi_B -->|"r=3 · 边特征: ⑤ prompt_edge_text_feat[0]"| u_B

    v_B -->|"r=1 · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_B
    noi_B -->|"r=3 · 边特征: ⑤ prompt_edge_text_feat[0]"| v_B

    noi_B -->|"r=2 · 边特征: ⑤ prompt_edge_text_feat[0]"| c0_B
    c0_B -->|"r=4 · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_B

    noi_B -->|"r=2 · 边特征: ⑤ prompt_edge_text_feat[0]"| c1_B
    c1_B -->|"r=4 · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_B
```

---

#### （C）知识图谱关系预测任务：`WN18RR` ($C=11$)

每次推理针对 `test.txt` 中的**一对头尾实体 `[h, t]`**。请重点对比图中 **左边的 `② edge_text_feat`（已知背景三元组拆成的正/逆边特征）**、**中间的 `⑤ prompt_edge_text_feat[1 vs 2]`（区分谁是头实体 $h$、谁是尾实体 $t$）** 以及 **右边的 `④ class_node_text_feat`（11 个待选关系类别点）**：

```mermaid
flowchart LR
    subgraph FG_C["train.txt 底图 2-hop 采样子图 (共 N_feat 个实体顶点)"]
        e2_C["邻居实体 2..N_feat-1 如:犬科 (特征: ① node_text_feat[e2])"]
        h_C["待测头实体 0 (h) 如:柯基犬 (特征: ① node_text_feat[h])"]
        t_C["待测尾实体 1 (t) 如:哺乳动物 (特征: ① node_text_feat[t])"]

        h_C -->|"r=0 训练已知正向边(r'=0) · 边特征: ② edge_text_feat[r']"| e2_C
        e2_C -->|"r=0 自动补的逆向边(r'+11=11) · 边特征: ② edge_text_feat[r'+11]"| h_C

        e2_C -->|"r=0 训练已知正向边(任意r''∈0..10) · 边特征: ② edge_text_feat[r'']"| t_C
        t_C -->|"r=0 自动补的逆向边(r''+11) · 边特征: ② edge_text_feat[r''+11]"| e2_C
    end

    subgraph PG_C["外挂 11 关系分类 Prompt 子图 (1 + 11 个顶点)"]
        noi_C["NOI 任务提示点 N_feat (特征: ③ noi_node_text_feat[0])"]
        c0_C["类别点 0 _hypernym (特征: ④ class_node_text_feat[0])"]
        ck_C["类别点 ... (其余关系)"]
        c10_C["类别点 10 第11种关系 (特征: ④ class_node_text_feat[10])"]
    end

    h_C -->|"r=1 · 边特征: ⑤ prompt_edge_text_feat[1] (SOURCE node)"| noi_C
    noi_C -->|"r=3 · 边特征: ⑤ prompt_edge_text_feat[1] (SOURCE node)"| h_C

    t_C -->|"r=1 · 边特征: ⑤ prompt_edge_text_feat[2] (TARGET node)"| noi_C
    noi_C -->|"r=3 · 边特征: ⑤ prompt_edge_text_feat[2] (TARGET node)"| t_C

    noi_C -->|"r=2 · 边特征: ⑤ prompt_edge_text_feat[0] (通用 prompt edge)"| c0_C
    c0_C -->|"r=4 · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_C

    noi_C -->|"r=2 · 边特征: ⑤ prompt_edge_text_feat[0]"| ck_C
    ck_C -->|"r=4 · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_C

    noi_C -->|"r=2 · 边特征: ⑤ prompt_edge_text_feat[0]"| c10_C
    c10_C -->|"r=4 · 边特征: ⑤ prompt_edge_text_feat[0]"| noi_C
```

从图（C）可以一眼看出 WN18RR 设计的精妙之处：
1. **子图内边向量 `②` 从 22 个固定向量里查表**：知识图谱本身有 11 种词义关系（如 `_hypernym` 上位词），每条已知训练边又补一条反方向的逆边，因此一共只有 **22 句固定英文**——正向边（`0..10`）为 `"feature edge. relation between two entities. _hypernym"`，逆向边（`11..21`）为 `"feature edge. relation between two entities. the inverse relation of _hypernym"`。Sentence-BERT 预先算好这 **22 个 768 维向量**，子图里哪条已知边是几号关系，就直接查表拿对应的那 1 个向量挂上去（待测的 `(h, ?, t)` 之间不直接连边，全靠这些已知多跳边传递上下文）。
2. **头尾方向怎么区分？**“柯基犬是哺乳动物的下位词”与“哺乳动物是柯基犬的上位词”方向相反。因为 `h` 连向 `NOI` 的边挂的是 `⑤[1] (...source node)`，而 `t` 连向 `NOI` 的边挂的是 `⑤[2] (...target node)`，`NOI` 节点就能明确分辨哪份特征来自头实体 $h$、哪份来自尾实体 $t$！
3. **最终预测看哪里？** 只看最右边 11 个类别点（初始挂着 `④ class_node_text_feat[0..10]`），经过 $L$ 层消息传递后，用共享 `MLP` 给这 11 个点各打一个分，分最高的就是预测的 `h -> t` 关系。
4. **`g.edge_attr`（即伪代码中的 `edge_feature` / `xe`）的组成**：代码把左框所有子图内部边向量 `②`（`r=0`）和右框所有辅助节点提示边向量 `⑤`（`r=1..4`）上下拼成一个 `[E, 768]` 矩阵，统一过一次 `llm_proj(768 -> 768)` 后，在全部 $L$ 层 RGCN/RGAT 中保持固定不变、逐层复用。

---

## 2. 阶段二：顶点与边的编码 —— Sentence-BERT 经过了什么计算？

在默认配置（`llm_name="ST"`）下，前端文本编码器采用 HuggingFace 的 **`sentence-transformers/multi-qa-distilbert-cos-v1`**，将上述 5 组自然语言文本统一编码为 **768 维**特征向量：
- **从算法/硬件全流程视角（如 HEAT 论文 TF-GNN 推理基准）**：前端 Sentence-BERT 编码属于推理开销的核心组成部分——朴素顺序数据流先将图中顶点文本全部编码为 768 维特征再采样子图送入后端 GNN（解耦数据流则按当前 2-hop 子图所需顶点按需触发编码，并用 Encode Table 跳过已编码的热顶点）。
- **从当前 OFA 纯软件仓库实现视角（`load_texts=False`）**：由于冻结的 Sentence-BERT 对同一文本输出恒定，仓库在数据集首次加载时一次性算完所有点/边/Prompt 文本的 768 维向量并缓存落盘，随后调用 `encoder.flush_model()` 卸载语言模型，后续采样直接按索引查表。两种调度方式下，**单个顶点的数学计算完全相同**。

每一条文本在 Sentence-BERT 内部严格经历以下 **4 步张量运算**：

1. **分词与截断填充（Tokenization）**：WordPiece 分词器在句首加 `[CLS]`、句尾加 `[SEP]`，最长截断至 `max_length = 500`（右侧截断、右侧补 `[PAD]`），输出词表索引 `input_ids: [B, L]` 与有效词掩码 `attention_mask: [B, L]`（有效词为 `1`，Padding 为 `0`）。
2. **6 层 DistilBERT Transformer 编码**：
   - 词嵌入 `word_embeddings(input_ids)` 与绝对位置嵌入 `position_embeddings(0..L-1)` 相加，接一次 `LayerNorm`。
   - 依次穿过 **6 层相同的 Transformer Encoder Block**：每层包含 **12 头自注意力（Multi-Head Self-Attention，$d_{\text{head}} = 64$）** + 残差 `LayerNorm`，以及 **两层前馈网络（`768 -> 3072 -> 768`，激活函数为 `GELU`）** + 残差 `LayerNorm`。
   - 取出第 6 层输出的序列隐状态 `last_hidden_state: [B, L, 768]`。
3. **掩码均值池化（Masked Mean Pooling）**：注意这里**不取 `[CLS]` 向量**，而是利用 `attention_mask` 仅对所有非 `[PAD]` 的真实 Token 隐向量求算术平均，压平为句子向量 `[B, 768]`。
4. **L2 单位球归一化（L2 Normalization）**：将每个 768 维向量除以自身的 L2 范数，使所有点特征、边特征、类别特征在进入 GNN 之前全部落在单位超球面上（模长恒为 1）。

### Sentence-BERT 完整计算展开伪代码

```python
import math
import torch
import torch.nn.functional as F


def distilbert_sentence_encode(texts, tokenizer, distilbert_weights):
    """
    展开 sentence-transformers/multi-qa-distilbert-cos-v1 的完整前向推理计算。
    输入: texts (长度为 B 的字符串列表)
    输出: sentence_embeddings [B, 768]，每行模长为 1.0
    """
    # 1. 分词：句首 [CLS]、句尾 [SEP]，右侧截断至最长 500 个 token，右侧补 [PAD]
    tokens = tokenizer(
        texts, padding="longest", truncation=True, max_length=500, return_tensors="pt"
    )
    input_ids = tokens["input_ids"]            # [B, L]
    attn_mask = tokens["attention_mask"]       # [B, L], 真实 token 为 1, PAD 为 0
    B, L = input_ids.shape
    D, H, d_k = 768, 12, 64                    # 768 = 12 heads * 64 dim

    # 2. 初始嵌入层：词向量 + 位置向量 -> LayerNorm
    pos_ids = torch.arange(L, device=input_ids.device).unsqueeze(0)  # [1, L]
    x = (
        distilbert_weights.word_emb[input_ids]
        + distilbert_weights.pos_emb[pos_ids]
    )                                          # [B, L, 768]
    x = F.layer_norm(x, (D,), distilbert_weights.emb_ln_w, distilbert_weights.emb_ln_b, eps=1e-12)

    # 构造自注意力屏蔽矩阵：将 PAD 位置的注意力分数置为 -inf
    # key_mask 形状 [B, 1, 1, L]
    key_mask = (1.0 - attn_mask.float())[:, None, None, :] * -1e9

    # 3. 依次通过 6 层 Transformer Encoder
    for layer in distilbert_weights.layers:    # 共 6 层
        # --- 3a. 12头自注意力 (Multi-Head Self-Attention) ---
        Q = F.linear(x, layer.W_q, layer.b_q).view(B, L, H, d_k).transpose(1, 2)  # [B, 12, L, 64]
        K = F.linear(x, layer.W_k, layer.b_k).view(B, L, H, d_k).transpose(1, 2)  # [B, 12, L, 64]
        V = F.linear(x, layer.W_v, layer.b_v).view(B, L, H, d_k).transpose(1, 2)  # [B, 12, L, 64]

        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(d_k) + key_mask            # [B, 12, L, L]
        probs = F.softmax(scores, dim=-1)                                         # [B, 12, L, L]
        context = (probs @ V).transpose(1, 2).contiguous().view(B, L, D)          # [B, L, 768]

        attn_out = F.linear(context, layer.W_o, layer.b_o)                        # [B, L, 768]
        x = F.layer_norm(x + attn_out, (D,), layer.sa_ln_w, layer.sa_ln_b, eps=1e-12)

        # --- 3b. 前馈网络 FFN (768 -> 3072 -> GELU -> 768) ---
        ffn_hidden = F.gelu(F.linear(x, layer.W_ffn1, layer.b_ffn1))              # [B, L, 3072]
        ffn_out = F.linear(ffn_hidden, layer.W_ffn2, layer.b_ffn2)                # [B, L, 768]
        x = F.layer_norm(x + ffn_out, (D,), layer.ffn_ln_w, layer.ffn_ln_b, eps=1e-12)

    # 4. 掩码均值池化 (Masked Mean Pooling)：只对真实 token 求均值
    mask_float = attn_mask.unsqueeze(-1).float()                                  # [B, L, 1]
    sum_embeddings = (x * mask_float).sum(dim=1)                                  # [B, 768]
    token_counts = mask_float.sum(dim=1).clamp(min=1e-10)                         # [B, 1]
    pooled = sum_embeddings / token_counts                                        # [B, 768]

    # 5. L2 归一化：投影到单位超球面
    sentence_embeddings = F.normalize(pooled, p=2, dim=1)                         # [B, 768]
    return sentence_embeddings
```

---

## 3. 阶段三：推理期子图采样与 Prompt 异构图拼接

在线推理阶段，DataLoader 对每个待测样本实时执行 **`采样局部邻居 -> 提取诱导子图 -> 外挂 NOI 与类别节点 -> 连上 4 种提示边`**，将其组装成一张独立的异构小图。

### 3.1 固定上限 2-Hop 邻居采样（`sample_fixed_hop_size_neighbor`）

以待测目标节点 `seed_nodes` 为起点（节点分类为 `[u]`，链路/知识图谱任务为 `[u, v]` 或 `[h, t]`），六大任务统一在底图无向邻接矩阵 `adj` 上向外扩展 **$K = 2$ 跳**（遵循 HEAT 第 6.1 节统一 2-hop 设置；注：上游 OFA 源码 `ConstructLinkCls` 曾写为 `hop=3`）：

1. 维护已访问集合 `visited = seed_nodes` 和当前前沿集合 `fringe = seed_nodes`。
2. 第 $h = 1 \dots K$ 跳时：找出 `fringe` 所有的一阶邻居中尚未访问过的节点作为新 `fringe`，并先将这批新节点全部记入 `visited`（防止后续跳重复回访）。
3. **截断限流**：如果当前跳的新邻居数超过 `max_nodes_per_hop = 100`，则从中**随机抽取 100 个节点**保留并作为下一跳的扩展前沿。
4. 将种子节点排在最前面：`sub_nodes = [seed_nodes..., 第1跳保留节点..., ..., 第K跳保留节点...]`，设总采样节点数为 $N_{\text{feat}}$。
   - 对单节点分类，待测点局部下标固定为 `target_local_ids = [0]`；
   - 对链路预测与 WN18RR，待测点对局部下标固定为 `target_local_ids = [0, 1]`。

### 3.2 外挂节点布局与 5 种结构关系边（`edge_type = 0..4`）

采样得到 $N_{\text{feat}}$ 个原图节点后，在节点特征矩阵末尾依次追加 **1 个 NOI 提示节点** 和 **$C$ 个候选类别节点**，总节点数变为 $N = N_{\text{feat}} + 1 + C$：

- `0 ... N_feat - 1`：**Feature Nodes**（局部子图节点）
- `N_feat`：**NOI Node**（唯一起桥梁作用的任务汇聚节点，记下标为 $i_{\text{noi}} = N_{\text{feat}}$）
- `N_feat + 1 ... N_feat + C`：**Class Nodes**（$C$ 个候选类别节点，掩码 `true_nodes_mask` 在这 $C$ 个位置为 `True`）

随后将原图内部边与提示边拼在一起，赋予 **5 种结构关系编号 `edge_type` $\in \{0, 1, 2, 3, 4\}$**：

| `edge_type` | 助记名 | 起点 $\to$ 终点 | 条数（单节点任务 / 点对任务） | 物理直觉与边特征 `xe` |
| :---: | :---: | :--- | :---: | :--- |
| **`0`** | `f2f` | 子图节点 $i \to$ 子图节点 $j$ | $E_{\text{feat}}$ | **原图局部上下文传播**。<br/>引文网统一挂共引边向量；WN18RR 正向边挂关系 $r'$ 向量，逆向边挂逆关系 $r'+11$ 向量。 |
| **`1`** | `f2n` | 待测点 `target_ids` $\to i_{\text{noi}}$ | `1` 条 / `2` 条 | **汇聚待测目标特征到 NOI**。<br/>Cora/PubMed/Arxiv 挂通用 `"prompt edge"`；**WN18RR 对 $0\to\text{NOI}$ 挂源点提示向量，对 $1\to\text{NOI}$ 挂汇点提示向量**。 |
| **`2`** | `n2c` | $i_{\text{noi}} \to$ 每个类别点 $c$ | $C$ 条 | **将目标与上下文广播给所有候选类别**。挂通用 `"prompt edge"`。 |
| **`3`** | `n2f` | $i_{\text{noi}} \to$ 待测点 `target_ids` | `1` 条 / `2` 条 | **任务信息反向注入待测目标点**（多跳交互）。WN18RR 同样区分源点/汇点提示向量。 |
| **`4`** | `c2n` | 每个类别点 $c \to i_{\text{noi}}$ | $C$ 条 | **候选类别语义反向汇总回 NOI**（使不同类别间可通过 NOI 相互感知对比）。挂通用 `"prompt edge"`。 |

```mermaid
flowchart TB
    subgraph FeatureGraph["局部采样特征子图 (N_feat 个节点)"]
        n2["邻居节点 2..N_feat-1"] <-->|"r=0 (f2f)"| t0["待测节点 0 (u 或 h)"]
        n2 <-->|"r=0 (f2f)"| t1["待测节点 1 (v 或 t, 仅边任务存在)"]
    end
    subgraph PromptGraph["外挂任务提示子图 (1 + C 个节点)"]
        noi["NOI 提示节点 (下标 N_feat)"]
        c1["类别节点 1"]
        c2["..."]
        cC["类别节点 C"]
    end
    t0 -->|"r=1 (f2n)"| noi
    t1 -->|"r=1 (f2n)"| noi
    noi -->|"r=3 (n2f)"| t0
    noi -->|"r=3 (n2f)"| t1
    noi -->|"r=2 (n2c)"| c1
    noi -->|"r=2 (n2c)"| c2
    noi -->|"r=2 (n2c)"| cC
    c1 -->|"r=4 (c2n)"| noi
    c2 -->|"r=4 (c2n)"| noi
    cC -->|"r=4 (c2n)"| noi
```

### 子图采样与 Prompt 图构建伪代码（覆盖全部六大任务）

```python
import numpy as np
import torch


def sample_khop_neighbors(adj_undirected, seed_nodes, num_hops, max_nodes_per_hop=100):
    """
    在无向稀疏邻接矩阵上按跳扩展采样邻居。
    seed_nodes: 单节点任务为 [u]，点对任务为 [u, v] 或 [h, t]
    """
    visited = np.array(seed_nodes, dtype=int)
    fringe = np.array(seed_nodes, dtype=int)
    sampled = []

    for _ in range(num_hops):
        # 找出当前前沿节点的所有一阶邻居，并剔除已访问节点
        _, next_nodes = adj_undirected[fringe].nonzero()
        fringe = np.setdiff1d(next_nodes, visited)
        visited = np.union1d(visited, fringe)

        if len(fringe) > max_nodes_per_hop:
            fringe = np.random.choice(fringe, size=max_nodes_per_hop, replace=False)
        if len(fringe) == 0:
            break
        sampled.append(fringe)

    extra_nodes = np.concatenate(sampled) if sampled else np.array([], dtype=int)
    # 种子节点永远排在局部编号最前面 (0 或 0, 1)
    return np.concatenate([seed_nodes, extra_nodes]).astype(int)


def build_prompted_subgraph_for_inference(task_type, query, db):
    """
    将单个待测样本构造成 5 关系异构 Prompted Graph。
    task_type:
      - "node_cls"  : Cora Node (C=7), PubMed Node (C=3), Arxiv (C=40)
      - "cite_link" : Cora Link (C=2), PubMed Link (C=2)
      - "kg_link"   : WN18RR (C=11)
    query: 单节点编号 u，或节点对 (u, v) / (h, t)
    db:    阶段二预先用 Sentence-BERT 算好的 768 维特征字典与底图结构
    """
    # ==================== 1. 采样局部节点并抽取 r=0 原图边 ====================
    if task_type == "node_cls":
        seed_nodes = [query]
        sub_nodes = sample_khop_neighbors(db.adj_full_undir, seed_nodes, num_hops=2, max_nodes_per_hop=100)
        target_ids = [0]

        # 抽取诱导子图内的无向边 (局部重编号为 0 .. N_feat-1)
        sub_coo = db.adj_full_undir[sub_nodes, :][:, sub_nodes].tocoo()
        f2f_edge_index = torch.tensor(np.vstack([sub_coo.row, sub_coo.col]), dtype=torch.long)
        f2f_edge_attr = db.edge_text_feat[0:1].repeat(f2f_edge_index.shape[1], 1)  # 共用 1 条共引边向量

    elif task_type == "cite_link":
        u, v = query
        seed_nodes = [u, v]
        # 引文链路预测在 85% 训练边无向图上统一采 2 跳（对齐 HEAT 2-hop 设置；OFA 原库此处曾硬编码为 3）
        sub_nodes = sample_khop_neighbors(db.adj_train_undir, seed_nodes, num_hops=2, max_nodes_per_hop=100)
        target_ids = [0, 1]

        sub_coo = db.adj_train_undir[sub_nodes, :][:, sub_nodes].tocoo()
        f2f_edge_index = torch.tensor(np.vstack([sub_coo.row, sub_coo.col]), dtype=torch.long)
        f2f_edge_attr = db.edge_text_feat[0:1].repeat(f2f_edge_index.shape[1], 1)

    elif task_type == "kg_link":
        h, t = query
        seed_nodes = [h, t]
        # WN18RR 在训练集三元组无向邻接上采 2 跳
        sub_nodes = sample_khop_neighbors(db.adj_train_undir, seed_nodes, num_hops=2, max_nodes_per_hop=100)
        target_ids = [0, 1]

        # 筛选两端都在 sub_nodes 内的有向训练三元组 (src_global, rel_id, dst_global)
        in_sub = np.isin(db.train_src, sub_nodes) & np.isin(db.train_dst, sub_nodes)
        global2local = {g_id: l_id for l_id, g_id in enumerate(sub_nodes)}
        src_local = [global2local[s] for s in db.train_src[in_sub]]
        dst_local = [global2local[d] for d in db.train_dst[in_sub]]
        rel_ids = db.train_rel[in_sub]                                             # 取值 0..10

        # 同时构造正向边 (src -> dst) 与逆向边 (dst -> src)
        fwd_edges = torch.tensor([src_local, dst_local], dtype=torch.long)
        inv_edges = torch.tensor([dst_local, src_local], dtype=torch.long)
        f2f_edge_index = torch.cat([fwd_edges, inv_edges], dim=1)                  # [2, 2*E_sub]

        # 正向边取 rel_ids (0..10)，逆向边取 rel_ids + 11 (11..21)
        f2f_rel_feat_idx = np.concatenate([rel_ids, rel_ids + 11])
        f2f_edge_attr = db.edge_text_feat[f2f_rel_feat_idx]                        # [2*E_sub, 768]

    N_feat = len(sub_nodes)
    E_feat = f2f_edge_index.shape[1]
    f2f_edge_type = torch.zeros(E_feat, dtype=torch.long)                          # 原图边结构类型恒为 0!

    # ==================== 2. 拼接节点特征 [Feature; NOI; Class] ====================
    x_feat = db.node_text_feat[sub_nodes]                                          # [N_feat, 768]
    x_noi = db.noi_node_text_feat                                                  # [1, 768]
    x_cls = db.class_node_text_feat                                                # [C, 768]
    C = x_cls.shape[0]

    x = torch.cat([x_feat, x_noi, x_cls], dim=0)                                   # [N_feat + 1 + C, 768]
    noi_id = N_feat
    cls_ids = list(range(N_feat + 1, N_feat + 1 + C))

    # ==================== 3. 构造 4 类结构提示边 (r = 1, 2, 3, 4) ====================
    e_f2n = torch.tensor([target_ids, [noi_id] * len(target_ids)], dtype=torch.long)  # r = 1
    e_n2c = torch.tensor([[noi_id] * C, cls_ids], dtype=torch.long)                   # r = 2
    e_n2f = torch.tensor([[noi_id] * len(target_ids), target_ids], dtype=torch.long)  # r = 3
    e_c2n = torch.tensor([cls_ids, [noi_id] * C], dtype=torch.long)                   # r = 4

    t_f2n = torch.full((len(target_ids),), 1, dtype=torch.long)
    t_n2c = torch.full((C,),               2, dtype=torch.long)
    t_n2f = torch.full((len(target_ids),), 3, dtype=torch.long)
    t_c2n = torch.full((C,),               4, dtype=torch.long)

    if task_type == "kg_link":
        # WN18RR 专有：用第 1、2 号提示边向量分别标记连向头实体 h(0) 与尾实体 t(1)
        attr_f2n = db.prompt_edge_text_feat[[1, 2]]                                # [2, 768]
        attr_n2f = db.prompt_edge_text_feat[[1, 2]]                                # [2, 768]
    else:
        # 引文网节点与链路任务：所有提示边共享第 0 号 "prompt edge" 向量
        attr_f2n = db.prompt_edge_text_feat[0:1].repeat(len(target_ids), 1)
        attr_n2f = db.prompt_edge_text_feat[0:1].repeat(len(target_ids), 1)

    attr_n2c = db.prompt_edge_text_feat[0:1].repeat(C, 1)
    attr_c2n = db.prompt_edge_text_feat[0:1].repeat(C, 1)

    # ==================== 4. 合并全图张量并生成类别节点掩码 ====================
    edge_index = torch.cat([f2f_edge_index, e_f2n, e_n2c, e_n2f, e_c2n], dim=1)    # [2, E]
    edge_type = torch.cat([f2f_edge_type, t_f2n, t_n2c, t_n2f, t_c2n], dim=0)      # [E], 取值 0..4
    edge_attr = torch.cat([f2f_edge_attr, attr_f2n, attr_n2c, attr_n2f, attr_c2n], dim=0)  # [E, 768]

    true_nodes_mask = torch.zeros(x.shape[0], dtype=torch.bool)
    true_nodes_mask[N_feat + 1 : N_feat + 1 + C] = True                            # 仅最后 C 个类别节点为 True

    return x, edge_index, edge_type, edge_attr, true_nodes_mask, C
```

> [!NOTE]
> **Mini-Batch 批处理（`OFA_collater`）**：推理时若设置 `batch_size = B`（如 128 或 256），DataLoader 只是把 $B$ 张上述互不相连的小图在节点维度直接拼接成一张超大图（第 $b$ 张小图的 `edge_index` 加上前 $b-1$ 张图的累计节点数偏移），`true_nodes_mask` 中共有 $B \times C$ 个 `True` 位置，算子逻辑与单图完全一致。

---

## 4. 阶段四：GNN 推理计算（RGCN / RGAT）与最终输出

拿到拼好的异构图 `(x, edge_index, edge_type, edge_attr, true_nodes_mask)` 后，整个神经网络在 `model.eval()` 模式下执行以下 **4 个顺序模块**（无 Dropout 随机丢弃，所有 `BatchNorm1d` 使用训练期冻结的全局均值 `running_mean` 与方差 `running_var`）。

### 4.1 模块一：点边共享输入线性投影（`llm_proj`）

节点特征 `x: [N, 768]` 和边特征 `edge_attr: [E, 768]` **共用同一个线性层 `llm_proj`**（权重 $W_{\text{proj}} \in \mathbb{R}^{D \times 768}$、偏置 $b_{\text{proj}} \in \mathbb{R}^{D}$，默认隐藏维度 $D = 768$）：

$$
\mathbf{h}^{(0)} = \mathbf{x} W_{\text{proj}}^{\top} + \mathbf{b}_{\text{proj}} \in \mathbb{R}^{N \times D}, \qquad
\mathbf{x}_e = \mathbf{e}_{\text{attr}} W_{\text{proj}}^{\top} + \mathbf{b}_{\text{proj}} \in \mathbb{R}^{E \times D}
$$

> [!TIP]
> **极其关键的计算特性**：边特征 $\mathbf{x}_e$ 只在进入 GNN 前投影这一次！在后续全部 $L$ 层 GNN 消息传递中，**节点状态 $\mathbf{h}^{(l)}$ 逐层更新，而边特征 $\mathbf{x}_e$ 每一层都原封不动地复用 $\mathbf{x}_e$**。

---

### 4.2 模块二：单层关系图卷积算子（二选一：RGCN 或 RGAT）

每一层接收当前节点特征 `x: [N, D]`、固定投影边特征 `xe: [E, D]`、边索引 `edge_index: [2, E]` 以及五类结构关系编号 `edge_type: [E]`（取值 `0..4`）。

#### 方案 A：带边特征的关系图卷积（`RGCNEdgeConv`）

对每种结构关系 $r \in \{0, 1, 2, 3, 4\}$ 独立计算：
1. 筛出关系为 $r$ 的边集 $E_r$，取出源节点特征 `x[src]` 与对应边特征 `xe[mask]`。
2. **边消息生成**：源点特征与边特征逐元素相加后过 `ReLU`，即 $\mathbf{m}_e = \text{ReLU}(\mathbf{x}_{\text{src}} + \mathbf{x}_e)$。
3. **按入度均值聚合**：将每条边的消息累加到目标节点 `dst` 上，并除以目标节点在**当前关系 $r$ 下**的入度 $\max(\text{deg}_r(v), 1)$。
4. **关系专属矩阵变换**：乘以当前关系的权重矩阵 $W_r \in \mathbb{R}^{D \times D}$，并将 5 种关系的结果累加到一起。
5. **自环残差分支（Root）**：最后加上节点自身特征的线性变换 $\mathbf{x} W_{\text{root}} + \mathbf{b}$。

```python
import torch


def rgcn_forward(x, edge_index, edge_type, edge_feature,
                 relation_weights, root_weight, bias):
    """
    单层 RGCNEdgeConv 前向推理展开。
    x:                [N, D]       当前层输入节点特征
    edge_index:       [2, E]       第 0 行 src，第 1 行 dst
    edge_type:        [E]          结构关系编号 0..4
    edge_feature:     [E, D]       经 llm_proj 投影后的固定边特征 xe
    relation_weights: [5, D, D]    5 种结构关系各自的变换矩阵
    root_weight:      [D, D]       节点自身特征的变换矩阵
    bias:             [D]          偏置向量
    """
    N, D = x.shape

    # 保存所有顶点的当前层输出
    out = torch.zeros_like(x)                            # [N, D]

    for r in range(5):
        # ① 只取当前关系 r 的边
        mask = edge_type == r
        src = edge_index[0, mask]                        # [E_r]
        dst = edge_index[1, mask]                        # [E_r]
        edge_r = edge_feature[mask]                      # [E_r, D]

        # ② 根据源顶点编号，取出每条边的邻居特征
        x_neighbor = x[src]                              # [E_r, D]

        # ③ 每条边融合源点与边语义，生成一条非负消息 // message(push/scatter)
        messages = torch.relu(x_neighbor + edge_r)       # [E_r, D]

        # ④ 按目标顶点编号，把消息累加到对应行（无入边的顶点保持全 0 行）
        aggregated = torch.zeros_like(x)                 # [N, D]
        aggregated.index_add_(0, dst, messages)          # [N, D]

        # ⑤ 当前关系下，按每个目标顶点的入度求平均
        degree = torch.bincount(dst, minlength=N)
        degree = degree.clamp_min(1).to(x.dtype)
        aggregated = aggregated / degree[:, None]        # [N, D]

        # ⑥ 乘当前关系的专属权重矩阵 // combination(NT)
        transformed = aggregated @ relation_weights[r]   # [N, D]

        # ⑦ 相同顶点的不同关系结果相加 // aggregate(partial/gather)
        out += transformed

    # ⑧ 每个顶点再加上自身特征的 root 线性变换与偏置
    out += x @ root_weight
    out += bias

    return out
```

#### 方案 B：带边特征的关系图注意力网络（`RGATEdgeConv`）

相比 RGCN 用固定入度均值聚合，RGAT 在每种关系 $r$ 内部引入**多头注意力（默认 `heads = 8`，$d = D / 8 = 96$）**动态决定每条入边的权重：
1. **拆多头**：节点 `x` **不做额外线性映射**，直接拆成 `[N, H, d]`；边特征 `xe` 先经过本层独有的 `lin_edge: Linear(D -> D)` 再拆成 `[E, H, d]`。
2. **注意力打分与边分组 Softmax**：对关系 $r$ 下的每条边，令 $\mathbf{v}_e = \mathbf{x}_{\text{src}} + \mathbf{x}_e \in \mathbb{R}^{H \times d}$；先对 $\mathbf{v}_e$ 做 `LeakyReLU(0.01)` 并与关系 $r$ 专属的注意力向量 $\mathbf{a}_r \in \mathbb{R}^{H \times d}$ 做内积得到标量分数，再在**同一目标节点 `dst`、同一头 `h` 的所有同关系入边之间做 Softmax** 得到权重 $\alpha_e$。
3. **加权求和与跨头融合**：注意消息加权时使用的是**未经过 LeakyReLU 的原始和 $\mathbf{v}_e$**，即 $\alpha_e \cdot \mathbf{v}_e$；按 `dst` 求和（`aggr="sum"`）后将 $H$ 个头拼回 `[N, D]`，乘上关系矩阵 $W_r \in \mathbb{R}^{D \times D}$。最后同样加上 `x @ root + bias`。

```python
import torch
import torch.nn.functional as F


def softmax_by_destination(scores, dst, num_nodes):
    """
    scores: [当前关系的边数 E_r, heads]
    dst:    [当前关系的边数 E_r]
    对每个目标节点、每个 head，分别归一化它的入边注意力分数。
    """
    heads = scores.shape[1]
    group_index = dst[:, None].expand(-1, heads)

    # 每个目标节点、每个 head 的最大分数（减最大值防止 exp 溢出）
    max_score = scores.new_full((num_nodes, heads), -float("inf"))
    max_score.scatter_reduce_(
        0, group_index, scores.detach(), reduce="amax", include_self=True
    )

    exp_score = (scores - max_score[dst]).exp()

    # 将每条边的 exp(score) 累加到对应目标节点的分母中
    denominator = scores.new_zeros((num_nodes, heads))
    denominator.index_add_(0, dst, exp_score)

    return exp_score / (denominator[dst] + 1e-16)


def rgat_forward_readable(layer, x, xe, edge_index, edge_type):
    """
    单层 RGATEdgeConv 前向推理展开（默认 heads=8, add_self_loops=False, aggr="sum"）。
    x:          [N, D]    当前层的节点输入
    xe:         [E, D]    已经过外部 llm_proj 投影的固定边特征
    edge_index: [2, E]    第 0 行 src，第 1 行 dst
    edge_type:  [E]       结构关系编号 0..4
    """
    N, D = x.shape
    H = layer.heads                                      # 默认 8
    d = D // H                                           # 默认 96

    # 1. 节点直接拆 head，无额外节点线性变换
    node_heads = x.reshape(N, H, d)                      # [N, H, d]

    # 2. 所有边先做一次本层专属线性变换：xe @ lin_edge.weight.T + lin_edge.bias
    edge_heads = layer.lin_edge(xe).reshape(-1, H, d)    # [E, H, d]

    output = x.new_zeros((N, D))

    for r in range(layer.num_relations):                 # r = 0..4
        # 3. 选出当前关系的边
        mask = edge_type == r
        src, dst = edge_index[:, mask]

        # 4. 读取源节点与边特征并相加
        source_features = node_heads[src]                # [E_r, H, d]
        edge_features = edge_heads[mask]                 # [E_r, H, d]
        values = source_features + edge_features         # [E_r, H, d]

        # 5. 当前关系的注意力向量 [H, d]，LeakyReLU 仅用于计算打分
        attention_vector = layer.att[0 if layer.share_att else r]
        scores = (
            F.leaky_relu(values, negative_slope=0.01) * attention_vector
        ).sum(dim=-1)                                    # [E_r, H]

        # 6. 同一目标节点、同一 head 的入边之间做 Softmax
        alpha = softmax_by_destination(scores, dst, N)   # [E_r, H]

        # 7. 用未经过 LeakyReLU 的 values 乘注意力权重 // message(att)
        messages = values * alpha.unsqueeze(-1)          # [E_r, H, d]

        # 8. 按目标节点求和聚合
        aggregated = x.new_zeros((N, H, d))
        aggregated.index_add_(0, dst, messages)          # [N, H, d]

        # 9. 拼接所有 heads，乘当前关系完整矩阵 // combination(NT) + aggregation(partial)
        aggregated = aggregated.reshape(N, D)
        output += aggregated @ layer.weight[r]           # [N, D]

    # 10. 加上节点自身的 root 分支与偏置
    output += x @ layer.root
    output += layer.bias
    return output
```

---

### 4.3 模块三：多层堆叠与跨层聚合（`MultiLayerMessagePassing` + `JK`）

1. **层间归一化与激活**：共有 $L$ 层（单任务默认配置 `default_config.yaml` 为 $L=6$，全任务联合配置 `e2e_all_config.yaml` 为 $L=7$）。
   - 第 $l$ 层卷积输出后，先经过本层独立的 **`BatchNorm1d(D)`**；
   - **前 $L-1$ 层**在 `BatchNorm1d` 后接 **`ReLU`** 激活；**最后一层（$l = L-1$）只做 `BatchNorm1d`，不做 `ReLU`**！
   - 為什麼需要至少 2~6 层？因为在 Prompted Graph 中，子图邻居信息走路径 `邻居 --(r=0)--> 待测点 --(r=1)--> NOI --(r=2)--> 类别点` 至少需要 3 跳才能完整抵达类别节点，6~7 层足以让局部多跳图结构与候选类别文本充分双向交互。

2. **跨层融合（Jumping Knowledge, `JK`）的两种默认模式**：
   - **`JK = "last"`（`default_config.yaml` 默认，对应 `BinGraphModel`）**：直接取第 $L$ 层的输出 $\mathbf{h}^{(L)} \in \mathbb{R}^{N \times D}$ 作为最终节点表示。
   - **`JK = "none"`（`e2e_all_config.yaml` 联合训练默认，对应 `BinGraphAttModel`）**：将全部 $L$ 层的输出堆叠成 $\mathbf{H}_{\text{stack}} \in \mathbb{R}^{N \times L \times D}$，以每个节点第 0 层的初始投影向量 $\mathbf{h}^{(0)} \in \mathbb{R}^{N \times 1 \times D}$ 作为 Query，$\mathbf{H}_{\text{stack}}$ 同时作为 Key 和 Value，做一次无参数的缩放点积注意力跨层池化：
     $$
     \boldsymbol{\beta}_i = \text{Softmax}\!\left(\frac{\mathbf{h}_i^{(0)} \mathbf{H}_{\text{stack}, i}^{\top}}{\sqrt{D}}\right) \in \mathbb{R}^{1 \times L}, \qquad
     \mathbf{h}_i^{\text{final}} = \boldsymbol{\beta}_i \mathbf{H}_{\text{stack}, i} \in \mathbb{R}^{D}
     $$
     *（注：源码 `SingleHeadAtt` 中虽然初始化了 `Wk, Wq` 参数，但 `forward` 中并未乘这两个矩阵，而是直接做点积缩放。）*

---

### 4.4 模块四：类别节点提取、MLP 二分类打分与任务输出

1. **提取类别节点**：利用布尔掩码 `true_nodes_mask`，从全图 $N$ 个节点中**仅切出最后 $C$ 个类别节点**（若 Batch 大小为 $B$，则切出 `[B * C, D]`），原图节点与 NOI 节点的向量到此完成使命、直接丢弃。
2. **三层共享 MLP 打分（`MLP([D, 2D, D, 1])`）**：对每个类别节点向量独立做二分类匹配度打分：
   - 第 1 层：`Linear(D -> 2D)` $\to$ `BatchNorm1d(2D)` $\to$ `ReLU`
   - 第 2 层：`Linear(2D -> D)` $\to$ `BatchNorm1d(D)` $\to$ `ReLU`
   - 第 3 层：`Linear(D -> 1)`（纯线性层，无 BN、无激活），输出标量 Logit。
3. **重排为 `[B, C]` 并生成六大任务的最终预测**：
   - **Cora Node ($C=7$) / PubMed Node ($C=3$) / Arxiv ($C=40$) / WN18RR ($C=11$)**：
     直接沿类别维取最大值下标 `pred = logits.argmax(dim=-1)`，即预测的论文类别编号或知识图谱关系编号（评估指标：**Multiclass Accuracy**）。
   - **Cora Link ($C=2$) / PubMed Link ($C=2$)**：
     先沿长度为 2 的类别维做 `probs = softmax(logits, dim=-1)`，取第 `1` 列 `probs[:, 1]`（即对应 `"two papers have co-citation"` 类别节点的概率）作为存在连边的预测置信度（评估指标：**Binary AUROC**；若需硬判别则取 `logits.argmax(dim=-1)`）。

### GNN 多层推理 + Readout 完整展开伪代码

```python
import math
import torch
import torch.nn.functional as F


def eval_batchnorm1d(x, bn_layer):
    """推理态 BatchNorm1d 展开：使用训练期冻结的 running_mean 与 running_var。"""
    return F.batch_norm(
        x,
        running_mean=bn_layer.running_mean,
        running_var=bn_layer.running_var,
        weight=bn_layer.weight,
        bias=bn_layer.bias,
        training=False,
        eps=bn_layer.eps,
    )


@torch.no_grad()
def ofa_gnn_inference(
    x, edge_index, edge_type, edge_attr, true_nodes_mask, num_classes,
    llm_proj, gnn_convs, gnn_bns, mlp_lins, mlp_bns,
    backbone="rgcn", jk_mode="last", task_eval_type="multiclass"
):
    """
    展开 BinGraphModel / BinGraphAttModel 的完整推理过程。
    输入:
      x:               [N_total, 768]   批内所有 Prompted Subgraph 拼接后的节点初始向量
      edge_index:      [2, E_total]     拼接后的边索引
      edge_type:       [E_total]        结构关系编号 0..4
      edge_attr:       [E_total, 768]   拼接后的边初始向量
      true_nodes_mask: [N_total]        标记所有候选类别节点的布尔掩码 (共 B * C 个 True)
      num_classes:     int              当前任务的候选类别数 C (7 / 3 / 40 / 2 / 11)
    """
    # 1. 输入特征共享投影 (768 -> D, 默认 D=768)
    h0 = F.linear(x, llm_proj.weight, llm_proj.bias)            # [N_total, D]
    xe = F.linear(edge_attr, llm_proj.weight, llm_proj.bias)    # [E_total, D] (后续各层固定复用!)

    # 2. L 层 RGCN 或 RGAT 消息传递
    num_layers = len(gnn_convs)
    h = h0
    layer_outputs = []

    for l in range(num_layers):
        conv = gnn_convs[l]
        if backbone == "rgcn":
            h = rgcn_forward(
                h, edge_index, edge_type, xe,
                conv.weight, conv.root, conv.bias
            )
        elif backbone == "rgat":
            h = rgat_forward_readable(conv, h, xe, edge_index, edge_type)

        # 每层必过 BatchNorm1d；仅前 L-1 层过 ReLU，最后一层不过 ReLU！
        h = eval_batchnorm1d(h, gnn_bns[l])
        if l < num_layers - 1:
            h = F.relu(h)

        layer_outputs.append(h)                                 # [N_total, D]

    # 3. 跨层聚合 (Jumping Knowledge)
    if jk_mode == "last":
        # BinGraphModel (default_config.yaml 默认)
        node_emb = layer_outputs[-1]                            # [N_total, D]
    elif jk_mode == "none":
        # BinGraphAttModel (e2e_all_config.yaml 默认)：用初始 h0 注意力池化各层输出
        H_stack = torch.stack(layer_outputs, dim=1)             # [N_total, L, D]
        query = h0.unsqueeze(1)                                 # [N_total, 1, D]
        D = h0.shape[-1]
        attn_scores = torch.bmm(query, H_stack.transpose(1, 2)) / math.sqrt(D)  # [N_total, 1, L]
        attn_weights = F.softmax(attn_scores, dim=-1)           # [N_total, 1, L]
        node_emb = torch.bmm(attn_weights, H_stack).squeeze(1)  # [N_total, D]

    # 4. 只抠出候选类别节点表示
    class_emb = node_emb[true_nodes_mask]                       # [B * C, D]

    # 5. 三层共享 MLP 二分类打分器: D -> 2D -> D -> 1
    z = F.linear(class_emb, mlp_lins[0].weight, mlp_lins[0].bias)  # [B * C, 2D]
    z = F.relu(eval_batchnorm1d(z, mlp_bns[0]))

    z = F.linear(z, mlp_lins[1].weight, mlp_lins[1].bias)          # [B * C, D]
    z = F.relu(eval_batchnorm1d(z, mlp_bns[1]))

    logits_flat = F.linear(z, mlp_lins[2].weight, mlp_lins[2].bias)  # [B * C, 1]

    # 6. 还原为每个样本 C 个候选分值，输出预测结果
    logits = logits_flat.view(-1, num_classes)                  # [B, C]

    if task_eval_type == "multiclass":
        # Cora Node (7), PubMed Node (3), Arxiv (40), WN18RR (11)
        pred_class = torch.argmax(logits, dim=-1)               # [B]
        return pred_class, logits
    elif task_eval_type == "binary_link_auc":
        # Cora Link (2), PubMed Link (2): 取第 1 类 ("有共引") 的 Softmax 概率算 AUC
        pos_prob = F.softmax(logits, dim=-1)[:, 1]              # [B]
        return pos_prob, logits
```

---

### 4.5 激活函数与稀疏性分布对比（面向硬件稀疏加速）

OFA 的 RGCN 与 RGAT 在外层骨架上共享**层间 `ReLU`**，但在单层算子内部存在本质差异，直接决定了各 GEMM / 聚合算子能否利用元素级零值稀疏（Activation Sparsity）：

| 计算位置 / 算子 | `RGCNEdgeConv` | `RGATEdgeConv` | 稀疏加速可利用性说明 |
| :--- | :--- | :--- | :--- |
| **层间输出激活**<br/>(`MultiLayerMessagePassing`) | 第 `0..L-2` 层过 `BN + ReLU`<br/>第 `L-1` 层仅过 `BN`（**无 ReLU**） | **完全相同**：第 `0..L-2` 层过 `BN + ReLU`<br/>第 `L-1` 层仅过 `BN`（**无 ReLU**） | 第 `0` 层输入 `x` 稠密；**第 `1..L-1` 层输入 `x` 两者均具 ~50% 元素级 ReLU 稀疏**。 |
| **自环分支 GEMM**<br/>(`x @ root_weight`) | 第 `1..L-1` 层输入 `x` 含 ~50% 零值 | 第 `1..L-1` 层输入 `x` 含 ~50% 零值 | **两者均可**在第 `1..L-1` 层直接做输入激活元素级稀疏加速。 |
| **层内边消息生成**<br/>(`message`) | **`ReLU(x[src] + xe)`**<br/>（层内多一次 `ReLU`！） | 打分用 `LeakyReLU(0.01)`（非零）；<br/>聚合值 `values = x[src] + lin_edge(xe)` **无激活**！ | **仅 RGCN 有层内消息 ReLU 稀疏**（连第 `0` 层也稀疏）！RGAT 中稀疏的 `x[src]` 加上稠密的 `lin_edge(xe)` 后，`values` 变为**完全稠密**。 |
| **关系变换 GEMM**<br/>(`aggregated @ weight[r]`) | **双料稀疏**：无该关系入边的顶点**整行全 0** + 有入边的行仍保留部分 **ReLU 元素 0** | **仅整行全 0 稀疏（Row Sparsity）**：有入边的行是稠密的，但无该关系入边的行严格全 0 | 对 `r=1,2,3,4` 提示关系，全图仅 `1`、`2` 或 `C` 个顶点有入边，**两者均可直接跳过 >90% 的全零行**；`r=0` 时外挂的 `1+C` 个提示节点行同样全 0。 |
| **边特征线性变换**<br/>(`lin_edge(xe)`) | 无此层 | `Linear(D -> D)`，输入 `xe` 稠密 | 虽无 ReLU 稀疏，但单图内不同边向量极少（引文网仅 **2** 种，WN18RR 最多 **25** 种），可去重计算后按边索引复用。 |
| **前端 SBERT / 后端 MLP** | SBERT 用 **`GELU`**（无精确零）；`MLP` 前两层带 `BN + ReLU` | 完全相同 | `MLP` 的第 2 层（`2D->D`）与第 3 层（`D->1`）输入具 ~50% ReLU 稀疏；第 1 层输入无 ReLU（因 GNN 末层跳过 ReLU）。 |

---

## 5. 全链路张量形状追踪（以单样本推理为例）

假设隐藏维度 $D = 768$，层数 $L = 6$，单个待测样本采样出 $N_{\text{feat}}$ 个子图节点和 $E_{\text{feat}}$ 条子图内部边（WN18RR 含正逆双向故为 $2 E_{\text{sub}}$ 条），下表给出每一步的确切张量维度：

| 计算阶段 | 张量名称 | Cora / PubMed / Arxiv 节点分类<br/>($C \in \{7, 3, 40\}$) | Cora / PubMed 链路预测<br/>($C = 2$) | WN18RR 知识图谱预测<br/>($C = 11$) |
| :--- | :--- | :--- | :--- | :--- |
| **1. 离线 Sentence-BERT** | 预编码向量维度 | `768` (L2 归一化) | `768` (L2 归一化) | `768` (L2 归一化) |
| **2. Prompted Graph 拼装** | 节点总数 $N$ | $N_{\text{feat}} + 1 + C$ | $N_{\text{feat}} + 1 + 2$ | $N_{\text{feat}} + 1 + 11$ |
| | 边总数 $E$ | $E_{\text{feat}} + 2 + 2C$ | $E_{\text{feat}} + 4 + 4$ | $2E_{\text{sub}} + 4 + 22$ |
| | `r=0` (`f2f`) 边数 | $E_{\text{feat}}$ | $E_{\text{feat}}$ | $2E_{\text{sub}}$（正+逆） |
| | `r=1,3` (`f2n`/`n2f`) | 各 `1` 条 | 各 `2` 条 | 各 `2` 条（区分 $h, t$ 向量） |
| | `r=2,4` (`n2c`/`c2n`) | 各 $C$ 条 | 各 `2` 条 | 各 `11` 条 |
| **3. `llm_proj` 投影** | `h0`, `xe` | `[N, 768]`, `[E, 768]` | `[N, 768]`, `[E, 768]` | `[N, 768]`, `[E, 768]` |
| **4. $L$ 层 RGCN / RGAT** | `node_emb` | `[N, 768]` | `[N, 768]` | `[N, 768]` |
| **5. 抠取类别节点** | `class_emb` | `[C, 768]` | `[2, 768]` | `[11, 768]` |
| **6. `MLP(768->1536->768->1)`** | `logits` | `[1, C]` | `[1, 2]` | `[1, 11]` |
| **7. 最终推理输出** | `prediction` | `argmax` $\in \{0..C-1\}$ | `softmax[:, 1]` $\in (0, 1)$ | `argmax` $\in \{0..10\}$ |

---

## 6. 源码文件定位对照索引（便于按需核查）

若后续需要对照仓库具体实现，只需按此索引定点查阅对应文件，无需通读全库：

- **主入口与推理评估指标绑定**：[run_cdm.py](file:///D:/Bishe/PIM/gnnear/OneForAll/run_cdm.py#L47-L153)、[metric.py](file:///D:/Bishe/PIM/gnnear/OneForAll/gp/lightning/metric.py#L11-L37)
- **六大任务配置与 `*_eval` 参数**：[task_config.yaml](file:///D:/Bishe/PIM/gnnear/OneForAll/configs/task_config.yaml#L1-L135)、[data_config.yaml](file:///D:/Bishe/PIM/gnnear/OneForAll/configs/data_config.yaml#L1-L115)、[e2e_all_config.yaml](file:///D:/Bishe/PIM/gnnear/OneForAll/e2e_all_config.yaml)
- **原始图加载与五类文本模板**：
  - Cora：[data/single_graph/Cora/gen_data.py](file:///D:/Bishe/PIM/gnnear/OneForAll/data/single_graph/Cora/gen_data.py#L24-L93)
  - PubMed：[data/single_graph/Pubmed/gen_data.py](file:///D:/Bishe/PIM/gnnear/OneForAll/data/single_graph/Pubmed/gen_data.py#L7-L60)
  - Arxiv：[data/single_graph/arxiv/gen_data.py](file:///D:/Bishe/PIM/gnnear/OneForAll/data/single_graph/arxiv/gen_data.py#L84-L110)
  - WN18RR：[data/KG/gen_data.py](file:///D:/Bishe/PIM/gnnear/OneForAll/data/KG/gen_data.py#L11-L140)
- **Sentence-BERT 分词、编码与归一化**：[utils.py](file:///D:/Bishe/PIM/gnnear/OneForAll/utils.py#L13-L37)、[models/model.py (`LLMModel`)](file:///D:/Bishe/PIM/gnnear/OneForAll/models/model.py#L195-L340)
- **数据集切分、防泄漏训练底图与采样拼接**：[task_constructor.py](file:///D:/Bishe/PIM/gnnear/OneForAll/task_constructor.py#L33-L250)、[gp/utils/graph.py (`sample_fixed_hop_size_neighbor`)](file:///D:/Bishe/PIM/gnnear/OneForAll/gp/utils/graph.py#L32-L47)、[ofa_datasets.py (`GraphTextDataset` 及其子类)](file:///D:/Bishe/PIM/gnnear/OneForAll/ofa_datasets.py#L95-L443)
- **输入投影、多层封装、RGCN/RGAT 算子与 MLP 读出**：[models/model.py (`BinGraphModel` / `BinGraphAttModel`)](file:///D:/Bishe/PIM/gnnear/OneForAll/models/model.py#L80-L184)、[gp/nn/models/GNN.py](file:///D:/Bishe/PIM/gnnear/OneForAll/gp/nn/models/GNN.py#L89-L123)、[gp/nn/layer/pyg.py (`RGCNEdgeConv` / `RGATEdgeConv`)](file:///D:/Bishe/PIM/gnnear/OneForAll/gp/nn/layer/pyg.py#L16-L159)、[gp/nn/models/util_model.py (`MLP`)](file:///D:/Bishe/PIM/gnnear/OneForAll/gp/nn/models/util_model.py#L10-L120)

---

## 7. GEMM 算子执行分析

将前端 **Sentence-BERT（6 层 DistilBERT）** 与后端 **OneForAll GNN（`llm_proj` + 6 层 RGCN/RGAT + 3 层 MLP）** 全流程中的所有 **GEMM 算子**按 $[M, K] \times [K, N]$ 的标准矩阵乘维度拉通对比，可以看到前后两端的重型 GEMM 矩阵形状高度同构（均围绕 $K=N=768$、$M \approx 120\sim 200$ 展开），而后端的稀疏提示边与去重边投影则退化为极瘦的 **Skinny GEMM / GEMV**。

### 前端 Transformer（Sentence-BERT：`multi-qa-distilbert-cos-v1`）GEMM 全览

**基本参数**：共 `6` 层，隐藏维 $D=768$，注意力头数 $H=12$，单头维度 $d_k=64$，FFN 中间维 $3072$；输入粒度为**单个顶点文本序列**，序列长度 $S$（Cora 均值 `179`，PubMed 均值 `383`，截断上限 `500`）。

| 算子名称 | GEMM 形状 $[M, K] \times [K, N]$ | 单层次数 / 批大小 | 单层 MACs ($S=179$ Cora) | 权重大小 (INT8) | 算术强度 & 硬件映射特征 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Q / K / V 投影** | $[S,\ 768] \times [768,\ 768]$ | 3 次独立 GEMM | `316.7 M` | $3 \times 576\text{ KB}$ | **标准方阵大 $M$**：`[179, 768]×[768, 768]`，切分为 `6×24` 个 $32\times 32$ Tile，PE 利用率极高 |
| **Attention $QK^T$** | $[S,\ 64] \times [64,\ S]$ | `Batch = 12` (12 Heads) | `24.6 M` | 0 (激活×激活) | **小 $K$ 批处理**：$K=64$，$M=N=S$；长文本（PubMed $S=383$）时占比飙升至 `112.7 M` |
| **Attention $A \cdot V$** | $[S,\ S] \times [S,\ 64]$ | `Batch = 12` (12 Heads) | `24.6 M` | 0 (激活×激活) | **小 $N$ 批处理**：$N=64$（仅 2 列 $32\times 32$ Tile），依赖 12 个 Head 跨 32 PE 并行 |
| **O 输出投影** | $[S,\ 768] \times [768,\ 768]$ | 1 次 | `105.6 M` | $576\text{ KB}$ | 同 Q/K/V 形状 |
| **FFN Up** | $[S,\ 768] \times [768,\ 3072]$ | 1 次 | `422.3 M` | $2.25\text{ MB}$ | **绝对算力大头**（占单层 32%），`6×96` 个 Tile，纯 Compute-Bound |
| **FFN Down** | $[S,\ 3072] \times [3072,\ 768]$ | 1 次 | `422.3 M` | $2.25\text{ MB}$ | **绝对算力大头**（占单层 32%），$K=3072$ 极长，输出驻留复用率最高 |

- **前端算子小结**：单层合计约 **`1.32 GMACs`**（6 层约 **`7.90 GMACs/顶点`**）；激活函数为 **`GELU`**（无精确零值，属于稠密激活）。

### 后端 GNN（OneForAll：`llm_proj` + 6 层 RGCN/RGAT + `MLP`）GEMM 全览

**基本参数**：隐藏维 $D=768$（INT8，依据 OFA 论文 Appendix D.1），默认共 `6` 层（联合训练为 `7` 层），单子图含 $N_{\text{feat}}$ 个原图点 + `1` 个 NOI 点 + $C$ 个类别点；以 **4-子图打包（1 个 SG）** 为典型执行批粒度：
- **Cora Node ($C=7$)**：$N_{\text{SG}} \approx 122$，4 个 NOI，28 个类别点；
- **PubMed Node ($C=3$)**：$N_{\text{SG}} \approx 179$，4 个 NOI，12 个类别点；
- **Arxiv ($C=40$)**：$N_{\text{SG}} \approx 150\sim 200$，4 个 NOI，160 个类别点；
- **WN18RR ($C=11$)**：4 个 NOI，44 个类别点，唯一边向量种类最多 25 种。

| 阶段 / 算子名称 | GEMM 形状 $[M, K] \times [K, N]$<br/>（已做行稀疏跳零 / 边去重） | 4-SG 下典型 $M$ 值 | 单层权重 (INT8) | 激活稀疏特征（见 §4.5） | 算术强度 & 形态分类 |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`llm_proj` (点投影)**<br/>*(仅进入前跑 1 次)* | $[N_{\text{total}},\ 768] \times [768,\ 768]$ | `122 ~ 180` | `576 KB` | 稠密（SBERT L2 归一化输出） | **Heavy GEMM**（与 Q/K/V 同构） |
| **`llm_proj` (边投影)**<br/>*(仅进入前跑 1 次)* | $[E_{\text{uniq}},\ 768] \times [768,\ 768]$ | 引文网: **`2`**<br/>WN18RR: **`25`** | 复用点投影权重 | 稠密（去重后行数极小） | **Skinny GEMM / GEMV** |
| **GNN `r=0` (`f2f`)**<br/>*(每层 1 次，共 6 层)* | $[N_{\text{feat}},\ 768] \times [768,\ 768]$ | `122 ~ 179` | `576 KB` | **RGCN**：含层内 ReLU 稀疏（~50% 零）<br/>**RGAT**：非零行稠密 | **Heavy GEMM**（极端 Compute-Bound） |
| **GNN `W_root` (自环)**<br/>*(每层 1 次，共 6 层)* | $[N_{\text{total}},\ 768] \times [768,\ 768]$ | `122 ~ 200` | `576 KB` | **Layer 1..5 均有 ~50% ReLU 稀疏**（RGCN/RGAT 皆有） | **Heavy GEMM**（极端 Compute-Bound） |
| **GNN `r=1, 3, 4` 提示边**<br/>*(每层 3 次，共 6 层)* | $[M_r,\ 768] \times [768,\ 768]$ | **`4`** (节点任务)<br/>**`4 ~ 8`** (链路/KG) | 各 `576 KB` | **>95% 整行全零稀疏**，跳过全零行后仅剩 4~8 行 | **极瘦 Skinny GEMM / GEMV**（Memory-Bound） |
| **GNN `r=2` (`n2c` 类别)**<br/>*(每层 1 次，共 6 层)* | $[4C,\ 768] \times [768,\ 768]$ | Link: **`8`** / PubMed: **`12`**<br/>Cora: **`28`** / WN: **`44`**<br/>Arxiv: **`160`** | `576 KB` | **行稀疏**（仅 $4C$ 个类别行非零） | 小 $C$ 为 Skinny/中等；**Arxiv 为 Heavy GEMM** |
| **RGAT `lin_edge(xe)`**<br/>*(仅 RGAT 每层 1 次)* | $[E_{\text{uniq}},\ 768] \times [768,\ 768]$ | 引文网: **`2`**<br/>WN18RR: **`25`** | `576 KB` | 去重前 $E \approx 400$（重型）；**去重后仅 2~25 行** | **Skinny GEMM / GEMV**（去重后转 Memory-Bound） |
| **Readout `MLP_0`**<br/>*(仅末层后 1 次)* | $[4C,\ 768] \times [768,\ 1536]$ | `8 ~ 160` | `1.125 MB` | 稠密（末层 GNN 跳过 ReLU） | 中等 / Heavy GEMM（Arxiv 重） |
| **Readout `MLP_1`**<br/>*(仅末层后 1 次)* | $[4C,\ 1536] \times [1536,\ 768]$ | `8 ~ 160` | `1.125 MB` | **~50% ReLU 稀疏** | 中等 / Heavy GEMM |
| **Readout `MLP_2`**<br/>*(仅末层后 1 次)* | $[4C,\ 768] \times [768,\ 1]$ | `8 ~ 160` | `0.75 KB` | **~50% ReLU 稀疏** | 极轻向量内积（可忽略） |

---

### 7.1 Baseline_Heat 配置

**HEAT（MICRO '25）** 采用 **NPU + DIMM 级共享 NDP** 异构架构（28nm 工艺，逻辑时钟统一综合于 **500 MHz**），硬件配置与量化位宽策略如下：

#### 1. 硬件架构配置（HEAT Table 4）

| 模块域 | 组件 | 规格配置 | 面积 ($\text{mm}^2$) | 功耗 ($\text{mW}$) | 关键性能参数 / 瓶颈说明 |
| :--- | :--- | :--- | :---: | :---: | :--- |
| **NPU**<br/>(主机侧) | PE Array | `32 × PE`，每 PE 含 `32×32` 1-bit Output-Stationary SA + `32×32` SU | 0.88 | 200.70 | 支持任意 $m\text{-bit } W \times n\text{-bit } X$ 的 bit-serial 分解；SA 与 SU 流水重叠 |
| | SFUs | Softmax / LayerNorm / GELU / 量化专用单元 | 0.28 | 11.98 | 与前序 GEMM 流式融合 |
| | NPU Buffer | `512 KB`（含 Input / Weight / Output Buffer + Encode Table） | 1.28 | 114.25 | 通过 `Encode Table` 跳过跨 SG 重复顶点的重编码 |
| **NDP**<br/>(DIMM Buffer Chip) | SIMD Cores | `32 × 16-way` INT8 MAC 阵列（共 **512 lanes** @ 500 MHz） | 0.13 | 38.69 | 峰值算力 **$256\text{ GMAC/s}$**（$512\text{ GOPS}$） |
| | 片上 5 类 Buffer | Adj `12 KB` / Weight `48 KB` / Feature `128 KB` / Agg `128 KB` / Hot `96 KB` | 1.13 | 97.62 | Feature/Agg Buffer 最多各存 170 个 768B 顶点；Hot Buffer 最多存 128 个热顶点 |
| **DRAM** | `DDR4_8Gb_x4_3200` | 1 DIMM = 2 Ranks × 16 GB（每 Rank 16 Banks，Row Size 8 KB） | — | — | 外部总线 **`25.6 GB/s`**；DIMM 内部双 Rank 聚合带宽 **`51.2 GB/s`** |

> [!IMPORTANT]
> **HEAT NDP 的 Roofline 算力瓶颈**：在双 Rank 内部 `51.2 GB/s`（`102.4 Bytes/cycle` @ 500 MHz）与 `512 MACs/cycle` 算力下，NDP 的算术强度拐点仅为 **$\text{OI}_{\text{ridge}} = 5.0\text{ MACs/Byte}$**（单 Rank 下为 `10.0 MACs/Byte`）。对于 OFA 的 $D=768$ GNN，只要超过 5 个顶点复用同一块 $768\times 768$ 权重矩阵（如 `llm_proj`、`r=0`、`W_root`），在 NDP 上执行 GEMM 就会迅速陷入严重的 **Compute-Bound**。

#### 2. HEAT 量化与位宽选择策略
- **前端 Transformer（全局拓扑感知混合精度，HEAT Algorithm 1 + §6.1）**：
  - 依据全图全局节点度数降序排列，选取 Top-$\alpha$（默认 $\alpha = 0.1$，即前 10%）高连接度节点作为 **Key 顶点**，其余 90% 作为 **Non-Key 顶点**。
  - **高精度档（Key 顶点）**：位宽范围为 8-bit ~ 10-bit，默认采用 **`10-bit 激活 × 8-bit 权重`**（`10×8b`）。
  - **低精度档（Non-Key 顶点）**：位宽范围为 2-bit ~ 7-bit，需在训练期通过 **Successive Halving (SH)** 根据训练损失按数据集搜索确定（例如论文 Fig. 6 示例为 `2×4b`，Cora Node 对应 `4×7b`，PubMed Node 对应 `5×5b`，PubMed Link 对应 `2×7b`）；低比特权重由 8-bit 权重经缩放截断公式 $Q = \text{clip}(\lfloor X_{8\text{bit}} / S \rfloor)$ 在线导出，无需多份存储。
- **后端 GNN（RGCN / RGAT）**：统一保持 **`8-bit`（INT8）** 计算。

---

### 7.2 TopoTaskFlow（迭代中的系统优化设计Idea）

#### 7.2.1 任务感知层次化混合精度量化（纯 PTQ）

##### (1) 核心观察与动机
对 OneForAll 子图推理过程进一步剖析，发现 HEAT 仅依赖“全图静态全局度数”划分重要性的假设存在两个局限：
1. **全局拓扑不能完全代表当前子图推理的重要性依据**：在局部 $K$-hop 诱导子图内，某些全图度数不高的桥接节点往往承担了关键的局部结构汇聚作用，反之全图高度数节点在特定查询子图中可能处于边缘位置。
2. **信息随距离目标节点的跳数递增而逐步衰减**：随着节点从待测目标节点（Target / Seed Node）向外扩展（1-hop $\to$ 2-hop $\to \dots$），外围节点在消息传递中对最终预测结果提供的有效信息量是逐步递减的。

##### (2) 任务感知重要性公式（纯 PTQ，无需 QAT）
基于上述观察，**TopoTaskFlow** 提出兼顾 **全局拓扑（Global Degree）**、**局部子图拓扑（Local Degree）** 以及 **目标节点距离衰减（Hop Decay）** 的任务感知节点重要性度量公式：

$$
S_q(u) = \frac{1 + 0.5\,\dfrac{d_{\mathrm{global}}(u)}{D_{\mathrm{global}}} + 0.5\,\dfrac{d_{\mathrm{local},q}(u)}{D_{\mathrm{local}}}}{\sqrt{\mathrm{step}_q(u)}}
$$

其中：
- $d_{\mathrm{global}}(u)$ 为节点 $u$ 在全图中的全局度数，$D_{\mathrm{global}}$ 为全局度数归一化尺度；
- $d_{\mathrm{local},q}(u)$ 为节点 $u$ 在当前查询任务 $q$ 采样子图中的局部度数，$D_{\mathrm{local}}$ 为局部度数归一化尺度；
- $\mathrm{step}_q(u)$ 为节点 $u$ 到查询任务 $q$ 目标节点（Seed / Task Node）的跳数距离，通过分母 $\sqrt{\mathrm{step}_q(u)}$ 刻画信息随跳数的衰减效应。

##### (3) 层次化三档量化策略与精度表现
在按 $S_q(u)$ 对子图内节点进行降序排名（Rank）后，**TopoTaskFlow** 采用 **对称三档层次化精度分配策略**：

| 节点排名区间 | 节点占比 | 精度档位 | 量化位宽（激活 × 权重） |
| :--- | :---: | :---: | :---: |
| **Top-$\alpha$（前 $\alpha$）** | $\alpha$ | **高精度** | **`A8W8`**（8-bit 激活 × 8-bit 权重） |
| **Middle（中间区间）** | $1 - 2\alpha$ | **中精度** | **`A8W4`**（8-bit 激活 × 4-bit 权重） |
| **Bottom-$\alpha$（后 $\alpha$）** | $\alpha$ | **低精度** | **`A4W4`**（4-bit 激活 × 4-bit 权重） |

- **$\alpha$ 贪心搜索**：在无需重新训练的前提下，通过**贪心搜索 $\alpha$ 从 `10%` 递增至 `50%`**（当 $\alpha = 50\%$ 时退化为前 50% `A8W8` + 后 50% `A4W4` 的两档配置），在精度约束下自动寻找最优的混合精度比例。
- **前端 Transformer 表现**：在**无需量化感知训练（QAT）、纯训练后量化（PTQ）**的前提下，已在多个 OFA 下游任务上**持平甚至超过 FP32 基准精度**；且 `A8W8 / A8W4 / A4W4` 全部为 2 的幂次标准位宽，相比 HEAT 的非规整位宽（如 `10×8b`、`4×7b`）对硬件位宽打包、对齐与脉动阵列映射更加友好。
- **后端 GNN 表现**：依然保持 **`8-bit`（INT8）** 计算。前端 TopoTaskFlow PTQ 与后端 8-bit GNN 结合，在保证推理基本无损的同时，整体精度与硬件适配度均优于 HEAT 仅依赖全局度数的量化策略。

---

#### 7.2.2 图内剪枝与图间融合：面向子图推理的无损计算重构

##### (1) 动机与建模前提：子图角色异质性带来的挑战与机遇

在文本属性图（TAG）与 OneForAll 的子图采样推理范式下，每个待测查询 $q$（单个目标节点或节点对）会各自采样出一张独立的局部 $K$-hop 诱导子图，并外挂专属的 `NOI` 与候选类别节点 `Class`。这种结构特征带来了一个独特的矛盾：
- **朴素公共计算冗余消除失效**：即便不同查询子图 $q_1, q_2$ 共享同一个原图顶点 $u$，由于 $u$ 在两张子图中的拓扑角色不同（例如在 $q_1$ 中是 1-hop 节点，在 $q_2$ 中是 2-hop 边界节点，诱导子图截断后的邻域也不同），无法像全图推理那样直接把多层中间状态全局合并去重。
- **由此催生两项互补的无损优化机遇**：
  1. **图内反向依赖剪枝（Intra-Subgraph Backward Dependency Pruning）**：利用最终 Readout 只读取 `Class` 节点的稀疏输出特性，沿计算图反向追踪可达依赖，逐层裁剪对最终预测零贡献的冗余节点与无效关系权重；
  2. **图间按层融合执行（Inter-Subgraph Layer-Wise Fusion）**：将同一批次（Batch / SG）内的多张子图按 GNN 层号对齐融合，使高层被剪枝后剩余的少量活跃顶点重新聚合成饱满的 GEMM 批次，**单次加载并复用关系权重 $W_r$**，消除计算阵列空转。

> [!NOTE]
> **建模简化前提（边特征去重常驻与忽略独立 `llm_proj`）**：  
> 1. **边特征向量**：标准 RGCN（ESWC '18）与 RGAT（2019）本身不含连续的边特征向量；在 OneForAll 框架下，经去重后的唯一边向量在引文网（Cora / PubMed / Arxiv）全图仅 **2 条**（`1.5 KB`），在知识图谱（WN18RR）中最多仅 **25 条**（`19 KB`），可在离线投影后常驻片上极小缓存，**不产生额外 DRAM 访存与 GEMM 瓶颈**。  
> 2. **输入投影层 `llm_proj`**：在前端文本编码与后端 GNN 之间，仅存在一次静态的 $768 \to 768$ 线性映射 `llm_proj`（且在 HEAT 原论文建模中亦未单独拆分，可直接视为与前端编码输出融合或忽略）。因此本节在建模与调度分析中**忽略独立的 `llm_proj` 阶段**，直接以顶点初始特征 $\mathbf{h}^{(0)}(u)$ 进入多层 GNN，聚焦于节点特征矩阵与关系权重矩阵 $W_r$ 的执行过程。

##### (2) 图内反向依赖剪枝（Intra-Subgraph Backward Dependency Pruning）

**1. 数学无损性依据**  
在推理态（`model.eval()`）下，OneForAll 后端 GNN 的全部算子满足严格局部因果性：
1. 每层的 `BatchNorm1d` 使用训练期冻结的全局 `running_mean` 与 `running_var`，属于**逐节点独立变换**，不存在跨节点统计依赖；
2. 最终 Readout（`true_nodes_mask`）**仅读取第 $L$ 层输出中的 $C$ 个类别节点 $\mathcal{C}_q$**（即使在 `JK = "none"` 的跨层注意力模式下，也仅读取 $\mathcal{C}_q$ 在各层的状态）。

因此，对任意查询子图 $q$，从第 $L$ 层输出所需节点集 $\mathcal{V}_q^{(L)} = \mathcal{C}_q$ 出发，沿消息传递的有向边反向递推，即可精确求出第 $l$ 层（$l = L, L-1, \dots, 1$）唯一需要计算输出表示的**有效活跃顶点集（Active Vertex Set）** $\mathcal{V}_q^{(l)}$：

$$
\mathcal{V}_q^{(L)} = \mathcal{C}_q, \qquad
\mathcal{V}_q^{(l-1)} = \mathcal{V}_q^{(l)} \cup \Big\{\, u \;\Big|\; \exists\, v \in \mathcal{V}_q^{(l)},\; (u \to v) \in \mathcal{E}_q \,\Big\}
$$

其中，$\mathcal{E}_q$ 表示查询子图 $q$（Prompted Subgraph）的**有向边集合**（包含 `r=0` 的原图内部边与 `r=1..4` 的提示边），$(u \to v) \in \mathcal{E}_q$ 表示子图 $q$ 中存在从源节点 $u$ 指向目标节点 $v$ 的有向消息传递边；$\mathcal{C}_q$ 为子图 $q$ 中的 $C$ 个候选类别节点集合。

任何满足 $v \notin \mathcal{V}_q^{(l)}$ 的节点在第 $l$ 层均属于**无依赖冗余节点（Redundant Nodes）**——无论其状态如何，在剩余 $L - l$ 跳内均不可达任何类别节点，**跳过其全部聚合与组合计算在数学上 100% 逐比特无损**。

**2. 默认 $L = 6$ 层的逐层活跃顶点收缩与权重跳过**  
在 Prompted Graph 中，节点按到 `Class` 节点的距离自然分层为 `Class` $\leftrightarrow$ `NOI` $\leftrightarrow$ `Target` $\leftrightarrow$ `1-hop` $\leftrightarrow$ `2-hop`。以默认 $L = 6$ 层为例，各层有效活跃顶点集逐层收缩如下表所示：

| GNN 层号 $l$ | 活跃顶点集 $\mathcal{V}_q^{(l)}$（仅需算输出） | 单子图活跃顶点数 | 裁剪的冗余节点 | 本层实际需要的关系权重 $\mathcal{R}^{(l)}$（其余 0 读取） |
| :---: | :--- | :---: | :--- | :--- |
| **Layer 6** | `Class` | $C$ | `NOI` + 全部原图节点（**100% 裁剪**） | 仅 **`W_2`, `W_root`**（`W_0, W_1, W_3, W_4` **全部跳过**） |
| **Layer 5** | `Class + NOI` | $C + 1$ | 全部原图节点（**100% 裁剪**） | 仅 **`W_1, W_2, W_4, W_root`**（`W_0, W_3` **跳过**） |
| **Layer 4** | `Class + NOI + Target` | $C + 2$ 或 $C + 3$ | 全部 `1-hop` 与 `2-hop` 邻居（**100% 裁剪**） | 全集，但 **`W_0` 仅计算 `Target` 的 1~2 行** |
| **Layer 3** | `Class + NOI + Target + 1-hop` | $C + 1 + N_{\le 1}$ | 全部 `2-hop` 邻居（占子图 **70%~90%** 裁剪） | 全集，但 **`W_0` 仅计算 `Target + 1-hop`** |
| **Layer 2** | 全部节点（含 `2-hop`） | $N_{\text{feat}} + 1 + C$ | 无（`2-hop` 节点需向 Layer 3 的 `1-hop` 传消息） | 全集（`r=1..4` 仍做行稀疏跳零） |
| **Layer 1** | 全部节点（含 `2-hop`） | $N_{\text{feat}} + 1 + C$ | 无 | 全集（`r=1..4` 仍做行稀疏跳零） |

- **计算量剪枝效果**：在 6 层 GNN 中，Layer 4~6 整整三层中 100% 的 `1-hop` 和 `2-hop` 邻居全部剪除，Layer 3 又剪除占子图 70%~90% 的 `2-hop` 邻居，**仅靠图内反向依赖剪枝即可无损削减 60%~65% 的 GNN Combination MAC 计算量**，并彻底省去 Layer 5、Layer 6 对最重关系矩阵 `W_0` 的 DRAM 加载。

##### (3) 图间按层融合与关系权重复用（Inter-Subgraph Layer-Wise Fusion）

**1. 剪枝后的新瓶颈：高层矩阵极瘦与权重重复加载**  
虽然图内反向依赖剪枝大幅削减了计算量，但如果批内每张子图仍**独立逐张执行**，会立刻暴露两个硬件效率问题：
1. **关系权重反复加载**：每执行 1 张子图，都要把每层所需的 `576 KB` 关系权重矩阵 $W_r$ 从 DRAM 流式读取一遍；
2. **计算单元严重空转**：经过反向依赖剪枝后，单张子图在 Layer 4~6 的活跃节点锐减至仅 $C \sim C+3$ 个（例如 PubMed 仅 `3~5` 个，Link 仅 `2~4` 个），Layer 4 的 `r=0` 仅剩 `1~2` 行；单个关系的源/目标顶点数量远小于脉动阵列行宽，导致计算单元大面积空转。

**2. 批内按层融合的完整计算过程**  
将同一批次（Batch / SG）内的 $B$ 张子图 $\mathcal{B} = \{q_1, q_2, \dots, q_B\}$ **打破子图边界，按 GNN 层号 $l = 1 \to 6$ 同步推进、按关系横向拼接**：

```mermaid
flowchart TB
    subgraph Batch["同批次 B 张子图 (q_1, q_2, ..., q_B) 按层同步推进"]
        direction TB
        L12["Layer 1 ~ Layer 2 (全部节点存活)\n批内横向拼接存活顶点 -> 每层仅读 1 遍 W_r / W_root\n同时复用 Layer 0 特征 & Layer 1 共享顶点 W_root"]
        L3["Layer 3 (剪除全部 2-hop 边界节点，砍掉 70%~90% 节点)\n仅将 B 张子图的 1-hop + Target + NOI + Class 拼为紧凑批矩阵"]
        L4["Layer 4 (剪除全部 1-hop 节点)\n将 B 张子图的 Target(B~2B行) 拼批共享 1 遍 W_0;\nNOI/Class 拼批共享 W_1..W_4"]
        L5["Layer 5 (跳过 W_0, W_3)\n仅保留 B*(C+1) 个 Class+NOI 节点，拼批共享 1 遍 W_1, W_2, W_4, W_root"]
        L6["Layer 6 (跳过 W_0, W_1, W_3, W_4)\n仅保留 B*C 个 Class 节点，拼批共享 1 遍 W_2, W_root -> 送入 Readout MLP"]

        L12 --> L3 --> L4 --> L5 --> L6
    end
```

对于第 $l$ 层（$l = 1, 2, \dots, 6$），具体的 **四步融合算子执行流程** 如下：

1. **Step 1：反向依赖筛选与分关系紧凑索引构建**
   - 从批内 $B$ 张子图中仅提取第 $l$ 层的活跃顶点集合，构成批级活跃顶点表：
     $$\mathcal{V}_{\mathcal{B}}^{(l)} = \bigsqcup_{b=1}^{B} \mathcal{V}_{q_b}^{(l)}, \qquad M_{\text{total}}^{(l)} = \sum_{b=1}^{B} \left|\mathcal{V}_{q_b}^{(l)}\right|$$
   - 对本层活跃的关系 $r \in \mathcal{R}^{(l)}$，进一步筛出**在关系 $r$ 下至少有 1 条入边的存活目标顶点**，构成紧凑的非零行集合 $\mathcal{V}_{\mathcal{B}, r}^{(l)}$（行数为 $M_r^{(l)} = \sum_{b=1}^{B} |\mathcal{V}_{q_b, r}^{(l)}|$），在物理存储上彻底剔除全零行。

2. **Step 2：分关系稀疏聚合（Sparse Aggregation）**
   - 对每个活跃关系 $r \in \mathcal{R}^{(l)}$，各子图沿指向 $\mathcal{V}_{q_b, r}^{(l)}$ 的关系 $r$ 入边，从上一层存活特征 $\mathbf{H}_{\mathcal{B}}^{(l-1)}$ 中读取源节点特征并执行均值/注意力聚合，直接紧凑写入批级聚合矩阵：
     $$\mathbf{A}_{\mathcal{B}, r}^{(l)} \in \mathbb{R}^{M_r^{(l)} \times D}$$
   - （注：由于第 $l-1$ 层的存活集满足 $\mathcal{V}_q^{(l-1)} \supseteq \mathcal{N}_{\text{in}, q}(\mathcal{V}_q^{(l)})$，所有需要的源节点特征在上一层均已精确算好，无任何缺失。）

3. **Step 3：单次加载关系权重 + 饱满 GEMM 复用（Combination）**
   - 依次对每个活跃关系 $r \in \mathcal{R}^{(l)}$，将权重矩阵 $\mathbf{W}_r^{(l)} \in \mathbb{R}^{D \times D}$（`576 KB`）从 DRAM **仅流式加载 1 次**，直接对整个批次的紧凑聚合矩阵执行单次稠密矩阵乘：
     $$\mathbf{Z}_{\mathcal{B}, r}^{(l)} = \mathbf{A}_{\mathcal{B}, r}^{(l)} \, \mathbf{W}_r^{(l)} \in \mathbb{R}^{M_r^{(l)} \times D}$$
   - **双重收益**：
     * **权重访存直降 $B$ 倍**：$B$ 张子图共用同一份片上流式权重块；
     * **消除阵列空转**：即便单子图在 Layer 6 只有 $C=7$ 个 Class 点，当 $B=16$ 时融合行数立即恢复为 $M_2^{(6)} = 16 \times 7 = 112$ 行，在高层也能把计算阵列喂饱；且因为高层每子图存活点数极少，**高层甚至可以采用比底层更大的融合批大小 $B$**，而不会撑爆片上 SRAM。

4. **Step 4：存活点自环变换、分关系归约与层间激活**
   - 仅加载 1 次自环权重 $\mathbf{W}_{\text{root}}^{(l)}$，对本层全部存活顶点执行融合自环 GEMM：
     $$\mathbf{Z}_{\mathcal{B}, \text{root}}^{(l)} = \mathbf{H}_{\mathcal{B}}^{(l-1)}\!\left[\mathcal{V}_{\mathcal{B}}^{(l)}\right] \, \mathbf{W}_{\text{root}}^{(l)} \in \mathbb{R}^{M_{\text{total}}^{(l)} \times D}$$
   - 按各子图在 $\mathcal{V}_{\mathcal{B}}^{(l)}$ 中的紧凑偏移位置，将 $\mathbf{Z}_{\mathcal{B}, \text{root}}^{(l)}$ 与各活跃关系的 $\mathbf{Z}_{\mathcal{B}, r}^{(l)}$ 及偏置 $\mathbf{b}^{(l)}$ 累加，随后统一经过冻结参数的 `BatchNorm1d` 与 `ReLU`（Layer 6 跳过 `ReLU`），输出紧凑的下一层存活特征表 $\mathbf{H}_{\mathcal{B}}^{(l)} \in \mathbb{R}^{M_{\text{total}}^{(l)} \times D}$。

##### (4) 按层执行下的公共邻居无损计算复用边界

在按层融合推进的框架下，结合 **§7.2.1 的任务感知混合精度量化**，批内共享顶点在**严格保证无损**的前提下，可按以下边界挖掘复用：

| 复用层级 | 可精确复用的算子 / 状态 | 复用规则与成立条件 | 不可合并的独立状态 |
| :--- | :--- | :--- | :--- |
| **Layer 0** | 顶点前端编码与 DRAM 特征读取 $\mathbf{h}^{(0)}(u)$ | **精度向上对齐后 100% 复用**：同一顶点 $u$ 在批内不同子图中因 $S_q(u)$ 不同可能被分配不同编码精度（如 $q_1$ 需 `A8W8`、$q_2$ 需 `A4W4`）；此时将 $u$ 的编码精度**统一对齐到批内所需的最高精度**（$\max_{q \ni u}\text{Prec}_q(u)$），即可只编码 1 次、只读 1 次 DRAM 并在批内所有子图间无损复用 | — |
| **Layer 1 (自环)** | 自环线性变换 $\mathbf{h}^{(0)}(u)\,\mathbf{W}_{\text{root}}^{(1)}$ | **100% 复用**：在 Layer 0 精度向上对齐后，批内共享顶点 $u$ 的 $\mathbf{h}^{(0)}(u)$ 完全一致，且自环变换与邻居无关，只需计算 1 次 | — |
| **Layer 1 (邻域聚合)** | 共享顶点的 `r=0` 聚合结果与 $\mathbf{h}^{(1)}(u)$ | **入邻居完全一致时精确复用**：若 $u$ 在多张子图中都不是最外层 2-hop 边界点（即 $u$ 的全部原图邻居都在 2-hop 范围内被完整采入，且未触发每跳 `100` 节点的随机截断），则 $u$ 在各子图中的入邻居集合完全相同，其 `r=0` 聚合结果严格相等，可只算 1 次并复用 | **2-hop 最外层边界点**（其位于 3-hop 外的原图邻居会被不同子图差异化截断，导致入邻居集合不同）及触发采样截断的节点，需按子图独立聚合 |
| **Layer $\ge 2$** | 关系权重矩阵 $\mathbf{W}_r^{(l)}, \mathbf{W}_{\text{root}}^{(l)}$ 的批级复用 | 节点状态因已受各自子图 Prompt/NOI 信息回流影响而按子图独立维护，但**通过按层拼批共享同一份权重读取** | 各子图存活节点表示 $\mathbf{h}_{q_b}^{(l)}$ 独立维护 |

##### (5) 协同重构收益总结

将 **图内反向依赖剪枝**、**图间按层融合** 与 **共享顶点精确复用** 组合后，在不引入任何精度损失的前提下，实现了后端 GNN 计算与访存的全面重构：
1. **计算量大幅缩减**：反向依赖剪枝无损砍掉 60%~65% 的无效节点 Combination MAC，结合 Layer 0/1 共享节点自环与完整邻域复用进一步消除冗余；
2. **权重访存断崖式下降**：Layer 5/6 直接免去最重矩阵 `W_0` 加载，且所有活跃层权重通过批内按层融合摊薄 **$B$ 倍**；
3. **计算硬件利用率拉满**：剪枝后原本极瘦的高层矩阵通过图间按层拼接重新恢复饱满维度，彻底消除了小样本子图导致的计算单元空转，为后续 **Transformer / GNN 统一异构算子映射与 NPU–NDP 协同调度** 奠定了规整的算子形态基础。
