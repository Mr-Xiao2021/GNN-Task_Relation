# 六任务测试集 Item → Subgraph

对六个任务的完整测试集逐 item 独立采样，每个 item 导出一行。所有实现和输出均在本目录，共三个 Python 文件；运行采样和验证只使用本目录的输入快照，不导入其他实验脚本或读取历史采样缓存。

## 结果格式

每个任务都有两个无表头、以单个空格分隔整数的 UTF-8 文本文件，末行也有换行符。

- `<task>_subgraph.txt`：第 i 行为测试集第 i 个 item 的原图顶点编号列表，包含采样起点，排除全部 NOI / ClassNode 辅助节点。
- `<task>_subgraph_summary.txt`：与上面的文件逐行对应。节点任务为 `target_id total_nodes`；双端点任务为 `source_id target_id total_nodes`，WN18RR 对应 `head_id tail_id total_nodes`。`total_nodes` 包含辅助节点。

原图编号从 **0** 开始，不是子图内部重新编号。WN18RR 使用模型的整数实体编号，`inputs/wn18rr_entity_ids.txt` 第 k+1 行给出整数编号 k 对应的原始实体字符串。

|任务前缀|测试 item / 文件行数|每项起点数|辅助节点数|summary 列数|
|---|---:|---:|---:|---:|
|cora_node|2,068|1|8 = 1 NOI + 7 ClassNode|2|
|cora_link|1,056|2|3 = 1 NOI + 2 ClassNode|3|
|pubmed_node|19,157|1|4 = 1 NOI + 3 ClassNode|2|
|pubmed_link|8,866|2|3 = 1 NOI + 2 ClassNode|3|
|arxiv|48,603|1|41 = 1 NOI + 40 ClassNode|2|
|wn18rr|3,134|2|12 = 1 NOI + 11 ClassNode|3|
|合计|82,884||||

`total_nodes = 对应 subgraph.txt 行的整数个数 + 辅助节点数`。原采样算法有放回，因此列表可能包含重复原图 ID；这些 ID 保留原顺序，对应实际 GNN 的不同顶点行，计数时不去重。

补充输出：`items.csv` 记录逐 item 的起点、标签、原始样本索引及各类计数；`manifest.json` 保存采样参数、输入/输出 SHA256 和逐任务汇总；`validation.json` 保存独立验证结果。

## 采样与测试划分

默认 `hop=2`、`max_nodes_per_hop=100`、`seed=10001`，每个任务单独重置 NumPy RandomState，按测试 item 顺序遍历一次。列表依次是起点、第一跳采样节点、第二跳采样节点；双端点共同采样，每跳共享 100 个节点的上限。

采样使用无向邻接。每跳候选先排序去重、排除已访问节点，再把**全部候选**加入已访问集合；候选超过上限时，按原 OFA 行为有放回抽取，保留重复项。无需生成向量特征或辅助边就能确定所需顶点列表及含辅助节点的总数。

- Cora/Pubmed 节点任务：原始数据的第一套 test mask，按原图节点编号升序；底图为完整原图。
- Cora/Pubmed 链接任务：seed=1 按无向节点对进行 85%/5%/10% 划分，底图仅训练边。测试正边在前、等量固定负边在后，分别为 528+528 和 4,433+4,433 项。负边排除全部已知正边、自环和跨划分重复节点对。
- Arxiv：官方 time/test 划分的文件顺序；底图为完整原图。
- WN18RR：官方 test.txt 三元组的文件顺序，头尾实体共同采样；底图仅训练三元组。此任务为 11 类关系分类，不增加负样本。

每行都对应原测试集顺序，不按子图大小或度数重新排序。

## 独立复跑

已提供本地 `inputs/` 快照，正常复跑只需要 NumPy 和 SciPy。在本目录运行：

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B sample_subgraphs.py
/data1/xxr_data/new_conda/ofa/bin/python -B validate.py
```

可以调整 `sample_subgraphs.py --seed 10001 --hop 2 --max-nodes-per-hop 100`；输出始终写在脚本所在目录。验证脚本按 manifest 的参数，用另一种邻接遍历实现重新采样全部 item，检查列表、顺序、格式、summary、CSV 和哈希。

三个 Python 文件分别为：

1. `prepare_inputs.py`：一次性从原始数据提取本地最小输入快照，独立实现固定划分和负采样；需要 PyTorch、PyG、NumPy 等既有 OFA 环境依赖。
2. `sample_subgraphs.py`：只读本地快照，执行六任务采样并导出 12 份 TXT。
3. `validate.py`：独立复核全部导出，写验证报告；`--plot-only` 绘制六任务频数分布图。

只有重新准备输入时才需要原始数据所在路径：

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B prepare_inputs.py --source-root /data1/xxr_data/GNN/GNN-Task_Relation
```

准备过程只读源数据，所有快照、来源记录和其他写入均限定在本目录；已生成的采样和验证不需要源目录存在。`inputs/provenance.json` 记录来源、校验信息和快照哈希。

## 六任务顶点数量频数图

在本目录运行（绘图额外使用现有环境中的 Matplotlib）：

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B validate.py --plot-only
```

输出 `subgraph_size_distribution.png`、矢量版 `subgraph_size_distribution.pdf` 和逐整数计数 `subgraph_size_distribution.csv`。

六个任务排成 2×3 大图。横轴标注为“顶点数量”，统计值沿用 summary 中包含辅助节点的总数；纵轴为恰有该顶点数的子图个数。将相邻整数处的实际频数连接成连续折线并轻填色。零频数也保留，不进行分箱合并、概率归一化或核密度平滑。横轴统一范围、每 50 个节点标一个刻度；六图纵轴分别缩放，以便看清各自分布。

WN18RR 在 214 个节点处的尖峰对应两跳均达到采样上限：2 个起点 + 2×100 个采样节点行 + 12 个辅助节点。当前共有 190 个子图落在这里。绘图模式只读本目录已有结果，不重新采样，不改写验证报告；Python 文件总数仍为三个。
