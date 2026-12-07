# Cora_node 采样中的节点重复访问

完整采样已执行。训练集140个target、测试集2,068个target各遍历一次；另对全图
2,708个原始节点各作一次target，作为HEAT“31次”的对照。使用5个独立随机种子
10001–10005，每个种子的计数单独保存，不将5次相加冒充单次遍历。

沿用项目原始构图：TaskData → run/cora_node_train.py:build_data →
SubgraphHierDataset → sample_fixed_hop_size_neighbor。2-hop，每跳最多100；
训练集shuffle=True、batch size=128，测试/全图按节点顺序、batch size=4，workers=0。
训练部分只是按一个完整epoch的target遍历方式采样，不做模型训练，也不读取测试标签训练。
采样底图为完整Cora无向图，训练/测试划分限制的是target，不是可用邻居节点。

## 统计定义

排除NOI、ClassNode等辅助节点，包含原始target及其邻居。设第i个子图的原始ID序列为S_i：

- `row_visits(v)`：v在所有S_i中的出现次数，保留同一子图内重复的原始ID。
- `subgraph_visits(v)`：包含v的子图数量，每个子图内同一ID只计一次。
- `mean_*_all_nodes`：频次总和/2,708；未被采到的节点频次按0计算。
- `mean_*_visited_nodes`：频次总和/该轮实际出现过的不同原始节点数。
- 以上访问次数包含首次；扣除首次的重复次数为 `max(visits(v)-1,0)`。
- 平均子图大小为节点出现总量/target数量，与每原图节点平均访问次数的分母不同。

当前原始采样器在候选数超过上限时调用 `np.random.choice(fringe, max_nodes_per_hop)`，
默认有放回。因此一个子图可能有重复ID；本次未改变采样器，两种口径均记录。
未计按边传播、GNN层数造成的重复计算，也不声称这是硬件实测DRAM访问次数。

## 结果

以下为5个种子结果均值；“±”为总体标准差（ddof=0）。

|采样范围|target数/轮|实际节点行总量/轮|每原图节点行访问次数|每原图节点跨子图次数|仅已访问节点的跨子图次数|
|---|---:|---:|---:|---:|---:|
|训练集|140|4,704|1.7371|1.5891 ± 0.0052|2.7416|
|测试集|2,068|64,168|23.6957|21.9619 ± 0.0091|21.9879|
|全图target对照|2,708|84,656|31.2614|29.0426 ± 0.0146|29.0426|

训练集覆盖1,568–1,571个不同原始节点；测试集覆盖2,704–2,705个；全图对照覆盖2,708个。
seed=10001测试集每个target及其全部原始节点ID序列，都与此前Lab1保存的2,068个测试子图
逐一一致；相应真实节点行总数64,168也与lab2已有统计一致。

训练/测试单轮平均访问次数不是31。全图逐target遍历、保留实际重复节点行，得到31.26次，
与HEAT的31次接近；但严格按“不同子图”的出现次数统计，全图对照是29.04次。
HEAT原文 heat/heat_en.md:119 未明确查询集合、分母、首次访问和单子图内部去重规则，
因此这是可解释该数量级的对照，不是严格复现论文的统计方法。

特别注意：测试集 `64,168/2,068=31.029` 是平均每子图节点行数；
`64,168/2,708=23.696` 才是平均每原图节点的行访问次数。

## 文件

- `summary.csv`：每个种子、每个采样范围的完整统计。
- `summary_across_seeds.csv`：独立种子的均值、标准差、最小值和最大值。
- `node_visits.csv`：每个种子/采样范围、全图2,708个节点逐个的行频次、子图频次、target/邻居频次。
- `sampled_items.csv`：每个item的target原始ID、所属batch、节点行数和不同节点数。
- `{split}_seed_{seed}.npz`：完整采样节点ID结果。第i个item的原始ID序列为
  `node_ids[offsets[i]:offsets[i+1]]`；`target_ids[i]`为target；包含重复ID且保持原顺序。
- `original_graph_and_splits.npz`：原图edge_index及train/valid/test的target划分。
- `manifest.json`：源文件校验、代码哈希、种子、配置及统计定义。

从项目根目录复算：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 /data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab2/cora_node_revisit.py
```

单个种子：追加 `--seeds 10001 --output /tmp/cora_revisit_single`。
