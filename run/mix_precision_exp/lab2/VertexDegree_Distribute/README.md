# 六任务涉及数据集的顶点度数分布

直接用浏览器打开 **index.html**。统计数据、样式和脚本都已内嵌，离线可用，不需要启动服务。

## 网页操作

- 默认显示四个数据集的完整原图：Cora、Pubmed、Arxiv、WN18RR。Cora与Pubmed各对应node/link两项任务。
- 顶部可切换到六任务各自的实际采样底图，并切换“独立邻居数”或“HEAT端点计数”。
- 每张图默认选中整数闭区间 **[0,25]**。拖动图中两侧边界调整上下限；拖动选区内部可平移；在选区外拖动可新建区间。
- 也可拖动图下方两个滑块，或直接输入最小/最大度。区间顶点数量及其占全图顶点比例同步更新。
- 支持一键选择“度≤25”“度=0”“全部”，也可设置统一阈值应用到当前全部图。
- 横轴和纵轴均可切换对数坐标。默认横轴为log(1+d)、纵轴为线性；完整长尾均保留。
- 鼠标悬停在图上可查看所处柱子覆盖的度数区间及数量。绘图会合并相邻度数，区间计数始终由原始逐度数据精确求和。
- 每张图的“区间CSV”导出当前范围内的逐度计数；顶部按钮导出当前所有图的区间汇总。浏览器下载的CSV使用UTF-8 BOM。

## 图范围与度数定义

只统计原始节点；包括当前底图上的零度节点，不包含NOI、ClassNode、prompt边、负样本查询边或采样子图的重复节点。

|视图|Cora / Pubmed|Arxiv|WN18RR|
|---|---|---|---|
|数据集全图（4项）|完整原图|完整原图|train+valid+test全部已知三元组，仅用于描述性统计|
|任务实际底图（6项）|node任务用完整原图；link任务只用训练边，保留全部节点|完整原图|只用训练三元组，保留全部节点|

四个数据集共有232,711个节点。六任务视图复用了Cora/Pubmed的数据集，不能将六项节点数之和解释为独立节点总数。

- **neighbors / 独立邻居数（默认）**：忽略方向、去除自环、合并重复节点对，每个不同邻居只计一次。
- **endpoint / HEAT端点计数**：对项目保存的每条边记录，源端与目标端分别加一；保留反向、多关系及重复记录，自环加二。沿用项目`TaskData.degree`口径。

Cora/Pubmed在项目中先转换为无向图，每条无向连接保存一次，因此这两个数据集的两种度数相同。
Arxiv的反向记录、WN18RR的多关系等可能使两种度数不同。链接任务训练边划分按当前`fixed_link_split`、seed=1的85/5/10协议复现，并与保存的实验划分核对。

默认“完整原图 + 独立邻居数”下，度≤25的统计：

|数据集|总顶点数|度≤25的顶点数|比例|最大度|
|---|---:|---:|---:|---:|
|Cora|2,708|2,691|99.37%|168|
|Pubmed|19,717|19,264|97.70%|171|
|Arxiv|169,343|150,414|88.82%|13,161|
|WN18RR|40,943|40,652|99.29%|520|

## 输出与开发文件

|文件|用途|
|---|---|
|index.html|可直接打开的完整交互网页|
|dashboard.html|网页开发模板，包含单个数据嵌入标记|
|build_distribution.py|只读原始数据、重建底图、统计及生成网页的脚本|
|data.json|网页内嵌数据的独立副本，4全图+6底图、两种度数|
|summary.csv|20行图/口径汇总：节点数、边数、最小/最大/平均/中位度、零度数、≤25数量与比例|
|degree_distribution.csv|合并逐度分布，包含scope、graph_id、metric、degree、vertex_count、percentage、cumulative_count等字段|
|vertex_degrees.csv|合并逐节点明细，保留图标识、原始节点ID和两种度数|
|csv/|逐图的节点明细及逐口径分布CSV|
|provenance.json|原始数据与代码SHA256、映射、统计定义及数据校验记录|
|backend_validation.json|独立复读CSV与JSON后的计数校验结果|
|verify_dashboard.mjs|使用本机Chromium进行区间计数、实际鼠标拖动、输入、导出和布局验收|

分布CSV列出从0到最大度的每个整数度，包含顶点数量为0的度数。每图每口径的vertex_count总和等于全图节点数；所有区间均为闭区间。详细CSV用UTF-8编码。

## 复算

从项目根目录运行（使用现有OFA环境，不联网、不运行模型）：

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab2/VertexDegree_Distribute/build_distribution.py
```

只在修改网页模板后重新嵌入已生成的数据：

```bash
python3 -B run/mix_precision_exp/lab2/VertexDegree_Distribute/build_distribution.py --render-only
```

浏览器验收：

```bash
node run/mix_precision_exp/lab2/VertexDegree_Distribute/verify_dashboard.mjs
```

所有脚本写入、缓存、浏览器测试文件均限定在本目录。统计脚本不调用会下载或改写数据缓存的数据集构造器。
