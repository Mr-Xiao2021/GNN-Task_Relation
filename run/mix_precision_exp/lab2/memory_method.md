# 六任务输入顶点特征内存占比：统计口径

日期：2026-11-15。统计当前 Lab1 已保存的完整测试集采样结果，seed=10001，
2-hop、每跳上限100。Cora_node 的 eval batch size=4，其余任务=8。
包含82,884个测试item、10,621个batch，不重新采样，不按原图ID去重。

这是 **FP32 GNN 单batch张量工作集的峰值估算**，不是整张图的存储占比，
也不是GPU进程显存的实测值。GNN包括输入投影、六层RGCN、BN及分类MLP；
768维FP32节点向量每行占3,072字节。六任务模型参数和buffer共96,875,588字节，
其中参数96,820,228字节，BN buffers 55,360字节。

对每个batch b：

- 普通输入 `I_real(b) = real_nodes(b) × 768 × 4`。
- 全部顶点输入 `I_all(b) = total_nodes(b) × 768 × 4`，包括NOI和ClassNode。
- `P(b)` 是执行整个GNN过程中，同时存活的ATen可见张量storage字节的最大值。
  包括模型参数、buffers、节点和边特征、图结构和mask、各层输出、聚合与逐边消息
  等中间结果及分类输出；共享storage的view只计一次，释放的临时张量不累加。
- 任务占比 `100 × sum_b I(b) / sum_b P(b)`，等价于平均输入字节/平均batch峰值。
  CSV另存逐batch百分比的算术平均，两种汇总不可混称。

`initial_projection` 会替换g.x/g.edge_attr；投影前后维度和FP32精度相同。
分子计一份节点输入缓冲区，在消息传递期间对应保留在batch中的投影后g.x，
不把所有层的节点表示都算成“输入”。前五层输出即使JK=last仍被h_list保留，
逐关系传播的特征gather、边特征子集、加法、ReLU、聚合等工作张量计入分母。

实现采用真实模型代码，在meta张量上执行浮点算子，拓扑索引用CPU整数张量，
通过TorchDispatchMode与弱引用追踪storage生命周期，不执行Transformer或重跑数值推理。
每个ATen操作的存活字节对 N、五种关系边数E0..E4、ClassNode数C为仿射函数；
有限差分获得逐操作公式，取最大值后应用到每个实际测试batch。
本次47组独立meta形状追踪逐算子验证通过，另有2组CPU真实数值forward的峰值一致。
这些检验不等价于CUDA峰值测量，CUDA后端的算子实现和内部工作区可能不同。

实际batch额外metadata由各任务首尾共12个真实OFA_collater结果核对：
`24E + 16N + 32B + 8` 字节，包含edge_index、edge_type、四种mask、bin_labels、
batch、ptr、y、sample_num_nodes、num_classes。估算器扣除已被追踪的metadata，避免双算。

**排除项**：Transformer权重/激活、离线全图特征缓存、实验同时预加载的多份精度缓存、
Python对象、指标累计、CUDA allocator预留/对齐及算子库内部工作区。
当前缓存中的低位量化结果仍以FP32张量保存，不能直接将其容量当成打包后的INT4/INT8。

|任务|batch size|平均全部节点输入 MiB|平均张量峰值 MiB|全部节点输入占比|仅普通节点占比|
|---|---:|---:|---:|---:|---:|
|Cora_node|4|0.4574|101.5256|0.4505%|0.3582%|
|Cora_link|8|1.3145|120.0599|1.0948%|1.0363%|
|Pubmed_node|8|1.1510|118.2578|0.9733%|0.8941%|
|Pubmed_link|8|2.1125|142.0801|1.4869%|1.4374%|
|Arxiv|8|3.1594|161.6258|1.9548%|1.3603%|
|WN18RR|8|2.1866|131.7907|1.6591%|1.4459%|

全图特征表容量另保存在memory_model_audit.json中，仅作缓存边界核查，未加入上表。
GPAce图3(a)使用全图输入，其网络/缓冲区细节未完整公开，不能把上表称为严格复现该图。
内存容量份额不等于访存带宽份额，也不等于计算量份额。

复算（项目根目录、OFA环境，建议OMP_NUM_THREADS=2、MKL_NUM_THREADS=2）：

```bash
python -B run/mix_precision_exp/lab2/collect_memory_shapes.py
python -B run/mix_precision_exp/lab2/estimate_gnn_memory.py
```

结果：memory_task_summary.csv（任务汇总）、memory_batch_breakdown.csv（逐batch结果）、
memory_batch_shapes.csv（实际形状）、memory_model_audit.json（checkpoint与来源校验）、
memory_estimator_validation.json（字节公式和验证记录）。
