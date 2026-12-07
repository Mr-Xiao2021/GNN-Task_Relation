# 六任务全局静态精度表

每个任务单独构造查询集合 Q。Cora Node、PubMed Node 和 Arxiv 遍历所有顶点，每个顶点作一次种子。Cora Link 和 PubMed Link 遍历原图的全部正边记录。WN18RR 遍历 train、valid、test 的所有三元组，以两个端点作种子。二分类 Link 的固定测试集同时含正、负样本。此实验假定离线可知全量查询端点，包括测试正边端点。Link、WN18RR 用训练拓扑采邻居，训练查询的目标边按原数据适配器处理。

## 打分和分档

每条记录按原顺序用随机种子 20261202 的随机数流采一次两跳子图，每跳上限 100。每张子图内同一原生 ID 只贡献一次。种子、一跳、二跳分别使用 step = 1、2、3。全局度取任务采样底图的度，局部度取采样子图中不同原生邻居的数量，归一化尺度沿用 TopoTask 已保存的参数。

```math
I_Q(u)=\sum_{q:u\in V_q}\frac{1+0.5\,d_{\rm global}(u)/D_{\rm global}+0.5\,d_{{\rm local},q}(u)/D_{\rm local}}{\sqrt{{\rm step}_q(u)}}.
```

全部查询共享一次按累计分数降序、同分按原生 ID 升序的排序。令 U 为活跃顶点数。前 ceil(αU) 个用 A8W8，后 floor(αU) 个用 A4W4，剩余用 A8W4。α 取 10%、20%、30%、40%、50%。

测试回放使用 select_quant 保存的固定测试子图、原 batch 大小及冻结的 FP32 RGCN 和 RGAT。首次遇到顶点时从已发布的 balanced_token_dynamic 对应精度缓存装入该行，后续查询使用同一行。测试过程的 Transformer 调用数为零。辅助节点和边使用已有 FP32 特征。FP32、全 A8W8 对照来自相同缓存版本、测试查询与检查点的已有记录。

## 运行

在仓库根目录执行。六任务完整运行示例

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/task_aware_quant/run.py --gpu 0
```

只生成一次离线表可加 `--stage offline`，复用表执行测试可加 `--stage test`，汇总已有六任务结果可加 `--stage summary`。可用 `--results` 指定另一个运行目录。离线及测试阶段均可用 `--tasks` 指定任务。

## 结果

- [六任务准确率对照](results/accuracy.csv) 每个任务及后端一行，包含 FP32、全 A8W8 与五组 α 的测试 Accuracy（%）。
- [推理明细](results/test.csv) 记录正确数、测试数、两个 Link 任务的 AUROC（0 到 1）、测试访问的唯一原生 ID 数、缓存复用次数及输入哈希。seconds 按条件记录首次行装入、GNN 前向与指标累计时间，共享的读图组批单独进行。
- [离线开销](results/offline_cost.csv) 记录全量查询数、查询与唯一顶点的配对数、每个阶段的 CPU 墙钟时间以及进程峰值 RSS。total 行为六次独立任务耗时之和，内存取各任务峰值的最大值。write_seconds 计至精度表写入并原子替换，哈希核验和计时报告自身写入在计时边界之外。
- 每任务的 `results/<task>/ranking.npz` 包含按原生顶点 ID 索引的 `utility`、`query_counts` 和 `alpha10` 至 `alpha50` 的 int8 精度表，`order` 为按分数降序排列的原生 ID。精度码 0、1、2 依次对应 A8W8、A8W4、A4W4，−1 表示离线未访问。本轮六任务均覆盖全部原生顶点。`offline.json` 记录实际计数、归一化尺度、种子、排序文件 SHA-256 和计时。
