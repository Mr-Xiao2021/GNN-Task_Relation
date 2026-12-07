# select_quant：新版三档量化分组实验

使用新版 A8W8、A8W4、A4W4 顶点文本特征缓存，分别评估六任务的冻结 RGCN、RGAT。
量化方式与 `lab1/topotask_quant/debug_threshold/` 相同，推理时直接查缓存，不重新编码 Transformer。

原生节点按全局度数由高到低、同度数按节点 ID 排序，再按节点数量近似等分十组。
每次仅当前组使用所选精度，其余原生节点、辅助节点、边特征及 GNN 保持 FP32。
每任务每后端 30 条结果，共 360 条，另有 12 个重新推理的 FP32 基线。

## 目录

```text
select_quant/
├── README.md
├── run.py                    # 统一运行入口
├── code/
│   ├── tasks.py              # 本实验维护的六任务图、标签与数据划分
│   ├── experiment.py         # 读取输入、验证缓存、运行两种 GNN
│   ├── run_queue.py          # tmux 后台队列、汇总并发布结果
│   ├── plot.py               # 从 CSV 生成 PNG/PDF
│   └── multitask/            # 缓存身份校验、任务恢复和评估
├── inputs/<task>/
│   ├── config.json           # 权重路径、数据身份、分组及基线检查配置
│   └── graphs/               # 固定测试子图
└── results/                  # 最新 CSV、PNG、PDF
```

`inputs/` 是运行必需的固定测试输入，共 83 个图文件、约 1.26 GiB，确保重跑沿用同一批子图。
图数据、缓存和模型权重的公共位置见仓库根目录 `Agents.md`。

## 后台运行

以下命令在仓库根目录执行。后台 worker 自动使用已有环境
`/data1/xxr_data/new_conda/ofa/bin/python`。

```bash
# 双卡：GPU 0 串行处理五个较小任务，GPU 1 处理 Arxiv
python3 -B run/mix_precision_exp/lab1/select_quant/run.py --launch --gpus 0 1

# 单卡：六任务串行
python3 -B run/mix_precision_exp/lab1/select_quant/run.py --launch --gpus 0

# 预览计划，不运行推理
python3 -B run/mix_precision_exp/lab1/select_quant/run.py --dry-run

# 查看当前任务状态
python3 -B run/mix_precision_exp/lab1/select_quant/run.py --status
```

任务在 tmux 中执行，启动命令会返回会话名及进度文件路径。临时日志、状态和断点文件写入
`/tmp/select-quant-*`，成功完成后自动清理。完整结果及图表发布到 `results/`；发布前会核验
全部 360 条结果，原结果保留到新运行成功。可用 `--output <目录>` 指定其他结果目录。
失败时临时目录保留以便排查；恢复时传 `--work-dir /tmp/select-quant-<对应目录>`。

## 结果

- `results/summary.csv`：全部 360 条干预结果。
- `results/baselines.csv`：12 个 FP32 基线。
- `results/rgcn/summary.csv`、`results/rgat/summary.csv`：每后端各 180 条。
- `results/<backend>/<task>/results.csv`：单任务 30 条，含准确率、BCE、正确数和精度差值；Link 另含 AUC。
- `results/figures/<backend>/<task>.png/.pdf`：每任务准确率下降和 BCE 损失变化。
- `results/figures/<backend>/accuracy_overview.png/.pdf`：六任务准确率总览。
- `results/figures/<backend>/six_tasks.pdf`：六页完整图集。

准确率为完整测试查询中的正确预测数占比。准确率下降为
`100 × (FP32 accuracy − intervention accuracy)`，单位百分点；BCE 损失增加为
`intervention loss − FP32 loss`。两者正值均表示退化。

六任务为 `cora_node`、`cora_link`、`pubmed_node`、`pubmed_link`、`arxiv`、`wn18rr`。
测试查询数分别为 2,068、1,056、19,157、8,866、48,603、3,134。
Cora Node 的推理 batch 为 4，其余为 8；均沿用固定 2-hop 子图和原最佳权重。

## 检查输入或重新绘图

```bash
# CPU 检查输入，不运行 GNN 推理
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/select_quant/code/experiment.py --task cora_node --output /tmp/select-quant-check --device cpu --check-inputs

# 直接从现有完整 CSV 重绘所有图
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/select_quant/code/plot.py --output run/mix_precision_exp/lab1/select_quant/results
```

三个精度目录中的每份缓存均覆盖全部原生顶点；分组替换发生在 GNN 输入查表阶段。
程序核验缓存及量化状态哈希、文本与节点顺序、图结构、测试划分、固定子图、分组和权重。
FP32 基线需要匹配配置中的正确数，Link AUC 允许 1e-6 绝对误差。
