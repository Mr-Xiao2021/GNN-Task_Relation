# 全部原生顶点使用新版 A8W8 / A4W4

使用 2026-11-26 发布的 `balanced_token_dynamic` 顶点文本缓存，联合评估六任务的
RGCN、RGAT。A8W8 从 `run/mix_precision_exp/a8w8/<dataset>/<task>.pt` 读取，
A4W4 从对应的 `a4w4/` 读取，均取 `features[0]` 替换全部原生顶点，包括目标和邻居。
辅助节点、提示、类别与边文本特征保持 FP32，GNN 的权重和计算保持 FP32、关闭 TF32。
A/W 指生成缓存时 Transformer 的激活/权重位宽；推理直接查缓存，不重新编码文本。

实验沿用 `select_quant/inputs/<task>/config.json` 与 `graphs/` 保留的完整测试输入，
不重新采样。任务为 `cora_node`、`cora_link`、`pubmed_node`、`pubmed_link`、
`wn18rr`、`arxiv`，每个组合使用固定的一次测试重复。每任务、每后端重新执行完整
FP32 推理并核对参考正确数（Link 另核对 AUC），再分别测试 A8W8 与 A4W4。
共 12 个新测 FP32 基线、24 条量化结果。缓存、量化状态、固定子图和权重均校验哈希。

## 运行与进度

从仓库根目录运行以下命令。队列默认在 **GPU 0 串行**处理全部六任务，两后端和两精度
共同运行；Arxiv 最后执行。后台 worker 使用已有环境
`/data1/xxr_data/new_conda/ofa/bin/python`。

```bash
# 后台启动完整实验；不带参数也默认后台启动
python3 -B run/mix_precision_exp/lab1/all_a8w8/run.py --launch --gpu 0

# 同样的 Bash 入口
bash run/mix_precision_exp/lab1/all_a8w8/launch.sh --gpu 0

# 只预览，不运行
python3 -B run/mix_precision_exp/lab1/all_a8w8/run.py --dry-run --gpu 0

# 查看队列和当前任务进度
python3 -B run/mix_precision_exp/lab1/all_a8w8/run.py --status

# 中断后沿用同一状态目录续跑（替换实际时间戳）
python3 -B run/mix_precision_exp/lab1/all_a8w8/run.py --launch --gpu 0 --run-dir run/mix_precision_exp/lab1/all_a8w8/runs/<时间戳>
```

`common/all_node_queue.py` 负责 tmux、GPU 映射、串行调度和汇总；
`all_a8w8/code/experiment.py` 负责完整推理。`queue.sh` 是前台队列入口，参数与共享
队列一致。启动后返回会话名、状态和日志路径。`latest.json` 指向最近运行，
`runs/<时间戳>/status.json`、`logs/<task>.log`、`tasks/<task>/` 保存队列进度、日志和
可恢复状态；失败立即停止。恢复时重新验证来源，已完成条件从状态恢复。

## 结果

| 结果位置 | 内容 |
|---|---|
| `all_a8w8/results/summary.csv` | RGCN 六任务 A8W8 |
| `all_a8w8/rgat/results/summary.csv` | RGAT 六任务 A8W8 |
| `all_a4w4/results/summary.csv` | RGCN 六任务 A4W4 |
| `all_a4w4/rgat/results/summary.csv` | RGAT 六任务 A4W4 |
| `all_a8w8/comparison.csv` | 两后端、两精度合并的 24 条结果 |

表中路径相对于 `run/mix_precision_exp/lab1/`。每完成一个任务，队列更新四份汇总和
合并表；运行中汇总只包含已完成任务。每个 `<results>/<task>/` 还保存 `results.csv`、
`baseline.json`、`manifest.json`、`status.json`，记录新测指标及来源。

Accuracy 是完整测试查询的正确预测数除以查询数。`acc_drop_pp` 和
`accuracy_drop_pp` 为 `100 × (FP32 Accuracy − 量化 Accuracy)`，单位百分点；
正值表示退化，负值表示改善。BCE 对所有查询与类别的二元交叉熵取均值，
`delta_loss = 量化 BCE − FP32 BCE`。Cora Link、PubMed Link 额外保存 AUC，
`auc_drop_pp = 100 × (FP32 AUC − 量化 AUC)`，与 Accuracy 分开报告。

只读检查并打印任一结果目录的简表：

```bash
python3 -B run/mix_precision_exp/lab1/all_a8w8/code/summarize.py run/mix_precision_exp/lab1/all_a8w8/results
python3 -B run/mix_precision_exp/lab1/all_a8w8/code/summarize.py run/mix_precision_exp/lab1/all_a4w4/rgat/results
```

该工具不写文件，完整汇总列由队列维护。新版缓存的发布记录和算法说明见
`run/mix_precision_exp/node-llm-quant/README.md`。
