# HEAT：新版三档特征的高低精度组合与 α 扫描

六任务的原图、标签和划分由本目录的 [tasks.py](code/tasks.py) 加载。
六个任务各在固定 FP32 RGCN、RGAT 上评估三种组合：

| 条件 | 全局度数排名前约 α% 原生节点 | 其余原生节点 |
|---|---|---|
| `a8w8_a8w4` | A8W8 | A8W4 |
| `a8w8_a4w4` | A8W8 | A4W4 |
| `a8w4_a4w4` | A8W4 | A4W4 |

α 是可设置的高精度原生节点百分比，支持 10、20、…、100，默认补跑 20、30、40、50。
沿用原始度数降序、节点 ID 打破同度数并列、近似等节点数的十组，前 `α / 10` 组为高精度组。
因此 α=10 完全保留原来的第一组选择，α=20 则选前两组，以此类推；实际节点数可能因分组取整略有差异。
这里的 α 与缓存生成时的通道均衡参数 `balance_alpha=0.5` 是两个独立参数；扫描不重新编码缓存。
复用原测试子图、查询、顺序和 batch 大小。普通节点包括预测目标和采样邻居；
辅助、NOI、类别、提示与边特征及 GNN 权重、计算保持 FP32，关闭 TF32。

HEAT 直接读取 `run/mix_precision_exp/{a8w8,a8w4,a4w4}/<dataset>/<task>.pt`。
这三档全节点向量由 [node-llm-quant](../../node-llm-quant/README.md) 用 `balanced_token_dynamic` 策略生成。启动时核验发布 SHA、量化状态、普通节点 ID、
原 FP32 编码来源以及辅助特征。输入校验适配 `select_quant/inputs/<task>/` 中迁移后的固定图。

FP32 基线直接从 `provenance/fp32_baselines.json` 读取。该文件保存两种模型各六项任务的
实测结果、来源清单和模型校验值，运行时验证模型、FP32 特征、固定采样及 batch 一致。
每个 α 的每任务 CSV 有一行 FP32 基线和三行混合精度结果；`baseline_accuracy_pct` / `fp32_accuracy_pct`
在每行记录本模型的 FP32 准确率。`accuracy_pct` 使用 Accuracy，两项 Link 任务的 AUC 另列。
`delta_acc` 为 FP32 准确率减本配置准确率，单位为百分点。

α=10 已完成结果保留为 `alpha10_results.csv`，其余 α 分别使用 `alpha20_results.csv`、
`alpha30_results.csv`、`alpha40_results.csv`、`alpha50_results.csv`。结果统一保存为：

- `results/rgcn/<task>/alpha<α>_results.csv`、`results/rgcn/alpha<α>_results.csv`
- `results/rgat/<task>/alpha<α>_results.csv`、`results/rgat/alpha<α>_results.csv`
- `results/alpha<α>_results.csv`：该 α 的两个后端合并，全部完成后共 48 行。
- `results/<backend>/<task>/alpha<α>/`：该次推理清单、状态与续跑指标。
- `results/runs/<session>/alpha<α>/<task>.log`：各任务日志；队列日志与状态在会话目录。
- `results/latest.json` 指向最近会话并记录该会话的 α 列表。

后台只使用物理 GPU0，一个队列依次处理所选 α；每个 α 下处理六任务，每任务依次运行 RGCN、RGAT：

```bash
bash run/mix_precision_exp/lab1/heat_quant/launch.sh --alphas 20 30 40 50
python3 -B run/mix_precision_exp/lab1/heat_quant/status.py
```

默认不传参数也会跑 20、30、40、50；只重启某组可使用 `--alphas 30`。
启动保留已完成的其他 α 和新组合，输入身份相同可续跑。
所有组均复用已保存的 FP32 结果，不重新进行 FP32 推理。
每完成一个条件就原子更新对应 α 的 CSV；仅出现 FP32 行不表示量化条件已完成。
