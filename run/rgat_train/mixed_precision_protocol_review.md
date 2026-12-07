# 既有 Transformer 混合精度实验核对记录

核对日期：2026-11-21（北京时间）。范围为 `run/mix_precision_exp/lab1` 的 `all_a8w8`、`select_quant`、`heat_quant` 及后期 `topotask_quant/debug_param` 实验。此次仅核对现有实现与结果，没有启动 RGAT 混合精度实验。以下代码位置均相对项目根目录。

## 后端、数据和精度含义

所核对的旧实验使用固定的 **RGCN** 权重：`run/eval/eval_utils.py:14` 导入原训练入口的模型工厂，`:130` 加载检查点；`run/cora_node_train.py:224` 的工厂构造 `PyGRGCNEdge`。新训练的 RGAT 权重尚未用于上述旧实验。

评估采用各任务完整测试集，并复用 `select_quant` 已保存的子图、样本顺序和批大小。六任务测试 item 数依次为 Cora_node 2,068、Cora_link 1,056、Pubmed_node 19,157、Pubmed_link 8,866、Arxiv 48,603、WN18RR 3,134。各策略保持辅助、NOI、类别、提示和边文本特征为 FP32；普通节点同时包括目标节点和采样邻居。GNN 权重固定，不量化、不更新；旧评估显式关闭 TF32，例见 `run/mix_precision_exp/lab1/all_a8w8/code/uniform_eval.py:112`。

`A4W4`、`A8W8`、`A10W8`、`A2W4` 表示 Transformer 被量化算子的激活/权重位宽。它们经过离线校准后，以浮点算子模拟量化并生成文本嵌入；**缓存嵌入本身仍是 FP32 tensor**，不是以对应低位宽压缩存储的输出向量。缓存也含不同精度的辅助文本编码，但下游策略只替换普通节点行，辅助字段取 FP32 版本。代码依据：`run/mix_precision_exp/lab1/select_quant/code/multitask/encode.py:158`、`:234`、`:320`。

## 已确认的缓存位置

六任务的 FP32、A2W4、A4W4、A8W8 缓存均存在：

```text
run/mix_precision_exp/{fp32,a2w4,a4w4,a8w8}/{dataset}/{task}.pt
```

六任务的 A10W8 缓存均存在于：

```text
run/mix_precision_exp/lab1/heat_quant/caches/a10w8/{dataset}/{task}.pt
```

全局目录 `run/mix_precision_exp/a10w8/` 仅有 Cora_node，不能据此判断其他五任务缺少 A10W8。`dataset` 为 `cora`、`pubmed`、`arxiv`、`wn18rr`；`task` 为对应的六任务名称。量化配置另存于相邻的 `<task>_quant_state.pt`。

## 三种既有策略的精确口径

| 策略 | 普通节点精度规则 | 辅助文本与 GNN |
|---|---|---|
| `all_a8w8` | 所有普通节点采用 A8W8 编码 | FP32 |
| `select_quant` | 全局度数降序、近似等节点数量分十组；每次仅选择一组，分别改为 A8W8、A4W4 或 Zero，其余九组 FP32。每任务 30 条结果 | FP32 |
| `heat_quant` | 第一组约 10% 的节点采用 A10W8，其余九组分别测试 A2W4、A4W4、A8W8；另含 FP32 和 all_a8w8 基线。每任务五条结果 | FP32 |

这里是**按排名等节点数量分组**，不是按度数数值等宽分箱。相同度数按原节点 ID 排序，可能跨组；不能以单一度数阈值完全替代组成员表。节点任务用原图拓扑，link/关系任务用相应训练底图。度数定义为 `bincount(task.topology.flatten())`，即两端点出现计数。全局第一组约占唯一原生顶点的 10%，但其在测试子图里的重复出现比例不一定为 10%。

代码依据：`run/mix_precision_exp/lab1/all_a8w8/code/uniform_eval.py:59`；`run/mix_precision_exp/lab1/select_quant/code/cora/evaluate.py:122`、`:255`；`run/mix_precision_exp/lab1/heat_quant/code/heat_eval.py:12`、`:42`。

## topotask 的后期融合版本

目录中同时保留早期线性打分、验证集搜索及后期测试集搜索等版本，不能只凭目录名认定唯一公式。后期 Cora 和其余五任务使用的融合形式为：

\[
s(v\mid G_i)=\frac{1+\alpha\,d_g(v)/D_g+(1-\alpha)\,d_i(v)/D_l}{\bigl(\operatorname{dist}_{G_i}^{\rightarrow}(v,T_i)+1\bigr)^\gamma}.
\]

`d_g` 是原任务底图度数；`d_i` 是当前子图中不同原生邻居的数量，排除自环及辅助节点。距离沿真实消息方向，从节点到任一目标取最短有向距离；目标自身距离为 0，不可达节点得分为 0。`D_g` 取任务底图最大度，`D_l` 取固定验证子图中的最大局部度，二者至少为 1；测试时不重新归一化、不截断超出验证最大值的局部度。公式与拓扑依据：`run/mix_precision_exp/lab1/topotask_quant/debug_param/fusion.py:19`、`topology.py:22`；后期五任务归一化见 `five_tasks/experiment.py:209`。

每个 item 独立选择高精度普通节点，预算为 `ceil(0.10 * N_i)`，其中 `N_i` 是该子图的普通节点行数（出现次数）。同一原节点 ID 在子图内重复出现时捆绑选择，按分数降序、ID 升序破同分；一组重复实例放不进剩余预算时跳过，因而实际高精度行数可能小于预算。目标节点不被强制选中。高精度用 **A10W8**，其余普通节点用 **A8W8**；辅助特征仍 FP32。同一个原节点在不同 item 中可有不同精度。预算依据：`topotask_quant/debug_param/topology.py:160`（完整前缀为 `run/mix_precision_exp/lab1/`）；实际特征替换见 `run/mix_precision_exp/lab1/topotask_quant/debug_param/five_tasks/experiment.py:147`。

后期 Cora 和五任务参数搜索明确使用了测试集指标选参数，应标记为**使用测试集选择参数的探索结果**，不能称为独立测试集评估。依据：`run/mix_precision_exp/lab1/topotask_quant/debug_param/focus_test_search_experiment.py:241`；`run/mix_precision_exp/lab1/topotask_quant/debug_param/five_tasks/experiment.py:280`。该结论不应反向套用于目录中早期仅使用验证集拟合的版本。

## Accuracy、AUC 和损失口径

三种旧策略的 `accuracy` / `condition_accuracy` 都是 **argmax 分类正确率**；`delta_acc` 是相对 FP32 的准确率下降，单位百分点。它们的两个 link 任务还单独计算并保存 `baseline_auc`、`condition_auc`、`delta_auc`，因此不能把 Accuracy 列当成 AUC。已检查三种策略的 Cora_link 和 Pubmed_link CSV，相关 AUC 列均有实际数值。实现见 `run/mix_precision_exp/lab1/select_quant/code/multitask/evaluate.py:377`、`:402`、`:427`。

损失为所有查询、所有类别二元标签上的平均 BCE；`delta_loss = 条件损失 - FP32损失`，正值表示退化。

后期 topotask 五任务搜索目标是 **argmax query accuracy**，同准确率时用 BCE 决定先后，两个 link 任务也如此，不能将其搜索成绩称为 AUC。见 `run/mix_precision_exp/lab1/topotask_quant/debug_param/five_tasks/experiment.py:287`。新 RGAT 训练则对两个 link 任务按验证 AUC 保存 best 权重；将来做后端对照时需要分别报告 Accuracy 和 AUC，保持同列指标一致。
