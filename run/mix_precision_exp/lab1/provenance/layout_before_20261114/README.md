# Lab 1：Cora 节点分类的度数区间干预

本实验按用户指定规则执行测试集观察，不训练模型、不改变图结构，也不计算梯度。观察目标是“不同度数区间的整体敏感性是否随度数单调变化”；区间级结果本身不能证明同一区间内部个体之间的差异。

## 编码缓存

采用 `run/eval/cora_node_eval.py` 对应的模型配置、数据划分、文本长度和 FP32 GNN 检查点。先保存四种完整文本编码，之后推理直接查表：

| 目录（相对于 `run/mix_precision_exp`） | 编码配置 | 本轮用途 |
| --- | --- | --- |
| `fp32/cora/cora_node.pt` | 原生 FP32，不安装量化包装 | 所有参考特征及辅助文本 |
| `a8w8/cora/cora_node.pt` | 激活8位、权重8位 | 高精度替换 |
| `a4w4/cora/cora_node.pt` | 激活4位、权重4位 | 低精度替换 |
| `a10w8/cora/cora_node.pt` | 激活10位、权重8位 | 完整缓存，暂不参与本轮干预 |

`features` 按 `fields` 保存各文本组的 CPU FP32 张量；第0组是所有2708个普通原节点，按原节点编号排列。其他组包含边、提示与类别文本。四个缓存都完整保存各自精度的辅助编码，但本实验推理始终使用 **FP32 缓存的辅助特征**。

三种量化配置共享一次两遍浮点校准得到的统计，保存于 `calibration/cora/cora_node.pt`；各精度分别在 `cora/` 下保存 `cora_node_quant_state.pt`。路径同时区分数据集和任务，因此将来的 `cora_link` 可以使用独立特征、校准统计和量化状态，避免覆盖 `cora_node`。Lab 1 当前仍只实现 `cora_node`。

缓存记录文本、模型权重、分词器、源码、编码批大小和版本等身份信息，不匹配时拒绝复用。目录整理只移动原文件，文件内容及其记录的生成源码身份保持不变。根目录的 `cache_relocation_20261113.json` 记录旧、新路径与文件校验值；原代码归档在 `lab1/provenance/cache_layout_before_20261113/`。已完成实验的 CSV、采样和 manifest 保留原始记录。

复用迁移后的缓存时使用 `--stage evaluate` 和新的结果目录，不加载文本编码器，也不重新编码。`--stage encode/all` 仍严格比较当前编码源码身份；目录重构后的源码与历史缓存不同，不通过改写历史 hash 强行兼容。若明确需要重新生成编码，请使用独立的 `--cache-root`。勿通过改名把旧缓存伪装成另一精度或任务。

## 度数区间与推理条件

度数沿用 `TaskData.degree`：统计原图边列表中每个端点出现的次数，不使用采样子图度数或提示边度数。Cora 当前范围为1–168。

按用户最后确认的规则，默认将普通节点按度数降序排列，同度数时按原节点编号升序，随后等人数划为10组，从高到低编号1–10。Cora各组人数为：`271, 271, 271, 271, 271, 271, 271, 271, 270, 270`。

同度数节点可能分到相邻组，因此不能仅凭度数数值判断组别。推理按固定原节点分组表执行，组内实际最小/最大度数可能与相邻组重叠。`node_bins.csv` 保存完整归属，保证不同条件使用同一批原节点。

数值等宽分组保留为显式可选的 `--binning degree_width`，不用于本轮结果。若某组没有命中固定测试子图，可以复用参考结果，`reused_baseline` 会标明。

沿用原测试划分的2068个目标节点、原两跳采样、提示节点与关系边构造。先将所有测试子图物化为带稳定文本编号的轻量图，所有条件使用同一份图。每次前向从编号恢复特征并克隆对象，避免模型输入投影修改固定图。

首先计算一次全FP32参考。对每个区间分别执行三种条件：

1. `a8w8`：该区间全部普通节点换成 A8W8 编码。
2. `a4w4`：该区间全部普通节点换成 A4W4 编码。
3. `zero`：该区间全部普通节点替换为全零向量，不删除节点或边。

替换覆盖目标节点及上下文邻居，并覆盖同一原节点在全部查询中的所有出现位置。其他区间普通节点及所有辅助/边特征保留FP32。

完整结果为30个干预条件，每行同时含准确率变化和损失变化，对应后续60根柱子的数值。高精度A10W8只缓存，不新增第四组柱子。

## 输出与符号

每次运行的输出目录独立，默认由启动命令指定。主要文件：

| 文件 | 内容 |
| --- | --- |
| `results.csv` | 30个条件的完整测试结果，每完成一个条件原子更新 |
| `baseline.json` | 全FP32准确率、损失、正确数与计数分母 |
| `node_bins.csv` | 2708个原节点的度数、区间和固定采样出现次数 |
| `sampling.pt` | 可复用的完整固定测试子图 |
| `adapter_verification.json` | 与原数值特征数据集的结构、特征、输出和损失一致性检查 |
| `manifest.json` / `results_state.json` | 输入身份、采样摘要及按条件恢复状态 |
| `pipeline_status.json` / `status.json` | 编码/评估实时阶段，以及已完成条件数 |
| `launch_manifest.json` / `run.log` | 启动配置、源码摘要与日志 |

核心 CSV 列：

- `bin_id`：1为最高度数区间，10为最低度数区间。
- `condition`：`a8w8`、`a4w4` 或 `zero`。
- `baseline_accuracy` / `condition_accuracy`：准确率，取值0到1。
- `delta_acc` / `acc_drop_pp`：`100 × (FP32准确率 − 干预准确率)`，单位为百分点；正值表示下降。
- `baseline_loss` / `condition_loss`：按全部测试查询及全部类别标签平均的 BCEWithLogits 损失，与原训练任务一致。BCE 指二元交叉熵。
- `delta_loss`：`干预损失 − FP32损失`；正值表示增加。
- `group_size`、`degree_interval_min/max`：普通节点组大小与区间整数边界。
- `sampled_node_occurrences`、`sampled_unique_nodes`：实际采样出现次数和涉及的唯一普通节点数。
- `target_occurrences`、`touched_query_count`：该组作为目标出现的次数，以及任意位置受到干预的查询数。

不对负变化量截断。人数差异和采样覆盖会影响区间整体损害，分析时应结合这些计数。整个实验使用测试集作指定观察，因此这些结果不应被当作未参与方法设计的最终泛化评价。

## 运行

项目根目录为 `/data1/xxr_data/GNN/GNN-Task_Relation`。以下使用当前已安装环境，GPU表示图形处理器；后台脚本将所选物理GPU映射为进程内的 `cuda:0`。

```bash
tmux new-session -d -s mix-precision-lab1-cora \
  -c /data1/xxr_data/GNN/GNN-Task_Relation \
  'bash run/mix_precision_exp/lab1/launch.sh /data1/xxr_data/GNN/GNN-Task_Relation/run/mix_precision_exp/lab1/results/cora_node_layout_v2 1'
```

默认编码批大小8、GNN批大小4、一次固定测试采样，PyTorch显存分配上限8 GiB。GiB为1024的三次方字节；限制不包括CUDA上下文本身等库开销。两块GPU已有任务时不结束或修改它们。

启动脚本发现四档缓存齐全时自动使用 `--stage evaluate`，否则执行完整编码与评估。它只判断文件是否齐全，文件身份和内容仍由 Python 读取器检查。

仅重新推理时使用下列命令，读取四档现有缓存，不加载文本编码器：

```bash
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
TRITON_CACHE_DIR=/tmp/mix-precision-lab1-triton \
/data1/xxr_data/new_conda/ofa/bin/python -B -u \
  run/mix_precision_exp/lab1/run.py \
  --stage evaluate --device cuda:0 \
  --output run/mix_precision_exp/lab1/results/cora_node_layout_v2
```

同一输出目录只允许相同输入、源码、模型、设备、批大小和采样设置恢复；变更条件应使用新输出目录。目录迁移前已完成的 `cora_node_rank_20261113` 是历史实验，不用当前代码在该目录续跑。特征缓存仍校验任务、文本顺序、位宽、身份一致性及量化状态，不能混用不同来源。

`--stage encode` 只生成缓存；`--stage verify` 只检查数据适配一致性，写 `preflight_adapter_verification.json`；默认 `--stage all` 依次缓存、验证、执行完整观察。正式运行内的一致性检查使用真实FP32编码，测试文件中的合成向量检查只用于验证实现。

## 开发验证

`test_lab1.py` 使用纯CPU的小图检查等人数稳定分组、度数边界、目标/邻居统一替换、辅助特征不变、图克隆和最后不足整批时的损失归约。`test_encode_cpu.py` 使用模拟编码器检查缓存生成、复用、缺失档恢复和错误身份拒绝。这些检查不代替真实缓存和GNN的正式一致性检查。

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/test_lab1.py
/data1/xxr_data/new_conda/ofa/bin/python -B run/mix_precision_exp/lab1/test_encode_cpu.py
```
