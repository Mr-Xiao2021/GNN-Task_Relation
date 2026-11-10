# Cora_node：Transformer 节点量化与 MEGA 度分组 GNN 联合 QAT

当前版本按用户要求训练完整 Cora_node，目标 200 epoch。Transformer 保留每个普通节点、每层 Q/K/V、Attention、FFN 的独立精度策略；新增 `--gnn-quantization mega_degree`，使 GNN 与 MEGA 的度分组参数共享规则对齐。两端模型权重和量化参数联合更新。辅助节点始终使用 FP32，不作为机制贡献。当前没有优于 HEAT 的正式结果。

## MEGA 度分组后端

同一层、原图入度相同的普通节点严格共享一对可学习参数 `(scale, bit)`，不同层分别学习。入度使用 `CoraData.degree` 的完整原图统计；采样子图和提示边不改变分组。输入投影单独一张表，每个 RGCN 层的各关系矩阵和根矩阵共用该层的表。缩放因子是组级标量参数，正常前向不会根据单个节点的 absmax 重估。

按照 MEGA，特征位宽是范围 `[2,8]` 的连续训练参数，前向四舍五入为整数，不限于 `{2,4,8}`。权重固定为 4 bit，每个输出通道独立学习缩放因子；各节点使用同一份主权重。此模式取消 GNN 的独立节点 A/W logits，Transformer 仍使用 `{2,4,8}` 节点／算子选择。导出的 Transformer 位宽表为 `[2708,96]`，GNN 位宽表为 `[2708,7]`（投影加六层），同度节点在每列的值严格相同。

尺度通过训练开始前的 FP32 验证工作负载做一次无标签范围校准，此后作为参数学习，不在训练前向或文本重算中更新观察统计。没有观测到的度组以该层最大观测范围初始化，导出文件明确标记覆盖情况。前五轮 GNN 使用 A8/W4 适应，第六轮释放特征位宽；两端主权重与缩放因子在预热期间也训练。初始统一 A8/W8 对照临时覆盖位宽并调整量化步长以保持范围，独立评估实际 A8/W4 初始模型用于最佳模型选择。

对齐范围是 MEGA 第 IV 节的度分组、可学习 scale/bit、固定 W4 和通道缩放。RGCN 继续执行 `mean(ReLU(source + edge)) @ W_relation`，其聚合保留 FP32；没有实现 MEGA 的 `B=XW` 通道再量化和整数聚合。训练继续采用端到端 BitOps 预算，而非原文的特征存储容量损失。因此这是面向本任务的 MEGA 机制适配，不是完整 MEGA 复现。

```bash
tmux new-session -d -s our-qat-cora-mega-200e-20261110 \
  -c /data1/xxr_data/GNN/GNN-Task_Relation \
  '/data1/xxr_data/new_conda/ofa/bin/python -B -u run/our_qat/launch_cora_200.py --gpu 0 --gnn-quantization mega_degree --output outputs/our_qat_cora_mega_degree_200e_20261110'
```

新机制使用独立输出目录，从相同初始模型重新训练，不能混用旧的节点独立 GNN 检查点。默认 `--gnn-quantization nodewise` 保留之前的机制，便于对照与检查历史结果。

## 原节点独立模式的精度粒度

默认候选 `{2,4,8}`，主权重保留一份 FP32 参数。节点选择该主权重的不同量化视图，不为每个节点训练独立模型。

| 位置 | 每层每节点的精度控制 |
| --- | --- |
| Transformer Q/K/V 投影 | 三个矩阵各有独立 A、W 选择，共 6 项 |
| Attention QK 与 PV | Q、K、P、V 四个操作数独立选择，共 4 项；这些操作数不是可训练权重 |
| Attention 输出投影 | 独立 A、W，共 2 项 |
| FFN 两个 Linear | 各有独立 A、W，共 4 项 |
| GNN 输入投影 | 独立 A、W，共 2 项 |
| GNN 每层 5 个关系矩阵和根矩阵 | 每个矩阵独立 A、W，共 12 项 |

在 `--gnn-quantization nodewise` 模式下，默认 6 层 Transformer、6 层 RGCN：Transformer 有 96 个控制位置，GNN 有 74 个，共 170 个。`node_policy*.pt` 的 `node_bits` 为 `[2708,170]`，`stages` 给出各列含义，`.a` 表示激活，`.w` 表示权重。下面的独立节点 GNN 位宽说明仅适用于这个旧模式。

共享策略 MLP 输入初始词嵌入的掩码均值和标准化的 `log(1+degree)`；另有 `[节点,位置,候选]` 的独立可学习偏移，使文本／度数相近的节点也能收到不同任务梯度。描述是固定的、无标签的输入，真正送入 GNN 的句向量则由当前 Transformer 在线重算。静态图推理可以导出位宽表，新节点需要重新产生策略。

前向位宽为离散硬选择；对位宽选择使用 softmax STE，对舍入使用 STE，并学习每个位宽候选的裁剪比例。节点权重策略的梯度通过候选量化权重所产生的输出反传；不会构造 `[节点数,权重矩阵尺寸]` 的完整复制。评估和冻结位宽阶段按选定位宽分组计算。

## 保留的 FP32 部分

- NOI、ClassNode、辅助／边文本编码、辅助节点的激活和权重操作，以及分类头保持 FP32。
- 来自辅助节点的消息对应的关系组合也绕过量化。
- 全部消息构造、均值聚合、归一化、残差、非线性和累加保持 FP32。
- RGCN 沿用 `mean(ReLU(source + edge)) @ W_relation + x @ W_root`，没有改写成另一种 GNN。

当前是组合矩阵乘法的 QAT，没有实现 MEGA 的整数聚合、混合尺度对齐或低位打包。数值格式是整数模拟量化，没有复现 ANT 的 int/flint/PoT 自适应类型选择。对 HEAT 的关键扩展假设是：最终任务和统一预算能联合决定前后端、各节点和算子的精度；这仍需要比较实验支持。

## 完整训练协议

- 原有 Cora 划分：140 个训练目标、500 个验证目标、2068 个测试目标；训练每轮检查所有 140 个目标都被访问一次。
- 从完整原图采样 2-hop 子图，沿用原采样器，每跳整个 frontier 最多 100 个节点。既有采样器未显式禁用重复抽样，保持与旧流程一致。
- 文本上限 500 token；6 层、768 维 RGCN；默认图 batch 8、文本微批 8、评估图 batch 16。
- Transformer 从本地 `multi-qa-distilbert-cos-v1` 加载，GNN 从现有 FP32 检查点初始化。两端权重均继续训练。
- 总共 200 epoch，无提前停止。前 5 轮固定最高候选位宽做 QAT 适应，第 6 轮开始学习位宽，预算权重在 20 轮中逐渐增至 5。
- 学习率：Transformer `1e-6`，GNN `1e-5`，策略 `1e-3`，裁剪参数 `1e-4`；固定学习率；梯度范数上限 1。
- 默认冻结 GNN BatchNorm 的运行统计，仿射参数继续训练，避免小图批次破坏原检查点统计。
- 训练开始前，在完整验证集计算 FP32 和统一 A8W8 对照；每 5 轮和第 200 轮完整验证。测试标签仅在训练结束后使用。
- 最终同时报告第 200 轮模型与按验证准确率选出的最佳模型。初始 8-bit 模型可以成为 epoch 0 最佳模型，因此结果会明确标出 `best_epoch`，不会把初始模型当作训练改善。

MEGA 模式按上文使用 A8/W4 预热和组级 scale/bit；其初始模型单独验证，其余数据、训练轮数、评估与端到端预算协议一致。

损失为

\[
L=L_{\mathrm{BCE}}+\lambda(e)\left[\max\left(0,C/C_{\mathrm{FP32}}-0.08\right)\right]^2.
\]

预算是软约束，目标并不保证达到。每批文本按 ID 去重，GNN 的损失梯度在同一步中通过文本重算传回 Transformer，同时补回前端成本梯度；恢复 dropout RNG 保证与直接反传的一阶梯度一致。`--direct-backward` 可保留完整文本计算图进行对照，但会增加显存需求。

## 后台执行与恢复

仓库根目录下，正式启动器先运行真实形状预检：500 token、每跳 100 节点、8 个训练目标、2 epoch，覆盖固定 8-bit 预热和可学习节点 A/W 的反传。预检成功后自动进入完整 200 epoch，正式命令显式使用 `--train-limit 0 --eval-limit 0`，不会沿用调试限制。

```bash
tmux new-session -d -s our-qat-cora-200e-20261110 \
  -c /data1/xxr_data/GNN/GNN-Task_Relation \
  '/data1/xxr_data/new_conda/ofa/bin/python -B -u run/our_qat/launch_cora_200.py --gpu 0 --output outputs/our_qat_cora_nodewise_200e_20261110'
```

启动器保存源文件副本、SHA256、完整命令、进程号、预检与正式训练独立日志。训练每步更新 `train/progress.json`，每轮原子更新 `train/last.pt`，包含优化器、随机状态、当前精度阶段。最佳模型存为不可变版本，`best.pt` 为原子更新的链接。

```bash
cat outputs/our_qat_cora_nodewise_200e_20261110/runner.json
cat outputs/our_qat_cora_nodewise_200e_20261110/train/progress.json
tail -n 10 outputs/our_qat_cora_nodewise_200e_20261110/train.log
tmux attach -t our-qat-cora-200e-20261110
```

若任务意外中断，先确认原进程已退出；从最后完成的 epoch 恢复，目标仍是总计 200 epoch。启动器会核对源代码；训练器还核对全部关键配置、原图拓扑与划分。

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B -u run/our_qat/launch_cora_200.py \
  --gpu 0 --output outputs/our_qat_cora_nodewise_200e_20261110 --resume-run
```

也可直接用 `experiment.py --output 新目录 --device cuda:0 --epochs 200` 启动完整训练。`--precision-layout legacy` 保留第一版的粗粒度接口，旧检查点重载需明确指定；本轮正式实验使用 `nodewise`。

## 输出与理论成本

| 文件 | 内容 |
| --- | --- |
| `train/baselines.json` | 完整验证集的初始 FP32、统一 8-bit 对照 |
| `train/progress.json` | 当前阶段／轮次／批次、每轮已覆盖训练目标数、耗时与估计剩余时间 |
| `train/steps.jsonl`、`history.jsonl` | 实际任务损失、预算项、梯度范数、精度阶段、验证准确率和成本 |
| `train/last.pt`、`best.pt` | 完成轮次的恢复检查点、验证最优检查点 |
| `train/policies/` | 每次验证的全图各位置节点位宽表与直方图 |
| `train/node_policy_last.pt`、`policy_last.json` | 第 200 轮的实际节点 A/W 选择 |
| `train/last_metrics.json`、`metrics.json` | 最后一轮与验证最优模型的完整验证／测试结果 |

MAC 代理成本为 `bA*bW + 32`，注意力分别按 `bQ*bK + 32` 和 `bP*bV + 32`；保留的 FP32 标量操作另计。使用 FP64 累计理论成本，前向张量仍是 FP32 fake quant。

`cold_encode_once` 在整个评估划分内把每个被引用文本编码一次，再计入所有采样图计算；`cached_gnn` 只统计已有文本缓存时的图推理。训练预算是每个训练批次去重的成本代理，与全评估划分去重口径不同，不能混为同一个预算。

辅助 FP32 路径在 FP32／Uniform8 参考中保持相同。非线性计数是近似，量化器、查表、打包、元数据和访存不包含在 BitOps 中；结果不是延迟或能耗加速比。保留完整 FP32 主权重，也不宣称获得相同倍数的权重存储压缩。

## 验证与历史结果

已有测试覆盖 FP32 等价、辅助保护、不同节点与算子的 A/W 精度、每个精度位置的任务梯度、逐操作成本、直接反传／重算梯度等价、预热、BN 冻结、检查点和中断恢复。

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRITON_CACHE_DIR=/tmp/our-qat-triton \
  /data1/xxr_data/new_conda/ofa/bin/python -B -m unittest discover -s tests/quant -p 'test_joint_*.py' -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRITON_CACHE_DIR=/tmp/our-qat-triton \
  /data1/xxr_data/new_conda/ofa/bin/python -B -m unittest discover -s tests/quant -p 'test_nodewise_*.py' -v
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 TRITON_CACHE_DIR=/tmp/our-qat-triton \
  /data1/xxr_data/new_conda/ofa/bin/python -B -m unittest discover -s tests/quant -p 'test_mega_*.py' -v
```

第一版只训练了 8 个目标、测试 16 个目标，且缩短文本与子图；其 18.75% 结果只是 3/16，不代表完整 Cora。较高策略学习率曾使前端整体转到 2-bit；较低学习率仍未在四步训练内改善准确率。这些记录位于 `outputs/our_qat_cora_smoke*`，不属于本轮 200 epoch 的结果，也不能用来证明优于 HEAT。

代码入口：[训练与恢复](experiment.py)、[后台启动器](launch_cora_200.py)、[精度策略](policy.py)、[联合反传](model.py)、[量化与成本](core.py)、[Transformer](transformer.py)、[原 GNN](gnn.py)、[MEGA 度分组量化器](mega.py)、[MEGA RGCN 适配](mega_gnn.py)、[数据构造](cora_data.py)。
