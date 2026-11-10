# Transformer–GNN 联合混合精度 QAT：Cora 实验入口

本目录实现一个可训练、可导出并能统计端到端理论 BitOps 的研究原型。研究假设是：**由最终图任务共同决定前端编码与后端组合的精度，在相同总预算下，比独立分配两端精度取得更好的准确率。** 当前实现和功能测试不证明这一假设，也不证明优于 HEAT；结论需要完整、多种子、预算匹配的实验。

## 与已有工作的关系

| 工作 | 已有机制 | 本实验要检验的差异 |
| --- | --- | --- |
| [HEAT 第 6.2.1 节](../../heat/heat_zh.md) | 第 291 行明确：量化前端 Transformer，后端 GNN 保持 8-bit；按度数选高低精度节点 | 两端分别分配精度，并由同一任务损失和总计算预算联合更新 |
| [MEGA](/data1/xxr_data/GNN/paper/quant/mega/mega_zh.md) | 按入度共享可学习特征位宽与缩放因子，权重固定 4-bit，以特征存储容量为约束 | 使用文本描述与拓扑描述进行任务驱动分配，约束前后端合计计算成本 |
| [ANT](/data1/xxr_data/GNN/paper/quant/ant/ant_zh.md) | 按张量误差选择 int/flint/PoT 等数值类型，并结合微调、混合精度 | 当前实现整数 QAT；尚未实现 ANT 数值类型选择或其硬件 |

这不是把 MEGA 接到 HEAT 后面即可成立的结论。关键实验是：让同一节点的 Transformer 精度与各 GNN 阶段精度分别变化，验证跨阶段的任务梯度和总预算能否改善准确率—计算量曲线。度数分配只是对照；`degree` 模式不是 HEAT 或 MEGA 的完整复现。已有思考见 [joint_quant.md](../../chat/joint_quant.md)。

## 实际实现的机制

仅支持 `cora_node`、DistilBERT 前端和仓库现有的边特征 RGCN；沿用 Cora 原有划分、邻居采样和分类流程。原图节点使用稳定文本 ID，采样中的重复节点可复用同一次编码。NOI、ClassNode 等辅助节点保留为现有任务适配结构，不参与精度分配，也不作为机制的贡献。

普通节点的描述为：初始预训练输入词嵌入的掩码均值、归一化后的 `log(1 + degree)`，或二者拼接。词嵌入均值是无标签、一次计算后脱离梯度的词汇描述，**不是完整 Transformer 的句向量，也不是预先测得的梯度敏感度**。共享两层 MLP 根据描述输出各阶段的位宽分数；任务敏感性通过最终分类损失对策略网络的梯度形成。

默认候选为 `{2, 4, 8}`。对节点 `i`，策略输出 `b_T(i)`、GNN 输入投影位宽和每层 GNN 组合位宽；前后端不必取相同值。同一节点的前端激活位宽用于各 Transformer 层；每个前端 Linear、后端关系矩阵与根投影另有独立、全节点共享的权重位宽选择。

| 计算位置 | 当前精度与粒度 |
| --- | --- |
| 普通节点 Transformer 的 Q/K/V、输出投影与 FFN | 节点级激活位宽；每个 Linear 独立权重位宽；逐 token 激活尺度、逐输出通道权重尺度 |
| Transformer 的 `QKᵀ` 与 `PV` | 两侧激活均量化；概率采用非负逐行尺度，保留掩码零值 |
| 普通节点的输入投影、RGCN 关系组合与根投影 | 节点、阶段级激活位宽；矩阵级权重位宽 |
| 边文本编码与边特征投影、辅助节点文本编码与组合、分类头 | FP32 激活和 FP32 权重操作 |
| 全部图消息构造与聚合、均值除法、归一化、残差、非线性和累加 | FP32 |

辅助节点的所有相关算子均使用 FP32。跨普通/辅助节点的边也用 FP32 构造和聚合消息；一个关系包含辅助源节点时，对应接收节点的该关系组合额外绕过激活和权重量化。FP32 运算不会消除普通节点此前已产生的量化误差。

这里的 RGCN 按关系执行 `mean(ReLU(x_source + edge)) @ W_relation`，再加根投影；没有改写成标准 `A(XW)`。当前探索的是**后端组合量化**，整数聚合、混合尺度对齐、节点特征打包与低位内核仍是后续工作。

前向通过硬选择只采用一个候选位宽；反向对位宽选择采用 softmax 的直通梯度，对舍入采用 STE。每个候选还有可学习的裁剪范围。训练目标为：

\[
\mathcal L=\mathcal L_{\mathrm{task}}+
\lambda\left[\max\left(0,\frac{C}{C_{\mathrm{FP32}}}-\rho\right)\right]^2.
\]

`L_task` 沿用原任务的类别节点二元交叉熵；`ρ=--target-ratio`，默认 0.25，`λ=--budget-weight`，默认 1。Transformer、GNN、精度策略与裁剪参数均可从最终任务得到梯度。预算项惩罚归一化成本超出目标的绝对差。预算是软惩罚，不保证达到目标；辅助 FP32 操作等还会形成不可消除的成本下界，尤其是普通节点较少的调试负载。模型按验证准确率选择，必须同时检查最终实际成本。

默认学习率分别为 Transformer `1e-5`、GNN `1e-4`、位宽策略 `1e-3`、裁剪参数 `1e-3`。初始策略偏向最高位宽。实际小样本验证中，策略学习率 `1e-2` 在四步后使全部节点的前端激活转为 2-bit，因此已降低默认值；这只减少过快切换，不保证长时间训练不会出现精度塌缩。可用 `--candidate-bits 4 6 8` 先探索较保守的范围。

默认在同一优化步内先编码、取得 GNN 对句向量的梯度，再逐文本微批重算 Transformer。重算恢复 dropout 随机状态，并补回前端预算项梯度；它与保留完整计算图的一阶链式求导等价，不使用陈旧离线特征训练。`--direct-backward` 可切换为保留全部文本激活的方式，显存需求更高。

## 理论计算量口径

`core.py` 的每个 MAC 计为 `b_activation × b_weight + 32`，其中 32 表示保留的 FP32 累加代理成本。注意力的两个矩阵乘法按 `b_activation² + 32` 计费。单独的 FP32 标量操作按每次 32 计费，非线性操作数量是明示的近似。

FP32 参考和 Uniform8 参考使用相同操作数量；Uniform8 也保留辅助节点、聚合等必需的 FP32 路径。实际执行的 padding 计入成本。报告 `fp32_reduction` 与 `uniform8_reduction`，其含义是对应参考成本除以当前成本。

- `cold_encode_once`：在固定采样的整个评估划分中，每个被引用的文本编码一次，再执行全部采样图。
- `frontend`：上述文本编码成本；包括被引用的辅助文本。
- `cached_gnn`：已有编码缓存时的全部图推理成本，包含重复出现节点的图计算。
- 训练预算：每个训练小批内文本编码一次的代理成本，与全划分去重后的冷启动成本不同；应报告两者实际值。

词汇描述和静态节点策略在部署准备阶段计算；`policy_preparation` 单列策略 MLP 的操作数。描述构造、查表、打包、量化尺度元数据、量化器本身开销、访存和调度不计入推理 BitOps；不能据此宣称这些开销为零。

当前运行的是 FP32 张量上的模拟量化，没有整数内核或真实加速测量；上述比例不是 FLOPs、延迟或能耗加速比。辅助路径仍需完整 FP32 权重，训练还保留 FP32 主权重，因此不宣称模型已获得相同比例的存储压缩。导出策略面向固定 Cora 图，新节点需要重新生成描述及精度配置。

## 运行方式

从仓库根目录执行。模型与 tokenizer 只读取本地缓存，不自动下载。默认前端为 `sentence-transformers/multi-qa-distilbert-cos-v1`，缓存目录是 `cache_data/model`；默认 GNN 从 `outputs/heat_frontend_full_20261017/cora_node/artifacts/FP32/best_model.pt` 初始化。`--init-gnn none` 可从随机 GNN 开始，比较时所有方案必须采用同一初始化。

```bash
QAT_PY=/data1/xxr_data/new_conda/ofa/bin/python
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled
export TRITON_CACHE_DIR=/tmp/our-qat-triton TOKENIZERS_PARALLELISM=false
```

完整联合实验默认使用 20 轮、500 token、2 跳采样、每跳最多 100 个邻居、6 层 GNN、768 维隐藏表示。每个命令必须使用新的输出目录，已有目录不会被覆盖。

```bash
"$QAT_PY" -u run/our_qat/experiment.py \
  --output outputs/our_qat/cora_joint_s1 --device cuda:0 \
  --scope joint --allocation learned --policy-features both --seed 1 \
  --epochs 20 --max-length 500 --max-nodes-per-hop 100 \
  --batch-size 2 --eval-batch-size 16 --text-batch-size 8 \
  --target-ratio 0.25 --budget-weight 1.0
```

快速验证命令只检查训练、评估与导出流程；缩短文本、采样和样本数后的准确率不能作为正式结论。没有可用 GPU 时可改为 `--device cpu`。

```bash
"$QAT_PY" -u run/our_qat/experiment.py \
  --output outputs/our_qat/cora_smoke --device cuda:0 \
  --epochs 1 --train-limit 2 --eval-limit 4 \
  --batch-size 1 --eval-batch-size 2 --text-batch-size 4 \
  --max-length 64 --max-nodes-per-hop 3
```

## 对照与消融

`--scope` 只控制量化范围，各模式仍可训练前后端权重：`joint` 两端量化，`frontend` 仅前端量化，`gnn` 仅后端组合量化，`fp32` 全部绕过量化。因此 `frontend` 的 GNN 为 FP32，并不等于 HEAT 的固定 GNN 8-bit 设置。

`--allocation learned` 学习激活和权重精度；`uniform` 固定为 `--fixed-bits`；`degree` 与 `random` 在每个启用阶段将 `--high-fraction` 比例节点设为最高候选位宽、其余设为最低候选位宽，并将权重固定为 `--fixed-bits`。后两者具有相同节点位宽直方图，但文本长度和节点使用次数不同，实际 BitOps 不一定相同。

`--gnn-fixed-bits 8` 可在 `joint` 范围中固定普通节点后端 A8W8，让前端继续学习或按度数分配。这提供“前端混合精度、后端固定 8-bit”的直接对照；辅助路径仍按相同规则保留 FP32。该对照未实现 HEAT 的逐节点权重位宽、SH 搜索或 ANT 数值类型，不能标为完整 HEAT 复现。

下面给出最小矩阵；其余参数沿用完整实验的默认值。它们用于生成比较点，不表示这些点已经具有相同计算预算。

```bash
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/fp32_s1 --scope fp32 --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/u8_s1 --scope joint --allocation uniform --fixed-bits 8 --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/u4_s1 --scope joint --allocation uniform --fixed-bits 4 --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/degree_s1 --scope joint --allocation degree --high-fraction 0.1 --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/random_s1 --scope joint --allocation random --high-fraction 0.1 --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/frontend_s1 --scope frontend --allocation learned --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/gnn_s1 --scope gnn --allocation learned --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/semantic_s1 --scope joint --policy-features semantic --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/topology_s1 --scope joint --policy-features topology --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/frontend_g8_s1 --scope joint --gnn-fixed-bits 8 --seed 1
"$QAT_PY" -u run/our_qat/experiment.py --output outputs/our_qat/degree_g8_s1 --scope joint --allocation degree --gnn-fixed-bits 8 --seed 1
```

正式比较需固定模型初始化、文本长度、采样规模、批大小、候选范围与种子集合，使用相同评估负载。通过扫描 `--target-ratio`、`--budget-weight` 和基线位宽/高精度比例，比较**相同实际总 BitOps** 下的准确率，再报告多个种子的均值与波动。语义、拓扑、二者联合的对照用于检验描述信息价值；前端、后端与联合范围的对照用于检验跨阶段收益。测试标签只在验证选择后的最终评估中使用。

可从目标比例 `{0.2, 0.3}`、惩罚系数 `{1, 5, 10}` 探索联合方案的预算曲线；这些是待验证的搜索点，不是已证明可达到的配置。例如：

```bash
for QAT_TARGET in 0.2 0.3; do
  for QAT_WEIGHT in 1 5 10; do
    "$QAT_PY" -u run/our_qat/experiment.py --scope joint --seed 1 \
      --target-ratio "$QAT_TARGET" --budget-weight "$QAT_WEIGHT" \
      --output "outputs/our_qat/joint_r${QAT_TARGET}_w${QAT_WEIGHT}_s1"
  done
done
```

## 检查点、导出与验证

训练产生 `best.pt` 和 `last.pt`；前者按验证准确率选择，后者额外保存优化器及随机状态。当前 `--checkpoint` 是重载评估入口，必须设置 `--epochs 0`，尚不支持续训。它会严格核对量化范围、分配方式、描述类型、候选与固定位宽、高精度比例、模型名称、GNN 层数/维度、文本长度、采样参数、种子及文本微批大小。

```bash
"$QAT_PY" -u run/our_qat/experiment.py \
  --output outputs/our_qat/cora_joint_s1_reload --device cuda:0 \
  --checkpoint outputs/our_qat/cora_joint_s1/best.pt --epochs 0 \
  --scope joint --allocation learned --policy-features both --seed 1 \
  --max-length 500 --max-nodes-per-hop 100 --text-batch-size 8
```

重载快速验证检查点时，需改为其对应的 `--max-length 64 --max-nodes-per-hop 3 --text-batch-size 4`；若要比较同一验证结果，还需保留相同 `--eval-limit` 与评估批大小。

| 输出 | 用途 |
| --- | --- |
| `config.json` | 参数、初始化/重载文件哈希、调试标记与实现口径 |
| `steps.jsonl`、`history.jsonl` | 任务损失、预算惩罚、梯度范数、训练/验证成本与准确率 |
| `metrics.json` | 最佳轮次、验证/测试准确率、冷启动与缓存成本、按算子和阶段分解 |
| `node_policy.pt` | 原图节点 ID 对应的各阶段离散位宽，未启用阶段标为 32 |
| `policy.json` | 实际启用的权重位宽、节点位宽直方图、辅助 FP32 约定 |

`node_policy.pt` 是策略表，不能替代包含模型权重、裁剪参数和策略状态的检查点。没有压缩打包的部署权重文件。

20 项离线 CPU 测试已通过，覆盖小型 DistilBERT 的 FP32 等价性、padding、任务与位宽梯度、辅助节点保护、真实操作加权成本、固定后端 A8W8 对照，以及包含 dropout、预算项和一次优化器更新的重算等价性。测试命令：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 "$QAT_PY" -m unittest discover \
  -s tests/quant -p 'test_joint_*.py' -v
```

入口为 [experiment.py](experiment.py)，数据映射为 [cora_data.py](cora_data.py)，联合求导为 [model.py](model.py)，策略为 [policy.py](policy.py)，量化与成本为 [core.py](core.py)，两端算子适配分别为 [transformer.py](transformer.py) 和 [gnn.py](gnn.py)。

## 2026-11-10 功能验证记录

已使用真实 Cora 文本、本地预训练 DistilBERT 和现有 FP32 GNN 检查点运行联合训练。负载刻意缩小为 8 个训练目标、验证/测试各 16 个目标、1 epoch（4 次更新）、128 token、每跳最多 5 个邻居；这些结果仅验证训练和成本统计流程。

| 验证 | 策略学习率 | 验证/测试准确率 | 测试冷启动 FP32 理论缩减比 | 解释 |
| --- | ---: | ---: | ---: | --- |
| [GPU 初步验证](../../outputs/our_qat_cora_smoke_v2_20261110/metrics.json) | 0.01 | 18.75% / 18.75% | 8.2579× | 所有普通节点的前端激活转为 2-bit；不能把高缩减比当作成功 |
| [调低学习率后的 CPU 验证](../../outputs/our_qat_cora_smoke_stable_20261110/metrics.json) | 0.001 | 37.50% / 18.75% | 约 6.1334× | 短训练内基本保持 8-bit；相对 Uniform8 没有额外计算收益 |

第一组已在 CPU 重载同一 GPU 检查点，验证/测试准确率和逐算子成本均一致，见 [重载记录](../../outputs/our_qat_cora_smoke_v2_reload_20261110/metrics.json)。第二组也进行了 [重载验证](../../outputs/our_qat_cora_smoke_stable_reload_20261110/metrics.json)；最终成本累加已改用 FP64，避免大模型操作计数的 FP32 舍入误差。所有保存的模型张量有限，真实 GNN 权重发生更新；Transformer、策略与裁剪参数的梯度由前述等价性测试覆盖。

**目前没有精度提升或优于 HEAT 的证据。** 下一轮正式实验需要使用完整划分、统一 token/采样设置、多个种子，并在相同实际端到端预算下比较。以上 16 样本结果不能与旧实验全测试集或论文准确率比较，也不能代表完整 Cora 的计算缩减比。
