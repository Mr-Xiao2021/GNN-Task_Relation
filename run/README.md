# 六任务 FP32 推理

`*_train.py` 为原训练入口，`eval/*_eval.py` 为加载已有权重的测试入口。原 `run/quant` 已更名为 [run/qat](qat/README.md)，其中保留原 HEAT 前端量化后重训 GNN 的实验。

推理入口默认加载下表中、与 [qat/README.md](qat/README.md) 最新权重表一致的 FP32 **best** 权重。PubMed_node 使用续训实验中第 87 轮的 best，其余使用原 50 轮实验中按验证集选出的 best。

| 任务 | 推理入口 | 默认 FP32 权重 | checkpoint 轮次 | README 测试 Accuracy | README 测试 AUC |
| --- | --- | --- | ---: | ---: | ---: |
| Cora_node | [cora_node_eval.py](eval/cora_node_eval.py) | [best_model.pt](../outputs/heat_frontend_full_20261017/cora_node/artifacts/FP32/best_model.pt) | 48 | 66.3926% | — |
| Cora_link | [cora_link_eval.py](eval/cora_link_eval.py) | [best_model.pt](../outputs/heat_frontend_parallel_20261017/gpu1/cora_link/artifacts/FP32/best_model.pt) | 21 | 81.8182% | 91.2798% |
| PubMed_node | [pubmed_node_eval.py](eval/pubmed_node_eval.py) | [best_model.pt](../outputs/heat_pubmed_resume150_20261107_122357/pubmed_node/artifacts/FP32/best_model.pt) | 87 | 73.1691% | — |
| PubMed_link | [pubmed_link_eval.py](eval/pubmed_link_eval.py) | [best_model.pt](../outputs/heat_frontend_parallel_20261017/gpu1/pubmed_link/artifacts/FP32/best_model.pt) | 16 | 93.0859% | 97.9632% |
| Arxiv | [arxiv_eval.py](eval/arxiv_eval.py) | [best_model.pt](../outputs/heat_frontend_parallel_20261017/gpu1/arxiv/artifacts/FP32/best_model.pt) | 7 | 71.9235% | — |
| WN18RR | [wn18rr_eval.py](eval/wn18rr_eval.py) | [best_model.pt](../outputs/heat_frontend_parallel_20261017/gpu1/wn18rr/artifacts/FP32/best_model.pt) | 16 | 97.4793% | — |

## 运行

在仓库根目录执行，例如：

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 \
  HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  /data1/xxr_data/new_conda/ofa/bin/python -u run/eval/cora_node_eval.py
```

将文件名替换为表内其他入口即可。程序打印权重路径、元数据路径、checkpoint 轮次、样本数量及测试集 Accuracy；两个 Link 任务额外打印测试 AUC。查看参数：

```bash
/data1/xxr_data/new_conda/ofa/bin/python run/eval/cora_node_eval.py --help
```

支持 `--checkpoint`、`--vertices`、`--batch_size`、`--llm_b_size`、`--num_workers`、`--test_rep`、`--device`。相对路径均相对于仓库根目录。可通过 `--checkpoint` 切换同任务的 FP32 best/last 权重；元数据自动从权重目录的 `vertices.pt` 或上一层的 `vertices.pt` 读取，移动权重后可用 `--vertices` 显式指定。

## 推理口径

六个入口均保留 `build_data / eval_<task> / main / parse_params` 结构。公共逻辑位于 [eval_utils.py](eval/eval_utils.py)：

- 从 `vertices.pt` 恢复模型架构、seed、2-hop 配置、每跳邻居上限、文本截断长度、ST 编码 batch size 和重复评估次数；通过原训练代码的 `build_model()` 严格加载 checkpoint 中的 `model`。
- 读取原始文本，用冻结的 FP32 ST 重新编码全部节点和辅助文本，再调用原 `*_train.py` 的 `build_data()` 构造 prompt 图。编码与 GNN 均保持 FP32，关闭 TF32；不会加载量化状态或更新模型参数。
- 节点任务与 WN18RR 检查官方划分是否与保存记录一致。两个 Link 任务注入保存的正边划分和固定负边，消息传递底图只包含训练正边。
- 在 `model.eval()`、`torch.no_grad()` 下仅遍历测试集；每次重复使用 `seed + 10000 + repeat`，与 README 的统一评估一致。Accuracy 是全部测试样本中 `argmax(logits)` 等于真实类别的比例；Link AUC 使用 `softmax(logits)[:, 1]`，在整个测试集上计算。多次重复取指标均值。

默认保留训练记录中的编码和评估 batch size。修改 batch size、worker 或重复次数可能因浮点运算、文本 padding 和邻居采样顺序使结果略有变化。原 Arxiv 数据构造仍可能访问 Stanford 的标题/摘要数据源；HF 离线开关仅限制模型下载。

验证记录位于 [outputs/fp32_eval_20261107](../outputs/fp32_eval_20261107/)，包含各任务完整测试日志与 [迁移后的自动检查日志](../outputs/fp32_eval_20261107/tests_after_move.log)。

## 后台验证

2026-11-08 已启动独立 tmux 会话 `gnn-fp32-eval-20261107`，使用 GPU 0。队列保留五个已完成任务的结果，仅继续未完成的 Arxiv；单项任务超时为 1800 秒。

- [status.json](../outputs/fp32_eval_20261107/status.json)：当前任务、进程、开始时间或最终状态。
- [results.json](../outputs/fp32_eval_20261107/results.json)：已完成任务的测试结果。
- [queue.log](../outputs/fp32_eval_20261107/queue.log)：后台队列日志。
- [arxiv.log](../outputs/fp32_eval_20261107/logs/arxiv.log)：Arxiv 详细日志。

```bash
cat outputs/fp32_eval_20261107/status.json
tail -f outputs/fp32_eval_20261107/logs/arxiv.log
```
