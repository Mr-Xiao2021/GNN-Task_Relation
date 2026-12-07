# Transformer Speedup Lab

从 `exp/encode/tf_profile` 复制并扩展的六任务离线 Encode 实验。
原始脚本、计时 helper、模型 profiler 和 `utils.py` 的副本位于 `provenance/`，
来源路径及 SHA256 见 `provenance/manifest.json`。

Transformer–GNN整体耗时、Encode内部细分、历史结果和tmux复现命令统一见
[TIMING_GUIDE.md](TIMING_GUIDE.md)。六任务整体重测入口为 `run_offline_six.sh`，
只读日志的系统阶段汇总入口为 `summarize_encode_gnn.py`。

## 本轮配置

- ST：`sentence-transformers/multi-qa-distilbert-cos-v1`，6层DistilBERT，D=768、H=12、FFN=3072。
- FP32参数/输出，`torch.set_float32_matmul_precision("high")`，eval/inference。
- Fast Tokenizer：`TOKENIZERS_PARALLELISM=true`、`RAYON_NUM_THREADS=8`。
- 文本batch=100，截断到500，`padding="longest"`，保持原始文本分组。
- 六任务为Cora Node/Link、PubMed Node/Link、Arxiv、WN18RR，逐任务运行。
- 本轮GPU1；每任务预热1批，原始路径计时1轮，组件完整路径计时5轮。

## 代码与结果

| 文件 | 用途 |
|---|---|
| `profile_encode_cpu.py` | 原始路径对照、同轮完整Encode计时与组件统计 |
| `transformer_profiler.py` | 复制的模块CUDA Event profiler |
| `run_encode_cpu_six.sh` | 六任务、硬件校准、Roofline采样与分析流水线 |
| `launch.sh` | 本轮GPU、解释器和结果路径 |
| `calibrate.py` | 实测FP32/TF32 GEMM屋顶、HBM/CPU copy带宽 |
| `roofline_probe.py` | 按真实常见B/L形状执行原eager算子并标注NVTX |
| `collect_roofline.sh` | Nsight Compute计数器与CUDA trace采样 |
| `analyze.py` | FLOPs/流量累计、Roofline图和分析报告 |
| `test_analysis.py` | FLOP/流量核算与trace关联测试 |

本轮输出为 `results/20261119_parallel8/`：每任务 `.json`、`.partial.json`、`.log`，
`summary.csv/md`，以及 `analysis/report.md`、`analysis/roofline.png/pdf`。
`roofline/` 保留原始采样和工具日志。`runner.state`、`run_status.csv` 为进度记录。

## 计时

Encode Total为同步后的`dataset.text2feature(texts)`墙钟，包含CPU tokenize、token H2D、
Transformer、pooling、embedding D2H、CPU拼接和调度。磁盘读取、模型加载、预热、
正确性检查、输出销毁和报告写入在计时外。

QKV/Attention/FFN与上述总时间来自**同一轮全量编码**。模块通过CUDA Event计时；
Attention为完整Attention模块减QKV，包含O投影；CPU tokenize用`perf_counter`；
H2D用阻塞`.to(device)`墙钟；D2H先同步计算，再计时阻塞`.cpu()`。
每项取5轮中位数，百分比分母为总墙钟中位数，Other为总时间减去各显式组件中位数。

每任务校验历史文本SHA256、条目数、micro-batch数、D2H字节数、组件调用覆盖；
正式计时前校验串并行token一致以及原始/插桩路径embedding逐位一致。
每批记录B、padding后L和真实token总数，供计算量和padding占比统计。

## Roofline

公式为 `P <= min(P_compute, bandwidth * AI)`，`AI = FLOPs / bytes`。
一次乘加为2 FLOPs；QKV为`6BLD²`，QKᵀ/AV各为`2BL²D`，O为`2BLD²`，
FFN两个Linear合计`4BLDF`。softmax按5次操作/元素、GELU按8次操作/元素单列。

Roofline主屋顶采用NVIDIA H100 PCIe标称值，并保留实测GEMM/copy参考曲线：51.2 TFLOP/s FP32、
378 TFLOP/s dense TF32、2 TB/s HBM。
[NVIDIA白皮书](https://resources.nvidia.com/en-us-hopper-architecture)
与[Nsight Compute方法](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html)。

算子操作数流量模型逐算子计算输入读取和输出写入，按每任务实际B/L分布累计6层。
Nsight Compute采样DRAM字节、kernel时间及Tensor活跃度；CUDA trace关联NVTX区间和
真实kernel名称。组件聚合图和算子图一起输出。

## 运行

在仓库根目录通过tmux启动，本轮启动脚本固定结果目录，重测时先改为新目录：

```bash
tmux new-session -d -s transformer-speedup-six-20261119 \
  -c /data1/xxr_data/GNN/GNN-Task_Relation \
  'bash run/transformer-speedup-lab/launch.sh'
```

仅重新生成分析：

```bash
/data1/xxr_data/new_conda/ofa/bin/python -B run/transformer-speedup-lab/analyze.py \
  --results run/transformer-speedup-lab/results/20261119_parallel8
python3 -B -m unittest discover -s run/transformer-speedup-lab -p test_analysis.py -v
```

测量说明：模块CUDA Event区间会包含区间内等待；插桩和无插桩全量路径的差异写入JSON。
操作数流量模型与实际HBM流量分别保存，kernel的实际精度路径按trace与计数器核对；
微基准为所测形状的性能参考，不作为所有kernel的绝对上限。
硬件计数器权限状态记录在工具日志。softmax/GELU的FLOPs是约定计数，特殊函数还有
自己的吞吐上限；CPU tokenize和PCIe传输按各自资源分析。最终结论的边界统一写在
`analysis/report.md`末段。
