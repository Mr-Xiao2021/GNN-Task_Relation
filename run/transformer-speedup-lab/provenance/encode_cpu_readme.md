# Encode 中 CPU tokenize 与 embedding 回传计时

`profile_encode_cpu.py` 直接读取历史日志指定的 `texts.pkl`，复用
`OFAPygDataset.text2feature/data2vec`、`SentenceEncoder.encode` 和现有
`OfflineEncodeTimer`，不构造图数据、GNN 或加载任务 checkpoint。

每个任务沿用历史 ST/FP32、文本 batch=100、max_length=500、1 个 warmup
micro-batch；先做 1 次无细分插桩的 Encode，再做 5 次带计时的全量 Encode。
六个任务独立进程、串行运行，即使 Cora/PubMed 的 node/link 文本相同也分别测量。
任务和文本分组、条目数、micro-batch 数、回传字节数会校验；文本内容记录 SHA256。

| 输出 | 计时范围 |
| --- | --- |
| `encode_total_seconds` | 含 embedding D2H 的 Encode 墙钟中位数，用于与 v4 历史日志比较 |
| `tokenize_seconds` | CPU tokenizer 调用：分词、padding/truncation、token 张量构造，不含 token H2D |
| `embedding_d2h_seconds` | GPU 同步完成后阻塞 `.cpu()` 的墙钟中位数，包含 CPU 目标分配；等待 Transformer/pooling 完成的时间保留在 Encode 中 |
| `encode_remaining_seconds` | 总时间减去 tokenize 和 D2H；包含 Transformer、token H2D、pooling、CPU 拼接及调度开销 |
| `legacy_uninstrumented_seconds` | 额外无细分插桩的 Encode，用于观察本次环境和历史耗时、插桩前后耗时的差异 |
| `total_vs_history_percent` | 当前含 D2H Encode 中位数相对历史 Encode 的变化百分比；绝对值超过 10% 会标记提示 |

详细 JSON 包含每次测量、median/IQR、调用次数、字节数、硬件/模型配置和历史日志路径。
`encode_seconds` 在原始 `runs` 中仍沿用现有 helper 的“不含 D2H”含义；与历史比较
应使用 `summary.encode_total_seconds`（即 `encode_wall_seconds_including_transfer` 的中位数）。
各子项分别取中位数，报告百分比使用子项中位数除以总时间中位数。
CPU tokenizer 时间始终包含在总 Encode 中；embedding D2H 也始终包含在本脚本的比较总时间中。
磁盘读取、模型加载、warmup、输出清理与 JSON 写入不计入 Encode。

从仓库根目录启动（输出目录使用新的绝对路径）：

```bash
tmux new-session -d -s encode-cpu-six -c /data1/xxr_data/GNN/GNN-Task_Relation \
  'bash exp/encode/tf_profile/run_encode_cpu_six.sh /absolute/new/result_directory > /absolute/new/result_directory/launcher.log 2>&1'
```

启动前创建结果目录。默认物理 GPU=1；设置 `GPU` 可指定其他空闲 GPU。
runner 使用本地缓存和 offline 模式。每个任务输出 `.log`、完整 `.json`，已完成的
repeat 另写 `.partial.json`；汇总写入 `summary.csv`、`summary.md`。
`run_status.csv` 和 `runner.state` 记录任务进度及最终失败数。
每个任务启动前会等待指定 GPU 的已用显存不超过 1 GiB、利用率不超过 5%，
每 20 秒检查一次；等待时 `runner.state` 显示 `waiting_for_gpu`。

## CPU tokenizer 并行对照

`utils.py` 和 runner 保留默认 `TOKENIZERS_PARALLELISM=false`，同时允许启动环境
覆盖。开启 CPU 并行时，在启动进程前设置 `TOKENIZERS_PARALLELISM=true` 和
`RAYON_NUM_THREADS=8`。图 batch、文本 batch、截断长度、模型与计时边界保持一致。

设置 `ENCODE_COMPARE_DIR` 指向此前串行补测目录，runner 会传入 `--compare-dir`。
脚本校验文本 SHA256、分组规模、模型版本和配置一致；计时前抽取每个文本组首尾
最多 8 条文本，分别以串行和指定并行配置分词，逐元素校验所有 token 张量一致。
该验证与线程池初始化不计入正式计时，不新增 token 缓存。

每项完成后自动更新 `comparison_vs_serial.csv` / `.md`，给出新旧 Encode 总时间、
tokenize、embedding D2H、剩余 Encode 时间和加速倍数。JSON 额外记录并行开关、
Rayon 线程数、Fast tokenizer 类别及 token 一致性校验。
与 9 月历史时间相比明显变快是预期优化效果；`within_history_tolerance=false`
在这种情况下仅表示超出旧时间的 ±10%，不代表实验失败。
