# Encode / Tokenizer 核对与 CPU 小样本探针

当前实际加载结果：`DistilBertTokenizerFast`，`is_fast=True`。Rust Rayon=8；PyTorch CPU线程64。模型为 `sentence-transformers/multi-qa-distilbert-cos-v1`，transformers 4.36.2，tokenizers 0.15.0。

## 11月19日全量 Encode：五轮中位数，单位秒

| Task | Tokenize | QKV | Attention含O | FFN | H2D | D2H | Other | Total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cora_node | 0.940301 | 0.132035 | 1.161601 | 0.420784 | 0.006000 | 0.002953 | 0.201574 | 2.865249 |
| cora_link | 0.924809 | 0.132399 | 1.162981 | 0.422549 | 0.005961 | 0.002846 | 0.202042 | 2.853587 |
| pubmed_node | 10.681152 | 0.965770 | 8.725031 | 3.119612 | 0.041288 | 0.020928 | 1.436250 | 24.990030 |
| pubmed_link | 10.081135 | 0.983770 | 8.777995 | 3.155806 | 0.038608 | 0.018959 | 1.424046 | 24.480320 |
| arxiv | 61.974148 | 8.395253 | 72.919213 | 26.674894 | 0.320280 | 0.211763 | 12.335055 | 182.830606 |
| WN18RR | 3.006225 | 0.442688 | 1.072921 | 1.067319 | 0.044713 | 0.106954 | 0.642327 | 6.383147 |

Tokenize包含整个HF tokenizer调用：Rust编码/截断/padding、Python ids/mask提取和重组、CPU tensor构造，不含H2D。Other为Total中位数减各显式组件中位数。

## 本次 CPU 小样本对照

每语料最大叶组均匀抽取10个完整batch，共1000条文本。5轮中位数，轮换方案顺序；max_length=500，原GPU批边界仍为100。仅CPU，不运行Transformer/GNN。

| 语料 | 当前PT batch100(s) | NP→Torch batch100(s) | 先不padding再pad100(s) | CPU batch1000→pad100(s) | 最后一项相对当前加速 |
|---|---:|---:|---:|---:|---:|
| Cora | 0.444452 | 0.388855 | 0.321727 | 0.208420 | 2.13x |
| Pubmed | 0.640748 | 0.521613 | 0.448957 | 0.281740 | 2.27x |
| arxiv | 0.518641 | 0.446471 | 0.369312 | 0.217886 | 2.38x |
| WN18RR | 0.080776 | 0.075478 | 0.064256 | 0.052688 | 1.53x |

NP路线使用`return_tensors="np"`再`torch.from_numpy`；后两条路线先生成未padding的token IDs/mask，再按原100条进行longest padding，并采用NP→Torch。候选路径输出包装和对象生命周期也有变化，加速包含这些变化。已逐批验证各输出键、形状、整数值、dtype=int64及CPU设备一致。

## Tokenize内部诊断：1000条样本，单位秒

| 语料 | Rust encode_batch | Python提取ids/mask | CPU tensor转换 | 诊断总时间 | 相对无插桩差异 |
|---|---:|---:|---:|---:|---:|
| Cora | 0.202270 | 0.016752 | 0.203465 | 0.434842 | -2.16% |
| Pubmed | 0.262842 | 0.018813 | 0.211380 | 0.501597 | -21.72% |
| arxiv | 0.226308 | 0.016249 | 0.203794 | 0.455900 | -12.10% |
| WN18RR | 0.045298 | 0.004491 | 0.025152 | 0.078417 | -2.92% |

分段诊断与普通路径仍有明显差异，CPU负载/执行顺序/插桩扰动尚不能完全分离。这些数据仅定位Rust与tensor转换两类成本，不能精确分摊历史全量Tokenize。当前CPU探针中的加速也不能直接当作全量Encode加速，需要带GPU重测。

## 优化判断

- 已启用Fast/Rust，不能再把切换Fast当作未实现优化。
- 当前调用为batch100，值得优先测试CPU较大批次分词、保留原GPU batch100与padding，及NumPy→Torch转换。
- 固定文本可缓存未padding token IDs；首轮分词/缓存构建和缓存命中应分别报告。
- 当前Encode逐批串行分词→GPU→D2H，CPU预取下一批有潜在收益，尚未测流水加速。
- Rayon线程数和Torch线程数属于不同线程池，继续加线程需实测。

官方依据：[Fast Tokenizer / BatchEncoding](https://huggingface.co/docs/transformers/en/main_classes/tokenizer)，[HF Datasets缓存](https://huggingface.co/docs/datasets/en/about_cache)。

可复跑：从仓库根目录运行 `/data1/xxr_data/new_conda/ofa/bin/python -B run/transformer-speedup-lab/results/tokenizer_cpu_probe_20261126/tokenizer_cpu_probe.py --output /tmp/tokenizer_cpu_probe_replay.json`。当前报告读取`probe_interleaved.json`，`probe.json`是先普通后细分的初版探索记录。
