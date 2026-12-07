# Parallel tokenizer vs serial baseline

Serial baseline: /data1/xxr_data/GNN/GNN-Task_Relation/exp/encode/tf_profile/results/encode_cpu_20261110_132600
All times are seconds, using five-repeat medians. Encode includes CPU tokenize and embedding D2H.
The same FP32 encoder, text files, grouping, batch size, and max length are used; no token cache is added.
Representative token IDs and masks are checked for equality before timing.

| Task | Serial Encode | Parallel Encode | Encode speedup | Serial tokenize | Parallel tokenize | Tokenize speedup | Serial D2H | Parallel D2H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cora_node | 3.372377 | 2.793776 | 1.21x | 1.444105 | 0.851893 | 1.70x | 0.003122 | 0.003208 |
| cora_link | 3.400690 | 2.841945 | 1.20x | 1.461941 | 0.876782 | 1.67x | 0.003249 | 0.002600 |
| pubmed_node | 32.576414 | 25.025538 | 1.30x | 17.662527 | 9.921029 | 1.78x | 0.078294 | 0.017861 |
| pubmed_link | 32.149075 | 23.726061 | 1.36x | 17.498343 | 9.052513 | 1.93x | 0.045351 | 0.016448 |
| arxiv | 235.337343 | 182.703155 | 1.29x | 112.879261 | 59.949310 | 1.88x | 0.238375 | 0.179526 |
| WN18RR | 6.807154 | 5.971469 | 1.14x | 3.631174 | 2.651758 | 1.37x | 0.085030 | 0.085191 |

Completed comparisons: 6/6. Updated 2026-11-10T16:14:39+08:00.
