# Parallel-8 Encode breakdown

Each cell is seconds / (percent of Encode total). All phases come from the same instrumented full replay; the table uses five-repeat medians.

| Task | CPU tokenize | QKV | Attention incl. O | FFN | Token H2D | Embedding D2H | Other | Encode total | Uninstrumented total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cora_node | 0.940301 / (32.82%) | 0.132035 / (4.61%) | 1.161601 / (40.54%) | 0.420784 / (14.69%) | 0.006000 / (0.21%) | 0.002953 / (0.10%) | 0.201574 / (7.04%) | 2.865249 | 2.887684 |
| cora_link | 0.924809 / (32.41%) | 0.132399 / (4.64%) | 1.162981 / (40.76%) | 0.422549 / (14.81%) | 0.005961 / (0.21%) | 0.002846 / (0.10%) | 0.202042 / (7.08%) | 2.853587 | 2.863040 |
| pubmed_node | 10.681152 / (42.74%) | 0.965770 / (3.86%) | 8.725031 / (34.91%) | 3.119612 / (12.48%) | 0.041288 / (0.17%) | 0.020928 / (0.08%) | 1.436250 / (5.75%) | 24.990030 | 24.437707 |
| pubmed_link | 10.081135 / (41.18%) | 0.983770 / (4.02%) | 8.777995 / (35.86%) | 3.155806 / (12.89%) | 0.038608 / (0.16%) | 0.018959 / (0.08%) | 1.424046 / (5.82%) | 24.480320 | 24.028413 |
| arxiv | 61.974148 / (33.90%) | 8.395253 / (4.59%) | 72.919213 / (39.88%) | 26.674894 / (14.59%) | 0.320280 / (0.18%) | 0.211763 / (0.12%) | 12.335055 / (6.75%) | 182.830606 | 181.585456 |
| WN18RR | 3.006225 / (47.10%) | 0.442688 / (6.94%) | 1.072921 / (16.81%) | 1.067319 / (16.72%) | 0.044713 / (0.70%) | 0.106954 / (1.68%) | 0.642327 / (10.06%) | 6.383147 | 6.244759 |

Other = total minus the six explicitly measured phases; includes backbone embeddings/norms/residuals, pooling, CPU concatenation and dispatch/synchronization.
Attention is the complete attention module minus Q/K/V Linear time. H2D and D2H are synchronized host wall times, including allocation and dispatch.
Model load, disk reads, warmup, validation, output destruction and report writing are outside total.
Completed: 6/6. Updated 2026-11-19T14:35:50+08:00.
