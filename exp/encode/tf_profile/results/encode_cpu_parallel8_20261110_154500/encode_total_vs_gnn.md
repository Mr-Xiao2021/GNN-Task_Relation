# Optimized Encode Total vs historical GNN pipeline

Time unit: seconds. Each phase uses its five-repeat median.
Encode Total uses 8-thread tokenization and includes CPU tokenize and embedding D2H.
GNN pipeline = historical GNN forward median + historical Other median.
Total = optimized Encode Total + GNN pipeline; percentages use this sum.
This combines the 2026-11-10 Encode measurement with the 2026-09-23 GNN measurement.

| Task | Encode Total / (%) | GNN pipeline / (%) | Total (s) |
|---|---:|---:|---:|
| cora_node | 2.794 / (47.53%) | 3.085 / (52.47%) | 5.878 |
| cora_link | 2.842 / (64.19%) | 1.586 / (35.81%) | 4.428 |
| pubmed_node | 25.026 / (45.35%) | 30.152 / (54.65%) | 55.178 |
| pubmed_link | 23.726 / (57.27%) | 17.706 / (42.73%) | 41.432 |
| arxiv | 182.703 / (53.59%) | 158.233 / (46.41%) | 340.936 |
| WN18RR | 5.971 / (48.72%) | 6.285 / (51.28%) | 12.257 |
