# Parallel-8 Encode breakdown

Each cell is seconds / (percent of Encode total). All phases come from the same instrumented full replay; the table uses five-repeat medians.

| Task | CPU tokenize | QKV | Attention incl. O | FFN | Token H2D | Embedding D2H | Other | Encode total | Uninstrumented total |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cora_node | 0.912523 / (32.16%) | 0.131901 / (4.65%) | 1.161870 / (40.95%) | 0.420285 / (14.81%) | 0.006045 / (0.21%) | 0.004072 / (0.14%) | 0.200491 / (7.07%) | 2.837187 | 2.919993 |
| cora_link | 0.919323 / (32.32%) | 0.132402 / (4.65%) | 1.162596 / (40.87%) | 0.421591 / (14.82%) | 0.005831 / (0.21%) | 0.002740 / (0.10%) | 0.200000 / (7.03%) | 2.844484 | 2.793567 |
| pubmed_node | 9.563517 / (40.06%) | 0.964001 / (4.04%) | 8.718527 / (36.52%) | 3.116607 / (13.05%) | 0.040051 / (0.17%) | 0.024378 / (0.10%) | 1.447216 / (6.06%) | 23.874297 | 23.623832 |
| pubmed_link | 9.968684 / (40.80%) | 0.983582 / (4.03%) | 8.772259 / (35.90%) | 3.154515 / (12.91%) | 0.039115 / (0.16%) | 0.018888 / (0.08%) | 1.495071 / (6.12%) | 24.432114 | 23.997285 |
| arxiv | 63.813730 / (34.48%) | 8.374272 / (4.53%) | 73.093626 / (39.50%) | 26.701983 / (14.43%) | 0.317145 / (0.17%) | 0.201328 / (0.11%) | 12.555669 / (6.78%) | 185.057754 | 182.144509 |
| WN18RR | 2.908910 / (47.11%) | 0.425102 / (6.88%) | 1.059786 / (17.16%) | 1.034003 / (16.74%) | 0.037255 / (0.60%) | 0.089394 / (1.45%) | 0.620829 / (10.05%) | 6.175279 | 6.265463 |

Other = total minus the six explicitly measured phases; includes backbone embeddings/norms/residuals, pooling, CPU concatenation and dispatch/synchronization.
Attention is the complete attention module minus Q/K/V Linear time. H2D and D2H are synchronized host wall times, including allocation and dispatch.
Model load, disk reads, warmup, validation, output destruction and report writing are outside total.
Completed: 6/6. Updated 2026-11-27T23:41:34+08:00.
