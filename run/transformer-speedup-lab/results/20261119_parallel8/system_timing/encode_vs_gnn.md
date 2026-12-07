Encode Total vs GNN pipeline. Units: seconds / (percent of combined time).

Encode source: `/data1/xxr_data/GNN/GNN-Task_Relation/run/transformer-speedup-lab/results/20261119_parallel8`.
GNN source: `/data1/xxr_data/GNN/GNN-Task_Relation/exp/encode/tf_profile/results/offline_tf_profile_260923005943`.
Encode Total includes tokenize, H2D, Transformer, pooling, D2H and CPU assembly.
GNN pipeline = full model forward median + GNN pipeline Other median.
Combined time = Encode Total + GNN pipeline. Source paths are also saved in CSV.

| Task | Encode Total / (%) | GNN pipeline / (%) | Combined (s) |
|---|---:|---:|---:|
| cora_node | 2.865 / (48.16%) | 3.085 / (51.84%) | 5.950 |
| cora_link | 2.854 / (64.28%) | 1.586 / (35.72%) | 4.439 |
| pubmed_node | 24.990 / (45.32%) | 30.152 / (54.68%) | 55.142 |
| pubmed_link | 24.480 / (58.03%) | 17.706 / (41.97%) | 42.186 |
| arxiv | 182.831 / (53.61%) | 158.233 / (46.39%) | 341.063 |
| WN18RR | 6.383 / (50.39%) | 6.285 / (49.61%) | 12.668 |

Measurement scope: these are sums of independently measured stage medians, not a continuous replay that passes newly encoded embeddings into the GNN. The source directories identify the measurement runs; this script performs no inference.
