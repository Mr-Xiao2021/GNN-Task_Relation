# Encode_pure vs GNN pipeline

Encode source: 2026-11-10 encode_cpu_20261110_132600, medians over five repeats.
GNN source: 2026-09-23 offline_tf_profile_260923005943, medians over five repeats.

Encode_pure = median(Encode including D2H) - median(CPU tokenize) - median(embedding D2H).
GNN pipeline = median(GNN forward) + median(Other).
Percentages use Encode_pure + GNN pipeline as the denominator.
Encode_pure still includes token H2D, pooling, CPU output concatenation, and scheduling.
The comparison combines separately measured phase medians; it is not a new continuous end-to-end measurement.

| Task | Encode_pure (s) | GNN pipeline (s) | Encode_pure % | GNN % | GNN / Encode_pure |
|---|---:|---:|---:|---:|---:|
| cora_node | 1.925 | 3.085 | 38.43% | 61.57% | 1.60 |
| cora_link | 1.935 | 1.586 | 54.97% | 45.03% | 0.82 |
| pubmed_node | 14.836 | 30.152 | 32.98% | 67.02% | 2.03 |
| pubmed_link | 14.605 | 17.706 | 45.20% | 54.80% | 1.21 |
| arxiv | 122.220 | 158.233 | 43.58% | 56.42% | 1.29 |
| WN18RR | 3.091 | 6.285 | 32.97% | 67.03% | 2.03 |
