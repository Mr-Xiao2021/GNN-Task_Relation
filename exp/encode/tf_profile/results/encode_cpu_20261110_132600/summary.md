# Encode CPU timing

All times are seconds. Total includes embedding GPU-to-CPU transfer, matching the historical Encode scope.
Tokenize and D2H are medians of five repeats by default; percentages divide these medians by the median total.
Remaining = total - tokenize - D2H; it includes Transformer, token H2D, pooling, CPU concatenation, and scheduling.
Legacy is an additional uninstrumented replay. It helps distinguish environment drift from timing instrumentation.

| Task | Encode total | CPU tokenize | Tokenize % | Embedding D2H | D2H % | Legacy | Historical | Total vs history |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cora_node | 3.372377 | 1.444105 | 42.82% | 0.003122 | 0.09% | 3.418075 | 3.374715 | -0.07% |
| cora_link | 3.400690 | 1.461941 | 42.99% | 0.003249 | 0.10% | 3.475731 | 3.370886 | +0.88% |
| pubmed_node | 32.576414 | 17.662527 | 54.22% | 0.078294 | 0.24% | 32.371948 | 31.664176 | +2.88% |
| pubmed_link | 32.149075 | 17.498343 | 54.43% | 0.045351 | 0.14% | 31.753688 | 31.644277 | +1.60% |
| arxiv | 235.337343 | 112.879261 | 47.96% | 0.238375 | 0.10% | 242.786101 | 231.092090 | +1.84% |
| WN18RR | 6.807154 | 3.631174 | 53.34% | 0.085030 | 1.25% | 6.869580 | 6.739968 | +1.00% |

Completed reports: 6/6. Updated 2026-11-10T14:35:31+08:00.
