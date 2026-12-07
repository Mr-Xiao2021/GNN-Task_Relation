# Encode CPU timing

All times are seconds. Total includes embedding GPU-to-CPU transfer, matching the historical Encode scope.
Tokenize and D2H are medians of five repeats by default; percentages divide these medians by the median total.
Remaining = total - tokenize - D2H; it includes Transformer, token H2D, pooling, CPU concatenation, and scheduling.
Legacy is an additional uninstrumented replay. It helps distinguish environment drift from timing instrumentation.

| Task | Encode total | CPU tokenize | Tokenize % | Embedding D2H | D2H % | Legacy | Historical | Total vs history |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cora_node | 2.793776 | 0.851893 | 30.49% | 0.003208 | 0.11% | 2.766485 | 3.374715 | -17.21% |
| cora_link | 2.841945 | 0.876782 | 30.85% | 0.002600 | 0.09% | 2.675411 | 3.370886 | -15.69% |
| pubmed_node | 25.025538 | 9.921029 | 39.64% | 0.017861 | 0.07% | 24.240716 | 31.664176 | -20.97% |
| pubmed_link | 23.726061 | 9.052513 | 38.15% | 0.016448 | 0.07% | 23.331932 | 31.644277 | -25.02% |
| arxiv | 182.703155 | 59.949310 | 32.81% | 0.179526 | 0.10% | 179.676859 | 231.092090 | -20.94% |
| WN18RR | 5.971469 | 2.651758 | 44.41% | 0.085191 | 1.43% | 6.400584 | 6.739968 | -11.40% |

Completed reports: 6/6. Updated 2026-11-10T16:14:39+08:00.
