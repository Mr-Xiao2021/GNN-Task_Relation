# FP32 Transformer + RGAT A8W8

Accuracy 为百分比，drop 为 FP32 减 A8W8 的百分点；正值表示退化。

| Task | Mode | N | Accuracy (%) | Drop (pp) | Agreement (%) | AUC (%) |
|---|---|---:|---:|---:|---:|---:|
| cora_node | fp32 | 4 | 50.0000 | +0.0000 | 100.0000 | — |
| cora_node | a8w8_row | 4 | 50.0000 | +0.0000 | 100.0000 | — |
| cora_link | fp32 | 8 | 100.0000 | +0.0000 | 100.0000 | — |
| cora_link | a8w8_row | 8 | 100.0000 | +0.0000 | 100.0000 | — |
| pubmed_node | fp32 | 8 | 62.5000 | +0.0000 | 100.0000 | — |
| pubmed_node | a8w8_row | 8 | 62.5000 | +0.0000 | 100.0000 | — |
| pubmed_link | fp32 | 8 | 100.0000 | +0.0000 | 100.0000 | — |
| pubmed_link | a8w8_row | 8 | 100.0000 | +0.0000 | 100.0000 | — |
| arxiv | fp32 | 8 | 75.0000 | +0.0000 | 100.0000 | — |
| arxiv | a8w8_row | 8 | 75.0000 | +0.0000 | 100.0000 | — |
| wn18rr | fp32 | 8 | 100.0000 | +0.0000 | 100.0000 | — |
| wn18rr | a8w8_row | 8 | 100.0000 | +0.0000 | 100.0000 | — |

主实验 a8w8_row：X 每个顶点/边向量一尺度；数学 W 每个输出列一尺度。
QDQ 精度模拟；BN、softmax、attention scores/probabilities、bias、累加和最终 logits 保留 FP32。未测 INT8 内核速度。
测试集未用于调参；全部模式共用原有 FP32 ST 输出、固定查询和原权重。
