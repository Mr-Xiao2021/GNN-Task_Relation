# RGAT 最佳权重登记

记录时间：2026-11-21T16:03:38+08:00

文件大小包含优化器等续训状态；参数大小只统计完整推理模型的 FP32 参数。

| 任务 | 最佳轮次 | 最佳验证指标 | checkpoint MiB | 参数 MiB | 权重路径 |
|---|---:|---:|---:|---:|---|
| cora_node | 86 | 73.4000% accuracy | 317.96 | 105.94 | `/data1/xxr_data/GNN/GNN-Task_Relation/run/rgat_train/runs/rgat-six-20261119-234941/cora_node/best_model.pt` |
| cora_link | 9 | 95.2852% auc | 317.96 | 105.94 | `/data1/xxr_data/GNN/GNN-Task_Relation/run/rgat_train/runs/rgat-six-20261119-234941/cora_link/best_model.pt` |
| pubmed_node | 66 | 70.4000% accuracy | 317.96 | 105.94 | `/data1/xxr_data/GNN/GNN-Task_Relation/run/rgat_train/runs/rgat-six-20261119-234941/pubmed_node/best_model.pt` |
| pubmed_link | 10 | 98.7066% auc | 317.96 | 105.94 | `/data1/xxr_data/GNN/GNN-Task_Relation/run/rgat_train/runs/rgat-six-20261119-234941/pubmed_link/best_model.pt` |
| arxiv | 10 | 74.0763% accuracy | 317.96 | 105.94 | `/data1/xxr_data/GNN/GNN-Task_Relation/run/rgat_train/runs/rgat-six-20261119-234941/arxiv/best_model.pt` |
| wn18rr | 27 | 98.4838% accuracy | 317.96 | 105.94 | `/data1/xxr_data/GNN/GNN-Task_Relation/run/rgat_train/runs/rgat-six-20261119-234941/wn18rr/best_model.pt` |

Arxiv 的用户停止记录见 `arxiv/stop_record.json`；该任务尚无完整测试结果时，清单中 test_score 为 null。
每份最佳及最后 checkpoint 的 SHA-256、精确字节数、模型状态张量大小、RGAT 主干参数大小详见 weights_manifest.json / .csv。
