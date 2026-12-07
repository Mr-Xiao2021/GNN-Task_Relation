# 三档 TopoTask 推理

[运行与评估协议](../README.md)列出了六任务、两个 GNN 后端和五组 α 的计算方式及启动命令。

- `cached_context.py` 读取固定测试子图、FP32 辅助特征和已训练模型。
- `cached_tiers.py` 根据当前发布清单加载 A8W8、A8W4、A4W4 的原生节点向量并校验 SHA-256。
- `routing.py` 按每个子图的节点排名和 α 分配三档，`worker.py` 用同一份 A8W8 表计算全高精度对照与混合精度结果。
- `run_queue.py` 执行任务队列，`summarize.py` 汇总各任务基线、准确率和 Link AUC。

每个任务的结果与输入清单位于 `results/<任务>/`。编码端的实现和操作说明见 [node-llm-quant](../../../../node-llm-quant/README.md)。
