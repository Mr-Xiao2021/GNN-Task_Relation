# TopoTask 子图排名

`topology.py` 提取原生节点的全局度、子图内度数以及到目标的有向距离。`fusion.py` 根据这些量给原生节点打分。各任务的 `normalization.json` 给出计算分数时使用的固定度数尺度。TopoTask 按该分数排列节点，然后按 α 从三张公共缓存中取出对应向量。[分档和运行说明](../debug_threshold/README.md)
