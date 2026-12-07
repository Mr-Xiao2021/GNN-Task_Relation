"""Pubmed 节点分类的独立 GNN 推理计时入口。

python -B run/eval/gnn_breakdown/pubmed_node.py --device cuda:0
只读取数据集，使用随机 FP32 特征/权重；不依赖原训练或评估代码。
"""
import sys
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import main


if __name__ == "__main__":
    main("pubmed_node")
