"""Train the Pubmed node-classification RGAT backend from cached features."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from run.rgat_train.trainer import main

if __name__ == "__main__":
    main("pubmed_node")
