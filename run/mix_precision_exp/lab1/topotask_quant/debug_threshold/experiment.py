"""Evaluate published node features with the three-tier TopoTask worker."""
from pathlib import Path
import os
import sys


if __name__ == '__main__':
    worker = Path(__file__).resolve().parent/'mixed_threshold/worker.py'
    os.execv(sys.executable, [sys.executable, '-B', str(worker), '--task', 'cora_node', *sys.argv[1:]])
