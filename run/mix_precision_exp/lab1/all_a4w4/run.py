"""Launch the shared A8W8/A4W4, RGCN/RGAT full-node evaluation suite."""
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    entry = Path(__file__).resolve().parents[1] / 'all_a8w8/run.py'
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name='__main__')
