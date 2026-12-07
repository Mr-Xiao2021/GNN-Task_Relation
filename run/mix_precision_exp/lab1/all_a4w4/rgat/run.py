"""Launch the shared suite, which includes RGAT and RGCN at both precisions."""
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    entry = Path(__file__).resolve().parents[1] / 'run.py'
    sys.argv[0] = str(entry)
    runpy.run_path(str(entry), run_name='__main__')
