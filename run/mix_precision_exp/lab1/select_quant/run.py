"""Run the three-precision, six-task select_quant background queue."""
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    code = Path(__file__).resolve().parent / 'code'
    sys.path.insert(0, str(code))
    sys.argv[0] = str(code / 'run_queue.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
