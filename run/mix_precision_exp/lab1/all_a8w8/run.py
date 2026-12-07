"""Launch the shared A8W8/A4W4, RGCN/RGAT full-node evaluation suite."""
from pathlib import Path
import runpy
import sys


if __name__ == '__main__':
    queue = Path(__file__).resolve().parents[1] / 'common/all_node_queue.py'
    if not any(arg in ('--launch', '--status', '--dry-run', '--help', '-h') for arg in sys.argv[1:]):
        sys.argv.append('--launch')
    sys.argv[0] = str(queue)
    runpy.run_path(sys.argv[0], run_name='__main__')
