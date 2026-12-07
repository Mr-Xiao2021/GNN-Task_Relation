"""Run escape_quant with paths adapted to the organized Lab 1 layout."""
from pathlib import Path
import runpy
import sys


def has_option(name):
    return any(value == name or value.startswith(name + '=') for value in sys.argv[1:])


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[4]
    code = Path(__file__).resolve().parent / 'code'
    if not has_option('--project-root'):
        sys.argv.extend(['--project-root', str(root)])
    sys.path.insert(0, str(code))
    sys.argv[0] = str(code / 'experiment.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
