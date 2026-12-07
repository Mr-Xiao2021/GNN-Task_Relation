"""Run heat_quant with paths adapted to the organized Lab 1 layout."""
from pathlib import Path
import runpy
import sys


def has_option(name):
    return any(value == name or value.startswith(name + '=') for value in sys.argv[1:])


def option_value(name):
    for index, value in enumerate(sys.argv[1:], 1):
        if value.startswith(name + '='):
            return value.split('=', 1)[1]
        if value == name and index + 1 < len(sys.argv):
            return sys.argv[index + 1]
    return None


if __name__ == '__main__':
    code = Path(__file__).resolve().parent / 'code'
    if not has_option('--project-root'):
        root = Path(__file__).resolve().parents[4]
        sys.argv.extend(['--project-root', str(root)])
    sys.path.insert(0, str(code))
    sys.argv[0] = str(code / 'experiment.py')
    runpy.run_path(sys.argv[0], run_name='__main__')
