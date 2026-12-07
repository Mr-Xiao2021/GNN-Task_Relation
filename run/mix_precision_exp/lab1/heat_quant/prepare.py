"""Initialize selected HEAT alpha results while retaining completed sweeps."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

HEAT = Path(__file__).resolve().parent
ROOT = HEAT.parents[3]
sys.path.insert(0, str(HEAT / 'code'))
from baseline_adapter import load_preserved_baselines
from reporting import BACKENDS, TASKS, atomic_csv, atomic_json, result_row, update_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alphas', type=int, nargs='+', default=[20, 30, 40, 50],
                        help='High-precision node percentages, in multiples of ten (default: 20 30 40 50)')
    args = parser.parse_args()
    if len(set(args.alphas)) != len(args.alphas) or any(alpha not in range(10, 101, 10) for alpha in args.alphas):
        parser.error('Use distinct alpha percentages from 10 to 100 in multiples of ten')
    latest = HEAT / 'results/latest.json'
    if latest.exists():
        info = json.loads(latest.read_text())
        session = info['session']
        running = subprocess.run(['tmux', 'has-session', '-t', session], capture_output=True)
        queue_status = Path(info['status'])
        finished = (queue_status.exists() and
                    json.loads(queue_status.read_text()).get('state') in ('completed', 'failed'))
        if running.returncode == 0 and not finished:
            raise RuntimeError('HEAT tmux session is already active: ' + session)
    preserved = load_preserved_baselines(ROOT)
    output = HEAT / 'results'
    output.mkdir(parents=True, exist_ok=True)
    for alpha in args.alphas:
        for backend in BACKENDS:
            for task in TASKS:
                entry = preserved['backends'][backend][task]
                folder = output / backend / task
                path = folder / f'alpha{alpha}_results.csv'
                if not path.exists():
                    rows = [result_row(backend, task, int(repeat), 'fp32', metrics, metrics, entry,
                                       alpha_pct=alpha)
                            for repeat, metrics in entry['repeats'].items()]
                    atomic_csv(path, rows)
                    atomic_json(folder / f'alpha{alpha}/status.json', dict(
                        state='pending', alpha_pct=alpha, expected_rows=4 * len(rows),
                        rows_completed=len(rows), fp32_baseline_reused=True))
        update_summary(output, alpha_pct=alpha)
    print('FP32 scores retained; initialized alpha percentages ' +
          ', '.join(map(str, args.alphas)) + ' at ' + str(output))


if __name__ == '__main__':
    main()
