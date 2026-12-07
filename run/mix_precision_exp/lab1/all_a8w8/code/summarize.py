"""Read and validate the current six-task results without rewriting any CSV."""
import argparse
import csv
from pathlib import Path
import sys

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB / 'common'))
from all_node_queue import BACKENDS, PRECISIONS, TASKS, result_root, task_row


def collect(root):
    matches = [(precision, backend) for precision in PRECISIONS for backend in BACKENDS
               if root == result_root(precision, backend).resolve()]
    if len(matches) != 1:
        raise ValueError('Choose all_a8w8/results, all_a8w8/rgat/results, '
                         'all_a4w4/results or all_a4w4/rgat/results')
    precision, backend = matches[0]
    rows = []
    for task in TASKS:
        row = {'task': task, 'backend': backend, 'condition': precision, 'status': 'queued'}
        if (root / task / 'results.csv').exists():
            measured = task_row(precision, backend, task)
            row.update(status='completed', fp32_accuracy_pct=measured['fp32_accuracy_pct'],
                       **{precision + '_accuracy_pct': measured[precision + '_accuracy_pct']},
                       accuracy_drop_pp=measured['accuracy_drop_pp'],
                       fp32_loss=measured['baseline_loss'],
                       **{precision + '_loss': measured['condition_loss']},
                       loss_increase=measured['delta_loss'], query_count=measured['query_count'])
        rows.append(row)
    return precision, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path, nargs='?', default=LAB / 'all_a8w8/results')
    args = parser.parse_args()
    precision, rows = collect(args.root.resolve())
    fields = ['task', 'backend', 'condition', 'status', 'fp32_accuracy_pct',
              precision + '_accuracy_pct', 'accuracy_drop_pp', 'fp32_loss',
              precision + '_loss', 'loss_increase', 'query_count']
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)


if __name__ == '__main__':
    main()
