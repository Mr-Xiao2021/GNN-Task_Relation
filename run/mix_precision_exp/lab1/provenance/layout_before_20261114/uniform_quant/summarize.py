"""Show six-task uniform-A8W8 results; optionally save an atomic summary."""
import argparse
import csv
import fcntl
import io
import json
import math
from pathlib import Path

TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'wn18rr')
FIELDS = ('task', 'status', 'fp32_accuracy_pct', 'a8w8_accuracy_pct', 'accuracy_drop_pp',
          'fp32_loss', 'a8w8_loss', 'loss_increase', 'query_count', 'results_csv')


def collect(root):
    output = []
    for task in TASKS:
        directory = root / task
        status_path = directory / 'pipeline_status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() else {'state': 'queued'}
        result = {'task': task, 'status': status['state'], 'results_csv': str(directory / 'results.csv')}
        if status['state'] == 'completed':
            with (directory / 'results.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            if len(rows) != 1:
                raise ValueError(f'{task}: expected one fixed test repetition, got {len(rows)}')
            row = rows[0]
            if row['task'] != task or row['strategy'] != 'uniform_quant' or row['condition'] != 'a8w8':
                raise ValueError(f'{task}: unexpected strategy or condition')
            if int(row['quantized_node_count']) != int(row['node_count']) or row['auxiliary_precision'] != 'fp32':
                raise ValueError(f'{task}: unexpected feature assignment')
            check = json.loads((directory / 'baseline_verification.json').read_text())['checks']
            if not check or not all(item['passed'] for item in check.values()):
                raise ValueError(f'{task}: FP32 baseline verification missing or failed')
            fp32_acc, acc = float(row['baseline_accuracy']), float(row['condition_accuracy'])
            fp32_loss, loss = float(row['baseline_loss']), float(row['condition_loss'])
            if not all(math.isfinite(x) for x in (fp32_acc, acc, fp32_loss, loss)):
                raise ValueError(f'{task}: nonfinite result')
            if not math.isclose(float(row['delta_acc']), 100 * (fp32_acc - acc), rel_tol=0, abs_tol=1e-8):
                raise ValueError(f'{task}: accuracy delta differs')
            if not math.isclose(float(row['delta_loss']), loss - fp32_loss, rel_tol=0, abs_tol=1e-10):
                raise ValueError(f'{task}: loss delta differs')
            result.update(fp32_accuracy_pct=100 * fp32_acc, a8w8_accuracy_pct=100 * acc,
                          accuracy_drop_pp=float(row['delta_acc']), fp32_loss=fp32_loss,
                          a8w8_loss=loss, loss_increase=float(row['delta_loss']), query_count=int(row['query_count']))
        output.append(result)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
    root = args.root.resolve()
    if args.write:
        with (root / '.summary.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            rows = collect(root)
            stream = io.StringIO(newline='')
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
            temporary = root / 'summary.csv.tmp'
            temporary.write_text(stream.getvalue())
            temporary.replace(root / 'summary.csv')
    else:
        rows = collect(root)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
