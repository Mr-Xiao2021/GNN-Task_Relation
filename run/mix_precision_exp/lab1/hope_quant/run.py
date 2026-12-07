"""Build HOPE precision tables, test the frozen GNNs and compare saved accuracies."""
import argparse
import csv
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv')
BACKENDS = ('rgcn', 'rgat')
ALPHAS = (10, 20, 30, 40, 50)


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def index_rows(rows, alpha_field='alpha_percent'):
    result = {}
    for row in rows:
        key = (row['task'], row['backend'], int(row[alpha_field]))
        if key in result:
            raise ValueError(f'Duplicate measurement {key}')
        result[key] = row
    return result


def write_csv(path, rows):
    with NamedTemporaryFile(mode='w', dir=path.parent, delete=False, newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    Path(stream.name).replace(path)


def accuracy(row):
    count = int(row['query_count'])
    correct = int(row.get('correct', row.get('condition_correct')))
    pct = float(row['accuracy_pct'])
    if not 0 <= correct <= count or count <= 0 or not math.isclose(pct, 100 * correct / count, abs_tol=1e-9):
        raise ValueError(f"Accuracy differs from correct/query_count for {row['task']} {row['backend']}")
    return pct


def summarize(directory, tasks):
    refs = {
        'task_aware': index_rows(read_csv(LAB / 'task_aware_quant/results/test.csv')),
        'topotask': index_rows(read_csv(LAB / 'topotask_quant/debug_threshold/mixed_threshold/results/summary.csv')),
    }
    heat = [row for alpha in ALPHAS for row in read_csv(LAB / f'heat_quant/results/alpha{alpha}_results.csv')]
    for pairing in ('a8w8_a8w4', 'a8w8_a4w4'):
        refs['heat_' + pairing] = index_rows((r for r in heat if r['condition'] == pairing), 'alpha_pct')

    wide, comparison = [], []
    for task in tasks:
        folder = directory / task
        rank_hash = hashlib.sha256((folder / 'ranking.npz').read_bytes()).hexdigest()
        rows = index_rows(read_csv(folder / 'test.csv'))
        expected = {(task, backend, alpha) for backend in BACKENDS for alpha in ALPHAS}
        if rows.keys() != expected:
            raise ValueError(f'{task}: expected both backends and all five alpha measurements')
        for backend in BACKENDS:
            first = rows[task, backend, ALPHAS[0]]
            summary = dict(task=task, backend=backend, test_queries=first['query_count'],
                           fp32_pct=first['fp32_accuracy_pct'], all_a8w8_pct=first['all_a8w8_accuracy_pct'])
            for alpha in ALPHAS:
                key = task, backend, alpha
                row = rows[key]
                pct = accuracy(row)
                if row['ranking_sha256'] != rank_hash:
                    raise ValueError(f'{key}: ranking changed since evaluation')
                summary[f'alpha{alpha}_pct'] = pct
                line = dict(task=task, backend=backend, alpha_percent=alpha, test_queries=row['query_count'],
                            fp32_pct=row['fp32_accuracy_pct'], hope_pct=pct,
                            hope_minus_fp32_pp=pct-float(row['fp32_accuracy_pct']))
                for name, indexed in refs.items():
                    other = indexed[key]
                    fields = ['sampling_sha256', 'checkpoint_sha256', 'query_count']
                    if name == 'task_aware':
                        fields.extend(['a8w8_sha256', 'a8w4_sha256', 'a4w4_sha256'])
                    if any(row[k] != other[k] for k in fields) or not math.isclose(
                        float(row['fp32_accuracy_pct']), float(other['fp32_accuracy_pct']), abs_tol=1e-9
                    ):
                        raise ValueError(f'{key}: incompatible inputs or FP32 baseline for {name}')
                    ref_pct = accuracy(other)
                    line[name + '_pct'] = ref_pct
                    line['hope_minus_' + name + '_pp'] = pct - ref_pct
                line.update(sampling_sha256=row['sampling_sha256'], checkpoint_sha256=row['checkpoint_sha256'],
                            ranking_sha256=rank_hash)
                comparison.append(line)
            wide.append(summary)
    suffix = '' if set(tasks) == set(TASKS) else '_' + '_'.join(task for task in TASKS if task in tasks)
    write_csv(directory / f'accuracy{suffix}.csv', wide)
    write_csv(directory / f'comparison{suffix}.csv', comparison)
    print(f'{len(wide)} task/backend rows and {len(comparison)} comparisons in {directory}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'policy', 'test', 'summary'), default='all')
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    parser.add_argument('--results', type=Path, default=HERE / 'results')
    device = parser.add_mutually_exclusive_group()
    device.add_argument('--device', help='PyTorch device, e.g. cpu or cuda:0 (default)')
    device.add_argument('--gpu', type=int, help='CUDA device index')
    args = parser.parse_args()
    if len(set(args.tasks)) != len(args.tasks):
        parser.error('Task names must be unique')
    chosen_device = args.device or f'cuda:{args.gpu if args.gpu is not None else 0}'
    directory = args.results.resolve()
    for phase in (('policy', 'test', 'summary') if args.stage == 'all' else (args.stage,)):
        if phase == 'summary':
            summarize(directory, args.tasks)
            continue
        for task in args.tasks:
            output = directory / task
            output.mkdir(parents=True, exist_ok=True)
            script = HERE / 'policy.py' if phase == 'policy' else LAB / 'task_aware_quant/evaluation.py'
            cmd = [sys.executable, '-B', '-u', str(script), '--task', task, '--output', str(output)]
            if phase == 'test':
                cmd.extend(['--device', chosen_device])
            print(f'{phase} {task} -> {output}', flush=True)
            with (output / f'{phase}.log').open('a') as log:
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'})


if __name__ == '__main__':
    main()
