"""Generate one global vertex ranking per workload and evaluate fixed test queries."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
LAB = HERE.parent
RESULTS = HERE / 'results'
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv')
ALPHAS = (10, 20, 30, 40, 50)
COST_FIELDS = ('task', 'query_count', 'node_count', 'active_vertices', 'query_node_pairs',
               'wall_seconds', 'load_seconds', 'sample_seconds', 'score_seconds',
               'rank_seconds', 'write_seconds', 'startup_and_other_seconds',
               'peak_rss_mib', 'table_bytes', 'ranking_file_bytes')


def write_csv(path, rows):
    temporary = path.with_suffix('.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize_offline(directory):
    costs, hashes = [], {}
    for task in TASKS:
        folder = directory / task
        cost = json.loads((folder / 'offline.json').read_text())
        rank = folder / 'ranking.npz'
        if cost['task'] != task or rank.stat().st_size != cost['ranking_file_bytes']:
            raise ValueError(f'{task}: inconsistent offline results')
        digest = hashlib.sha256(rank.read_bytes()).hexdigest()
        if cost['ranking_sha256'] != digest:
            raise ValueError(f'{task}: ranking changed after offline timing')
        hashes[task] = digest
        costs.append({key: cost[key] for key in COST_FIELDS})
    # Tasks are independent workloads. Memory is a peak, all other costs sum.
    totals = {k: sum(row[k] for row in costs) for k in COST_FIELDS if k != 'task'}
    totals.update(task='total', peak_rss_mib=max(row['peak_rss_mib'] for row in costs))
    write_csv(directory / 'offline_cost.csv', [*costs, totals])
    return hashes


def summarize(directory):
    hashes = summarize_offline(directory)
    metrics, accuracy = [], []
    for task in TASKS:
        folder = directory / task
        with (folder / 'test.csv').open(newline='') as stream:
            rows = list(csv.DictReader(stream))
        expected = {(backend, a) for backend in ('rgcn', 'rgat') for a in ALPHAS}
        actual = {(r['backend'], int(r['alpha_percent'])) for r in rows}
        if len(rows) != len(expected) or actual != expected:
            raise ValueError(f'{task}: result matrix incomplete')
        config = json.loads((LAB / 'select_quant/inputs' / task / 'config.json').read_text())
        total = int(config['query_count'])
        for row in rows:
            if (row['task'] != task or row['ranking_sha256'] != hashes[task]
                    or int(row['query_count']) != total or not math.isclose(
                        float(row['accuracy_pct']), 100 * int(row['correct']) / total, abs_tol=1e-9)):
                raise ValueError(f'{task}: test results and input artifacts disagree')
        metrics.extend(rows)
        for backend in ('rgcn', 'rgat'):
            by_alpha = {int(r['alpha_percent']): r for r in rows if r['backend'] == backend}
            accuracy.append(dict(task=task, backend=backend, test_queries=total,
                                 fp32_pct=by_alpha[10]['fp32_accuracy_pct'],
                                 all_a8w8_pct=by_alpha[10]['all_a8w8_accuracy_pct'],
                                 **{f'alpha{a}_pct': by_alpha[a]['accuracy_pct'] for a in ALPHAS}))
    write_csv(directory / 'test.csv', metrics)
    write_csv(directory / 'accuracy.csv', accuracy)
    print(f'{len(hashes)} offline rankings, {len(metrics)} full-test measurements', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('all', 'offline', 'test', 'summary'), default='all')
    parser.add_argument('--tasks', nargs='+', choices=TASKS, default=TASKS)
    parser.add_argument('--results', type=Path, default=RESULTS)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    directory = args.results.resolve()
    if len(args.tasks) != len(set(args.tasks)):
        parser.error('Task names must be unique')
    if args.stage == 'all' and set(args.tasks) != set(TASKS):
        parser.error('Use --stage offline or --stage test for a task subset')
    phases = ('offline', 'test', 'summary') if args.stage == 'all' else (args.stage,)
    for phase in phases:
        if phase == 'summary':
            summarize(directory)
            continue
        for task in args.tasks:
            output = directory / task
            output.mkdir(parents=True, exist_ok=True)
            script = HERE / ('evaluation.py' if phase == 'test' else 'offline.py')
            command = [sys.executable, '-B', '-u', str(script), '--task', task, '--output', str(output)]
            env = {**os.environ, 'OMP_NUM_THREADS': '2', 'MKL_NUM_THREADS': '2'}
            if phase == 'test':
                command += ['--device', 'cuda:0']
                env['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
            print(f'{phase} {task} -> {output}', flush=True)
            with (output / (phase + '.log')).open('a') as log:
                subprocess.run(command, check=True, env=env, stdout=log, stderr=subprocess.STDOUT)
        if phase == 'offline' and set(args.tasks) == set(TASKS):
            summarize_offline(directory)


if __name__ == '__main__':
    main()
