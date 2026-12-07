"""Read-only artifact and source checks after Lab 1 directory reorganization."""
import argparse
import ast
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path('/data1/xxr_data/GNN/GNN-Task_Relation')
LAB = ROOT / 'run/mix_precision_exp/lab1'
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'wn18rr')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sources', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads((LAB / 'provenance/layout_before_20261114/migration_plan.json').read_text())
    migration = json.loads((LAB / 'provenance/layout_20261114.json').read_text())
    adapted = {row['path']: row for row in migration['adapted_files']}
    for row in plan['files']:
        path = LAB / row['new']
        expected = adapted.get(row['new'], {}).get('after_sha256', row['sha256'])
        assert path.is_file() and digest(path) == expected, path
        if expected != row['sha256']:
            assert digest(LAB / 'provenance/layout_before_20261114' / row['old']) == row['sha256'], row
    for old, new in migration['legacy_aliases'].items():
        assert (LAB / old).resolve() == (LAB / new).resolve(), old
    report = {'all_original_files_accounted_for': len(plan['files']),
              'protected_result_files_unchanged': migration['protected_result_files_checked'],
              'strategies': {}, 'source_checks': {}}
    for strategy, count in (('select_quant', 30), ('escape_quant', 20), ('all_a8w8', 1)):
        task_counts = {}
        for task in TASKS:
            p = LAB / strategy / 'results' / task / 'results.csv'
            with p.open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            assert len(rows) == count, p
            expected_strategy = 'uniform_quant' if strategy == 'all_a8w8' else strategy
            assert all(r['task'] == task and r['strategy'] == expected_strategy for r in rows), p
            task_counts[task] = len(rows)
        report['strategies'][strategy] = task_counts
    for strategy in ('select_quant', 'escape_quant'):
        assert len(list((LAB / strategy / 'figures').glob('*.png'))) == 6
    for path in LAB.rglob('*.py'):
        ast.parse(path.read_text())
    if args.sources:
        os.chdir(ROOT)
        sys.path[:0] = [str(ROOT), str(LAB / 'select_quant/code/multitask'), str(LAB / 'escape_quant/code')]
        import gc
        import torch
        from gp.utils.utils import set_random_seed
        from run.eval.eval_utils import parse_eval_params
        from run_task import restore_task
        from source_io import load_reference
        torch.set_num_threads(4)
        for task_name in TASKS:
            source = LAB / 'select_quant/runs' / ('cora_node_rank_20261113' if task_name == 'cora_node' else 'five_tasks_20261113/' + task_name)
            launch = json.loads((source / 'launch_manifest.json').read_text())
            entry = importlib.import_module(f'run.eval.{task_name}_eval')
            params = parse_eval_params(task_name, entry.DEFAULT_CHECKPOINT,
                ['--checkpoint', launch['checkpoint'], '--vertices', launch['vertices'], '--device', 'cpu',
                 '--batch_size', str(launch['eval_batch_size']), '--llm_b_size', str(launch['encode_batch_size']),
                 '--num_workers', '0', '--test_rep', str(launch['repeats'])])
            params.sampling_shard_size = launch.get('sampling_shard_size', 1024)
            set_random_seed(params.seed)
            task = restore_task(params, ROOT)
            reference = load_reference(params, task, LAB.parent, source)
            report['source_checks'][task_name] = {'passed': True, 'queries': len(reference['graph_repeats'][0])}
            print(task_name, 'source validation passed', flush=True)
            del reference, task, params
            gc.collect()
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(report, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
