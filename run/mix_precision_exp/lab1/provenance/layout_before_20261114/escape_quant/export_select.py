"""Label historical results as select_quant without rewriting their original provenance."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'wn18rr')


def atomic_json(path, value):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', type=Path, required=True)
    parser.add_argument('--output-root', type=Path, required=True)
    args = parser.parse_args()
    results = args.project_root.resolve() / 'run/mix_precision_exp/lab1/results'
    for task in TASKS:
        source = results / ('cora_node_rank_20261113' if task == 'cora_node' else 'five_tasks_20261113/' + task)
        input_path = source / 'results.csv'
        with input_path.open() as stream:
            reader = csv.DictReader(stream)
            old_fields, rows = list(reader.fieldnames), list(reader)
        expected = {(i, c) for i in range(1, 11) for c in ('a8w8', 'a4w4', 'zero')}
        if len(rows) != 30 or {(int(r['bin_id']), r['condition']) for r in rows} != expected:
            raise ValueError(f'Historical results are incomplete: {task}')
        for row in rows:
            if not math.isclose(float(row['delta_acc']), 100 * (float(row['baseline_accuracy']) - float(row['condition_accuracy'])), abs_tol=1e-10):
                raise ValueError(f'Accuracy delta mismatch: {task}')
            if not math.isclose(float(row['delta_loss']), float(row['condition_loss']) - float(row['baseline_loss']), abs_tol=1e-10):
                raise ValueError(f'Loss delta mismatch: {task}')
            row.update(task=task, strategy='select_quant', selected_precision=row['condition'], outside_precision='fp32')
        manifest = json.loads((source / 'manifest.json').read_text())
        baseline = json.loads((source / 'baseline.json').read_text())
        provenance = {'task': task, 'strategy': 'select_quant', 'source_directory': str(source),
                      'source_csv_sha256': hashlib.sha256(input_path.read_bytes()).hexdigest(),
                      'source_run_fingerprint': manifest['run_fingerprint'], 'rows': 30,
                      'selected_precision': 'condition', 'outside_precision': 'fp32',
                      'auxiliary_precision': 'fp32', 'note': 'Labeled CSV export; original metrics and experiment artifacts retained.'}
        output = args.output_root.resolve() / task
        output.mkdir(parents=True, exist_ok=True)
        if (output / 'source.json').exists() and json.loads((output / 'source.json').read_text()) != provenance:
            raise ValueError(f'Existing select_quant export has different provenance: {output}')
        if (output / 'results.csv').exists() and not (output / 'source.json').exists():
            raise ValueError(f'Existing CSV has no source record: {output}')
        fields = ['task', 'strategy', 'selected_precision', 'outside_precision'] + [k for k in old_fields if k not in ('task', 'strategy', 'selected_precision', 'outside_precision')]
        atomic_json(output / 'source.json', provenance)
        temporary = output / 'results.csv.tmp'
        with temporary.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(output / 'results.csv')
        atomic_json(output / 'baseline.json', {**baseline, 'strategy': 'select_quant'})
        print(task, 'select_quant', len(rows), str(output / 'results.csv'))


if __name__ == '__main__':
    main()
