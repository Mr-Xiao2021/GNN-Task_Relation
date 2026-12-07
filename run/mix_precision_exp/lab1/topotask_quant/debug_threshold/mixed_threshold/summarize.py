"""Summarize six-task three-tier PTQ inference, preserving unfinished cells."""
import argparse
import csv
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
PTQ = HERE.parent
sys.path.insert(0, str(PTQ))
from artifacts import atomic_csv, atomic_json, digest, file_hash, now
from cached_tiers import PRECISIONS, publication_records

TASKS = ('cora_node', 'cora_link', 'wn18rr', 'pubmed_link', 'pubmed_node', 'arxiv')
BACKENDS = ('rgcn', 'rgat')
ALPHAS = (10, 20, 30, 40, 50)
BASELINES = ('fp32', 'all_a8w8')


def read_rows(path):
    if not Path(path).exists():
        return []
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def check_rows(rows, task, kind, complete=False):
    expected = ({(b, a) for b in BACKENDS for a in ALPHAS} if kind == 'mixed'
                else {(b, c) for b in BACKENDS for c in BASELINES})
    found = set()
    for row in rows:
        backend = row['backend'].lower()
        key = (backend, int(row['alpha_percent']) if kind == 'mixed' else row['condition'])
        if row.get('task', task) != task or key not in expected or key in found:
            raise ValueError(f'{task}: unexpected or duplicated {kind} row {key}')
        found.add(key)
    if complete and found != expected:
        raise ValueError(f'{task}: incomplete {kind} results: {len(found)}/{len(expected)}')


def current_fingerprint(directory):
    manifest_path = directory/'manifest.json'
    if not manifest_path.is_file():
        return None
    manifest = json.loads(manifest_path.read_text())
    if manifest.get('task') != directory.name:
        return None
    fingerprint = manifest.pop('fingerprint')
    if fingerprint != digest(manifest):
        raise ValueError(f'{directory.name}: invalid result manifest fingerprint')
    if manifest.get('schema') not in (2, 3):
        return None
    features = manifest['features']
    if manifest['schema'] == 3:
        receipt = json.loads((directory/'publication_receipt.json').read_text())
        checksum = receipt.pop('receipt_sha256')
        if (digest(receipt) != checksum or receipt['manifest_fingerprint'] != fingerprint
                or receipt['evaluation_fingerprint'] != manifest['evaluation_fingerprint']
                or receipt['task'] != directory.name):
            raise ValueError(f'{directory.name}: invalid publication receipt')
        if (file_hash(directory/'results.csv') != receipt['results_sha256']
                or file_hash(directory/'baselines.csv') != receipt['baselines_sha256']):
            raise ValueError(f'{directory.name}: recorded evaluation rows changed')
    records = publication_records(directory.name)
    for tier, precision in PRECISIONS.items():
        found = features[tier]
        record = records[precision]
        if (found['precision'] != precision or found['sha256'] != record['cache_sha256']
                or found['state_sha256'] != record['state_sha256']):
            return None
    return fingerprint


def validate_completed_task(directory):
    directory = Path(directory)
    task = directory.name
    status = json.loads((directory/'status.json').read_text())
    if status.get('stage') != 'completed':
        raise ValueError(f'{task}: worker did not report completed')
    mixed = read_rows(directory/'results.csv')
    baselines = read_rows(directory/'baselines.csv')
    fingerprint = current_fingerprint(directory)
    if (not fingerprint or any(r.get('fingerprint') != fingerprint for r in mixed) or
            any(r.get('fingerprint', r.get('mixed_fingerprint')) != fingerprint for r in baselines)):
        raise ValueError(f'{task}: results do not match the current published caches')
    check_rows(mixed, task, 'mixed', complete=True)
    check_rows(baselines, task, 'baselines', complete=True)
    return dict(mixed_rows=len(mixed), baseline_rows=len(baselines))


def summarize(directory=HERE):
    directory = Path(directory)
    output = directory/'results'
    mixed, baselines, stages = [], [], []
    for task in TASKS:
        task_dir = output/task
        fingerprint = current_fingerprint(task_dir)
        task_mixed, task_baselines = [], []
        if fingerprint:
            task_mixed = [row for row in read_rows(task_dir/'results.csv')
                          if row.get('fingerprint') == fingerprint]
            task_baselines = [row for row in read_rows(task_dir/'baselines.csv')
                              if row.get('fingerprint', row.get('mixed_fingerprint')) == fingerprint]
        check_rows(task_mixed, task, 'mixed')
        check_rows(task_baselines, task, 'baselines')
        mixed.extend(dict(row, task=task) for row in task_mixed)
        baselines.extend(dict(row, task=task) for row in task_baselines)
        status_path = task_dir/'status.json'
        status = json.loads(status_path.read_text()) if status_path.exists() and fingerprint else {}
        stages.append(dict(task=task, stage=status.get('stage', 'queued'),
                           mixed_rows=len(task_mixed), baseline_rows=len(task_baselines),
                           backend=status.get('backend'), alpha_percent=status.get('alpha_percent')))
    atomic_csv(output/'summary.csv', mixed)
    atomic_csv(output/'baselines.csv', baselines)
    for backend in BACKENDS:
        accuracy, auc = [], []
        for task in TASKS:
            base = {r['condition']: r for r in baselines
                    if r['task'] == task and r['backend'].lower() == backend}
            candidates = {int(r['alpha_percent']): r for r in mixed
                          if r['task'] == task and r['backend'].lower() == backend}
            for metric, rows in (('accuracy_pct', accuracy), ('auc', auc)):
                def value(row):
                    v = row.get(metric, '')
                    return float(v)*100 if metric == 'auc' and v != '' else v
                row = dict(task=task, fp32_pct=value(base.get('fp32', {})),
                           all_a8w8_pct=value(base.get('all_a8w8', {})))
                row.update({f'alpha{a}_pct': value(candidates.get(a, {})) for a in ALPHAS})
                rows.append(row)
        atomic_csv(output/f'comparison_{backend}.csv', accuracy)
        atomic_csv(output/f'comparison_{backend}_auc.csv', auc)
    snapshot = dict(updated_at=now(), tasks=stages, mixed_rows=len(mixed), baseline_rows=len(baselines),
                    expected_mixed_rows=60, expected_baseline_rows=24,
                    quantization_method='balanced_token_dynamic', alpha_percent=list(ALPHAS))
    atomic_json(output/'summary_status.json', snapshot)
    return snapshot


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, default=HERE)
    print(json.dumps(summarize(parser.parse_args().directory), ensure_ascii=False, indent=2))
