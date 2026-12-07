"""Move Lab 1 artifacts by strategy, preserving completed experimental bytes."""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil

ROOT = Path('/data1/xxr_data/GNN/GNN-Task_Relation/run/mix_precision_exp/lab1')
STAGE = Path('/tmp/lab1_reorganize_20261114')
OVERLAY = STAGE / 'overlay'
ARCHIVE = ROOT / 'provenance/layout_before_20261114'
CORAFILES = ['encode.py', 'evaluate.py', 'run.py', 'launch.sh', 'test_lab1.py',
             'test_encode_cpu.py', 'check_evaluate_cpu.py']
MOVES = [(name, 'select_quant/code/cora/' + name) for name in CORAFILES] + [
    ('multitask', 'select_quant/code/multitask'),
    ('escape_quant/export_select.py', 'select_quant/code/export_select.py'),
    ('uniform_quant', 'all_a8w8'),
    ('results/select_quant', 'select_quant/results'),
    ('results/cora_node_rank_20261113', 'select_quant/runs/cora_node_rank_20261113'),
    ('results/five_tasks_20261113', 'select_quant/runs/five_tasks_20261113'),
    ('results/six_task_figures_20261113', 'select_quant/history/six_task_figures_20261113'),
    ('results/escape_quant', 'escape_quant/results'),
    ('results/uniform_a8w8', 'all_a8w8/results'),
    ('figures/select_quant', 'select_quant/figures'),
    ('figures/escape_quant', 'escape_quant/figures'),
    ('plot_results.py', 'common/plot_results.py'),
    ('plot_strategy_tasks.py', 'common/plot_strategy_tasks.py'),
    ('plot_six_tasks.py', 'select_quant/history/plot_six_tasks.py'),
    ('migrate_layout_20261113.py', 'provenance/migrations/migrate_layout_20261113.py'),
]
ALIASES = {
    'results/select_quant': 'select_quant/results',
    'results/escape_quant': 'escape_quant/results',
    'results/uniform_a8w8': 'all_a8w8/results',
    'results/cora_node_rank_20261113': 'select_quant/runs/cora_node_rank_20261113',
    'results/five_tasks_20261113': 'select_quant/runs/five_tasks_20261113',
    'results/six_task_figures_20261113': 'select_quant/history/six_task_figures_20261113',
    'figures/select_quant': 'select_quant/figures',
    'figures/escape_quant': 'escape_quant/figures',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def mapped(path):
    for old, new in MOVES:
        if path == old or path.startswith(old + '/'):
            path = new + path[len(old):]
            break
    for strategy in ('escape_quant', 'all_a8w8'):
        relative = Path(path)
        if relative.parent == Path(strategy) and relative.suffix in ('.py', '.json'):
            path = str(Path(strategy) / 'code' / relative.name)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if ARCHIVE.exists():
        raise RuntimeError('Migration archive already exists; inspect before continuing')
    for old, new in MOVES:
        if not (ROOT / old).exists() or (ROOT / new).exists():
            raise RuntimeError(f'Move precondition failed: {old} -> {new}')
    for strategy in ('escape_quant', 'uniform_quant'):
        if (ROOT / strategy / 'code').exists():
            raise RuntimeError(f'Unexpected preexisting code directory: {strategy}')
    for strategy in ('escape_quant', 'uniform_a8w8'):
        for task in ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'wn18rr'):
            status = json.loads((ROOT / 'results' / strategy / task / 'pipeline_status.json').read_text())
            if status['state'] != 'completed':
                raise RuntimeError(f'Cannot relocate unfinished task: {strategy}/{task}')
    required = ['README.md', 'common/plot_strategy_tasks.py']
    for strategy in ('select_quant', 'escape_quant', 'all_a8w8'):
        required.extend(strategy + '/' + name for name in ('README.md', 'run.py', 'launch.sh', 'queue.sh'))
    required.extend(strategy + '/code/experiment.py' for strategy in ('escape_quant', 'all_a8w8'))
    for name in required:
        if not (OVERLAY / name).is_file():
            raise RuntimeError(f'Missing prepared file: {name}')
    inventory = []
    for path in sorted(ROOT.rglob('*')):
        if path.is_file() and not path.is_symlink():
            relative = str(path.relative_to(ROOT))
            inventory.append({'old': relative, 'new': mapped(relative),
                              'bytes': path.stat().st_size, 'sha256': digest(path)})
    plan = {'created_at': dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
            'root': str(ROOT), 'moves': MOVES, 'legacy_aliases': ALIASES,
            'files': inventory, 'overlay_files': sorted(str(p.relative_to(OVERLAY)) for p in OVERLAY.rglob('*') if p.is_file())}
    (STAGE / 'migration_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2) + '\n')
    print('Prepared:', len(inventory), 'files,', sum(r['bytes'] for r in inventory), 'bytes')
    if not args.apply:
        return
    ARCHIVE.mkdir(parents=True)
    # Archive all executable/document sources, including originals about to be adapted.
    for row in inventory:
        source = ROOT / row['old']
        if source.suffix in ('.py', '.sh', '.md') or source.name == '.gitignore':
            target = ARCHIVE / row['old']
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2(STAGE / 'migration_plan.json', ARCHIVE / 'migration_plan.json')
    for old, new in MOVES:
        target = ROOT / new
        target.parent.mkdir(parents=True, exist_ok=True)
        (ROOT / old).rename(target)
    for strategy in ('escape_quant', 'all_a8w8'):
        directory = ROOT / strategy
        (directory / 'code').mkdir()
        for path in list(directory.iterdir()):
            if path.is_file() and path.suffix in ('.py', '.json'):
                path.rename(directory / 'code' / path.name)
    # Verify every preexisting byte before any path-adapted code is installed.
    for row in inventory:
        if digest(ROOT / row['new']) != row['sha256']:
            raise RuntimeError(f'Unexpected change during move: {row}')
    changed = []
    for source in sorted(OVERLAY.rglob('*')):
        if not source.is_file():
            continue
        relative = source.relative_to(OVERLAY)
        target = ROOT / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        before = digest(target) if target.exists() else None
        shutil.copy2(source, target)
        if target.suffix == '.sh':
            target.chmod(0o755)
        changed.append({'path': str(relative), 'before_sha256': before, 'after_sha256': digest(target)})
    # Old result/image links remain readable without a second copy of large artifacts.
    for name in ('results', 'figures'):
        (ROOT / name).rmdir()
        legacy = ROOT / 'provenance/legacy_paths' / name
        legacy.mkdir(parents=True)
        (ROOT / name).symlink_to(os.path.relpath(legacy, ROOT), target_is_directory=True)
    for old, new in ALIASES.items():
        alias = ROOT / 'provenance/legacy_paths' / old
        alias.symlink_to(os.path.relpath(ROOT / new, alias.parent), target_is_directory=True)
    # Existing historical source paths retain their original text in JSON records.
    protected = [r for r in inventory if r['old'].startswith(('results/', 'figures/'))]
    for row in protected:
        if digest(ROOT / row['new']) != row['sha256']:
            raise RuntimeError(f'Experiment artifact was modified: {row}')
    report = {'complete': True, 'moved_files_checked': len(inventory),
              'protected_result_files_checked': len(protected), 'adapted_files': changed,
              'legacy_aliases': ALIASES, 'note': 'Historical metrics, sampling, logs and provenance preserved byte for byte.'}
    (ROOT / 'provenance/layout_20261114.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    shutil.copy2(Path(__file__), ROOT / 'provenance/migrations/reorganize_lab1_20261114.py')
    print(json.dumps({'complete': True, 'moved_files_checked': len(inventory), 'protected_result_files_checked': len(protected)}))


if __name__ == '__main__':
    main()
