"""Move Cora cache artifacts without changing tensor bytes or historical results."""
import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path
import shutil

ROOT = Path('/data1/xxr_data/GNN/GNN-Task_Relation/run/mix_precision_exp')
STAGE = Path('/tmp/lab1_cora_layout_20261113')
CODE_FILES = ('encode.py', 'evaluate.py', 'test_lab1.py', 'test_encode_cpu.py',
              'check_evaluate_cpu.py', 'README.md', 'launch.sh')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    mappings = []
    for precision in ('fp32', 'a8w8', 'a4w4', 'a10w8'):
        mappings.append((ROOT / precision / 'cora_node.pt', ROOT / precision / 'cora/cora_node.pt'))
        if precision != 'fp32':
            mappings.append((ROOT / precision / 'quant_state.pt',
                             ROOT / precision / 'cora/cora_node_quant_state.pt'))
    mappings.append((ROOT / 'calibration_statistics.pt', ROOT / 'calibration/cora/cora_node.pt'))
    archive = ROOT / 'lab1/provenance/cache_layout_before_20261113'
    record_path = ROOT / 'cache_relocation_20261113.json'
    if record_path.exists() or archive.exists():
        raise FileExistsError('Migration record/archive already exists; inspect it before repeating')
    for source, destination in mappings:
        if not source.is_file() or destination.exists():
            raise ValueError(f'Expected an existing source and absent destination: {source} -> {destination}')
    for name in CODE_FILES:
        if not (STAGE / name).is_file() or not (ROOT / 'lab1' / name).is_file():
            raise FileNotFoundError(name)
    record = {
        'started_at': dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        'status': 'planned', 'task': 'cora_node', 'dataset': 'cora',
        'note': 'Path-only relocation. Original tensor bytes and embedded encoding provenance retained. Historical result manifests, sampling, CSV and figures are unchanged. Use stage=evaluate and a new output directory for subsequent inference.',
        'source_archive': str(archive),
        'files': [{'old_path': str(a), 'new_path': str(b), 'sha256': digest(a),
                   'bytes': a.stat().st_size, 'moved': False} for a, b in mappings],
        'code': {name: {'before_sha256': digest(ROOT / 'lab1' / name),
                        'after_sha256': digest(STAGE / name)} for name in CODE_FILES},
    }
    if not args.apply:
        print(json.dumps(record, ensure_ascii=False, indent=2))
        return

    def save():
        temporary = record_path.with_suffix('.json.tmp')
        temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n')
        temporary.replace(record_path)

    archive.mkdir(parents=True)
    for name in CODE_FILES:
        shutil.copy2(ROOT / 'lab1' / name, archive / name)
    save()
    for entry in record['files']:
        source, destination = Path(entry['old_path']), Path(entry['new_path'])
        destination.parent.mkdir(parents=True, exist_ok=True)
        source.rename(destination)
        if digest(destination) != entry['sha256']:
            raise ValueError(f'Checksum mismatch after move: {destination}')
        entry['moved'] = True
        save()
    for name in CODE_FILES:
        shutil.copy2(STAGE / name, ROOT / 'lab1' / name)
    shutil.copy2(Path(__file__), ROOT / 'lab1/migrate_layout_20261113.py')
    record['status'] = 'completed'
    record['finished_at'] = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()
    save()
    print(json.dumps({'status': 'completed', 'moved_files': len(mappings), 'record': str(record_path)}))


if __name__ == '__main__':
    main()
