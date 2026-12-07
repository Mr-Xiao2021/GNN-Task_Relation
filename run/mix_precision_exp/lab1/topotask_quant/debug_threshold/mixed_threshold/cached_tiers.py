"""Read the three published node embedding tables used by TopoTask."""
import json
from importlib import import_module
from pathlib import Path

MIX = Path(__file__).resolve().parents[4]
PRECISIONS = {'high': 'a8w8', 'medium': 'a8w4', 'low': 'a4w4'}


def publication_records(task):
    latest = json.loads((MIX/'node-llm-quant/latest.json').read_text())
    status = json.loads(Path(latest['status']).read_text())
    records = [r for r in status['published'] if r['task'] == task]
    by_precision = {r['precision']: r for r in records}
    if (status['stage'] != 'completed' or len(records) != 3
            or set(by_precision) != set(PRECISIONS.values())):
        raise ValueError('Incomplete node cache publication for ' + task)
    return by_precision


def load_tiers(task, fp32, fp32_sha256):
    import torch
    publisher = import_module('run.mix_precision_exp.node-llm-quant.run.worker')
    records = publication_records(task)
    dataset = task.split('_', 1)[0]
    tables, files = {}, {}
    for tier, precision in PRECISIONS.items():
        record = records[precision]
        path = MIX/precision/dataset/(task+'.pt')
        state_path = path.with_name(task+'_quant_state.pt')
        if (publisher.sha256(path) != record['cache_sha256']
                or publisher.sha256(state_path) != record['state_sha256']):
            raise ValueError(f'{task}/{precision}: published file checksum differs')
        payload = torch.load(path, map_location='cpu')
        state = torch.load(state_path, map_location='cpu')
        meta = payload['metadata']
        publisher.validate_cache(payload, state, fp32, precision, task,
                                 meta['identity_sha256'], record['state_sha256'])
        source = meta['identity']['balanced_ptq_refresh']
        if source['fp32_file_sha256'] != fp32_sha256:
            raise ValueError(f'{task}/{precision}: FP32 source differs')
        tables[tier] = payload['features'][0]
        files[tier] = dict(precision=precision, path=str(path), sha256=record['cache_sha256'],
                           state_sha256=record['state_sha256'], identity_sha256=meta['identity_sha256'])
    return tables, files
