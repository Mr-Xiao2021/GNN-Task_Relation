"""Read and validate an immutable select_quant run for its paired escape_quant run."""
import csv
import json
import math
from pathlib import Path

import torch
import evaluate as ev


SELECT_CONDITIONS = ('a8w8', 'a4w4', 'zero')
STAT_FIELDS = ('sampled_node_occurrences', 'sampled_unique_nodes', 'target_occurrences',
               'distinct_target_nodes_in_bin', 'touched_query_count', 'distinct_touched_targets')


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _json(path):
    return json.loads(Path(path).read_text())


def _matches_csv(value, text):
    if value is None:
        return text in ('', 'None')
    if isinstance(value, bool):
        return text == str(value)
    if isinstance(value, (int, float)):
        try:
            return math.isfinite(float(text)) and float(text) == value
        except (ValueError, TypeError):
            return False
    return text == str(value)


def _validate_results(source_dir, manifest, task):
    state = _json(source_dir / 'results_state.json')
    baseline_file = _json(source_dir / 'baseline.json')
    repeats = int(manifest['inputs']['repeats'])
    fingerprint = manifest['run_fingerprint']
    for name, payload in [('state', state), ('baseline', baseline_file)]:
        _require(payload.get('run_fingerprint') == fingerprint, f'Original {name} provenance differs')
    _require(state['baselines'] == baseline_file['baselines'], 'Original baseline files disagree')
    status = _json(source_dir / 'status.json')
    _require(status.get('stage') == 'complete' and status.get('run_fingerprint') == fingerprint,
             'Original select_quant run is not complete')
    _require(status.get('conditions_completed') == 30 * repeats, 'Original condition count is incomplete')
    expected = {(r, g, c) for r in range(repeats) for g in range(1, 11) for c in SELECT_CONDITIONS}
    keys = lambda rows: [(int(row['repeat']), int(row['bin_id']), row['condition']) for row in rows]
    stored_keys = keys(state['rows'])
    _require(len(stored_keys) == len(expected) and set(stored_keys) == expected,
             'Original saved results are incomplete or duplicated')
    with (source_dir / 'results.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    csv_keys = keys(rows)
    _require(len(csv_keys) == len(expected) and set(csv_keys) == expected,
             'Original CSV is incomplete or duplicated')
    stored = dict(zip(stored_keys, state['rows']))
    classes, queries = int(task.classes), int(task.counts['test'])
    _require(manifest['test_queries_per_repeat'] == queries, 'Original test query count differs')
    _require(set(state['baselines']) == {str(r) for r in range(repeats)}, 'Missing original baselines')
    for repeat, baseline in state['baselines'].items():
        _require(baseline['total'] == queries and baseline['loss_count'] == queries * classes,
                 f'Original baseline has an incomplete denominator: {repeat}')
        _require(baseline['accuracy'] == baseline['correct'] / queries, 'Original baseline accuracy differs')
        _require(math.isclose(baseline['loss'], baseline['loss_sum'] / baseline['loss_count'],
                             rel_tol=0, abs_tol=1e-12), 'Original baseline loss differs')
    for key, row in zip(csv_keys, rows):
        _require(row.get('task', task.task) == task.task, 'Original CSV task differs')
        for field, value in stored[key].items():
            _require(field in row and _matches_csv(value, row[field]),
                     f'Original CSV differs from saved state: {key}, {field}')
        baseline = state['baselines'][str(key[0])]
        _require(int(row['query_count']) == queries and int(row['loss_count']) == queries * classes,
                 f'Incomplete original test query metrics: {key}')
        _require(float(row['baseline_accuracy']) == baseline['accuracy'] and
                 float(row['baseline_loss']) == baseline['loss'], 'Original CSV baseline differs')
        _require(math.isclose(float(row['delta_acc']),
                             100 * (baseline['accuracy'] - float(row['condition_accuracy'])),
                             rel_tol=0, abs_tol=1e-10), 'Original accuracy delta differs')
        _require(math.isclose(float(row['delta_loss']), float(row['condition_loss']) - baseline['loss'],
                             rel_tol=0, abs_tol=1e-10), 'Original loss delta differs')
    verification = _json(source_dir / 'adapter_verification.json')
    _require(verification.get('passed') and verification.get('run_fingerprint') == fingerprint,
             'Original data adapter verification failed or differs')
    return state, stored


def _load_graphs(source_dir, manifest, params):
    repeats = int(manifest['inputs']['repeats'])
    graphs, provenance = [], []
    if (source_dir / 'sampling.pt').is_file():
        path = source_dir / 'sampling.pt'
        checksum = ev._file_sha256(path)
        _require(checksum == manifest['sampling_sha256'], 'Original Cora fixed sampling changed')
        sampling = ev._load(path)
        _require(sampling['input_fingerprint'] == manifest['input_fingerprint'], 'Original sampling identity differs')
        _require(sampling['seeds'] == [int(params.seed) + 10000 + r for r in range(repeats)],
                 'Original sampling seeds differ')
        graphs = sampling['graphs']
        provenance.append({'format': 'monolithic', 'path': str(path), 'sha256': checksum})
    else:
        index_hashes = []
        for repeat in range(repeats):
            directory = source_dir / 'sampling' / f'repeat_{repeat:03d}'
            path = directory / 'index.json'
            checksum = ev._file_sha256(path)
            _require(checksum == manifest['sampling_index_sha256'][repeat],
                     'Original sampled graph index changed')
            index = _json(path)
            identity = index['identity']
            _require(index.get('complete') and identity['input_fingerprint'] == manifest['input_fingerprint'],
                     'Original sampling index is incomplete or has a different identity')
            _require(identity['seed'] == int(params.seed) + 10000 + repeat and
                     identity['batch_size'] == int(params.eval_batch_size) and
                     identity['queries'] == manifest['test_queries_per_repeat'],
                     'Original sampling parameters differ')
            _require(len({record['file'] for record in index['shards']}) == len(index['shards']),
                     'Duplicate sampled graph shard')
            for record in index['shards']:
                shard = directory / record['file']
                _require(shard.resolve().parent == directory.resolve(), 'Invalid sampled shard path')
                _require(int(record['count']) > 0 and ev._file_sha256(shard) == record['sha256'],
                         f'Original sampled graph shard changed: {shard}')
            graphs.append(ev.GraphShards(directory, index['shards']))
            index_hashes.append(checksum)
            provenance.append({'format': 'sharded', 'index': str(path), 'sha256': checksum,
                               'shards': index['shards']})
        _require(ev._json_fingerprint(index_hashes) == manifest['sampling_sha256'],
                 'Original combined sampling fingerprint differs')
    _require(len(graphs) == repeats and all(len(g) == manifest['test_queries_per_repeat'] for g in graphs),
             'Original fixed graphs do not cover all test queries')
    return graphs, provenance


def load_reference(params, task, cache_root, source_dir):
    """Return validated original graphs, caches, bins and metrics without writing.

    Current cache paths may differ from historical paths after the recorded Cora
    directory migration. Actual feature and quantizer-state bytes must match.
    The original run's metadata and fingerprints are never rewritten.
    """
    source_dir = Path(source_dir).resolve()
    cache_root = Path(cache_root).resolve()
    manifest = _json(source_dir / 'manifest.json')
    inputs = manifest['inputs']
    _require(ev._json_fingerprint(inputs) == manifest['input_fingerprint'], 'Original input manifest was modified')
    _require(ev._json_fingerprint({'input': manifest['input_fingerprint'],
                                  'sampling': manifest['sampling_sha256']}) == manifest['run_fingerprint'],
             'Original run fingerprint is inconsistent')
    _require(inputs['task'] == task.task and inputs['binning'] == 'rank' and inputs['bins'] == 10,
             'Original task or degree grouping differs')
    _require(inputs['interventions'] == list(SELECT_CONDITIONS), 'Source is not the original select_quant strategy')
    _require(int(inputs['repeats']) > 0, 'Original repeats must be positive')

    caches, files = ev._read_caches(task, cache_root, params)
    _require(set(files) == set(inputs['features']), 'Original precision cache set differs')
    for precision, file in files.items():
        original = inputs['features'][precision]
        for key in ('sha256', 'bytes', 'identity_sha256', 'quant_state_sha256'):
            _require(file.get(key) == original.get(key), f'Original feature cache changed: {precision}, {key}')
    current = ev._input_manifest(params, task, files, 'rank', int(inputs['repeats']))
    for key in ('architecture_sampling', 'splits', 'negative_edges', 'knowledge_graph_queries',
                'split_protocol', 'offline_text_source', 'graph_edges_sha256',
                'graph_labels_sha256', 'sampling_topology_sha256', 'degree_sha256'):
        if key in inputs:
            _require(current[key] == inputs[key], f'Current graph/model settings differ from original: {key}')
    for key in ('checkpoint', 'vertices'):
        _require(key in inputs and current[key]['sha256'] == inputs[key]['sha256'],
                 f'Original {key} changed')
    # These dependencies implement graph construction and GNN computation. Layout
    # migration changed the old Cora I/O helper source, while preserving all bytes.
    for name, expected in inputs.get('dependency_sha256', {}).items():
        if name.startswith(('run/', 'models/', 'data/', 'gp/')) or name == 'ofa_datasets.py':
            _require(current['dependency_sha256'].get(name) == expected,
                     f'Original graph/GNN implementation changed: {name}')
        elif int(inputs.get('schema', 1)) >= 2:
            _require(current['dependency_sha256'].get(name) == expected,
                     f'Original multi-task helper changed: {name}')
    if int(inputs.get('schema', 1)) >= 2:
        _require(current['source_sha256'] == inputs['source_sha256'], 'Original multi-task evaluator changed')

    state, stored_rows = _validate_results(source_dir, manifest, task)
    node_to_bin, groups = ev.degree_bins(task.degree, 'rank')
    repeats, nodes = int(inputs['repeats']), len(node_to_bin)
    seen = set()
    with (source_dir / 'node_bins.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            repeat, node = int(row['repeat']), int(row['node_id'])
            _require(0 <= repeat < repeats and 0 <= node < nodes and (repeat, node) not in seen,
                     'Original node bin membership is invalid or duplicated')
            _require(int(row['degree']) == int(task.degree[node]) and
                     int(row['bin_id']) == int(node_to_bin[node]) + 1,
                     f'Original node degree/group differs: {node}')
            _require(int(row['sampled_occurrences']) >= 0 and int(row['target_occurrences']) >= 0,
                     'Invalid original node appearance count')
            seen.add((repeat, node))
    _require(len(seen) == repeats * nodes, 'Original node bins do not cover all nodes')
    statistics = []
    for repeat in range(repeats):
        stats = []
        for group in groups:
            row = stored_rows[(repeat, group['bin_id'], 'a8w8')]
            for key, value in group.items():
                if key != 'node_ids':
                    _require(row[key] == value, f'Original selected-group metadata differs: {key}')
            stats.append({key: int(row[key]) for key in STAT_FIELDS})
        statistics.append(stats)

    graph_repeats, sampling_provenance = _load_graphs(source_dir, manifest, params)
    source_metadata = {
        'strategy': 'select_quant', 'source_dir': str(source_dir), 'task': task.task,
        'run_fingerprint': manifest['run_fingerprint'], 'input_fingerprint': manifest['input_fingerprint'],
        'sampling_sha256': manifest['sampling_sha256'], 'repeats': repeats,
        'test_queries_per_repeat': manifest['test_queries_per_repeat'],
        'source_files': {name: {'path': str(source_dir / name), 'sha256': ev._file_sha256(source_dir / name)}
                         for name in ('manifest.json', 'results.csv', 'results_state.json', 'baseline.json',
                                      'node_bins.csv', 'adapter_verification.json', 'status.json')},
        'feature_files': files, 'sampling': sampling_provenance,
        'validation': 'original metrics, feature/state bytes, GNN checkpoint and dependencies, graph, labels, splits, degree, every node group and every fixed-sampling file verified',
    }
    return {'caches': caches, 'files': files, 'graph_repeats': graph_repeats,
            'baselines': state['baselines'], 'node_to_bin': node_to_bin, 'groups': groups,
            'statistics': statistics, 'source_metadata': source_metadata}
