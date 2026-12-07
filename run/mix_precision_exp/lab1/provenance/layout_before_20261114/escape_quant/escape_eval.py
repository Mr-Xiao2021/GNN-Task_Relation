"""Keep one degree group FP32 while quantizing all other ordinary nodes."""
from pathlib import Path
import json
import math

import torch
import evaluate as ev


CONDITIONS = ('a8w8', 'a4w4')
STAT_FIELDS = ('sampled_node_occurrences', 'sampled_unique_nodes', 'target_occurrences',
               'distinct_target_nodes_in_bin', 'touched_query_count', 'distinct_touched_targets')
RESULT_COLUMNS = [name for name in ev.RESULT_COLUMNS if name not in STAT_FIELDS]
RESULT_COLUMNS[1:1] = ['strategy', 'selected_precision', 'outside_precision']
RESULT_COLUMNS += ['quantized_node_count']
RESULT_COLUMNS += ['exempt_' + name for name in STAT_FIELDS]
RESULT_COLUMNS += ['quantized_' + name for name in STAT_FIELDS]


def escape_table(fp32_table, ordinary_alternative, exempt_ids):
    """Quantize ordinary rows outside exempt_ids, retaining all FP32 auxiliaries."""
    if ordinary_alternative is None or ordinary_alternative.ndim != 2:
        raise ValueError('An ordinary-node feature matrix is required')
    count = len(ordinary_alternative)
    if count > len(fp32_table) or ordinary_alternative.shape[1:] != fp32_table.shape[1:]:
        raise ValueError('Quantized ordinary features have incompatible dimensions')
    ids = torch.as_tensor(exempt_ids, device=fp32_table.device, dtype=torch.long).reshape(-1)
    if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= count):
        raise ValueError('Exempt node ID is outside the ordinary-node range')
    table = fp32_table.clone()
    table[:count] = ordinary_alternative.to(table.device)
    table[ids] = fp32_table[ids]
    return table


def complement_statistics(graphs, node_to_bin, total_texts, exempt_statistics):
    """Count actual group-external exposure, including jointly affected queries."""
    bin_count = len(exempt_statistics)
    node_count = len(node_to_bin)
    observed = torch.zeros(node_count, dtype=torch.long)
    target_observed = torch.zeros(node_count, dtype=torch.long)
    touched_queries = [0] * bin_count
    touched_targets = [set() for _ in range(bin_count)]
    exempt_queries = [0] * bin_count
    exempt_targets = [set() for _ in range(bin_count)]
    for graph in graphs:
        ids = ev._text_ids(graph.x, total_texts).cpu()
        ordinary = ids[ids < node_count]
        target_ids = ids[torch.as_tensor(graph.target_node_mask, dtype=torch.bool)]
        target_ids = target_ids[target_ids < node_count]
        observed.index_add_(0, ordinary, torch.ones_like(ordinary))
        target_observed.index_add_(0, target_ids, torch.ones_like(target_ids))
        present = torch.unique(node_to_bin[ordinary]).tolist()
        targets = target_ids.tolist()
        for group in present:
            exempt_queries[group] += 1
            exempt_targets[group].update(targets)
        # A query may contain both an exempt node and a quantized neighbor.
        # Its quantized exposure is not total_queries minus exempt exposure.
        for group in range(bin_count):
            if len(present) > 1 or (present and present[0] != group):
                touched_queries[group] += 1
                touched_targets[group].update(targets)
    statistics = []
    for group, expected in enumerate(exempt_statistics):
        selected = node_to_bin == group
        actual = {
            'sampled_node_occurrences': int(observed[selected].sum()),
            'sampled_unique_nodes': int((observed[selected] > 0).sum()),
            'target_occurrences': int(target_observed[selected].sum()),
            'distinct_target_nodes_in_bin': int((target_observed[selected] > 0).sum()),
            'touched_query_count': exempt_queries[group],
            'distinct_touched_targets': len(exempt_targets[group]),
        }
        if any(int(expected[name]) != actual[name] for name in STAT_FIELDS):
            raise ValueError(f'Saved select_quant exposure differs from fixed graphs for group {group+1}')
        quantized = ~selected
        statistics.append({
            'sampled_node_occurrences': int(observed[quantized].sum()),
            'sampled_unique_nodes': int((observed[quantized] > 0).sum()),
            'target_occurrences': int(target_observed[quantized].sum()),
            'distinct_target_nodes_in_bin': int((target_observed[quantized] > 0).sum()),
            'touched_query_count': touched_queries[group],
            'distinct_touched_targets': len(touched_targets[group]),
        })
    if hasattr(graphs, 'release'):
        graphs.release()
    return statistics


def _save(output, state, total, stage='running', error=None):
    ev._atomic_json(output / 'results_state.json', state)
    ev._atomic_csv(output / 'results.csv', state['rows'], RESULT_COLUMNS)
    ev._atomic_json(output / 'baseline.json', {
        'strategy': 'escape_quant', 'run_fingerprint': state['run_fingerprint'],
        'reference': 'the original select_quant all-FP32 baseline',
        'baselines': state['baselines'],
    })
    ev._atomic_json(output / 'baseline_verification.json', {
        'run_fingerprint': state['run_fingerprint'], 'checks': state['baseline_checks'],
        'loss_absolute_tolerance': 1e-6,
    })
    ev._atomic_json(output / 'status.json', {
        'strategy': 'escape_quant', 'stage': stage, 'run_fingerprint': state['run_fingerprint'],
        'conditions_completed': len(state['rows']), 'conditions_total': total,
        'baselines_verified': len(state['baseline_checks']), 'error': error,
    })


def run_escape(params, task, cache_root, source_dir, output_dir, progress_callback=None):
    """Run every test query for two outside precisions and ten FP32 exemptions."""
    from source_io import load_reference
    from run.eval.eval_utils import load_fp32_model
    source_dir, output = Path(source_dir).resolve(), Path(output_dir).resolve()
    if output == source_dir:
        raise ValueError('escape_quant output must differ from the source observation')
    output.mkdir(parents=True, exist_ok=True)
    ev._emit(progress_callback, stage='validating_select_quant_source')
    source = load_reference(params, task, cache_root, source_dir)
    caches, files = source['caches'], source['files']
    graph_repeats = source['graph_repeats']
    baselines = source['baselines']
    groups, node_to_bin = source['groups'], source['node_to_bin']
    if len(groups) != 10 or not graph_repeats:
        raise ValueError('Expected ten groups and at least one fixed test repetition')
    fp32_groups = caches['fp32']['features']
    fp32_table = torch.cat(fp32_groups)
    node_count = len(fp32_groups[0])
    if node_count != len(node_to_bin) or sum(group['group_size'] for group in groups) != node_count:
        raise ValueError('Exempt groups do not partition the ordinary nodes')
    source_hashes = {'escape_eval.py': ev._file_sha256(__file__),
                     'source_io.py': ev._file_sha256(Path(__file__).with_name('source_io.py')),
                     'evaluate.py': ev._file_sha256(ev.__file__)}
    for name in ('experiment.py',):
        p = Path(__file__).with_name(name)
        if p.exists():
            source_hashes[name] = ev._file_sha256(p)
    inputs = {
        'strategy': 'escape_quant', 'task': task.task, 'conditions': list(CONDITIONS),
        'selected_precision': 'fp32', 'outside_precision': 'condition column',
        'reference': 'all ordinary and auxiliary features FP32',
        'source': source['source_metadata'], 'features': files,
        'device': str(params.device), 'eval_batch_size': int(params.eval_batch_size),
        'num_classes': int(params.num_classes), 'source_sha256': source_hashes,
        'delta_acc': '100 * (original FP32 accuracy - condition accuracy), percentage points',
        'delta_loss': 'condition mean BCE - original FP32 mean BCE',
        'statistics': 'group_size and exempt_* describe the retained FP32 group; quantized_* describe its complement',
    }
    fingerprint = ev._json_fingerprint(inputs)
    manifest = output / 'manifest.json'
    if manifest.exists():
        stored = json.loads(manifest.read_text())
        if stored['run_fingerprint'] != fingerprint:
            raise ValueError('escape_quant resume fingerprint mismatch; use a new output directory')
    else:
        if any((output / name).exists() for name in ('results.csv', 'results_state.json', 'baseline.json')):
            raise ValueError('Untracked existing results in escape_quant output directory')
        ev._atomic_json(manifest, {'run_fingerprint': fingerprint, 'inputs': inputs})
    state_path = output / 'results_state.json'
    state = (json.loads(state_path.read_text()) if state_path.exists() else {
        'run_fingerprint': fingerprint, 'baselines': baselines, 'baseline_checks': {}, 'rows': [],
    })
    if state['run_fingerprint'] != fingerprint or state['baselines'] != baselines:
        raise ValueError('Saved results or FP32 baseline belong to different source data')
    completed = {(int(row['repeat']), int(row['bin_id']), row['condition']) for row in state['rows']}
    expected = {(repeat, group['bin_id'], condition) for repeat in range(len(graph_repeats))
                for group in groups for condition in CONDITIONS}
    if len(completed) != len(state['rows']) or not completed.issubset(expected):
        raise ValueError('Invalid or duplicate escape_quant conditions')
    total = len(expected)
    if completed == expected and len(state['baseline_checks']) == len(graph_repeats):
        _save(output, state, total, 'complete')
        ev._emit(progress_callback, stage='complete', conditions_completed=total,
                 conditions_total=total, resumed=True)
        return state
    _save(output, state, total)
    try:
        statistics = []
        for repeat, graphs in enumerate(graph_repeats):
            ev._emit(progress_callback, stage='coverage', repeat=repeat)
            statistics.append(complement_statistics(graphs, node_to_bin, len(fp32_table),
                                                     source['statistics'][repeat]))
        bins_path = source_dir / 'node_bins.csv'
        if bins_path.is_file():
            ev._atomic_write(output / 'node_bins.csv', lambda stream: stream.write(bins_path.read_bytes()), binary=True)
        device = torch.device(params.device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = load_fp32_model(params, device)
        model.float().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        dataset = ev.build_id_datasets(params, task, fp32_groups)['test']
        collate = dataset.get_collate_fn()
        fp32_table = fp32_table.to(device)
        alternatives = {name: caches[name]['features'][0].to(device) for name in CONDITIONS}
        for repeat, graphs in enumerate(graph_repeats):
            key = str(repeat)
            baseline = baselines[key]
            if len(graphs) != baseline['total'] or len(dataset) != baseline['total']:
                raise ValueError('Full test query count differs from source baseline')
            if key not in state['baseline_checks']:
                ev._emit(progress_callback, stage='baseline_verification', repeat=repeat)
                metrics = ev._evaluate_graphs(model, graphs, collate, fp32_table, params, device,
                                              progress_callback,
                                              {'repeat': repeat, 'condition': 'fp32', 'bin_id': 0})
                passed = (all(metrics[name] == baseline[name] for name in ('correct', 'total', 'loss_count'))
                          and math.isclose(metrics['loss'], baseline['loss'], rel_tol=0, abs_tol=1e-6))
                if 'auc' in baseline:
                    passed = passed and math.isclose(metrics['auc'], baseline['auc'], rel_tol=0, abs_tol=1e-6)
                state['baseline_checks'][key] = {'passed': passed, 'original': baseline, 'recomputed': metrics,
                    'loss_difference': metrics['loss'] - baseline['loss']}
                _save(output, state, total)
                if not passed:
                    raise ValueError('Full FP32 baseline does not reproduce the source observation')
            elif not state['baseline_checks'][key]['passed']:
                raise ValueError('A previous FP32 baseline verification failed')
            for group in groups:
                for condition in CONDITIONS:
                    condition_key = (repeat, group['bin_id'], condition)
                    if condition_key in completed:
                        continue
                    table = escape_table(fp32_table, alternatives[condition], group['node_ids'])
                    metrics = ev._evaluate_graphs(model, graphs, collate, table, params, device,
                                                  progress_callback,
                                                  {'repeat': repeat, 'condition': condition, 'bin_id': group['bin_id']})
                    del table
                    drop = 100 * (baseline['accuracy'] - metrics['accuracy'])
                    delta_loss = metrics['loss'] - baseline['loss']
                    exempt = source['statistics'][repeat][group['bin_id'] - 1]
                    quantized = statistics[repeat][group['bin_id'] - 1]
                    row = {
                        'task': task.task, 'strategy': 'escape_quant', 'selected_precision': 'fp32',
                        'outside_precision': condition, 'repeat': repeat,
                        'sampling_seed': int(params.seed) + 10000 + repeat, 'binning': 'rank',
                        'condition': condition,
                        **{name: value for name, value in group.items() if name != 'node_ids'},
                        'quantized_node_count': node_count - group['group_size'],
                        **{'exempt_' + name: exempt[name] for name in STAT_FIELDS},
                        **{'quantized_' + name: quantized[name] for name in STAT_FIELDS},
                        'baseline_accuracy': baseline['accuracy'], 'condition_accuracy': metrics['accuracy'],
                        'baseline_loss': baseline['loss'], 'condition_loss': metrics['loss'],
                        'delta_acc': drop, 'acc_drop_pp': drop,
                        'delta_acc_condition_minus_baseline_pp': -drop,
                        'delta_accuracy_fraction': metrics['accuracy'] - baseline['accuracy'],
                        'delta_loss': delta_loss, 'delta_loss_baseline_minus_condition': -delta_loss,
                        'baseline_correct': baseline['correct'], 'condition_correct': metrics['correct'],
                        'query_count': metrics['total'], 'loss_count': metrics['loss_count'],
                        'baseline_loss_sum': baseline['loss_sum'], 'condition_loss_sum': metrics['loss_sum'],
                        'seconds': metrics['seconds'], 'reused_baseline': False,
                        'baseline_auc': baseline.get('auc'), 'condition_auc': metrics.get('auc'),
                        'delta_auc': baseline['auc'] - metrics['auc'] if 'auc' in baseline else None,
                    }
                    state['rows'].append(row)
                    completed.add(condition_key)
                    _save(output, state, total)
                    ev._emit(progress_callback, stage='condition_complete', strategy='escape_quant',
                             repeat=repeat, bin_id=group['bin_id'], condition=condition,
                             conditions_completed=len(completed), conditions_total=total,
                             delta_acc=drop, delta_loss=delta_loss)
        _save(output, state, total, 'complete')
        ev._emit(progress_callback, stage='complete', conditions_completed=total,
                 conditions_total=total, resumed=False)
        return state
    except BaseException as error:
        _save(output, state, total, 'failed', error=f'{type(error).__name__}: {error}')
        raise
