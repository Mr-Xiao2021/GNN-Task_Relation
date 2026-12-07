"""Evaluate A8W8 for every ordinary node against the original full-FP32 baseline."""
import json
import math
from pathlib import Path

import torch
import evaluate as ev
import escape_eval
import source_io


RESULT_COLUMNS = [
    'task', 'strategy', 'condition', 'repeat', 'sampling_seed', 'query_count',
    'node_count', 'quantized_node_count', 'auxiliary_precision',
    'baseline_accuracy', 'condition_accuracy', 'delta_acc', 'acc_drop_pp',
    'baseline_loss', 'condition_loss', 'delta_loss', 'baseline_correct',
    'condition_correct', 'loss_count', 'baseline_loss_sum', 'condition_loss_sum',
    'seconds', 'baseline_auc', 'condition_auc', 'delta_auc',
]


def _save(output, state, total, stage='running', error=None):
    ev._atomic_json(output / 'results_state.json', state)
    ev._atomic_csv(output / 'results.csv', state['rows'], RESULT_COLUMNS)
    ev._atomic_json(output / 'baseline.json', {
        'strategy': 'uniform_quant', 'run_fingerprint': state['run_fingerprint'],
        'reference': 'the original select_quant full-FP32 baseline',
        'baselines': state['baselines'],
    })
    ev._atomic_json(output / 'baseline_verification.json', {
        'run_fingerprint': state['run_fingerprint'], 'checks': state['baseline_checks'],
        'loss_absolute_tolerance': 1e-6,
    })
    ev._atomic_json(output / 'status.json', {
        'strategy': 'uniform_quant', 'condition': 'a8w8', 'stage': stage,
        'run_fingerprint': state['run_fingerprint'], 'conditions_total': total,
        'conditions_completed': len(state['rows']),
        'baselines_verified': len(state['baseline_checks']), 'error': error,
    })


def run_uniform(params, task, cache_root, source_dir, output_dir, progress_callback=None):
    """Reuse exact sampled queries and quantize all ordinary node feature rows."""
    from run.eval.eval_utils import load_fp32_model
    source_dir, output = Path(source_dir).resolve(), Path(output_dir).resolve()
    if source_dir == output:
        raise ValueError('uniform_quant requires a separate output directory')
    output.mkdir(parents=True, exist_ok=True)
    ev._emit(progress_callback, stage='validating_select_quant_source')
    source = source_io.load_reference(params, task, cache_root, source_dir)
    caches, baselines = source['caches'], source['baselines']
    graph_repeats = source['graph_repeats']
    fp32_groups = caches['fp32']['features']
    node_count = len(fp32_groups[0])
    if not graph_repeats or node_count != int(task.graph.num_nodes):
        raise ValueError('Missing fixed test graphs or ordinary-node count mismatch')
    dependencies = [Path(__file__), Path(__file__).with_name('experiment.py'),
                    Path(ev.__file__), Path(escape_eval.__file__), Path(source_io.__file__)]
    inputs = {
        'task': task.task, 'strategy': 'uniform_quant', 'condition': 'a8w8',
        'precision_scope': 'all ordinary original-graph nodes including targets and neighbors',
        'auxiliary_precision': 'fp32', 'gnn_precision': 'fp32',
        'source': source['source_metadata'], 'features': source['files'],
        'node_count': node_count, 'device': str(params.device),
        'eval_batch_size': int(params.eval_batch_size), 'num_classes': int(params.num_classes),
        'source_sha256': {str(p): ev._file_sha256(p) for p in dependencies},
        'delta_acc': '100 * (original FP32 accuracy - condition accuracy), percentage points',
        'delta_loss': 'condition mean BCE - original FP32 mean BCE',
    }
    fingerprint = ev._json_fingerprint(inputs)
    manifest_path = output / 'manifest.json'
    state_path = output / 'results_state.json'
    if manifest_path.exists():
        if json.loads(manifest_path.read_text())['run_fingerprint'] != fingerprint:
            raise ValueError('uniform_quant resume fingerprint mismatch; use a new output directory')
    else:
        if any((output / name).exists() for name in ('results.csv', 'results_state.json', 'baseline.json')):
            raise ValueError('Untracked existing uniform_quant results')
        ev._atomic_json(manifest_path, {'run_fingerprint': fingerprint, 'inputs': inputs})
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        'run_fingerprint': fingerprint, 'baselines': baselines, 'baseline_checks': {}, 'rows': [],
    }
    if state['run_fingerprint'] != fingerprint or state['baselines'] != baselines:
        raise ValueError('Saved results or baseline have different provenance')
    expected = {(repeat, 'a8w8') for repeat in range(len(graph_repeats))}
    completed = {(int(row['repeat']), row['condition']) for row in state['rows']}
    if len(completed) != len(state['rows']) or not completed.issubset(expected):
        raise ValueError('Invalid or duplicate uniform_quant results')
    for row in state['rows']:
        baseline = baselines[str(row['repeat'])]
        if (row['strategy'] != 'uniform_quant' or row['task'] != task.task or
                row['auxiliary_precision'] != 'fp32' or row['quantized_node_count'] != node_count or
                row['query_count'] != baseline['total'] or row['loss_count'] != baseline['loss_count']):
            raise ValueError('Invalid saved uniform_quant precision scope or denominator')
        if not math.isclose(row['delta_acc'], 100 * (baseline['accuracy'] - row['condition_accuracy']),
                            rel_tol=0, abs_tol=1e-10):
            raise ValueError('Invalid saved accuracy delta')
        if not math.isclose(row['delta_loss'], row['condition_loss'] - baseline['loss'],
                            rel_tol=0, abs_tol=1e-10):
            raise ValueError('Invalid saved loss delta')
    for key, check in state['baseline_checks'].items():
        if key not in baselines or not check['passed'] or check['original'] != baselines[key]:
            raise ValueError('Previous baseline verification failed or has different provenance')
    total = len(expected)
    if completed == expected and set(state['baseline_checks']) == set(baselines):
        _save(output, state, total, 'complete')
        ev._emit(progress_callback, stage='complete', conditions_completed=total,
                 conditions_total=total, resumed=True)
        return state
    _save(output, state, total)
    try:
        device = torch.device(params.device)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        model = load_fp32_model(params, device).float().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        dataset = ev.build_id_datasets(params, task, fp32_groups)['test']
        collate = dataset.get_collate_fn()
        fp32_table = torch.cat(fp32_groups).to(device)
        uniform_table = escape_eval.escape_table(fp32_table, caches['a8w8']['features'][0], [])
        if not torch.equal(uniform_table[node_count:], fp32_table[node_count:]):
            raise ValueError('Auxiliary features must remain FP32')
        for repeat, graphs in enumerate(graph_repeats):
            key = str(repeat)
            baseline = baselines[key]
            if len(graphs) != baseline['total'] or len(dataset) != baseline['total']:
                raise ValueError('Fixed full-test query count differs from original baseline')
            if key not in state['baseline_checks']:
                ev._emit(progress_callback, stage='baseline_verification', repeat=repeat,
                         conditions_total=total, conditions_completed=len(completed))
                metrics = ev._evaluate_graphs(model, graphs, collate, fp32_table, params, device,
                                              progress_callback, {'repeat': repeat, 'condition': 'fp32'})
                passed = (all(metrics[name] == baseline[name] for name in ('correct', 'total', 'loss_count'))
                          and math.isclose(metrics['loss'], baseline['loss'], rel_tol=0, abs_tol=1e-6))
                if 'auc' in baseline:
                    passed = passed and math.isclose(metrics['auc'], baseline['auc'], rel_tol=0, abs_tol=1e-6)
                state['baseline_checks'][key] = {
                    'passed': passed, 'original': baseline, 'recomputed': metrics,
                    'loss_difference': metrics['loss'] - baseline['loss'],
                }
                _save(output, state, total)
                if not passed:
                    raise ValueError('Full FP32 baseline does not reproduce the original run')
            if (repeat, 'a8w8') in completed:
                continue
            metrics = ev._evaluate_graphs(model, graphs, collate, uniform_table, params, device,
                                          progress_callback, {'repeat': repeat, 'condition': 'a8w8'})
            drop = 100 * (baseline['accuracy'] - metrics['accuracy'])
            row = {
                'task': task.task, 'strategy': 'uniform_quant', 'condition': 'a8w8', 'repeat': repeat,
                'sampling_seed': int(params.seed) + 10000 + repeat,
                'node_count': node_count, 'quantized_node_count': node_count, 'auxiliary_precision': 'fp32',
                'query_count': metrics['total'], 'baseline_accuracy': baseline['accuracy'],
                'condition_accuracy': metrics['accuracy'], 'delta_acc': drop, 'acc_drop_pp': drop,
                'baseline_loss': baseline['loss'], 'condition_loss': metrics['loss'],
                'delta_loss': metrics['loss'] - baseline['loss'],
                'baseline_correct': baseline['correct'], 'condition_correct': metrics['correct'],
                'loss_count': metrics['loss_count'], 'baseline_loss_sum': baseline['loss_sum'],
                'condition_loss_sum': metrics['loss_sum'], 'seconds': metrics['seconds'],
                'baseline_auc': baseline.get('auc'), 'condition_auc': metrics.get('auc'),
                'delta_auc': baseline['auc'] - metrics['auc'] if 'auc' in baseline else None,
            }
            state['rows'].append(row)
            completed.add((repeat, 'a8w8'))
            _save(output, state, total)
            ev._emit(progress_callback, stage='condition_complete', strategy='uniform_quant',
                     repeat=repeat, condition='a8w8', conditions_completed=len(completed),
                     conditions_total=total, delta_acc=drop, delta_loss=row['delta_loss'])
        _save(output, state, total, 'complete')
        ev._emit(progress_callback, stage='complete', conditions_completed=total,
                 conditions_total=total, resumed=False)
        return state
    except BaseException as error:
        _save(output, state, total, 'failed', error=f'{type(error).__name__}: {error}')
        raise
