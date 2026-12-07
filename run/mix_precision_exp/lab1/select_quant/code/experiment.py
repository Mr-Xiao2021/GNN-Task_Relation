"""Fresh degree-group inference using the three balanced PTQ node caches."""
import argparse
import csv
import fcntl
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace
from datetime import datetime
from zoneinfo import ZoneInfo

for _key, _value in {
    'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'WANDB_MODE': 'disabled',
    'TOKENIZERS_PARALLELISM': 'false', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
    'TRITON_CACHE_DIR': '/tmp/select-quant-triton',
    'XDG_CACHE_HOME': '/tmp/select-quant-xdg',
    'MPLCONFIGDIR': '/tmp/select-quant-matplotlib',
}.items():
    os.environ.setdefault(_key, _value)

HERE = Path(__file__).resolve().parent
SELECT = HERE.parent
ROOT = SELECT.parents[3]
MIX = ROOT / 'run/mix_precision_exp'
TRAIN = ROOT / 'run/rgat_train/runs/rgat-six-20261119-234941'
PRECISIONS = ('a8w8', 'a8w4', 'a4w4')
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv')
BACKENDS = ('rgcn', 'rgat')


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix('.csv.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def module(name, path):
    if name in sys.modules:
        result = sys.modules[name]
        if Path(result.__file__).resolve() != Path(path).resolve():
            raise ValueError('Unexpected module: ' + name)
        return result
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def require(value, message):
    if not value:
        raise ValueError(message)


def intervention_table(fp32, alternatives, node_ids, precision):
    """Replace selected original IDs only; all other FP32 rows stay intact."""
    if precision not in PRECISIONS:
        raise ValueError('Unsupported precision: ' + precision)
    result = fp32.clone()
    result[node_ids] = alternatives[precision][node_ids]
    return result


def validate_baseline(measured, reference):
    require(measured['total'] == reference['total'] and measured['correct'] == reference['correct'],
            'Fresh FP32 baseline differs from historical prediction counts')
    if reference.get('auc') is not None:
        require(math.isclose(measured['auc'], reference['auc'], abs_tol=1e-6, rel_tol=0),
                'Fresh FP32 AUC differs from historical reference')


def load_caches(task, params, original, helpers, refresh):
    import torch
    encoder = helpers['encode']
    validator = module('select_balanced_cache_validator', MIX / 'node-llm-quant/run/worker.py')
    source = Path(refresh['status'])
    published = read_json(source)
    require(published['stage'] == 'completed' and published['precisions'] == list(PRECISIONS)
            and published['completed_cache_count'] == 18, 'Balanced cache refresh is incomplete')
    records = {(r['task'], r['precision']): r for r in published['published']}
    dataset = task.task.split('_', 1)[0]
    fp32_path = MIX / 'fp32' / dataset / (task.task + '.pt')
    fp32_hash = sha256(fp32_path)
    require(fp32_hash == original['features']['fp32']['sha256'], 'Historical FP32 source changed')
    fp32 = torch.load(fp32_path, map_location='cpu', weights_only=False)
    identity, fingerprint = fp32['metadata']['identity'], fp32['metadata']['identity_sha256']
    require(encoder._json_hash(identity) == fingerprint, 'Corrupt FP32 identity')
    expected = {'task': task.task, 'fields': list(task.fields),
                'group_sizes': [len(g) for g in task.texts],
                'text_sha256': encoder._json_hash([[str(t) for t in g] for g in task.texts]),
                'embedding_dim': int(params.emb_dim), 'max_length': int(params.llm_max_length),
                'encode_batch_size': int(params.llm_b_size)}
    require(all(identity.get(k) == v for k, v in expected.items()), 'FP32 task/text identity mismatch')
    require(fp32['fields'] == list(task.fields) and torch.equal(
        fp32['node_ids'], torch.arange(int(task.graph.num_nodes))), 'FP32 node ordering changed')
    caches = {'fp32': fp32}
    files = {'fp32': {'path': str(fp32_path), 'sha256': fp32_hash,
                      'identity_sha256': fingerprint, 'bytes': fp32_path.stat().st_size}}
    for precision in PRECISIONS:
        record = records[task.task, precision]
        path = MIX / precision / dataset / (task.task + '.pt')
        state_path = path.with_name(task.task + '_quant_state.pt')
        require(sha256(path) == record['cache_sha256'] and sha256(state_path) == record['state_sha256'],
                'Published balanced feature/state bytes changed: ' + precision)
        payload = torch.load(path, map_location='cpu', weights_only=False)
        state = torch.load(state_path, map_location='cpu', weights_only=False)
        metadata = payload['metadata']
        validator.validate_cache(payload, state, fp32, precision, task.task,
                                 metadata['identity_sha256'], record['state_sha256'])
        spec = metadata['identity']['balanced_ptq_refresh']
        require(spec['fp32_identity_sha256'] == fingerprint and spec['fp32_file_sha256'] == fp32_hash,
                'Balanced cache refers to another FP32 encoder')
        require(spec['node_precision_scope'] == 'all_original_nodes' and spec['balance_alpha'] == 0.5
                and spec['method'] == 'balanced_token_dynamic', 'Unexpected quantization method')
        require(validator.matches_calibration_source(spec['implementation_sha256']['quantization']),
                'Unexpected calibration source for published cache')
        caches[precision] = payload
        files[precision] = {'path': str(path), 'sha256': record['cache_sha256'],
                            'bytes': path.stat().st_size, 'identity_sha256': metadata['identity_sha256'],
                            'quant_state_sha256': record['state_sha256'],
                            'effective_state_sha256': metadata['effective_state_sha256'],
                            'method': metadata['variant'], 'node_precision_scope': metadata['node_precision_scope']}
        del state
    return caches, files


def load_fixed_graphs(ev, directory, config, params):
    sampling = config['sampling']
    if sampling['format'] == 'monolithic':
        path = directory / sampling['file']
        require(sha256(path) == sampling['sha256'], 'Fixed test graph bytes changed')
        payload = ev._load(path)
        require(payload['input_fingerprint'] == sampling['input_fingerprint'], 'Fixed graph identity changed')
        require(payload['seeds'] == [int(params.seed) + 10000], 'Fixed sampling seed changed')
        require(len(payload['graphs']) == 1, 'Expected one fixed test repeat')
        graphs = payload['graphs'][0]
    else:
        require(sampling['format'] == 'sharded', 'Unknown fixed graph storage format')
        graph_dir = directory / sampling['directory']
        for record in sampling['shards']:
            path = graph_dir / record['file']
            require(path.resolve().parent == graph_dir.resolve() and sha256(path) == record['sha256'],
                    'Fixed test graph shard changed')
        graphs = ev.GraphShards(graph_dir, sampling['shards'])
    require(len(graphs) == config['query_count'], 'Fixed graphs do not cover every test query')
    return graphs


def prepare(task_name, device, progress, *, task_module=None):
    import torch
    sys.path.insert(0, str(ROOT))
    if task_module is None:
        from run.mix_precision_exp.lab1.select_quant.code import tasks as task_module
    helper_dir = HERE / 'multitask'
    sys.path.insert(0, str(helper_dir))
    helpers = {name: module(name, helper_dir / (name + '.py')) for name in ('encode', 'evaluate', 'run_task')}
    ev = helpers['evaluate']
    from gp.utils.utils import set_random_seed
    from run.eval.eval_utils import parse_eval_params
    directory = SELECT / 'inputs' / task_name
    config_path = directory / 'config.json'
    config = read_json(config_path)
    require(config['task'] == task_name, 'Wrong task input configuration')
    launch, original = config['launch'], config['original']
    params = parse_eval_params(task_name, launch['checkpoint'], [
        '--checkpoint', launch['checkpoint'], '--vertices', launch['vertices'], '--device', str(device),
        '--batch_size', str(launch['eval_batch_size']), '--llm_b_size', str(launch['encode_batch_size']),
        '--num_workers', '0', '--test_rep', '1'], task_specs=task_module.TASKS)
    params.sampling_shard_size = launch.get('sampling_shard_size', 1024)
    set_random_seed(params.seed)
    progress('restoring_original_graph')
    task = helpers['run_task'].restore_task(params, ROOT, task_type=task_module.TaskData)
    refresh = read_json(MIX / 'node-llm-quant/latest.json')
    progress('validating_new_caches')
    caches, files = load_caches(task, params, original, helpers, refresh)
    current = ev._input_manifest(params, task, files, 'rank', 1, task_source=task_module.__file__)
    for key in ('architecture_sampling', 'splits', 'negative_edges', 'knowledge_graph_queries',
                'split_protocol', 'offline_text_source', 'graph_edges_sha256', 'graph_labels_sha256',
                'sampling_topology_sha256', 'degree_sha256'):
        if key in original:
            require(current[key] == original[key], 'Original graph/query settings changed: ' + key)
    for key in ('checkpoint', 'vertices'):
        require(current[key]['sha256'] == original[key]['sha256'], 'Original ' + key + ' changed')
    ev.check_fixed_dependencies(original, current, ROOT, task_module.__file__)
    node_to_bin, groups = ev.degree_bins(task.degree, 'rank')
    require(ev._tensor_sha256(node_to_bin) == config['node_to_bin_sha256'], 'Degree-group membership changed')
    statistics = config['statistics']
    require(len(statistics) == 10, 'Missing degree-group exposure statistics')
    progress('loading_fixed_test_graphs')
    graphs = load_fixed_graphs(ev, directory, config, params)
    datasets = ev.build_id_datasets(params, task, caches['fp32']['features'])
    require(len(datasets['test']) == config['query_count'], 'Test query count differs')
    metadata = {'task': task_name, 'input_config': str(config_path), 'input_config_sha256': sha256(config_path),
                'sampling_sha256': config['sampling_sha256'],
                'node_to_bin_sha256': config['node_to_bin_sha256'], 'query_count': len(datasets['test']),
                'architecture_sampling': current['architecture_sampling'], 'features': files,
                'refresh_status_path': refresh['status'], 'method': 'balanced_token_dynamic',
                'precisions': list(PRECISIONS), 'outside_precision': 'fp32', 'auxiliary_precision': 'fp32',
                'gnn_precision': 'fp32', 'transformer_instantiated': False, 'fixed_test_graphs_reused': True,
                'code_sha256': {name: sha256(HERE / name) for name in ('experiment.py', 'plot.py')},
                'shared_dependencies': current['dependency_sha256'], 'shared_evaluator_sha256': current['source_sha256']}
    return dict(task=task, params=params, ev=ev, caches=caches, groups=groups, statistics=statistics,
                graphs=graphs, collate_fn=datasets['test'].get_collate_fn(), metadata=metadata,
                original=original, historical_rgcn=config['baseline_reference']['rgcn'],
                baseline_references=config['baseline_reference'])


def load_model(context, backend, device):
    import torch
    ev, task, params = context['ev'], context['task'], context['params']
    if backend == 'rgcn':
        from run.eval.eval_utils import load_fp32_model
        model = load_fp32_model(params, device).float().eval()
        info = {'path': str(params.checkpoint), 'sha256': sha256(params.checkpoint)}
        reference = context['historical_rgcn']
    else:
        from run.rgat_train.model import build_model
        folder = TRAIN / task.task
        checkpoint = ev._load(folder / 'best_model.pt')
        training = ev._load(folder / 'data_metadata.pt')
        fp32 = context['metadata']['features']['fp32']
        require(checkpoint['backend'] == 'RGAT' and checkpoint['task'] == task.task, 'Wrong RGAT checkpoint')
        require(checkpoint['feature_sha256'] == training['feature_sha256'] == fp32['sha256']
                and training['feature_identity_sha256'] == fp32['identity_sha256'], 'RGAT FP32 frontend differs')
        for key, value in (('graph_edges_sha256', task.graph.edge_index),
                           ('sampling_topology_sha256', task.topology), ('degree_sha256', task.degree)):
            require(training[key] == ev._tensor_sha256(value), 'RGAT task graph differs: ' + key)
        require(set(training['split']) == set(task.split), 'RGAT split names differ')
        for split in task.split:
            require(torch.equal(torch.as_tensor(training['split'][split]), torch.as_tensor(task.split[split])), 'RGAT split IDs differ')
        require(set(training['negative_edges'] or {}) == set(task.negative_edges or {}), 'RGAT negative splits differ')
        for split, edges in (task.negative_edges or {}).items():
            require(torch.equal(torch.as_tensor(training['negative_edges'][split]), torch.as_tensor(edges)), 'RGAT negative edges differ')
        for name in ('seed', 'hop', 'max_nodes_per_hop', 'emb_dim', 'num_classes', 'llm_name'):
            require(checkpoint['params'][name] == getattr(params, name), 'RGAT setting differs: ' + name)
        inventory = {r['task']: r for r in read_json(TRAIN / 'weights_manifest.json')['tasks']}
        checkpoint_hash = sha256(folder / 'best_model.pt')
        require(checkpoint_hash == inventory[task.task]['best_checkpoint_sha256'], 'RGAT checkpoint bytes changed')
        model = build_model(SimpleNamespace(**checkpoint['params']), device).float().eval()
        require(model.architecture_config == checkpoint['architecture'], 'RGAT architecture differs')
        model.load_state_dict(checkpoint['model'], strict=True)
        info = {'path': str(folder / 'best_model.pt'), 'sha256': checkpoint_hash,
                'training_metadata_sha256': sha256(folder / 'data_metadata.pt')}
        reference = context['baseline_references']['rgat']
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    require(all(p.dtype == torch.float32 for p in model.parameters()), 'GNN parameters must be FP32')
    return model, info, reference


def run(args, progress):
    import torch
    device = torch.device(args.device)
    context = prepare(args.task, device, progress)
    if args.check_inputs:
        progress('inputs_verified', query_count=context['metadata']['query_count'])
        return
    from plot import plot_task
    ev = context['ev']
    fp32 = torch.cat(context['caches']['fp32']['features']).to(device)
    alternatives = {p: context['caches'][p]['features'][0].to(device) for p in PRECISIONS}
    for backend in BACKENDS:
        output = args.output / backend / args.task
        output.mkdir(parents=True, exist_ok=True)
        progress('loading_model', backend=backend)
        model, checkpoint, reference = load_model(context, backend, device)
        identity = {**context['metadata'], 'backend': backend, 'checkpoint': checkpoint}
        fingerprint = ev._json_fingerprint(identity)
        state_path = output / 'results_state.json'
        state = read_json(state_path) if state_path.exists() else {}
        if state.get('fingerprint') != fingerprint:
            state = {'fingerprint': fingerprint, 'baseline': None, 'rows': []}
            atomic_json(state_path, state)
        atomic_json(output / 'manifest.json', {'fingerprint': fingerprint, **identity})
        completed = {(int(r['bin_id']), r['condition']) for r in state['rows']}
        require(len(completed) == len(state['rows']), 'Duplicate completed conditions')

        def measure(table, condition, group):
            progress('inference', backend=backend, condition=condition, bin_id=group,
                     conditions_completed=len(state['rows']), queries_done=0,
                     queries_total=context['metadata']['query_count'])
            return ev._evaluate_graphs(model, context['graphs'], context['collate_fn'], table,
                context['params'], device, progress_callback=lambda event: progress(
                    'inference', backend=backend, condition=condition, bin_id=group,
                    **{k: v for k, v in event.items() if k != 'stage'}))

        try:
            if state['baseline'] is None:
                state['baseline'] = measure(fp32, 'fp32', 0)
                validate_baseline(state['baseline'], reference)
                atomic_json(state_path, state)
            baseline = state['baseline']
            validate_baseline(baseline, reference)
            atomic_json(output / 'baseline.json', {'backend': backend, 'fingerprint': fingerprint,
                        'baseline': baseline, 'matches_historical_prediction_counts': True})
            for group, statistics in zip(context['groups'], context['statistics']):
                ids = group['node_ids'].to(device)
                for precision in PRECISIONS:
                    if (group['bin_id'], precision) in completed:
                        continue
                    table = intervention_table(fp32, alternatives, ids, precision)
                    measured = measure(table, precision, group['bin_id'])
                    del table
                    require(measured['total'] == context['metadata']['query_count'], 'Incomplete test evaluation')
                    row = {'task': args.task, 'backend': backend, 'strategy': 'select_quant',
                           'repeat': 0, 'sampling_seed': int(context['params'].seed) + 10000,
                           'condition': precision, 'selected_precision': precision, 'outside_precision': 'fp32',
                           'binning': 'rank', **{k:v for k,v in group.items() if k != 'node_ids'}, **statistics,
                           'baseline_accuracy': baseline['accuracy'], 'condition_accuracy': measured['accuracy'],
                           'baseline_accuracy_pct': 100 * baseline['accuracy'], 'accuracy_pct': 100 * measured['accuracy'],
                           'acc_drop_pp': 100 * (baseline['accuracy'] - measured['accuracy']),
                           'delta_acc': 100 * (baseline['accuracy'] - measured['accuracy']),
                           'baseline_loss': baseline['loss'], 'condition_loss': measured['loss'],
                           'delta_loss': measured['loss'] - baseline['loss'],
                           'baseline_correct': baseline['correct'], 'condition_correct': measured['correct'],
                           'query_count': measured['total'], 'loss_count': measured['loss_count'],
                           'baseline_loss_sum': baseline['loss_sum'], 'condition_loss_sum': measured['loss_sum'],
                           'baseline_auc': baseline.get('auc'), 'condition_auc': measured.get('auc'),
                           'auc_drop_pp': None if measured.get('auc') is None else 100 * (baseline['auc'] - measured['auc']),
                           'seconds': measured['seconds'], 'sampling_sha256': context['metadata']['sampling_sha256'],
                           'checkpoint_sha256': checkpoint['sha256'], 'fingerprint': fingerprint,
                           'quantizer': 'balanced_token_dynamic', 'auxiliary_precision': 'fp32', 'gnn_precision': 'fp32'}
                    state['rows'].append(row)
                    completed.add((group['bin_id'], precision))
                    atomic_json(state_path, state)
                    atomic_csv(output / 'results.csv', state['rows'])
                    atomic_json(output / 'status.json', {'stage': 'running', 'rows': len(state['rows']),
                                'expected_rows': 30, 'updated_at': now(), 'fingerprint': fingerprint})
            require(completed == {(g, p) for g in range(1, 11) for p in PRECISIONS}, 'Incomplete condition matrix')
            plot_task(args.output, backend, args.task)
            atomic_json(output / 'status.json', {'stage': 'completed', 'rows': 30, 'expected_rows': 30,
                        'updated_at': now(), 'fingerprint': fingerprint, 'figures_completed': True})
            progress('backend_completed', backend=backend, conditions_completed=30)
        finally:
            del model
            gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    progress('completed', completed_rows=60, finished_at=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    args.output = args.output.resolve()
    require(args.output not in (SELECT, HERE, SELECT / 'inputs') and HERE not in args.output.parents and SELECT / 'inputs' not in args.output.parents,
            'Output must not overwrite code or fixed inputs')
    sys.path[:0] = [str(HERE), str(ROOT)]
    import torch
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    output = args.output / 'tasks' / args.task
    output.mkdir(parents=True, exist_ok=True)
    state = {'task': args.task, 'pid': os.getpid(), 'started_at': now()}

    def progress(stage, **fields):
        state.update(stage=stage, updated_at=now(), **fields)
        atomic_json(output / 'status.json', state)
        print(json.dumps({'time': now(), 'stage': stage, **fields}, ensure_ascii=False), flush=True)

    with (output / 'worker.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args, progress)
        except BaseException as error:
            progress('failed', error=str(error), traceback=traceback.format_exc())
            raise


if __name__ == '__main__':
    main()
