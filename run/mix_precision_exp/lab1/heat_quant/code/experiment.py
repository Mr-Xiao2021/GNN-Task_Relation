"""Replay three current-cache HEAT pairs through frozen RGCN and RGAT models."""
import argparse
import fcntl
import gc
import json
import os
from pathlib import Path
import traceback

from conditions import ALPHAS, CONDITIONS, PAIRS, feature_table, high_precision_mask
from reporting import HEAT, atomic_csv, atomic_json, now, result_row, update_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv'))
    parser.add_argument('--alpha', type=int, choices=ALPHAS, default=10,
                        help='High precision node percentage, using the first alpha/10 degree groups')
    parser.add_argument('--backends', nargs='+', choices=('rgcn', 'rgat'), default=['rgcn', 'rgat'])
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--gpu-memory-gb', type=float, default=12)
    parser.add_argument('--project-root', type=Path, default=HEAT.parents[3])
    parser.add_argument('--output', type=Path, default=HEAT / 'results')
    parser.add_argument('--check-inputs', action='store_true')
    args = parser.parse_args()
    if args.threads < 1 or args.gpu_memory_gb <= 0:
        parser.error('Thread count and memory limit must be positive')
    for key, value in {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                       'WANDB_MODE': 'disabled', 'TOKENIZERS_PARALLELISM': 'false',
                       'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                       'TRITON_CACHE_DIR': '/tmp/heat-pairs-triton'}.items():
        os.environ.setdefault(key, value)
    root = args.project_root.resolve()
    os.chdir(root)
    output = args.output.resolve()
    log_state = dict(task=args.task, state='running', started_at=now(), pid=os.getpid(),
                     device=args.device, visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                     conditions=list(PAIRS), alpha_pct=args.alpha, fp32_baseline_reused=True)
    status_path = output / 'tasks' / f'alpha{args.alpha}' / args.task / 'status.json'

    def progress(event):
        if isinstance(event, str):
            event = {'stage': event}
        log_state.update(event, updated_at=now())
        atomic_json(status_path, log_state)
        print(json.dumps({'time': now(), 'task': args.task, 'alpha_pct': args.alpha, **event}, ensure_ascii=False), flush=True)

    output.mkdir(parents=True, exist_ok=True)
    with (output / f'.alpha{args.alpha}.{args.task}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            import torch
            from baseline_adapter import load_backend, load_preserved_baselines
            from current_inputs import load_inputs
            device = torch.device(args.device)
            if device.type == 'cuda':
                if not torch.cuda.is_available():
                    raise RuntimeError('CUDA is unavailable')
                total_memory = torch.cuda.get_device_properties(device).total_memory
                torch.cuda.set_per_process_memory_fraction(min(1, args.gpu_memory_gb * 1024**3 / total_memory), device)
            context = load_inputs(args.task, root, device, args.threads, progress_callback=progress)
            source, ev = context['source'], context['ev']
            preserved = load_preserved_baselines(root)
            fp32 = torch.cat(source['caches']['fp32']['features'])
            ordinary = {precision: source['caches'][precision]['features'][0]
                        for precision in ('a8w8', 'a8w4', 'a4w4')}
            bins = source['node_to_bin']
            high_mask = high_precision_mask(bins, args.alpha)
            high_bin_count = args.alpha // 10
            for backend in args.backends:
                progress({'stage': 'loading_model', 'backend': backend})
                loaded = load_backend(backend, context['task'], context['params'], ev, source, root, device)
                model, collate = loaded['model'], loaded['collate_fn']
                entry = preserved['backends'][backend][args.task]
                if args.check_inputs:
                    progress({'stage': 'model_inputs_validated', 'backend': backend})
                    del model, loaded
                    gc.collect()
                    continue
                folder = output / backend / args.task / f'alpha{args.alpha}'
                csv_path = folder.parent / f'alpha{args.alpha}_results.csv'
                inputs = dict(task=args.task, backend=backend, conditions=list(PAIRS),
                              alpha_pct=args.alpha, high_bin_ids=list(range(1, high_bin_count + 1)),
                              high_node_mask_sha256=ev._tensor_sha256(high_mask),
                              high_node_count=int(high_mask.sum()),
                              features=source['files'], checkpoint=entry['checkpoint'],
                              source=source['source_metadata'], node_to_bin_sha256=ev._tensor_sha256(bins),
                              auxiliary_precision='fp32', gnn_precision='fp32', tf32=False,
                              code_sha256={name: ev._file_sha256(Path(__file__).with_name(name))
                                           for name in ('experiment.py', 'conditions.py', 'current_inputs.py', 'baseline_adapter.py')})
                fingerprint = ev._json_fingerprint(inputs)
                state_path = folder / 'results_state.json'
                manifest_path = folder / 'manifest.json'
                state = json.loads(state_path.read_text()) if state_path.is_file() else {}
                # Completed measurements retain the fingerprint of the code that produced them.
                # Reuse them across a metadata migration only for the verified input and output bytes.
                if manifest_path.is_file():
                    measured = json.loads(manifest_path.read_text())
                    verified = measured.get('verified_resume', {})
                    if (verified.get('input_fingerprint') == fingerprint
                            and state.get('run_fingerprint') == measured['run_fingerprint']
                            and ev._json_fingerprint(measured['inputs']) == measured['run_fingerprint']
                            and ev._file_sha256(state_path) == verified['state_sha256']
                            and csv_path.is_file() and ev._file_sha256(csv_path) == verified['csv_sha256']):
                        update_summary(output, alpha_pct=args.alpha)
                        progress({'stage': 'completed_results_verified', 'backend': backend})
                        del model, loaded
                        gc.collect()
                        continue
                if state.get('run_fingerprint') != fingerprint:
                    state = dict(run_fingerprint=fingerprint, metrics={})
                    atomic_json(state_path, state)
                atomic_json(manifest_path, dict(run_fingerprint=fingerprint, inputs=inputs,
                            fp32_baseline_reused=True, fp32_evaluated=False,
                            graph_reuse='Original fixed graphs/order/batch size; no resampling'))

                def write_results():
                    rows = []
                    for repeat in range(len(source['graph_repeats'])):
                        baseline = entry['repeats'][str(repeat)]
                        stats = source['statistics'][repeat]
                        total_nodes = sum(s['sampled_node_occurrences'] for s in stats)
                        high_nodes = sum(s['sampled_node_occurrences'] for s in stats[:high_bin_count])
                        for condition in CONDITIONS:
                            measured = (baseline if condition == 'fp32'
                                        else state['metrics'].get(f'{repeat}:{condition}'))
                            if measured is None:
                                continue
                            rows.append(result_row(
                                backend, args.task, repeat, condition, measured, baseline, entry,
                                alpha_pct=args.alpha,
                                run_fingerprint=fingerprint, sampling_seed=int(context['params'].seed) + 10000 + repeat,
                                sampling_sha256=source['source_metadata']['sampling_sha256'],
                                node_count=len(bins), global_top10_node_count=int((bins == 0).sum()),
                                global_high_node_count=int(high_mask.sum()),
                                sampled_node_occurrences=total_nodes,
                                high_node_occurrences=total_nodes if condition == 'fp32' else high_nodes,
                                low_node_occurrences=0 if condition == 'fp32' else total_nodes - high_nodes,
                                high_precision_selection=f'global degree rank first {high_bin_count} of 10 equal node-count bins'))
                    atomic_json(state_path, state)
                    atomic_csv(csv_path, rows)
                    update_summary(output, alpha_pct=args.alpha)
                    return len(rows)

                count = write_results()
                for repeat, graphs in enumerate(source['graph_repeats']):
                    for condition in PAIRS:
                        identity = f'{repeat}:{condition}'
                        if identity in state['metrics']:
                            continue
                        progress({'stage': 'inference', 'backend': backend, 'condition': condition,
                                  'repeat': repeat, 'processed_queries': 0, 'total_queries': len(graphs)})
                        table = feature_table(fp32, ordinary, bins, condition, alpha=args.alpha).to(device)
                        measured = ev._evaluate_graphs(
                            model, graphs, collate, table, context['params'], device,
                            progress_callback=lambda event: progress(dict(
                                stage='inference', backend=backend, condition=condition, repeat=repeat,
                                processed_queries=event['queries_done'], total_queries=event['queries_total'],
                                batch=event['batch'], batches=event['batches'])))
                        if measured['total'] != entry['repeats'][str(repeat)]['total']:
                            raise ValueError('Inference did not cover the complete fixed test set')
                        state['metrics'][identity] = measured
                        del table
                        count = write_results()
                        progress({'stage': 'condition_complete', 'backend': backend,
                                  'condition': condition, 'rows_completed': count,
                                  'accuracy_pct': 100 * measured['accuracy']})
                atomic_json(folder / 'status.json', dict(state='completed', finished_at=now(),
                            rows_completed=count, expected_rows=4 * len(source['graph_repeats']),
                            alpha_pct=args.alpha,
                            run_fingerprint=fingerprint, fp32_baseline_reused=True))
                del model, loaded
                gc.collect()
                if device.type == 'cuda':
                    torch.cuda.empty_cache()
            progress({'state': 'completed', 'stage': 'inputs_checked' if args.check_inputs else 'complete',
                      'finished_at': now()})
        except Exception as error:
            progress({'state': 'failed', 'stage': 'failed', 'error': str(error), 'traceback': traceback.format_exc()})
            raise


if __name__ == '__main__':
    main()
