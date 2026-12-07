"""Fixed TopoTask ranking with improved A8W8/A8W4/A4W4 encoding views."""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import traceback

HERE = Path(__file__).resolve().parent
PTQ = HERE.parent
ROOT = PTQ.parents[4]
sys.path[:0] = [str(HERE), str(PTQ), str(ROOT)]

from artifacts import atomic_csv, atomic_json, digest, now
from routing import ALPHA_PERCENTAGES, POLICY_PATH, TOPO, make_routes, make_collate
from cached_tiers import load_tiers

TASKS = ('cora_node', 'cora_link', 'wn18rr', 'pubmed_link', 'pubmed_node', 'arxiv')
HIGH_CONDITION = 'all_a8w8'


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def run(task_name, progress, output=None, device="cuda:0"):
    import torch
    from cached_context import load_inputs, load_rgcn

    device = torch.device(device)
    output = Path(output) if output is not None else HERE/'results'/task_name
    context = load_inputs(
        task_name, device=device, threads=2,
        progress_callback=lambda event: progress(event['stage']))
    if len(context['graph_repeats']) != 1:
        raise ValueError('Expected the original single fixed test repeat')
    actual = context['actual_inputs']
    tiers, files = load_tiers(task_name, context['caches']['fp32'], actual['features']['sha256'])
    routes, routing_info = make_routes(context, progress)
    atomic_json(output/'routing.json', routing_info)
    fields = context['caches']['fp32']['features']
    node_count = int(context['task'].graph.num_nodes)
    table_size = sum(len(f) for f in fields)
    table = torch.cat([tiers['medium'], *fields[1:], tiers['high'], tiers['low']]).to(device)
    full_tables = {'fp32': torch.cat(fields), 'all_a8w8': torch.cat([tiers['high'], *fields[1:]])}
    del tiers
    if not torch.equal(table[node_count:table_size], torch.cat(fields[1:]).to(device)):
        raise AssertionError('Auxiliary/edge features changed')
    graphs = context['graph_repeats'][0]
    params = context['params']
    sources = [Path(__file__), HERE/'routing.py', HERE/'cached_tiers.py', HERE/'cached_context.py',
               POLICY_PATH, TOPO/'topology.py', TOPO/'fusion.py']
    sampling = context['source']['source_metadata']['sampling_sha256']
    checkpoints = {b: actual[key] for b, key in (('rgcn','fixed_input_rgcn_checkpoint'), ('rgat','checkpoint'))}
    identity = dict(schema=2, task=task_name, features=files, fp32_sha256=actual['features']['sha256'],
                    checkpoints=checkpoints, sampling_sha256=sampling, routing=routing_info,
                    alphas=list(ALPHA_PERCENTAGES), auxiliary_precision='fp32', gnn_precision='fp32',
                    code_sha256={str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    fingerprint = digest(identity)
    # Only resume rows evaluated with these exact public caches, graphs, models and code.
    def matching_rows(path):
        return [r for r in read_rows(path) if r.get('fingerprint') == fingerprint] if path.is_file() else []
    results_path = output/'results.csv'
    baseline_path = output/'baselines.csv'
    rows, baseline_rows = matching_rows(results_path), matching_rows(baseline_path)
    atomic_json(output/'manifest.json', dict(fingerprint=fingerprint, **identity))
    (output/'publication_receipt.json').unlink(missing_ok=True)
    atomic_csv(results_path, rows)
    atomic_csv(baseline_path, baseline_rows)
    for backend in ('rgcn', 'rgat'):
        progress('loading_model', backend=backend)
        model = load_rgcn(params, device) if backend == 'rgcn' else context['model']
        model.float().eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        baselines = {r['condition']: r for r in baseline_rows if r['backend'] == backend}
        for condition, values in full_tables.items():
            if condition not in baselines:
                progress('baseline_inference', backend=backend, condition=condition)
                result = context['ev']._evaluate_graphs(model, graphs, context['collate_fn'],
                                                        values.to(device), params, device)
                row = dict(task=task_name, backend=backend, condition=condition,
                           accuracy_pct=100*result['accuracy'], correct=result['correct'],
                           query_count=result['total'], loss=result['loss'], auc=result.get('auc'),
                           sampling_sha256=sampling, checkpoint_sha256=checkpoints[backend]['sha256'],
                           feature_sha256=files['high']['sha256'] if condition=='all_a8w8' else identity['fp32_sha256'],
                           mixed_fingerprint=fingerprint, fingerprint=fingerprint)
                baselines[condition] = row
                baseline_rows.append(row)
                atomic_csv(baseline_path, baseline_rows)
        fp32, all8 = baselines['fp32'], baselines['all_a8w8']
        for index, alpha in enumerate(ALPHA_PERCENTAGES):
            if any(row['backend'] == backend and int(row['alpha_percent']) == alpha for row in rows):
                continue
            progress('inference', backend=backend, alpha_percent=alpha,
                     queries_done=0, queries_total=len(graphs))
            collate = make_collate(context, routes, index, table_size, node_count, device, table)
            def report(event):
                progress('inference', backend=backend, alpha_percent=alpha,
                         queries_done=event['queries_done'], queries_total=event['queries_total'])
            result = context['ev']._evaluate_graphs(
                model, graphs, collate, table, params, device, progress_callback=report)
            stats = routing_info['counts'][alpha]
            total = stats['total_node_occurrences']
            row = dict(
                task=task_name, backend=backend, alpha_percent=alpha,
                accuracy_pct=100*result['accuracy'], correct=result['correct'],
                query_count=result['total'], loss=result['loss'], auc=result.get('auc'),
                fp32_accuracy_pct=fp32['accuracy_pct'], all_a8w8_accuracy_pct=all8['accuracy_pct'],
                acc_drop_vs_fp32_pp=float(fp32['accuracy_pct'])-100*result['accuracy'],
                acc_drop_vs_all_a8w8_pp=float(all8['accuracy_pct'])-100*result['accuracy'],
                sampling_sha256=fp32['sampling_sha256'], checkpoint_sha256=fp32['checkpoint_sha256'],
                fingerprint=fingerprint, seconds=result['seconds'],
                high_precision='a8w8', medium_precision='a8w4', low_precision='a4w4',
                quantizer='balanced_token_dynamic', high_baseline_condition=HIGH_CONDITION,
                gnn_precision='fp32', auxiliary_precision='fp32', **stats)
            # alpha_percent is already carried by the policy totals only when
            # explicitly requested; make_routes excludes it from aggregated stats.
            for tier in ('high', 'medium', 'low'):
                row[tier+'_occurrence_pct'] = 100*stats[tier+'_node_occurrences']/total
            if result.get('auc') is not None:
                row.update(fp32_auc=fp32['auc'], all_a8w8_auc=all8['auc'],
                           auc_drop_vs_fp32_pp=100*(float(fp32['auc'])-result['auc']),
                           auc_drop_vs_all_a8w8_pp=100*(float(all8['auc'])-result['auc']))
            rows.append(row)
            atomic_csv(results_path, sorted(rows, key=lambda r: (r['backend'], int(r['alpha_percent']))))
            progress('condition_complete', backend=backend, alpha_percent=alpha,
                     accuracy_pct=row['accuracy_pct'], completed_conditions=len(rows))
        del model
        torch.cuda.empty_cache()
    progress('completed', mixed_rows=len(rows), baseline_rows=len(baseline_rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=TASKS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    if args.describe:
        print(f'{args.task}: RGCN/RGAT, alpha10/20/30/40/50; balanced A8W8/A8W4/A4W4')
        return 0
    os.chdir(ROOT)
    output = args.output or HERE/'results'/args.task
    output.mkdir(parents=True, exist_ok=True)
    def interrupted(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    with (output/'.worker.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        def progress(stage, **fields):
            record = dict(task=args.task, stage=stage, pid=os.getpid(), updated_at=now(),
                          **{k:v for k,v in fields.items() if k != 'task'})
            atomic_json(output/'status.json', record)
            print(json.dumps(record, ensure_ascii=False, default=str), flush=True)
        try:
            progress('starting')
            run(args.task, progress, output, args.device)
        except KeyboardInterrupt:
            progress('stopped_by_user')
            return 130
        except BaseException:
            progress('failed', error=traceback.format_exc())
            raise
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
