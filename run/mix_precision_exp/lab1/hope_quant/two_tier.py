"""Frozen 90/10 D_down allocation with training-calibrated A8W4 bias."""
import argparse
import gc
import hashlib
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3]))
from run.mix_precision_exp.lab1.hope_quant.run import ALPHAS, BACKENDS, LAB, TASKS, accuracy, index_rows, read_csv, write_csv


def published_encoder(task):
    """Read calibration and batching parameters from the verified A8W4 publication."""
    import torch
    from run.mix_precision_exp.lab1.topotask_quant.debug_threshold.mixed_threshold.cached_tiers import publication_records
    from run.mix_precision_exp.lab3 import data

    record = publication_records(task)['a8w4']
    path = data.MIX / 'a8w4' / data.DATASETS[task] / f'{task}.pt'
    if Path(record['path']).resolve() != path or data.file_sha256(path) != record['cache_sha256']:
        raise ValueError(f'{task}: published A8W4 file differs')
    payload = torch.load(str(path), map_location='meta', weights_only=False, mmap=True)
    identity = payload['metadata']['identity']
    if payload['task'] != task or data._json_fingerprint(identity) != payload['metadata']['identity_sha256']:
        raise ValueError(f'{task}: invalid encoder identity')
    return identity, record['cache_sha256']


def evaluate(task, directory, device):
    import numpy as np
    import torch
    from run.cora_node_train import build_model as build_rgcn
    from run.rgat_train.model import build_model as build_rgat
    from run.mix_precision_exp.lab1.task_aware_quant import evaluation as ev

    identity, published_hash = published_encoder(task)
    calibration = identity['balanced_ptq_refresh']
    ids = torch.tensor(calibration['calibration_ids'], dtype=torch.long)
    if len(ids) != calibration['calibration_count']:
        raise ValueError(f'{task}: published calibration count differs')
    rank_path = HERE / 'results' / task / 'ranking.npz'
    with np.load(rank_path, allow_pickle=False) as saved:
        risk = saved['D_down']
    n = len(risk)
    if (len(ids) != len(torch.unique(ids)) or not len(ids) or int(ids.min()) < 0 or int(ids.max()) >= n
            or risk.shape != (n,) or not np.isfinite(risk).all()):
        raise ValueError(f'Invalid calibration IDs or D_down ranking for {task}')
    low_ids = torch.from_numpy(np.argsort(risk, kind='stable')[:n//10])
    codes = torch.zeros(n, dtype=torch.int8)
    codes[low_ids] = 1
    static = dict(task=task, a8w8_nodes=n-len(low_ids), a8w4_nodes=len(low_ids), calibration_nodes=len(ids),
                  calibration_ids_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                  ranking_sha256=ev.data.file_sha256(rank_path), codes_sha256=hashlib.sha256(codes.numpy().tobytes()).hexdigest())
    tiers = None
    rows = []
    for backend, reader, builder in [('rgcn', ev.data, build_rgcn), ('rgat', ev.rgat_data, build_rgat)]:
        print(f'Loading {task} {backend}', flush=True)
        bundle = reader.load_task(task)
        if tiers is None:
            tiers, hashes = ev.load_tiers(bundle)
            if hashes['a8w4'] != published_hash:
                raise ValueError('Calibration and evaluation use different A8W4 publications')
            if len(tiers[0]) != n:
                raise ValueError('Native ID count differs across ranking and embeddings')
            tiers = tiers[:2]
            bias = (bundle['features'][ids] - tiers[1][ids]).mean(0)
            if not torch.isfinite(bias).all():
                raise ValueError('Invalid calibration residual')
            # These are private in-memory cache tensors. Only selected rows are read at replay.
            tiers[1][low_ids] = tiers[1][low_ids] + bias
            static.update(a8w8_sha256=hashes['a8w8'], a8w4_source_sha256=hashes['a8w4'],
                          bias_sha256=hashlib.sha256(bias.numpy().tobytes()).hexdigest())
        ref = ev.task_row('a8w8', backend, task)
        provenance = bundle['provenance']
        if (static['a8w8_sha256'] != ref['cache_sha256'] or bundle['config']['sampling_sha256'] != ref['sampling_sha256']
                or provenance['checkpoint']['sha256'] != ref['checkpoint_sha256']
                or bundle['reference']['correct'] != int(ref['baseline_correct'])):
            raise ValueError(f'{task} {backend}: published reference uses other inputs')
        model = builder(bundle['params'], device)
        model.load_state_dict(bundle.pop('state'), strict=True)
        model.float().eval().requires_grad_(False)
        if backend == 'rgat' and model.architecture_config != provenance['architecture']:
            raise ValueError('RGAT architecture mismatch')
        score, = ev.measure(bundle, model, tiers, [codes], device)
        score.pop('alpha_percent')
        if score['query_count'] != int(ref['query_count']):
            raise ValueError('Fixed test count differs from reference')
        rows.append(dict(**static, backend=backend, **score, fp32_accuracy_pct=ref['fp32_accuracy_pct'],
                         all_a8w8_accuracy_pct=ref['a8w8_accuracy_pct'], sampling_sha256=ref['sampling_sha256'],
                         checkpoint_sha256=ref['checkpoint_sha256']))
        print(f"{task} {backend}: {score['correct']}/{score['query_count']} = {score['accuracy_pct']:.4f}%", flush=True)
        del bundle, model
        gc.collect()
    dest = directory / task
    dest.mkdir(exist_ok=True, parents=True)
    write_csv(dest / 'test.csv', rows)


def summarize(directory, tasks):
    refs = index_rows(read_csv(LAB / 'topotask_quant/debug_threshold/mixed_threshold/results/summary.csv'))
    report = []
    for task in tasks:
        measured = read_csv(directory / task / 'test.csv')
        if sorted(r['backend'] for r in measured) != sorted(BACKENDS):
            raise ValueError(f'{task}: expected both backends once')
        for row in measured:
            backend = row['backend']
            score = accuracy(row)
            comparators = [refs[task,backend,a] for a in ALPHAS]
            for other in comparators:
                if row['task'] != task or any(row[k] != other[k] for k in ('checkpoint_sha256','sampling_sha256','query_count')):
                    raise ValueError(f'{task} {backend}: reference query/checkpoint mismatch')
                if any(not math.isclose(float(row[k]),float(other[k]),abs_tol=1e-9)
                       for k in ('fp32_accuracy_pct','all_a8w8_accuracy_pct')):
                    raise ValueError(f'{task} {backend}: FP32 or A8W8 baseline differs')
            best = max(accuracy(r) for r in comparators)
            best_alphas = [r['alpha_percent'] for r in comparators if float(r['accuracy_pct']) == best]
            all8, fp32 = float(row['all_a8w8_accuracy_pct']), float(row['fp32_accuracy_pct'])
            report.append(dict(task=task,backend=backend,query_count=row['query_count'],two_tier_pct=score,
                               topotask_best_pct=best,topotask_best_alphas_pct=','.join(best_alphas),
                               two_tier_minus_topotask_pp=score-best,all_a8w8_pct=all8,two_tier_minus_all_a8w8_pp=score-all8,
                               fp32_pct=fp32,two_tier_minus_fp32_pp=score-fp32))
    suffix = '' if set(tasks) == set(TASKS) else '_' + '_'.join(tasks)
    write_csv(directory / f'summary{suffix}.csv',report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--tasks',nargs='+',choices=TASKS,default=TASKS)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--stage',choices=['test','summary'],default='test')
    parser.add_argument('--results',type=Path,default=HERE/'results/two_tier')
    args=parser.parse_args()
    if args.stage=='summary':
        summarize(args.results,args.tasks)
        return
    import torch
    device=torch.device(args.device)
    if device.type=='cuda':
        torch.cuda.set_device(device)
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for task in args.tasks:
        evaluate(task,args.results,device)


if __name__=='__main__':
    main()
