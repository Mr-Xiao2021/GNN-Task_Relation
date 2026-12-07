"""Run the frozen GNNs on the published node tables in an independent result directory."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import shlex
import signal
import subprocess
import sys
import traceback
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
MIXED = HERE/'mixed_threshold'
PYTHON = '/data1/xxr_data/new_conda/ofa/bin/python'
TASKS = ('cora_node','cora_link','wn18rr','pubmed_link','pubmed_node','arxiv')
ALPHAS = (10,20,30,40,50)
BACKENDS = ('rgcn','rgat')


def default_output(task):
    timestamp = datetime.now(ZoneInfo('Asia/Shanghai')).strftime('%Y%m%d-%H%M%S-%f')
    return HERE/'reproductions'/timestamp/task


def checked_output(path):
    path = Path(path).resolve()
    if (HERE/'reproductions').resolve() not in path.parents:
        raise ValueError('Output must be a new directory below debug_threshold/reproductions')
    if path.exists():
        raise FileExistsError(f'Reproduction output already exists: {path}')
    return path


def plan(task, output, device):
    return dict(task=task, output=str(output), device=device,
                conditions=['fp32','all_a8w8',*[f'alpha{a}' for a in ALPHAS]],
                backends=list(BACKENDS), expected_rows=14, full_test=True,
                transformer_loaded=False, embeddings_reused=True,
                publication=str(HERE.parents[2]/'node-llm-quant/latest.json'))


def comparison(result, reference):
    """Exact accuracy counts; AUC gets a small floating-point tolerance."""
    total, correct = int(result['total']), int(result['correct'])
    expected_total, expected_correct = int(reference['query_count']), int(reference['correct'])
    if total < 1 or not 0 <= correct <= total:
        raise ValueError('Invalid measured prediction counts')
    if expected_total < 1 or not 0 <= expected_correct <= expected_total:
        raise ValueError('Invalid reference prediction counts')
    measured_accuracy = 100*correct/total
    if abs(float(result['accuracy'])*100-measured_accuracy) > 1e-9:
        raise ValueError('Measured accuracy does not agree with prediction counts')
    expected_auc = reference.get('auc')
    expected_auc = None if expected_auc in (None, '') else float(expected_auc)
    actual_auc = result.get('auc')
    auc_matches = expected_auc is None or (
        actual_auc is not None and math.isclose(float(actual_auc), expected_auc, rel_tol=0, abs_tol=1e-6))
    return dict(accuracy_pct=measured_accuracy, correct=correct, query_count=total,
                expected_accuracy_pct=float(reference['accuracy_pct']),
                expected_correct=expected_correct, expected_query_count=expected_total,
                accuracy_delta_pp=measured_accuracy-float(reference['accuracy_pct']),
                auc=actual_auc, expected_auc=expected_auc,
                auc_delta=None if expected_auc is None or actual_auc is None else float(actual_auc)-expected_auc,
                correct_count_matches=(correct == expected_correct and total == expected_total),
                auc_matches=auc_matches,
                matches_reference=(correct == expected_correct and total == expected_total and auc_matches))


def read_rows(path):
    with Path(path).open(newline='') as stream:
        return list(csv.DictReader(stream))


def run(args, progress, atomic_csv):
    sys.path.insert(0, str(MIXED))
    from worker import run as evaluate_task

    measured = args.output/'evaluation'
    evaluate_task(args.task, progress, measured, args.device)
    fingerprint = json.loads((measured/'manifest.json').read_text())['fingerprint']
    def conditions(directory):
        rows = {}
        for name in ('baselines.csv', 'results.csv'):
            path = directory/name
            for row in read_rows(path) if path.is_file() else ():
                if row.get('fingerprint') != fingerprint:
                    continue
                condition = row.get('condition') or ('alpha'+row['alpha_percent'])
                rows[row['backend'], condition] = row
        return rows

    reference = conditions(MIXED/'results'/args.task)
    results = []
    for (backend, condition), row in conditions(measured).items():
        item = dict(task=args.task, backend=backend, condition=condition,
                    accuracy_pct=row['accuracy_pct'], correct=row['correct'],
                    query_count=row['query_count'], auc=row.get('auc'), loss=row['loss'],
                    fingerprint=fingerprint)
        if (backend, condition) in reference:
            auc = row.get('auc')
            value = dict(total=int(row['query_count']), correct=int(row['correct']),
                         accuracy=float(row['accuracy_pct'])/100, auc=float(auc) if auc else None)
            item.update(comparison(value, reference[backend, condition]))
        results.append(item)
    if len(results) != 14:
        raise ValueError('Expected fourteen GNN evaluations')
    atomic_csv(args.output/'results.csv', results)
    passed = all(r.get('matches_reference', True) for r in results)
    progress('completed' if passed else 'mismatch', rows=len(results),
             compared_rows=sum('matches_reference' in r for r in results),
             transformer_loaded=False)
    return 0 if passed else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=TASKS)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--dry-run', action='store_true')
    parser.add_argument('--launch', action='store_true')
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    if args.gpu < 0:
        parser.error('GPU index must be nonnegative')
    args.output = checked_output(args.output or default_output(args.task))
    if args.dry_run:
        print(json.dumps(plan(args.task,args.output,args.device),ensure_ascii=False,indent=2))
        return 0
    if args.launch:
        if args.device not in ('cpu','cuda','cuda:0'):
            parser.error('--launch maps --gpu to cuda:0; use --device cpu or cuda:0')
        session = 'cached-ptq-replay-'+args.task
        if subprocess.run(['tmux','has-session','-t',session],capture_output=True).returncode == 0:
            raise RuntimeError(f'{session} already exists')
        logs = HERE/'reproductions/logs'; logs.mkdir(parents=True,exist_ok=True)
        log = logs/(default_output(args.task).parent.name+'-'+args.task+'.log')
        environment = {'CUDA_VISIBLE_DEVICES':str(args.gpu),'OMP_NUM_THREADS':'2','MKL_NUM_THREADS':'2',
                       'OPENBLAS_NUM_THREADS':'2','HF_HUB_OFFLINE':'1','TRANSFORMERS_OFFLINE':'1',
                       'WANDB_MODE':'disabled','TOKENIZERS_PARALLELISM':'false','PYTHONDONTWRITEBYTECODE':'1',
                       'CUBLAS_WORKSPACE_CONFIG':':4096:8','TRITON_CACHE_DIR':str(HERE/'reproductions/runtime_cache/triton')}
        command = ['env',*[f'{k}={v}' for k,v in environment.items()],PYTHON,'-B','-u',str(Path(__file__).resolve()),
                   '--task',args.task,'--device',args.device,'--output',str(args.output)]
        shell = shlex.join(command)+' > '+shlex.quote(str(log))+' 2>&1'
        subprocess.run(['tmux','new-session','-d','-s',session,'-c',str(ROOT),shell],check=True)
        print(f'Started {session}; output: {args.output}; log: {log}')
        return 0
    args.output.mkdir(parents=True,exist_ok=False)
    for key, value in {'TRITON_CACHE_DIR':'triton', 'XDG_CACHE_HOME':'xdg',
                       'MPLCONFIGDIR':'matplotlib'}.items():
        os.environ.setdefault(key,str(args.output/'runtime_cache'/value))
    os.chdir(ROOT)
    sys.path[:0] = [str(HERE),str(ROOT)]
    from artifacts import atomic_csv, atomic_json, now
    def progress(stage,**fields):
        record = dict(task=args.task,stage=stage,pid=os.getpid(),updated_at=now(),
                      **{k:v for k,v in fields.items() if k != 'task'})
        atomic_json(args.output/'status.json',record)
        print(json.dumps(record,ensure_ascii=False,default=str),flush=True)
    def interrupted(signum,frame):
        raise KeyboardInterrupt(f'Received signal {signum}')
    signal.signal(signal.SIGTERM,interrupted)
    try:
        progress('starting')
        return run(args,progress,atomic_csv)
    except KeyboardInterrupt:
        progress('stopped_by_user')
        return 130
    except BaseException:
        progress('failed',error=traceback.format_exc())
        raise


if __name__ == '__main__':
    raise SystemExit(main())
