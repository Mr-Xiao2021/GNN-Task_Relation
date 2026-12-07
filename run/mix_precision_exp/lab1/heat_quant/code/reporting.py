"""Atomic CSV reporting for both HEAT backends, including reused FP32 rows."""
import csv
from datetime import datetime
import fcntl
import json
from pathlib import Path
from zoneinfo import ZoneInfo

from conditions import CONDITIONS, PAIRS

TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'wn18rr', 'arxiv')
BACKENDS = ('rgcn', 'rgat')
HEAT = Path(__file__).resolve().parents[1]
BASELINES = HEAT / 'provenance/fp32_baselines.json'


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def atomic_csv(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_suffix(path.suffix + '.tmp')
    with temporary.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def result_row(backend, task, repeat, condition, measured, baseline, entry, alpha_pct=10, **extra):
    if alpha_pct not in range(10, 101, 10):
        raise ValueError('alpha_pct must be a multiple of 10 from 10 to 100')
    reused = condition == 'fp32'
    high, low = ('fp32', 'fp32') if reused else PAIRS[condition]
    base_auc, auc = baseline.get('auc'), measured.get('auc')
    return dict(
        task=task, backend=backend, strategy='heat_quant', condition=condition,
        condition_order=CONDITIONS.index(condition), repeat=repeat,
        alpha_pct=alpha_pct, high_bin_count=alpha_pct // 10,
        high_precision=high, low_precision=low, high_bin_id=1, binning='rank',
        auxiliary_precision='fp32', gnn_precision='fp32', tf32_enabled=False,
        accuracy=measured['accuracy'], accuracy_pct=100 * measured['accuracy'],
        condition_accuracy=measured['accuracy'], baseline_accuracy=baseline['accuracy'],
        baseline_accuracy_pct=100 * baseline['accuracy'], fp32_accuracy_pct=100 * baseline['accuracy'],
        delta_acc=100 * (baseline['accuracy'] - measured['accuracy']),
        acc_drop_pp=100 * (baseline['accuracy'] - measured['accuracy']),
        loss=measured['loss'], condition_loss=measured['loss'], baseline_loss=baseline['loss'],
        delta_loss=measured['loss'] - baseline['loss'],
        condition_correct=measured['correct'], baseline_correct=baseline['correct'],
        query_count=measured['total'], loss_count=measured['loss_count'],
        condition_loss_sum=measured['loss_sum'], baseline_loss_sum=baseline['loss_sum'],
        auc=auc, condition_auc=auc, baseline_auc=base_auc,
        delta_auc=None if base_auc is None or auc is None else base_auc - auc,
        reused_baseline=reused, fp32_baseline_reused=True,
        metric_source='historical_fp32' if reused else 'fresh_inference',
        seconds=0 if reused else measured.get('seconds'),
        historical_fp32_seconds=baseline.get('seconds'),
        checkpoint_path=entry['checkpoint']['path'], checkpoint_sha256=entry['checkpoint']['sha256'],
        baseline_provenance_file=str(BASELINES), **extra)


def update_summary(output, alpha_pct=10):
    output = Path(output)
    if alpha_pct not in range(10, 101, 10):
        raise ValueError('alpha_pct must be a multiple of 10 from 10 to 100')
    filename = f'alpha{alpha_pct}_results.csv'
    with (output / '.summary.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        all_rows = []
        for backend in BACKENDS:
            rows = []
            for task in TASKS:
                path = output / backend / task / filename
                if path.is_file():
                    with path.open(newline='') as stream:
                        rows.extend(csv.DictReader(stream))
            if rows:
                atomic_csv(output / backend / filename, rows)
                all_rows.extend(rows)
        if all_rows:
            atomic_csv(output / filename, all_rows)
