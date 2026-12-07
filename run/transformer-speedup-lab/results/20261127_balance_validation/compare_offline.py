"""Recompute the paired six-task summaries using saved profiler reports."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REF = HERE.parent / '20261119_parallel8'
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'WN18RR')
STAGES = ('encode_total', 'tokenize', 'qkv', 'attention', 'ffn', 'token_h2d', 'embedding_d2h', 'other')


def main():
    rows = []
    for task in TASKS:
        previous, current = [
            json.loads((directory / (task + '.json')).read_text())
            for directory in (REF, HERE / 'offline')
        ]
        for key in ('text_files', 'model_commit', 'actual_tokens', 'shape_histogram',
                    'device_name', 'model_dtype', 'text_batch_size', 'max_length',
                    'rayon_num_threads', 'torch_num_threads', 'float32_matmul_precision',
                    'attention_implementation', 'baseline_repeats', 'repeats'):
            if previous[key] != current[key]:
                raise ValueError(f'{task}: different {key}')
        for stage in STAGES:
            field = stage + '_seconds'
            old = previous['summary'][field]
            new = current['summary'][field]
            old_total = previous['summary']['encode_total_seconds']
            new_total = current['summary']['encode_total_seconds']
            rows.append(dict(task=task, stage=stage, old_seconds=old, new_seconds=new,
                             change_percent=(new / old - 1) * 100,
                             old_share_percent=100 * old / old_total,
                             new_share_percent=100 * new / new_total,
                             old_iqr_seconds=previous['timing_stats'][field]['iqr'],
                             new_iqr_seconds=current['timing_stats'][field]['iqr']))
    with (HERE / 'offline' / 'vs_1119.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__ == '__main__':
    main()
