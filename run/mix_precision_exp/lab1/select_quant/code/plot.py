"""Plot measured balanced-cache select_quant CSVs; never synthesize metrics."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
TASKS = ('cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'wn18rr')
TITLES = {'cora_node': 'Cora 节点分类', 'cora_link': 'Cora 链接预测',
          'pubmed_node': 'PubMed 节点分类', 'pubmed_link': 'PubMed 链接预测',
          'arxiv': 'Arxiv 节点分类', 'wn18rr': 'WN18RR 关系分类'}
PRECISIONS = ('a8w8', 'a8w4', 'a4w4')
COLORS = {'a8w8': '#2878B5', 'a8w4': '#3E9B78', 'a4w4': '#E07A2D'}


def read_results(path, backend, task):
    with Path(path).open() as stream:
        rows = list(csv.DictReader(stream))
    expected = {(g, p) for g in range(1, 11) for p in PRECISIONS}
    lookup = {(int(r['bin_id']), r['condition']): r for r in rows}
    if len(rows) != 30 or set(lookup) != expected:
        raise ValueError('Incomplete or duplicate group/precision matrix: ' + str(path))
    first = rows[0]
    for row in rows:
        if (row['task'] != task or row['backend'] != backend or row['strategy'] != 'select_quant'
                or row['outside_precision'] != 'fp32' or row['selected_precision'] != row['condition']
                or row['quantizer'] != 'balanced_token_dynamic'):
            raise ValueError('Wrong plot task/backend/intervention context')
        total = int(row['query_count'])
        if total <= 0 or not 0 <= int(row['condition_correct']) <= total:
            raise ValueError('Invalid prediction counts')
        measured = int(row['condition_correct']) / total
        baseline = int(row['baseline_correct']) / total
        for actual, wanted in ((float(row['condition_accuracy']), measured),
                               (float(row['baseline_accuracy']), baseline),
                               (float(row['accuracy_pct']), 100 * measured),
                               (float(row['acc_drop_pp']), 100 * (baseline - measured)),
                               (float(row['delta_loss']), float(row['condition_loss']) - float(row['baseline_loss']))):
            if not math.isfinite(actual) or not math.isclose(actual, wanted, abs_tol=1e-9, rel_tol=0):
                raise ValueError('CSV metric disagrees with measured counts/definitions')
        for key in ('query_count', 'baseline_correct', 'baseline_loss', 'fingerprint', 'sampling_sha256', 'checkpoint_sha256'):
            if row[key] != first[key]:
                raise ValueError('Mixed evaluation context: ' + key)
    for group in range(1, 11):
        if len({(lookup[group, p]['degree_min'], lookup[group, p]['degree_max'],
                 lookup[group, p]['group_size']) for p in PRECISIONS}) != 1:
            raise ValueError('Degree-group metadata differs across precisions')
    return rows, lookup, first


def setup():
    os.environ.setdefault('MPLCONFIGDIR', '/tmp/select-balanced-matplotlib')
    sys.path.insert(0, str(HERE.parents[1] / 'common'))
    # The shared style owns the repository's local CJK font configuration.
    from plot_results import configure_style
    chinese = configure_style()
    import matplotlib.pyplot as plt
    return plt, chinese


def group_labels(lookup):
    labels = []
    for group in range(1, 11):
        row = lookup[group, PRECISIONS[0]]
        low, high = int(row['degree_min']), int(row['degree_max'])
        labels.append(f'{group}\n({low}' + (f'–{high}' if low != high else '') + ')')
    return labels


def draw_task(plt, chinese, backend, task, lookup, first):
    import numpy as np
    fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.1))
    title = TITLES[task] if chinese else task.replace('_', ' ').title()
    fig.suptitle(f'{backend.upper()} · {title}', y=0.98, fontsize=18)
    labels, x, width = group_labels(lookup), np.arange(10), 0.24
    for ax, metric, ylabel in zip(axes, ('acc_drop_pp', 'delta_loss'),
            (('准确率下降（百分点）', '平均 BCE 损失增加') if chinese else
             ('Accuracy drop (percentage points)', 'Mean BCE loss increase'))):
        values = []
        for j, precision in enumerate(PRECISIONS):
            ys = [float(lookup[g, precision][metric]) for g in range(1, 11)]
            values.extend(ys)
            ax.bar(x + (j - 1) * width, ys, width=width * .95, color=COLORS[precision],
                   label=precision.upper(), zorder=3)
        ax.axhline(0, color='#56606D', linewidth=.8, zorder=4)
        ax.set_xticks(x, labels)
        ax.set_ylabel(ylabel)
        ax.set_xlabel('度数组（由高到低；括号为度数范围）' if chinese else 'Degree group (high to low; degree range)')
        ax.grid(axis='y', color='#E4E8ED', linewidth=.7, zorder=0)
        low, high = min(0, min(values)), max(0, max(values))
        span = max(high - low, 1e-4)
        ax.set_ylim(low - span * .1, high + span * .16)
        ax.legend(frameon=False, loc='upper right', ncols=3, fontsize=10)
    note = (f"全 FP32 基线：Accuracy {float(first['baseline_accuracy_pct']):.4f}%，BCE {float(first['baseline_loss']):.6f}；"
            f"完整测试查询 {int(first['query_count']):,} 个。" if chinese else
            f"FP32 baseline: Accuracy {float(first['baseline_accuracy_pct']):.4f}%, BCE {float(first['baseline_loss']):.6f}; "
            f"all {int(first['query_count']):,} test queries.")
    policy = ('仅当前组使用所选精度，其余原生顶点、辅助节点、边特征及 GNN 保持 FP32。正值表示退化，负值表示改善。'
              if chinese else 'Only the selected group changes precision; all other features and GNN stay FP32. Positive values indicate degradation.')
    fig.text(.065, .095, note, fontsize=10)
    fig.text(.065, .045, policy, fontsize=9.5)
    fig.subplots_adjust(left=.07, right=.985, top=.86, bottom=.25, wspace=.23)
    return fig


def plot_task(output, backend, task):
    output = Path(output)
    source = output / backend / task / 'results.csv'
    _, lookup, first = read_results(source, backend, task)
    plt, chinese = setup()
    fig = draw_task(plt, chinese, backend, task, lookup, first)
    target = output / 'figures' / backend
    target.mkdir(parents=True, exist_ok=True)
    fig.savefig(target / (task + '.png'), dpi=200)
    fig.savefig(target / (task + '.pdf'))
    plt.close(fig)
    return {'task': task, 'backend': backend, 'source_csv': str(source),
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'png': str(target / (task + '.png')), 'pdf': str(target / (task + '.pdf'))}


def plot_all(output):
    from matplotlib.backends.backend_pdf import PdfPages
    import numpy as np
    output = Path(output)
    plt, chinese = setup()
    manifest = {'precisions': list(PRECISIONS), 'method': 'balanced_token_dynamic',
                'accuracy_drop': 'FP32 accuracy minus condition accuracy, in percentage points',
                'loss_increase': 'condition mean BCE minus FP32 mean BCE', 'figures': []}
    for backend in ('rgcn', 'rgat'):
        target = output / 'figures' / backend
        target.mkdir(parents=True, exist_ok=True)
        overview, axes = plt.subplots(2, 3, figsize=(17, 9.5))
        with PdfPages(target / 'six_tasks.pdf') as combined:
            for task, ax in zip(TASKS, axes.flat):
                record = plot_task(output, backend, task)
                manifest['figures'].append(record)
                _, lookup, first = read_results(output / backend / task / 'results.csv', backend, task)
                fig = draw_task(plt, chinese, backend, task, lookup, first)
                combined.savefig(fig)
                plt.close(fig)
                x, width = np.arange(1, 11), .24
                values = []
                for j, p in enumerate(PRECISIONS):
                    ys = [float(lookup[g, p]['acc_drop_pp']) for g in range(1, 11)]
                    values.extend(ys)
                    ax.bar(x + (j - 1) * width, ys, width=width * .95, color=COLORS[p], label=p.upper(), zorder=3)
                ax.axhline(0, color='#56606D', linewidth=.7)
                ax.set_xticks(x)
                ax.set_title(TITLES[task] if chinese else task.replace('_', ' ').title(), fontsize=14)
                ax.set_ylabel('准确率下降（百分点）' if chinese else 'Accuracy drop (pp)', fontsize=10)
                ax.set_xlabel('度数组（由高到低）' if chinese else 'Degree group (high to low)', fontsize=10)
                ax.grid(axis='y', color='#E4E8ED', linewidth=.6, zorder=0)
                low, high = min(0, min(values)), max(0, max(values))
                span = max(high - low, 1e-4)
                ax.set_ylim(low - span * .1, high + span * .15)
        overview.suptitle(backend.upper() + (' · 新版量化：度数组敏感性' if chinese else ' · Balanced PTQ degree-group sensitivity'), fontsize=20)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        overview.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .94), ncols=3, frameon=False)
        overview.tight_layout(rect=(0, 0, 1, .9))
        overview.savefig(target / 'accuracy_overview.png', dpi=200)
        overview.savefig(target / 'accuracy_overview.pdf')
        plt.close(overview)
    return manifest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot_all(args.output)
