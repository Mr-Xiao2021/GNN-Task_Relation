"""Plot one accuracy/loss figure per task from named Lab 1 strategy CSVs."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/lab1-matplotlib-cache')

TASKS = (
    ('cora_node', 'Cora 节点分类'),
    ('cora_link', 'Cora 链接预测'),
    ('pubmed_node', 'PubMed 节点分类'),
    ('pubmed_link', 'PubMed 链接预测'),
    ('arxiv', 'Arxiv 节点分类'),
    ('wn18rr', 'WN18RR 关系分类'),
)


def read_strategy(source, strategy, task, conditions):
    with source.open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    expected = {(group, condition) for group in range(1, 11) for condition in conditions}
    lookup = {}
    for row in rows:
        key = (int(row['bin_id']), row['condition'])
        if key in lookup:
            raise ValueError(f'Duplicate condition: {source}: {key}')
        lookup[key] = row
        if row['task'] != task or row['strategy'] != strategy:
            raise ValueError(f'Wrong task or strategy: {source}: {key}')
        precision_pair = (row['selected_precision'], row['outside_precision'])
        wanted = ('fp32', row['condition']) if strategy == 'escape_quant' else (row['condition'], 'fp32')
        if precision_pair != wanted:
            raise ValueError(f'Wrong precision assignment: {source}: {key}')
        for field in ('delta_acc', 'delta_loss', 'baseline_accuracy', 'baseline_loss',
                      'condition_accuracy', 'condition_loss'):
            if not math.isfinite(float(row[field])):
                raise ValueError(f'Nonfinite {field}: {source}: {key}')
        acc_drop = 100 * (float(row['baseline_accuracy']) - float(row['condition_accuracy']))
        loss_change = float(row['condition_loss']) - float(row['baseline_loss'])
        if not math.isclose(float(row['delta_acc']), acc_drop, rel_tol=0, abs_tol=1e-8):
            raise ValueError(f'Accuracy sign/unit mismatch: {source}: {key}')
        if not math.isclose(float(row['delta_loss']), loss_change, rel_tol=0, abs_tol=1e-10):
            raise ValueError(f'Loss sign mismatch: {source}: {key}')
    if set(lookup) != expected:
        raise ValueError(f'Incomplete or unexpected conditions: {source}')
    first = lookup[(1, conditions[0])]
    for row in rows:
        for field in ('repeat', 'sampling_seed', 'query_count', 'baseline_correct', 'baseline_loss', 'baseline_accuracy'):
            if row[field] != first[field]:
                raise ValueError(f'Mixed evaluation context ({field}): {source}')
    labels, sizes = [], []
    for group in range(1, 11):
        group_rows = [lookup[(group, c)] for c in conditions]
        metadata = {(int(r['degree_min']), int(r['degree_max']), int(r['group_size'])) for r in group_rows}
        if len(metadata) != 1:
            raise ValueError(f'Inconsistent group metadata: {source}: {group}')
        low, high, size = metadata.pop()
        interval = str(low) if low == high else f'{low}–{high}'
        labels.append(f'{group}\n({interval})')
        sizes.append(size)
    if max(sizes) - min(sizes) > 1:
        raise ValueError(f'Unequal-count groups: {source}')
    return lookup, labels, first, sizes, conditions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab1-dir', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--strategy', choices=('select_quant', 'escape_quant'), required=True)
    parser.add_argument('--results-dir', type=Path, help='Run directory containing <task>/results.csv')
    parser.add_argument('--output-dir', type=Path)
    args = parser.parse_args()
    lab = args.lab1_dir.resolve()
    source_dir = (args.results_dir or lab / args.strategy / 'results').resolve()
    output = (args.output_dir or (source_dir / 'figures' if args.results_dir else lab / args.strategy / 'figures')).resolve()
    sys.path.insert(0, str(lab / 'common'))
    from plot_results import configure_style, COLORS
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    import numpy as np

    if not configure_style():
        raise RuntimeError('A local CJK font is required for these Chinese figures')
    output.mkdir(parents=True, exist_ok=True)
    escape = args.strategy == 'escape_quant'
    conditions = ('a8w8', 'a4w4', 'zero')
    if escape:
        with (source_dir / TASKS[0][0] / 'results.csv').open(newline='') as stream:
            has_middle_tier = any(row['condition'] == 'a8w4' for row in csv.DictReader(stream))
        conditions = ('a8w8', 'a8w4', 'a4w4') if has_middle_tier else ('a8w8', 'a4w4')
    tiers = '、'.join('置零' if c == 'zero' else c.upper() for c in conditions)
    policy = (f'选中区间保留 FP32，其余区间分别使用{tiers}' if escape else
              f'选中区间分别使用{tiers}，其余区间保留 FP32')
    manifest = {
        'strategy': args.strategy, 'policy': policy,
        'delta_acc': '100 * (FP32 accuracy - intervention accuracy), percentage points',
        'delta_loss': 'intervention mean BCE - FP32 mean BCE',
        'colors': COLORS, 'figure_size_inches': [15.6, 6.1], 'png_dpi': 200,
        'y_axes': 'Independent linear axes including zero and negative values; no axis breaks',
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'style_sha256': hashlib.sha256((lab / 'common' / 'plot_results.py').read_bytes()).hexdigest(),
        'tasks': [],
    }
    document = [f'# {args.strategy}：六任务结果', '', policy + '。', '',
                '每张图左侧为准确率下降（百分点），右侧为平均 BCE 损失增加。均相对于全 FP32 基线；正值表示退化，负值表示改善。', '',
                '区间按节点度数降序、等节点数划分；括号内为实际度数范围，同度节点可能跨组。', '']
    with PdfPages(output / 'six_tasks.pdf') as combined:
        for task, title in TASKS:
            source = source_dir / task / 'results.csv'
            lookup, labels, first, sizes, conditions = read_strategy(source, args.strategy, task, conditions)
            fig, axes = plt.subplots(1, 2, figsize=(15.6, 6.1))
            fig.subplots_adjust(left=0.065, right=0.982, bottom=0.245, top=0.705, wspace=0.225)
            fig.suptitle(f'{title}  |  {args.strategy}', x=0.065, y=0.97,
                         ha='left', va='top', fontsize=19)
            fig.text(0.065, 0.885, policy, fontsize=12, color='#56606D')
            legend_prefix = '组外 ' if escape else '组内 '
            handles = [Patch(facecolor=COLORS[c], label=legend_prefix + ('置零' if c == 'zero' else c.upper()))
                       for c in conditions]
            fig.legend(handles=handles, loc='upper right', bbox_to_anchor=(0.987, 0.974),
                       ncol=len(conditions), frameon=False, fontsize=11, handlelength=1.5)
            report = {
                'task': task, 'title': title, 'source_csv': str(source),
                'csv_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                'rows': len(lookup), 'conditions': list(conditions),
                'baseline_accuracy': float(first['baseline_accuracy']),
                'baseline_loss': float(first['baseline_loss']),
                'group_sizes': sizes, 'query_count': int(first['query_count']),
                'png': f'{task}.png', 'pdf': f'{task}.pdf', 'panels': [],
            }
            positions = np.arange(10)
            width = 0.33 if len(conditions) == 2 else 0.235
            for ax, metric in zip(axes, ('delta_acc', 'delta_loss')):
                accuracy = metric == 'delta_acc'
                values = []
                for index, condition in enumerate(conditions):
                    heights = [float(lookup[(group, condition)][metric]) for group in range(1, 11)]
                    values.extend(heights)
                    offset = (index - (len(conditions) - 1) / 2) * width
                    ax.bar(positions + offset, heights, width=width, color=COLORS[condition],
                           edgecolor='white', linewidth=0.35, zorder=3)
                baseline = (f"FP32 准确率：{100 * float(first['baseline_accuracy']):.2f}%" if accuracy
                            else f"FP32 损失：{float(first['baseline_loss']):.6f}")
                ax.set_title('准确率下降' if accuracy else '损失增加', loc='left', fontsize=14, pad=17)
                ax.text(1, 1.07, baseline, transform=ax.transAxes, ha='right', va='bottom',
                        fontsize=10, color='#56606D')
                ax.set_xticks(positions, labels, fontsize=9)
                ax.tick_params(axis='x', length=0, pad=8)
                ax.tick_params(axis='y', length=0, labelsize=10)
                ax.set_xlim(-0.65, 9.65)
                low, high = min(0.0, min(values)), max(0.0, max(values))
                span = high - low or (1.0 if accuracy else 0.001)
                ax.set_ylim(low - 0.08 * span, high + 0.12 * span)
                ax.set_ylabel('FP32 准确率 − 干预准确率（百分点）' if accuracy
                              else '干预损失 − FP32 损失（BCE）', fontsize=10.5, labelpad=9)
                ax.set_xlabel('保留 FP32 的节点区间' if escape else '施加干预的节点区间', fontsize=11, labelpad=10)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
                formatter = ScalarFormatter(useOffset=False)
                formatter.set_scientific(False)
                ax.yaxis.set_major_formatter(formatter)
                ax.set_axisbelow(True)
                ax.grid(axis='y', color='#E5E9EE', linewidth=0.7)
                ax.axhline(0, color='#56606D', linewidth=0.85, zorder=4)
                report['panels'].append({'metric': metric, 'bar_count': len(ax.patches),
                                         'min_value': min(values), 'max_value': max(values),
                                         'ylim': list(ax.get_ylim())})
            counts = f'{min(sizes):,}' if min(sizes) == max(sizes) else f'{min(sizes):,}–{max(sizes):,}'
            topology = '训练底图' if task in ('cora_link', 'pubmed_link', 'wn18rr') else '原图'
            fig.text(0.065, 0.10, f'区间 1 → 10：按{topology}度数从高到低、等节点数划分；每组 {counts} 个节点。括号为实际度数范围，同度节点可能跨组。',
                     fontsize=10, color='#65707D')
            fig.text(0.065, 0.052, f'固定 {int(first["query_count"]):,} 个测试查询；GNN 权重与计算均为 FP32。正值表示退化，负值表示改善；BCE 为二元交叉熵。',
                     fontsize=10, color='#65707D')
            for extension in ('png', 'pdf'):
                fig.savefig(output / f'{task}.{extension}', dpi=200)
            combined.savefig(fig)
            plt.close(fig)
            manifest['tasks'].append(report)
            document += [f'## {title}', '', f'![{title}]({task}.png)', '']
            print(f'{args.strategy}: {task}: {len(lookup)} rows, {len(conditions) * 10} bars per panel', flush=True)
    (output / 'plot_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (output / 'index.md').write_text('\n'.join(document))


if __name__ == '__main__':
    main()
