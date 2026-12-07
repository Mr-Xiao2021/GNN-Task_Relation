"""Plot measured accuracy/loss changes for all six Lab 1 tasks with one style."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ.setdefault('MPLCONFIGDIR', '/tmp/lab1-matplotlib-cache')

TASKS = (
    ('cora_node', 'Cora 节点分类'),
    ('cora_link', 'Cora 链接预测'),
    ('pubmed_node', 'Pubmed 节点分类'),
    ('pubmed_link', 'Pubmed 链接预测'),
    ('arxiv', 'Arxiv 节点分类'),
    ('wn18rr', 'WN18RR 关系分类'),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--lab1-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    lab = args.lab1_dir.resolve()
    sys.path.insert(0, str(lab))
    from plot_results import configure_style, read_data, COLORS, CONDITIONS
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import MaxNLocator, ScalarFormatter
    import numpy as np

    if not configure_style():
        raise RuntimeError('A local CJK font is needed for the requested Chinese charts')
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest = {
        'conditions': list(CONDITIONS), 'colors': COLORS,
        'figure_size_inches': [12.8, 5.9], 'png_dpi': 220,
        'y_limits': 'independent linear axes per figure; zero and all negative values retained',
        'delta_acc': '100 * (FP32 accuracy - intervention accuracy), percentage points',
        'delta_loss': 'intervention mean BCE - FP32 mean BCE',
        'plot_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'plot_helper_sha256': hashlib.sha256((lab / 'plot_results.py').read_bytes()).hexdigest(),
        'tasks': [],
    }
    document = ['# 六任务观察图', '', '蓝色：A8W8；橙色：A4W4；绿色：置零。各图使用独立线性纵轴。', '']
    with PdfPages(output / 'six_tasks.pdf') as combined:
        for task, title_prefix in TASKS:
            directory = (lab / 'results/cora_node_rank_20261113' if task == 'cora_node'
                         else lab / 'results/five_tasks_20261113' / task)
            source = directory / 'results.csv'
            lookup, labels, first = read_data(source)
            if any(row.get('task', task) != task for row in lookup.values()):
                raise ValueError(f'Task label mismatch: {source}')
            group_sizes = [int(lookup[(i, CONDITIONS[0])]['group_size']) for i in range(1, 11)]
            if max(group_sizes) - min(group_sizes) > 1:
                raise ValueError(f'Groups are not balanced: {task}')
            task_output = output / task
            task_output.mkdir(exist_ok=True)
            report = {'task': task, 'title': title_prefix, 'csv': str(source),
                      'csv_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
                      'rows': len(lookup), 'nodes': sum(group_sizes),
                      'test_queries': int(first['query_count']),
                      'baseline_accuracy': float(first['baseline_accuracy']),
                      'baseline_loss': float(first['baseline_loss']), 'figures': []}
            document += [f'## {title_prefix}', '']
            for metric in ('delta_acc', 'delta_loss'):
                accuracy = metric == 'delta_acc'
                title = title_prefix + ('：各节点区间的准确率变化' if accuracy else '：各节点区间的损失变化')
                definition = ('准确率下降 = FP32 准确率 − 干预准确率' if accuracy else
                              '损失增加 = 干预损失 − FP32 损失；BCE 为二元交叉熵')
                baseline = (f"FP32 基线：准确率 {100 * float(first['baseline_accuracy']):.4f}%" if accuracy else
                            f"FP32 基线：BCE 损失 {float(first['baseline_loss']):.6f}")
                count_text = (f'{min(group_sizes):,}' if min(group_sizes) == max(group_sizes)
                              else f'{min(group_sizes):,}–{max(group_sizes):,}')
                topology = '训练底图度数' if task in ('cora_link', 'pubmed_link', 'wn18rr') else '原图度数'
                footer = (f'每组 {count_text} 个节点；{topology}；固定 {int(first["query_count"]):,} 个测试查询。'
                          '正值表示退化，负值表示改善。')
                fig, ax = plt.subplots(figsize=(12.8, 5.9))
                fig.subplots_adjust(left=0.085, right=0.985, bottom=0.22, top=0.75)
                fig.suptitle(title, x=0.085, y=0.97, ha='left', va='top', fontsize=17)
                fig.text(0.085, 0.903, definition, fontsize=10.5, color='#56606D')
                fig.text(0.985, 0.903, baseline, ha='right', fontsize=10.5, color='#56606D')
                positions = np.arange(10)
                width, all_values = 0.235, []
                for index, condition in enumerate(CONDITIONS):
                    heights = [float(lookup[(i, condition)][metric]) for i in range(1, 11)]
                    all_values.extend(heights)
                    ax.bar(positions + (index - 1) * width, heights, width=width,
                           label='置零' if condition == 'zero' else condition.upper(),
                           color=COLORS[condition], edgecolor='white', linewidth=0.35, zorder=3)
                ax.set_xticks(positions, labels)
                ax.tick_params(axis='x', length=0, pad=8)
                ax.tick_params(axis='y', length=0, pad=7)
                ax.set_xlim(-0.65, 9.65)
                low, high = min(0, min(all_values)), max(0, max(all_values))
                span = high - low or (1 if accuracy else 0.001)
                ax.set_ylim(low - 0.09 * span, high + 0.14 * span)
                ax.set_ylabel('准确率下降（百分点）' if accuracy else 'BCE 损失增加', labelpad=12)
                ax.set_xlabel('节点区间（按度数从高到低排序；括号内为实际度数范围）', labelpad=15)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
                formatter = ScalarFormatter(useOffset=False)
                formatter.set_scientific(False)
                ax.yaxis.set_major_formatter(formatter)
                ax.set_axisbelow(True)
                ax.grid(axis='y', color='#E5E9EE', linewidth=0.7)
                ax.axhline(0, color='#56606D', linewidth=0.85, zorder=4)
                ax.legend(loc='lower left', bbox_to_anchor=(0, 1.035), ncol=3, frameon=False,
                          borderaxespad=0, columnspacing=2.4, handlelength=1.5, handletextpad=0.6)
                fig.text(0.085, 0.035, footer, color='#65707D', fontsize=9.5)
                stem = 'accuracy_change' if accuracy else 'loss_change'
                for extension in ('png', 'pdf'):
                    fig.savefig(task_output / f'{stem}.{extension}', dpi=220)
                combined.savefig(fig)
                report['figures'].append({'metric': metric, 'min_value': min(all_values),
                                          'max_value': max(all_values),
                                          'ylim': list(ax.get_ylim()),
                                          'bar_count': len(ax.patches),
                                          'png': f'{task}/{stem}.png'})
                document += [f'![{title}]({task}/{stem}.png)', '']
                plt.close(fig)
                print(task, metric, '30 bars', flush=True)
            manifest['tasks'].append(report)
    (output / 'plot_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + '\n')
    (output / 'index.md').write_text('\n'.join(document))


if __name__ == '__main__':
    main()
