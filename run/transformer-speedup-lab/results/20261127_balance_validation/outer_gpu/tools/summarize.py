import csv
import json
from pathlib import Path

outer = Path(__file__).resolve().parents[1]
lines = [
    '# 外层图 batch 顶点数均衡的真实 Encode 计时',
    '',
    'Cora Node、Arxiv 各复用在线基准已经采样的 32 个测试子图。每个任务原来有 4 批，每批 8 图。恢复单图后使用 OFA_collater 重新拼回原顺序，逐字段核对张量和文本数组与源 batch 完全一致。均衡组将这 32 个子图按包含提示和类别节点的总顶点数降序，依次放入仍有空位且当前总顶点最少的批。在每批内按原查询顺序处理，标准去重保持节点文本、边文本第一次出现的顺序。',
    '',
    '单卡 H100 PCIe，宿主 CPU 0–7。两组依次预热全部 4 批，再用 AB、BA、AB、BA 顺序串行测 4 轮。每轮、每组的总 Encode 为 4 个图 batch 的 wall time 之和，表列 4 轮中位数。每批计时从 Python 去重开始，含原 PyTorch tokenizer（最长 500、每块 100 条）、H2D、ST 编码与池化、拼接和恢复图特征，至 GPU 同步结束。组批、图转设备、token 统计及 GNN 与预测头均在计时之外。每轮的 CV 为 4 批时延的总体标准差/均值。单卡顺序执行，最大批代表这一窗口内观测到的最慢一批。',
    '',
    '| 任务 | 分组 | 4 批顶点数 | 各批去重文本数之和 | Padding 后 token 总数 | 总 Encode (ms) | 最慢批 (ms) | 最慢/中位批 | 批时延 CV |',
    '|---|---|---|---:|---:|---:|---:|---:|---:|',
]
rows = []
notes = []
for task in ('cora_node', 'arxiv'):
    data = json.loads((outer / 'raw' / f'{task}.json').read_text())
    for mode in ('original', 'balanced'):
        info = data['input_statistics'][mode]
        med = data['totals'][mode]['median']
        nodes = [r['vertices'] for r in info]
        row = dict(task=task, mode=mode, batch_vertices=','.join(map(str,nodes)),
                   unique_texts=sum(r['unique_texts'] for r in info),
                   padded_tokens=sum(r['padded_tokens'] for r in info), **med)
        rows.append(row)
        label = {'original':'原顺序', 'balanced':'按顶点均衡'}[mode]
        lines.append(f"| {task} | {label} | {row['batch_vertices']} | {row['unique_texts']} | {row['padded_tokens']} | {med['total_ms']:.2f} | {med['max_ms']:.2f} | {med['max_over_median']:.3f} | {med['cv']:.2%} |")
    comparisons = data['comparisons']
    a,b = [data['totals'][m]['median']['total_ms'] for m in ('original','balanced')]
    speed = a/b
    agreement = [r['agreement_count'] for r in comparisons]
    close = sum(r['allclose'] for r in comparisons)
    err = max(r['max_abs_diff'] for r in comparisons)
    notes.append(f"{task} 的原顺序/均衡总时延为 {speed:.3f}×。将分类 logits 逆排回 32 个原查询后，4 轮逐轮预测一致数为 {agreement}（每轮 32），其中 {close}/4 轮的全部 logits 满足 rtol=1e−3、atol=3e−4，最大绝对误差 {err:.3g}。")
lines.extend(['',*notes,'','每个任务只测一个 32 图窗口。记录的去重文本数为每批独立去重后再求和，跨批重复项会多次编码。逐图查询和分组见 [输入清单](inputs/)，逐批时延、预测 logits 及其校验见 [原始结果](raw/)。'])
(outer/'summary.md').write_text('\n'.join(lines) + '\n')
with (outer/'summary.csv').open('w',newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
