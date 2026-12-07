import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
modes = ['original_pt', 'char_sorted_pt', 'char_sorted_bulk_np']
tasks = ['cora_node', 'cora_link', 'pubmed_node', 'pubmed_link', 'arxiv', 'WN18RR']
rows = []
table = []
for task in tasks:
    data = json.loads((here / 'raw' / f'{task}.json').read_text())
    prior = json.loads((here.parent / 'online' / f'{task}.json').read_text())
    assert data['status']=='complete' and len(data['records'])==36
    assert data['dataset_indices']==prior['metadata']['dataset_indices']
    for mode in modes:
        stats = data['by_mode'][mode]
        reference = stats['comparisons_vs_online_original']
        within = stats['comparisons_vs_original']
        changed = sorted({idx for comparison in within for idx in comparison['prediction_changes']})
        old = prior['aggregate'][mode]['median']['encode_wall_seconds']
        old_base = prior['aggregate']['original_pt']['median']['encode_wall_seconds']
        rows.append(dict(task=task, mode=mode, encode_s=stats['encode_s'], speedup=stats['speedup'],
                         previous_instrumented_s=old, previous_speedup=old_base/old,
                         clean_vs_online_original_exact_rounds=sum(c['exact_logits'] for c in reference),
                         clean_vs_online_original_allclose_rounds=sum(c['allclose'] for c in reference),
                         clean_vs_online_original_max_abs=max(c['max_abs_diff'] for c in reference),
                         online_original_prediction_changes=max(len(c['prediction_changes']) for c in reference),
                         vs_clean_original_max_abs=max(c['max_abs_diff'] for c in within),
                         vs_clean_original_allclose_rounds=sum(c['allclose'] for c in within),
                         changed_query_count=len(changed), changed_positions=str(changed),
                         accuracy=stats['accuracy_by_repeat'][0]))
    orig, sort, bulk = rows[-3:]
    table.append(f"| {task} | {orig['encode_s']:.3f} | {sort['encode_s']:.3f} | {bulk['encode_s']:.3f} | {sort['speedup']:.3f}× | {bulk['speedup']:.3f}× | {orig['clean_vs_online_original_max_abs']:.3g} | {sort['changed_query_count']} / {bulk['changed_query_count']} |")
with (here/'summary.csv').open('w', newline='') as handle:
    writer=csv.DictWriter(handle, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
totals=[sum(row['encode_s'] for row in rows if row['mode']==m) for m in modes]
old_totals=[sum(row['previous_instrumented_s'] for row in rows if row['mode']==m) for m in modes]
orig=[r for r in rows if r['mode']==modes[0]]
cand=[r for r in rows if r['mode']!=modes[0]]
summary = [
    '# 六任务真实在线 Encode 墙钟复测',
    '',
    '每个任务复用之前保存的 4 个固定图 batch（每批 8 个测试查询）及相同任务 checkpoint。NVIDIA H100 PCIe 0、CPU 0–7，ST 编码器以每块最多 100 条文本、最长 500 tokens 运行。原顺序直接调用生产模型的 _encode_texts。两个候选均按去重文本的字符长度稳定升序排列并还原 embedding 顺序。排序 PT 使用逐块分词。排序 bulk NP 对每个图 batch 的全部唯一文本一次分词，再逐块 padding、生成 NumPy 数组并转为 PyTorch 张量。三条路径都对冻结编码器逐块设置 eval 模式。',
    '',
    '每种路径预热全部 4 批。随后按 ABC、BCA、CAB 顺序测 3 轮。每个图 batch 在 prepare 前同步，从去重开始，汇总实际排序、分词、H2D、Transformer 与池化、拼接逆置和图特征恢复，恢复后同步取 wall time。逐块形状统计、CUDA Event 和逐块显式同步均已移除。GNN 和 logits 核验在此区间之后。下表以秒表示一轮四批的总 Encode，取 3 轮中位数。原/排序、原/bulk 为耗时比。',
    '',
    '| 任务 | 原 PT (s) | 排序 PT (s) | 排序 bulk NP (s) | 原/排序 | 原/bulk | 原 PT 相比旧基线最大 logit 绝差 | 预测变化查询数（排序 PT / bulk） |',
    '|---|---:|---:|---:|---:|---:|---:|---:|', *table, '',
    f'各任务中位时间相加，原 PT 为 {totals[0]:.3f} s，排序 PT 为 {totals[1]:.3f} s（{totals[0]/totals[1]:.3f}×），排序 bulk NP 为 {totals[2]:.3f} s（{totals[0]/totals[2]:.3f}×）。这一合计对应六个固定窗口共 192 个查询。',
    '',
    f'原 PT 与历史在线原 PT 的逐元素 logits 有 {sum(r["clean_vs_online_original_exact_rounds"] for r in orig)}/18 个任务轮次完全相同，{sum(r["clean_vs_online_original_allclose_rounds"] for r in orig)}/18 个任务轮次通过 rtol=1e−3、atol=3e−4。两个候选与干净原 PT 的 logits 有 {sum(r["vs_clean_original_allclose_rounds"] for r in cand)}/36 个任务轮次通过该容差，最大绝差 {max(r["vs_clean_original_max_abs"] for r in cand):.5g}。表中预测为按查询类别 logits 取 argmax，变化数取 3 轮发生过变化的查询并集。',
    '',
    f'先前逐文本块同步并统计形状时三种模式的六项中位数之和分别为 {old_totals[0]:.3f}、{old_totals[1]:.3f}、{old_totals[2]:.3f} s。两次计时得到的候选排序相反。两次运行的预热、执行次序和逐块调用也有差别，单一同步点的影响未单独测量。',
    '',
    '首次启动出现两个队列。终止重复队列并核对进程后，从头独占 GPU0 重测全部六项。表格和原始结果来自这次重测。[启动记录](single_instance.log)',
    '',
    '原始批级耗时和 logits 在 [raw](raw/)。[CSV](summary.csv) 含每种模式的既有逐块插桩耗时、加速比及本次校验数值。', ''
]
(here/'summary.md').write_text('\n'.join(summary))
