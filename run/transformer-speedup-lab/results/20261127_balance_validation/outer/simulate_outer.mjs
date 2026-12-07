/** Full-stream scheduling simulation. Reads saved IDs/lengths, never loads a model. */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import zlib from 'node:zlib';
import crypto from 'node:crypto';
import assert from 'node:assert/strict';

const OUT = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(OUT, '../../../../..');
const SG = path.join(ROOT, 'run/mix_precision_exp/lab2/TestSubgraph');
const LENGTHS = path.join(ROOT, 'outputs/vertex_text_lengths_20261112');
const GRAPH_BATCHES = [4, 16, 128];
const CHUNKS = [16, 32, 100];
const WINDOW_BATCHES = 8;
const INNER = ['original', 'bucket64', 'length_sorted'];
const POLICIES = ['original', 'window_greedy_nodes', 'window_greedy_tokens', 'window_node_budget'];
const DATASETS = { cora_node: 'cora', cora_link: 'cora', pubmed_node: 'pubmed', pubmed_link: 'pubmed', arxiv: 'arxiv', wn18rr: 'wn18rr' };
const D = 768, FFN = 3072, LAYERS = 6;
const LINEAR_COEF = 8 * D * D + 4 * D * FFN;
const QUADRATIC_COEF = 4 * D;
const started = new Date().toISOString();
const sourceHashes = [];
const manifest = JSON.parse(source(path.join(SG, 'manifest.json')).toString('utf8'));
const lengthManifest = JSON.parse(source(path.join(LENGTHS, 'summary.json')).toString('utf8'));
const outerRows = [], paddingRows = [], subgraphRows = [], validation = [];

function hash(buffer) { return crypto.createHash('sha256').update(buffer).digest('hex'); }
function source(file) {
  const data = fs.readFileSync(file);
  sourceHashes.push({ path: path.relative(ROOT, file), bytes: data.length, sha256: hash(data) });
  return data;
}
function csvCell(value) {
  const s = String(value ?? '');
  return /[\n\r",]/.test(s) ? '"' + s.replaceAll('"', '""') + '"' : s;
}
function saveCSV(file, rows) {
  if (!rows.length) return fs.writeFileSync(path.join(OUT, file), '');
  const keys = [...new Set(rows.flatMap(r => Object.keys(r)))];
  fs.writeFileSync(path.join(OUT, file), [keys.map(csvCell).join(','), ...rows.map(r => keys.map(k => csvCell(r[k])).join(','))].join('\n') + '\n');
}
function quantile(sorted, q) {
  if (!sorted.length) return null;
  const p = (sorted.length - 1) * q, i = Math.floor(p), f = p - i;
  return sorted[i] * (1 - f) + sorted[Math.min(i + 1, sorted.length - 1)] * f;
}
function stats(values) {
  if (!values.length) return { count: 0, mean: null, p50: null, p95: null, max: null, min: null, cv: null };
  const mean = values.reduce((a, b) => a + b, 0) / values.length;
  const variance = values.reduce((s, x) => s + (x - mean) ** 2, 0) / values.length;
  const sorted = [...values].sort((a, b) => a - b);
  return { count: values.length, mean, p50: quantile(sorted, .5), p95: quantile(sorted, .95), max: sorted.at(-1), min: sorted[0], cv: Math.sqrt(variance) / mean };
}
function withPrefix(obj, prefix, values) { for (const [k, v] of Object.entries(values)) obj[prefix + k] = v; }
function proxy(tokens, squares) { return LAYERS * (LINEAR_COEF * tokens + QUADRATIC_COEF * squares); }
function padCost(lens, chunk) {
  let tokens = 0, squares = 0, calls = 0;
  for (let i = 0; i < lens.length; i += chunk) {
    let max = 0;
    const end = Math.min(i + chunk, lens.length);
    for (let j = i; j < end; j++) max = Math.max(max, lens[j]);
    tokens += (end - i) * max;
    squares += (end - i) * max * max;
    calls++;
  }
  return { tokens, squares, calls };
}
function innerOrders(lens) {
  const buckets = Array.from({ length: 8 }, () => []);
  for (const len of lens) buckets[Math.floor((len - 1) / 64)].push(len);
  return { original: lens, bucket64: buckets.flat(), length_sorted: [...lens].sort((a, b) => a - b) };
}
function padAccumulator() {
  return Object.fromEntries(CHUNKS.flatMap(c => INNER.map(i => [c + ':' + i, { tokens: 0, squares: 0, calls: 0, real: 0, seqs: 0 }])));
}
function addPadding(accum, lens) {
  const orders = innerOrders(lens), real = lens.reduce((a, b) => a + b, 0);
  for (const c of CHUNKS) for (const name of INNER) {
    const cost = padCost(orders[name], c), dst = accum[c + ':' + name];
    dst.tokens += cost.tokens; dst.squares += cost.squares; dst.calls += cost.calls; dst.real += real; dst.seqs += lens.length;
  }
}
function paddingSummary(task, g, policy, accum, destination) {
  for (const c of CHUNKS) for (const name of INNER) {
    const x = accum[c + ':' + name], ref = accum[c + ':original'];
    assert.equal(x.calls, ref.calls);
    if (name === 'length_sorted') {
      assert(x.tokens <= ref.tokens, 'length sort increased padded token total');
      assert(x.squares <= ref.squares, 'length sort increased quadratic total');
    }
    destination.push({ task, graph_batch: g, outer_policy: policy, encoder_chunk: c, inner_policy: name,
      encoded_sequences: x.seqs, real_tokens: x.real, encoder_calls: x.calls,
      padded_tokens: x.tokens, sum_batch_length_squared: x.squares,
      padding_percent: 100 * (1 - x.real / x.tokens),
      gemm_flops_proxy: proxy(x.tokens, x.squares),
      padded_token_reduction_vs_original_percent: 100 * (1 - x.tokens / ref.tokens),
      quadratic_reduction_vs_original_percent: 100 * (1 - x.squares / ref.squares),
      gemm_flops_reduction_vs_original_percent: 100 * (1 - proxy(x.tokens, x.squares) / proxy(ref.tokens, ref.squares)),
    });
  }
}
function makeBatches(graphs, g, policy) {
  const batches = [], w = g * WINDOW_BATCHES;
  const budget = Math.round(graphs.reduce((s, x) => s + x.nodes.length, 0) / graphs.length * g);
  for (let start = 0; start < graphs.length; start += w) {
    const window = graphs.slice(start, start + w), windowIndex = start / w;
    if (policy === 'window_node_budget') {
      let current = [], nodes = 0;
      for (const graph of window) {
        if (current.length && (nodes + graph.nodes.length > budget || current.length >= 2 * g)) {
          batches.push({ graphs: current, window: windowIndex }); current = []; nodes = 0;
        }
        current.push(graph); nodes += graph.nodes.length;
      }
      if (current.length) batches.push({ graphs: current, window: windowIndex });
    } else if (policy === 'original') {
      for (let i = 0; i < window.length; i += g) batches.push({ graphs: window.slice(i, i + g), window: windowIndex });
    } else {
      const k = Math.ceil(window.length / g);
      const bins = Array.from({ length: k }, (_, i) => ({ graphs: [], load: 0, cap: Math.min(g, window.length - i * g) }));
      const weight = graph => policy === 'window_greedy_nodes' ? graph.nodes.length : graph.tokenSum;
      const sorted = [...window].sort((a, b) => weight(b) - weight(a) || a.index - b.index);
      for (const graph of sorted) {
        let best = -1;
        for (let i = 0; i < k; i++) if (bins[i].graphs.length < bins[i].cap && (best < 0 || bins[i].load < bins[best].load)) best = i;
        assert(best >= 0);
        bins[best].graphs.push(graph); bins[best].load += weight(graph);
      }
      for (const bin of bins) {
        // Restore query order within the chosen batch, so length order is an independent variable.
        bin.graphs.sort((a, b) => a.index - b.index);
        batches.push({ graphs: bin.graphs, window: windowIndex });
      }
    }
  }
  const ids = batches.flatMap(batch => batch.graphs.map(x => x.index)).sort((a, b) => a - b);
  assert.equal(ids.length, graphs.length);
  for (let i = 0; i < ids.length; i++) assert.equal(ids[i], i, 'query lost or duplicated');
  if (policy !== 'window_node_budget') {
    assert.equal(batches.length, Math.ceil(graphs.length / g));
    for (const batch of batches.slice(0, -1)) assert.equal(batch.graphs.length, g);
  }
  return { batches, budget };
}

const batchKeys = ['task', 'graph_batch', 'outer_policy', 'window_index', 'batch_index', 'graph_count', 'native_vertex_rows', 'graph_vertex_rows_with_aux', 'unique_node_ids', 'raw_effective_tokens', 'unique_effective_tokens', 'unique_characters', 'id_dedup_saving_percent', 'query_indices'];
const batchFD = fs.openSync(path.join(OUT, 'batch_metrics.csv'), 'w');
fs.writeSync(batchFD, batchKeys.join(',') + '\n');

const lengthCache = {};
for (const ds of new Set(Object.values(DATASETS))) {
  const file = path.join(LENGTHS, ds + '_vertex_lengths.csv.gz');
  const rows = zlib.gunzipSync(source(file)).toString('utf8').trim().split(/\r?\n/).slice(1);
  const lens = [], chars = [];
  for (const row of rows) {
    const [id, characters, raw, eff] = row.split(',').map(Number);
    assert.equal(id, lens.length); assert.equal(eff, Math.min(raw, 500));
    lens.push(eff); chars.push(characters);
  }
  lengthCache[ds] = { lens, chars };
}

for (const [task, ds] of Object.entries(DATASETS)) {
  fs.writeFileSync(path.join(OUT, 'state'), 'running ' + task + '\n');
  const taskStarted = performance.now(), meta = manifest.tasks[task], { lens, chars } = lengthCache[ds];
  assert.equal(lens.length, meta.num_nodes);
  const buffer = source(path.join(SG, task + '_subgraph.txt'));
  assert.equal(hash(buffer), meta.outputs.subgraph.sha256);
  const graphs = buffer.toString('utf8').trim().split(/\r?\n/).map((row, index) => {
    const nodes = row.split(' ').map(Number);
    let tokenSum = 0;
    for (const id of nodes) { assert(Number.isInteger(id) && id >= 0 && id < lens.length); tokenSum += lens[id]; }
    return { index, nodes, tokenSum };
  });
  assert.equal(graphs.length, meta.num_test_items);
  const expectedRaw = graphs.reduce((s, graph) => s + graph.nodes.length, 0);
  assert.equal(expectedRaw, meta.total_real_node_rows);
  const subgraphAccumulator = padAccumulator();
  for (const graph of graphs) addPadding(subgraphAccumulator, graph.nodes.map(nid => lens[nid]));
  paddingSummary(task, 1, 'original_subgraph_rows_no_dedup', subgraphAccumulator, subgraphRows);

  for (const g of GRAPH_BATCHES) {
    let reference = null;
    for (const policy of POLICIES) {
      const scheduleStart = performance.now();
      const { batches, budget } = makeBatches(graphs, g, policy);
      const schedulingMs = performance.now() - scheduleStart;
      const accum = padAccumulator(), metrics = [];
      let csvBuffer = '';
      for (let i = 0; i < batches.length; i++) {
        const batch = batches[i], unique = new Set();
        let native = 0, rawTokens = 0;
        for (const graph of batch.graphs) {
          native += graph.nodes.length; rawTokens += graph.tokenSum;
          for (const id of graph.nodes) unique.add(id);
        }
        const uniqueIDs = [...unique], uniqueLens = uniqueIDs.map(id => lens[id]);
        const row = { task, graph_batch: g, outer_policy: policy, window_index: batch.window, batch_index: i,
          graph_count: batch.graphs.length, native_vertex_rows: native,
          graph_vertex_rows_with_aux: native + meta.auxiliary_nodes * batch.graphs.length,
          unique_node_ids: uniqueIDs.length, raw_effective_tokens: rawTokens,
          unique_effective_tokens: uniqueLens.reduce((s, x) => s + x, 0),
          unique_characters: uniqueIDs.reduce((s, id) => s + chars[id], 0),
          id_dedup_saving_percent: 100 * (1 - uniqueIDs.length / native),
          query_indices: batch.graphs.map(x => x.index).join(';') };
        metrics.push(row); csvBuffer += batchKeys.map(k => csvCell(row[k])).join(',') + '\n';
        if (csvBuffer.length > 1024 * 1024) { fs.writeSync(batchFD, csvBuffer); csvBuffer = ''; }
        addPadding(accum, uniqueLens);
      }
      if (csvBuffer) fs.writeSync(batchFD, csvBuffer);
      const allRaw = metrics.reduce((s, row) => s + row.native_vertex_rows, 0);
      const allUnique = metrics.reduce((s, row) => s + row.unique_node_ids, 0);
      assert.equal(allRaw, expectedRaw);
      assert(allUnique <= allRaw);
      const summary = { task, graph_batch: g, outer_policy: policy, window_graphs: g * WINDOW_BATCHES,
        node_budget: policy === 'window_node_budget' ? budget : '',
        graph_queries: graphs.length, graph_batches: batches.length,
        native_vertex_rows: allRaw, unique_id_encodes: allUnique,
        unique_token_encodes: metrics.reduce((s, row) => s + row.unique_effective_tokens, 0),
        unique_character_encodes: metrics.reduce((s, row) => s + row.unique_characters, 0),
        id_dedup_saving_percent: 100 * (1 - allUnique / allRaw),
        scheduling_wall_ms_diagnostic: schedulingMs };
      withPrefix(summary, 'graph_count_', stats(metrics.map(row => row.graph_count)));
      withPrefix(summary, 'native_nodes_all_', stats(metrics.map(row => row.native_vertex_rows)));
      withPrefix(summary, 'unique_ids_all_', stats(metrics.map(row => row.unique_node_ids)));
      withPrefix(summary, 'unique_tokens_all_', stats(metrics.map(row => row.unique_effective_tokens)));
      const full = metrics.filter(row => row.graph_count === g);
      withPrefix(summary, 'native_nodes_full_', stats(full.map(row => row.native_vertex_rows)));
      withPrefix(summary, 'unique_ids_full_', stats(full.map(row => row.unique_node_ids)));
      withPrefix(summary, 'unique_tokens_full_', stats(full.map(row => row.unique_effective_tokens)));
      if (policy === 'original') reference = summary;
      assert(reference);
      summary.unique_id_change_vs_original_percent = 100 * (allUnique / reference.unique_id_encodes - 1);
      summary.unique_token_change_vs_original_percent = 100 * (summary.unique_token_encodes / reference.unique_token_encodes - 1);
      summary.unique_character_change_vs_original_percent = 100 * (summary.unique_character_encodes / reference.unique_character_encodes - 1);
      summary.id_dedup_saving_change_pp = summary.id_dedup_saving_percent - reference.id_dedup_saving_percent;
      summary.graph_batch_count_change_percent = 100 * (batches.length / reference.graph_batches - 1);
      outerRows.push(summary);
      paddingSummary(task, g, policy, accum, paddingRows);
      console.log(task, 'G=' + g, policy, 'native_CV=' + summary.native_nodes_full_cv?.toFixed(4), 'unique_delta=' + summary.unique_id_change_vs_original_percent.toFixed(3) + '%');
    }
  }
  validation.push({ task, source_sha256_matches_manifest: true, graph_queries: graphs.length,
    native_vertex_rows: expectedRaw, all_policies_preserve_every_query_once: true,
    all_fixed_policies_preserve_graph_batch_cardinality: true,
    length_sort_does_not_increase_padding: true, duration_seconds: (performance.now() - taskStarted) / 1000 });
  saveCSV('outer_summary.csv', outerRows); saveCSV('inner_padding_summary.csv', paddingRows);
  saveCSV('subgraph_padding_summary.csv', subgraphRows);
  fs.writeFileSync(path.join(OUT, 'validation.json'), JSON.stringify(validation, null, 2) + '\n');
}
fs.closeSync(batchFD);

const f = (x, digits = 2) => Number.isFinite(x) ? x.toFixed(digits) : 'n/a';
const lines = [
  '# 外层图batch均衡：六任务全测试流静态模拟', '',
  '本实验只读取已存子图ID和文本token长度，无GPU、无Transformer推理；全部结果为工作量/调度代理，不是耗时加速比。', '',
  '输入是TestSubgraph的82,884个测试item（seed=10001，2-hop，每hop最多100）；原生顶点行保留采样重复ID。文本长度来自11月12日逐顶点CSV，含项目模板和特殊token，截断至500。', '',
  '每个窗口至多8个graph batch；固定graph batch=4/16/128，保持窗口内每个query恰好出现一次。greedy_nodes按原生顶点行数降序，将图分配到未满且负载最小的批；greedy_tokens改用原生有效token总数。选定批内恢复原query顺序，避免把外层重排与内层长度排序混在一起。', '',
  'node_budget保留窗口内图顺序，以全流平均原生顶点数×名义graph batch为预算，最多2倍名义图数；会改变实际图数和batch数，单列呈现。', '',
  '每个图batch以原图ID去重（不是按字符串去重），首现顺序作为编码基线。对相同唯一ID集合，分别使用原顺序、64-token宽长度桶稳定排列、完整按长排序，再按encoder chunk=16/32/100切块，批内padding到最长。辅助文本、边、GNN特征行、跨batch Encode Table均未计入文本编码代理。', '',
  '## 固定图数、按顶点数均衡：对完整图batch的影响', '',
  'CV/P95排除末尾不足一个graph batch的尾批；唯一文本总量统计包含全部batch。唯一文本增加表示批间复用变差，是均衡的潜在代价。', '',
  '| Task | graph B | 顶点CV 原→均衡 | 顶点P95 原→均衡 | 唯一ID编码量变化 | 唯一token量变化 |',
  '|---|---:|---:|---:|---:|---:|',
];
for (const task of Object.keys(DATASETS)) for (const g of GRAPH_BATCHES) {
  const original = outerRows.find(r => r.task === task && r.graph_batch === g && r.outer_policy === 'original');
  const balanced = outerRows.find(r => r.task === task && r.graph_batch === g && r.outer_policy === 'window_greedy_nodes');
  lines.push(`| ${task} | ${g} | ${f(original.native_nodes_full_cv, 3)} → ${f(balanced.native_nodes_full_cv, 3)} | ${f(original.native_nodes_full_p95, 0)} → ${f(balanced.native_nodes_full_p95, 0)} | ${f(balanced.unique_id_change_vs_original_percent)}% | ${f(balanced.unique_token_change_vs_original_percent)}% |`);
}
lines.push('', '## 相同图batch内长度排序的额外工作量变化（encoder chunk=32）', '',
  '表中外层均衡本身已固定。这里只比较同一组唯一ID的原始顺序与按长排序，不改变图数、编码文本数或encoder调用次数。', '',
  '| Task | graph B | 外层策略 | 原顺序padding | 排序padding | 线性B·L减少 | Attention B·L²减少 | 总GEMM FLOPs代理减少 |',
  '|---|---:|---|---:|---:|---:|---:|---:|');
for (const task of Object.keys(DATASETS)) for (const g of [4, 128]) for (const policy of ['original', 'window_greedy_nodes']) {
  const orig = paddingRows.find(r => r.task === task && r.graph_batch === g && r.outer_policy === policy && r.encoder_chunk === 32 && r.inner_policy === 'original');
  const sorted = paddingRows.find(r => r.task === task && r.graph_batch === g && r.outer_policy === policy && r.encoder_chunk === 32 && r.inner_policy === 'length_sorted');
  lines.push(`| ${task} | ${g} | ${policy} | ${f(orig.padding_percent)}% | ${f(sorted.padding_percent)}% | ${f(sorted.padded_token_reduction_vs_original_percent)}% | ${f(sorted.quadratic_reduction_vs_original_percent)}% | ${f(sorted.gemm_flops_reduction_vs_original_percent)}% |`);
}
lines.push('', '## 文件和解释范围', '',
  '- `outer_summary.csv`：全部72种任务×graph batch×外层策略，含P50/P95/CV、原生顶点数、唯一ID/token/字符量、去重收益变化及预算策略实际图数。',
  '- `batch_metrics.csv`：每个批次的原生/辅助顶点行、唯一文本量、原始query索引，可复核组批；不保存或改写原图。',
  '- `inner_padding_summary.csv`：全部648种外层配置×encoder chunk×内层策略，保留累计token/二次工作/编码调用次数。',
  '- `subgraph_padding_summary.csv`：单子图、不去重、原顺序/长度桶/排序的54种静态对照。',
  '- `provenance.json`和`validation.json`：输入/代码hash、参数、验证断言和每任务完成情况。', '',
  '总GEMM代理为6×[(8D²+4DF)ΣB·Lmax +4DΣB·Lmax²]，D=768、F=3072；未计bias、norm、GELU、softmax、CPU排序/查表/分词或kernel效率。CV下降不等于总工作量下降，也不等于端到端加速。graph batch=128通常已经在统计上聚合了许多小图，有限窗口均衡能进一步压低波动，但若破坏跨图ID共现就可能多编码文本。', '',
  '按节点预算策略可能增加batch数。没有测GPU墙钟，也没有测GNN，所以不能把此模拟替代线上固定图batch的实际复测。11月23日子图seed与历史9月计时seed不同。缓存只按ID去重，文本相同但ID不同的进一步去重不在本实验范围。', '',
  '复跑：`bash run/transformer-speedup-lab/results/20261127_balance_validation/outer/launch.sh`（脚本本身由tmux后台调用，单核CPU8、nice19，无GPU）。', '',
);
fs.writeFileSync(path.join(OUT, 'report.md'), lines.join('\n'));
fs.writeFileSync(path.join(OUT, 'provenance.json'), JSON.stringify({
  started_at: started, finished_at: new Date().toISOString(),
  root: ROOT, node_version: process.version, script_sha256: hash(fs.readFileSync(fileURLToPath(import.meta.url))),
  parameters: { graph_batches: GRAPH_BATCHES, window_batches: WINDOW_BATCHES, encoder_chunks: CHUNKS,
    outer_policies: POLICIES, inner_policies: INNER, length_bucket_width: 64, max_length: 500,
    model_proxy: { layers: LAYERS, D, FFN, linear_coefficient: LINEAR_COEF, quadratic_coefficient: QUADRATIC_COEF },
    cpu_affinity_requested: '8', nice_requested: 19, gpu: false, graph_sampling: manifest.sampling,
    source_tokenizer_class: lengthManifest.tokenizer_class, source_tokenizer_sha256: lengthManifest.tokenizer_sha256 },
  sources: sourceHashes, output_rows: { outer_summary: outerRows.length, inner_padding_summary: paddingRows.length, subgraph_padding_summary: subgraphRows.length },
}, null, 2) + '\n');
fs.writeFileSync(path.join(OUT, 'state'), 'complete\n');
console.log('COMPLETE', JSON.stringify({ outer_rows: outerRows.length, inner_rows: paddingRows.length, subgraph_rows: subgraphRows.length }));
