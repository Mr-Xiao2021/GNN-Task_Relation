"""Measure complete Encode wall time using the online benchmark's fixed graphs."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'outer_gpu/tools'))
from benchmark import build_model, online, torch

MODES = ('original_pt', 'char_sorted_pt', 'char_sorted_bulk_np')
REPEATS = 3
RAW = HERE / 'raw'
ONLINE = HERE.parent / 'online'


def encode(model, texts, mode):
    if mode == 'original_pt':
        return model._encode_texts(texts)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    inverse = [0] * len(texts)
    for pos, idx in enumerate(order):
        inverse[idx] = pos
    arranged = [texts[idx] for idx in order]
    outputs = []
    for tokens in online.token_batches(model.llm_model.tokenizer, arranged, mode, model.text_batch_size):
        tokens = {key: value.to('cuda:0') for key, value in tokens.items()}
        # Production _encode_texts calls eval on the frozen encoder per chunk.
        model.llm_model.eval()
        features, _ = model.llm_model.encode(tokens, pooling=True)
        outputs.append(features)
    return torch.cat(outputs)[torch.tensor(inverse, device='cuda:0')]


def execute(model, source, mode):
    batch = copy.deepcopy(source).to('cuda:0')
    torch.cuda.synchronize()
    start = time.perf_counter()
    texts, mapping, n = model._prepare_graph_texts(batch)
    features = encode(model, texts, mode)
    model._restore_graph_text_features(batch, features, mapping, n)
    torch.cuda.synchronize()
    encoded = time.perf_counter()
    logits = online.BinGraphModel.forward(model, batch)
    torch.cuda.synchronize()
    return encoded - start, time.perf_counter() - encoded, logits.reshape(batch.num_graphs, -1).cpu()


def compare(base, candidate):
    report = online.compare(base, candidate)
    base_pred = base.argmax(1)
    pred = candidate.argmax(1)
    report['prediction_changes'] = (base_pred != pred).nonzero().flatten().tolist()
    report['exact_logits'] = torch.equal(base, candidate)
    return report


def run(task):
    path = ONLINE / f'{task}_fixed_inputs.pt'
    fixed = online.load(path)
    batches = fixed['batches']
    assert [b.num_graphs for b in batches] == [8] * 4
    model, checkpoint = build_model(task)
    old = online.load(ONLINE / f'{task}_outputs.pt')['mode_logits']
    reference = {m: torch.cat(old[m]).reshape(32, -1) for m in MODES}
    records = []
    outputs = {mode:[] for mode in MODES}
    labels = torch.cat([b.y for b in batches]).reshape(-1).long()
    assert len(labels) == 32
    with torch.inference_mode():
        for mode in MODES:
            for batch in batches:
                execute(model, batch, mode)
        for rep in range(REPEATS):
            for mode in MODES[rep:] + MODES[:rep]:
                logits = []
                for idx, batch in enumerate(batches):
                    elapsed, gnn_s, out = execute(model, batch, mode)
                    records.append(dict(mode=mode, repeat=rep, batch=idx, encode_s=elapsed, gnn_s=gnn_s))
                    logits.append(out)
                outputs[mode].append(torch.cat(logits))
            print(task, 'repeat', rep + 1, flush=True)
    torch.save(outputs, RAW / f'{task}_outputs.pt')
    by_mode = {}
    for mode in MODES:
        runs = [sum(row['encode_s'] for row in records if row['mode']==mode and row['repeat']==r)
                for r in range(REPEATS)]
        by_mode[mode] = dict(encode_s=statistics.median(runs), sum_by_repeat_s=runs,
                             comparisons_vs_original=[compare(a,b) for a,b in zip(outputs['original_pt'],outputs[mode])],
                             comparisons_vs_online_original=[compare(reference['original_pt'],x) for x in outputs[mode]],
                             comparisons_vs_online_same_mode=[compare(reference[mode],x) for x in outputs[mode]],
                             accuracy_by_repeat=[(x.argmax(1)==labels).float().mean().item() for x in outputs[mode]])
    for mode in MODES:
        by_mode[mode]['speedup'] = by_mode['original_pt']['encode_s'] / by_mode[mode]['encode_s']
    report = dict(task=task, status='complete', source=str(path.relative_to(online.ROOT)),
                  source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  dataset_indices=fixed['dataset_indices'], checkpoint=checkpoint, graph_batch=8,
                  text_batch=model.text_batch_size, max_length=model.llm_model.max_length,
                  device=torch.cuda.get_device_name(), cpu_affinity=sorted(os.sched_getaffinity(0)),
                  rayon_threads=os.environ.get('RAYON_NUM_THREADS'), dtype=str(next(model.parameters()).dtype),
                  matmul_precision=torch.get_float32_matmul_precision(), records=records, by_mode=by_mode)
    (RAW/f'{task}.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task')
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    run(parser.parse_args().task)
