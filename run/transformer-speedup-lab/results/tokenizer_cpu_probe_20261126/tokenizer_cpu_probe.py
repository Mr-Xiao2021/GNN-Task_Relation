"""CPU-only diagnostic; preserve original batch-100 token IDs and masks."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone, timedelta
import gc
import json
import os
from pathlib import Path
import statistics
import time

os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('TRANSFORMERS_OFFLINE', '1')
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'true')
os.environ.setdefault('RAYON_NUM_THREADS', '8')
os.environ.setdefault('CUDA_VISIBLE_DEVICES', '')
import torch
from transformers import AutoTokenizer
from transformers.tokenization_utils_base import BatchEncoding

ROOT = Path('/data1/xxr_data/GNN/GNN-Task_Relation')
KWARGS = dict(padding='longest', truncation=True, max_length=500)

def groups(value):
    if isinstance(value, str):
        yield [value]
    elif len(value):
        if isinstance(value[0], str):
            yield value
        else:
            for child in value:
                yield from groups(child)

def sample_texts(dataset):
    value = torch.load(ROOT / f'cache_data/{dataset}/ST/processed/texts.pkl', map_location='cpu')
    largest = max(groups(value), key=len)
    full_batches = len(largest) // 100
    indices = [round(i * (full_batches - 1) / 9) for i in range(10)]
    return [str(text) for batch in indices for text in largest[100*batch:100*(batch+1)]]

def run(tokenizer, texts, mode):
    output = []
    if mode in ('cpu_batch1000_then_pad100', 'cpu_batch100_then_pad100'):
        cpu_batch_size = 1000 if mode == 'cpu_batch1000_then_pad100' else 100
        for outer in range(0, len(texts), cpu_batch_size):
            encoded = tokenizer(texts[outer:outer+cpu_batch_size], padding=False, truncation=True, max_length=500, return_tensors=None)
            for start in range(0, len(encoded['input_ids']), 100):
                part = {key: values[start:start+100] for key, values in encoded.items()}
                batch = tokenizer.pad(part, padding='longest', return_tensors='np')
                output.append({key: torch.from_numpy(value) for key, value in batch.items()})
    else:
        for start in range(0, len(texts), 100):
            if mode == 'pt':
                output.append(tokenizer(texts[start:start+100], return_tensors='pt', **KWARGS))
            elif mode == 'np_then_from_numpy':
                batch = tokenizer(texts[start:start+100], return_tensors='np', **KWARGS)
                output.append({key: torch.from_numpy(value) for key, value in batch.items()})
            else:
                raise ValueError(mode)
    return output

def equal(left, right):
    return len(left) == len(right) and all(a.keys() == b.keys() and all(a[k].dtype == b[k].dtype and a[k].device == b[k].device and torch.equal(a[k], b[k]) for k in a) for a,b in zip(left,right))

@contextmanager
def detail(tokenizer):
    phases = dict(rust_encode_batch=0., python_extract_ids_masks=0., tensor_conversion=0.)
    backend = tokenizer._tokenizer
    convert = tokenizer._convert_encoding
    tensor_convert = BatchEncoding.convert_to_tensors
    class Backend:
        def __getattr__(self, name):
            return getattr(backend, name)
        def encode_batch(self, *args, **kwargs):
            begin = time.perf_counter()
            result = backend.encode_batch(*args, **kwargs)
            phases['rust_encode_batch'] += time.perf_counter() - begin
            return result
    def convert_encoding(*args, **kwargs):
        begin = time.perf_counter()
        result = convert(*args, **kwargs)
        phases['python_extract_ids_masks'] += time.perf_counter() - begin
        return result
    def convert_tensors(self, *args, **kwargs):
        begin = time.perf_counter()
        result = tensor_convert(self, *args, **kwargs)
        phases['tensor_conversion'] += time.perf_counter() - begin
        return result
    tokenizer._tokenizer = Backend()
    tokenizer._convert_encoding = convert_encoding
    BatchEncoding.convert_to_tensors = convert_tensors
    try:
        yield phases
    finally:
        tokenizer._tokenizer = backend
        tokenizer._convert_encoding = convert
        BatchEncoding.convert_to_tensors = tensor_convert

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(64)
    tok = AutoTokenizer.from_pretrained('sentence-transformers/multi-qa-distilbert-cos-v1', cache_dir=str(ROOT/'cache_data/model'), add_eos_token=True, local_files_only=True)
    report = dict(completed_at=datetime.now(timezone(timedelta(hours=8))).isoformat(), tokenizer_type=str(type(tok)), is_fast=tok.is_fast, rayon_threads=os.environ['RAYON_NUM_THREADS'], torch_threads=torch.get_num_threads(), gpu_used=False, repeats=5, samples_per_corpus=1000, batch_size=100, max_length=500, note='CPU-only isolated sample; not a replacement for historical full Encode timings. Rust section includes Rust padding/truncation; Python tensor phase includes BatchEncoding conversion.', corpora={})
    for corpus in ['Cora', 'Pubmed', 'arxiv', 'WN18RR']:
        texts = sample_texts(corpus)
        reference = run(tok,texts,'pt')
        modes = ['pt','np_then_from_numpy','cpu_batch100_then_pad100','cpu_batch1000_then_pad100']
        samples = {mode: [] for mode in modes}
        for mode in modes:
            result = run(tok,texts,mode)
            assert equal(reference,result), (corpus,mode)
            del result
        phases_samples = []
        all_modes = modes + ['detail']
        for repeat in range(5):
            offset = repeat % len(all_modes)
            order = all_modes[offset:] + all_modes[:offset]
            for mode in order:
                gc.collect()
                if mode == 'detail':
                    with detail(tok) as phases:
                        begin = time.perf_counter()
                        result = run(tok,texts,'pt')
                        total = time.perf_counter()-begin
                    assert equal(reference,result)
                    phases['total'] = total
                    phases['remaining_wrapper'] = total - sum(value for key,value in phases.items() if key != 'total')
                    phases_samples.append(phases)
                else:
                    begin = time.perf_counter()
                    result = run(tok,texts,mode)
                    samples[mode].append(time.perf_counter()-begin)
                del result
        medians = {mode: statistics.median(values) for mode,values in samples.items()}
        phases_median = {key:statistics.median(row[key] for row in phases_samples) for key in phases_samples[0]}
        data = dict(texts=len(texts), characters=sum(map(len,texts)), padded_slots=sum(batch['input_ids'].numel() for batch in reference), output_bitwise_equal=True, samples_seconds=samples, median_seconds=medians, speedup={mode: medians['pt']/value for mode,value in medians.items()}, phases_samples_seconds=phases_samples, phases_median_seconds=phases_median)
        report['corpora'][corpus] = data
        print(corpus,json.dumps(data),flush=True)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print('OUTPUT',args.output,flush=True)

if __name__ == '__main__':
    main()
