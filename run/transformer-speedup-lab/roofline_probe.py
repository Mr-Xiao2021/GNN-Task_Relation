"""Profile eager DistilBERT operator shapes with NVTX and Nsight Compute."""
import argparse
from collections import Counter
import json
from contextlib import nullcontext
from pathlib import Path
import statistics


def main():
    import torch
    import torch.nn.functional as F
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--torch-trace", action="store_true")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.cuda.set_device(0)
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(1)
    shapes = {(100, 500), (100, 128), (100, 64)}
    if args.smoke:
        shapes = {(2, 64)}
    else:
        for path in args.results.glob("*.json"):
            data = json.loads(path.read_text())
            if "shape_histogram" not in data:
                continue
            counts = Counter({(x["B"], x["L"]): x["count"] for x in data["shape_histogram"]})
            shapes.update(shape for shape, _ in counts.most_common(2))
    results = []
    for b, l in sorted(shapes):
        d, h, f = 768, 12, 3072
        x = torch.randn(b, l, d, device="cuda")
        wq, wk, wv, wo = [torch.randn(d, d, device="cuda") for _ in range(4)]
        w1, w2 = torch.randn(f, d, device="cuda"), torch.randn(d, f, device="cuda")
        bias = torch.zeros(d, device="cuda")
        bias1 = torch.zeros(f, device="cuda")
        q = F.linear(x, wq, bias).view(b, l, h, d // h).transpose(1, 2) / 8
        k = F.linear(x, wk, bias).view(b, l, h, d // h).transpose(1, 2)
        v = F.linear(x, wv, bias).view(b, l, h, d // h).transpose(1, 2)
        scores = q @ k.transpose(2, 3)
        mask = torch.zeros(b, 1, 1, l, dtype=torch.bool, device="cuda").expand_as(scores)
        weights = F.softmax(scores, dim=-1)
        ctx = weights @ v
        merged = ctx.transpose(1, 2).contiguous().view(b, l, d)
        hidden = F.linear(x, w1, bias1)
        mask_value = torch.tensor(torch.finfo(scores.dtype).min)
        operations = {
            "qkv": lambda: (F.linear(x, wq, bias), F.linear(x, wk, bias), F.linear(x, wv, bias)),
            "qk": lambda: q @ k.transpose(2, 3),
            "mask": lambda: scores.masked_fill(mask, mask_value),
            "softmax": lambda: F.softmax(scores, dim=-1),
            "av": lambda: weights @ v,
            "layout": lambda: ctx.transpose(1, 2).contiguous().view(b, l, d),
            "o": lambda: F.linear(merged, wo, bias),
            "ffn1": lambda: F.linear(x, w1, bias1),
            "gelu": lambda: F.gelu(hidden),
            "ffn2": lambda: F.linear(hidden, w2, bias),
        }
        for op, fn in operations.items():
            for _ in range(5):
                value = fn()
            samples = []
            for _ in range(5):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                value = fn()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / 1000)
            results.append({"op": op, "B": b, "L": l, "seconds": statistics.median(samples)})
        torch.cuda.synchronize()
        capture = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
            torch.profiler.ProfilerActivity.CUDA]) if args.torch_trace else nullcontext()
        with capture as trace:
            torch.cuda.cudart().cudaProfilerStart()
            for op, fn in operations.items():
                label = f"{op}_B{b}_L{l}"
                torch.cuda.nvtx.range_push(label)
                with torch.profiler.record_function(label):
                    value = fn()
                torch.cuda.nvtx.range_pop()
            torch.cuda.synchronize()
            torch.cuda.cudart().cudaProfilerStop()
        if args.torch_trace:
            trace.export_chrome_trace(str(args.output.parent / f"torch_trace_B{b}_L{l}.json"))
        print(f"Completed operator probe B={b}, L={l}", flush=True)
        del value, operations, x, q, k, v, scores, weights, ctx, merged, hidden
        torch.cuda.empty_cache()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"precision": "high", "operator_timings": results}, indent=2) + "\n")


if __name__ == "__main__":
    main()
