"""Measure sustained GEMM, HBM copy and CPU bandwidth roofs outside inference."""
import argparse
import json
from pathlib import Path
import statistics
import time


def main():
    import torch
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.cuda.set_device(0)
    torch.manual_seed(1)
    result = {"device": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "source": "empirical microbenchmarks; independently measured, not inference"}
    for precision in ["highest", "high"]:
        torch.set_float32_matmul_precision(precision)
        points = []
        for n in [4096, 8192]:
            a = torch.randn(n, n, device="cuda")
            b = torch.randn_like(a)
            c = torch.empty_like(a)
            for _ in range(5):
                torch.mm(a, b, out=c)
            samples = []
            for _ in range(5):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    torch.mm(a, b, out=c)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / 1000 / 10)
            seconds = statistics.median(samples)
            points.append({"n": n, "seconds": seconds, "tflops": 2 * n**3 / seconds / 1e12})
            del a, b, c
        result[precision + "_gemm"] = points
        rectangular = []
        for m, k, n in [(50000, 768, 768), (50000, 768, 3072), (50000, 3072, 768)]:
            a = torch.randn(m, k, device="cuda")
            weight = torch.randn(n, k, device="cuda")
            bias = torch.zeros(n, device="cuda")
            c = torch.empty(m, n, device="cuda")
            for _ in range(5):
                torch.addmm(bias, a, weight.t(), out=c)
            samples = []
            for _ in range(5):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(10):
                    torch.addmm(bias, a, weight.t(), out=c)
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end) / 1000 / 10)
            seconds = statistics.median(samples)
            rectangular.append({"m": m, "k": k, "n": n, "seconds": seconds,
                                "tflops": 2 * m * k * n / seconds / 1e12})
            del a, weight, bias, c
        result[precision + "_rect_gemm"] = rectangular
    points = []
    for size in [64 * 1024**2, 256 * 1024**2]:
        a = torch.ones(size, device="cuda", dtype=torch.uint8)
        b = torch.empty_like(a)
        for _ in range(5):
            b.copy_(a)
        samples = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(20):
                b.copy_(a)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) / 1000 / 20)
        seconds = statistics.median(samples)
        points.append({"bytes_per_tensor": size, "seconds": seconds,
                       "bandwidth_TB_s": 2 * size / seconds / 1e12})
        del a, b
    result["hbm_copy"] = points
    # Same-process CPU tensor copy roof, with data exceeding LLC.
    a = torch.ones(256 * 1024**2, dtype=torch.uint8)
    b = torch.empty_like(a)
    cpu = []
    for threads in [1, 8, torch.get_num_threads()]:
        torch.set_num_threads(threads)
        for _ in range(3):
            b.copy_(a)
        samples = []
        for _ in range(5):
            started = time.perf_counter()
            for _ in range(10):
                b.copy_(a)
            samples.append((time.perf_counter() - started) / 10)
        cpu.append({"threads": threads, "GB_s": 2 * a.numel() / statistics.median(samples) / 1e9})
    result["cpu_copy"] = cpu
    result["empirical_fp32_tflops"] = max(x["tflops"] for x in result["highest_gemm"] + result["highest_rect_gemm"])
    result["empirical_tf32_tflops"] = max(x["tflops"] for x in result["high_gemm"] + result["high_rect_gemm"])
    result["empirical_hbm_TB_s"] = max(x["bandwidth_TB_s"] for x in result["hbm_copy"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
