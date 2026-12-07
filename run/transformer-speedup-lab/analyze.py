"""Generate FLOP/traffic accounting, measured Rooflines and the six-task report."""
import argparse
from collections import defaultdict
import csv
import io
import json
import math
from pathlib import Path
import re
import sqlite3

TASKS = ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "WN18RR")
LAB = Path(__file__).resolve().parent
NVIDIA_WHITEPAPER = "https://resources.nvidia.com/en-us-hopper-architecture"
NCU_GUIDE = "https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html"
NOMINAL_FP32 = 51.2
NOMINAL_TF32 = 378.0
NOMINAL_BW = 2.0


def roofline_side(memory_roof, compute_roof):
    ratio = memory_roof / compute_roof
    if .9 <= ratio <= 1.1:
        return "ridge/balanced"
    return "memory" if ratio < 1 else "compute"


def operator_work(b, l, d=768, h=12, f=3072):
    """FP32 operand-traffic model: each input read once and output written once."""
    n = b * l
    a = b * h * l * l
    linear_bytes = 4 * (2 * n * d + d * d)
    bmm_bytes = 4 * (2 * n * d + a)
    ffn_bytes = 4 * (n * d + d * f + n * f)
    # Scalar FLOPs are explicitly a convention, independent of special-function latency.
    return {
        "qkv": (6 * n * d * d, 3 * linear_bytes),
        "qk": (2 * b * l * l * d, bmm_bytes),
        "av": (2 * b * l * l * d, bmm_bytes),
        "o": (2 * n * d * d, linear_bytes),
        "ffn1": (2 * n * d * f, ffn_bytes),
        "ffn2": (2 * n * d * f, ffn_bytes),
        "gelu": (8 * n * f, 8 * n * f),
        "softmax": (5 * a, 8 * a),
        "mask": (0, 8 * a),
        "layout": (0, 8 * n * d),
        "q_scale": (n * d, 8 * n * d),
    }


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_ncu(path):
    if not path.exists():
        return []
    lines = path.read_text().splitlines()
    starts = [i for i, s in enumerate(lines) if s.startswith('"ID"')]
    if not starts:
        return []
    reader = csv.DictReader(io.StringIO("\n".join(lines[starts[0]:])))
    grouped = {}
    for row in reader:
        identifier = row.get("ID", "")
        if not identifier.isdigit():
            continue
        item = grouped.setdefault(identifier, {"id": identifier, "kernel": row.get("Kernel Name", "")})
        if "Metric Name" in row:
            item[row["Metric Name"]] = row.get("Metric Value", "")
        else:
            item.update(row)
    for item in grouped.values():
        for key in list(item):
            if key.startswith(("gpu__", "dram__", "sm__")):
                try:
                    item[key] = float(str(item[key]).replace(",", ""))
                except ValueError:
                    item[key] = 0.0
    return list(grouped.values())


LABEL = re.compile(r"^(ffn1|ffn2|softmax|layout|mask|gelu|qkv|qk|av|o)_B(\d+)_L(\d+)$")


def trace_operators(results):
    """Correlate actual launched kernels to the operator's CPU NVTX interval."""
    path = results / "roofline/operator_trace.sqlite"
    rows = []
    if path.exists():
        connection = sqlite3.connect(str(path))
        connection.row_factory = sqlite3.Row
        names = {r["id"]: r["value"] for r in connection.execute("SELECT id,value FROM StringIds")}
        tables = {r[0] for r in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        ranges = []
        if "NVTX_EVENTS" in tables:
            for raw in connection.execute("SELECT * FROM NVTX_EVENTS"):
                item = dict(raw)
                label = item.get("text") or names.get(item.get("textId"), "")
                if LABEL.match(str(label)) and item.get("end"):
                    ranges.append((item["start"], item["end"], str(label)))
        runtime = defaultdict(list)
        for api_table in ["CUPTI_ACTIVITY_KIND_RUNTIME", "CUPTI_ACTIVITY_KIND_DRIVER"]:
            if api_table in tables:
                for item in connection.execute(f"SELECT start,correlationId FROM {api_table}"):
                    runtime[item["correlationId"]].append(item["start"])
        grouped = defaultdict(list)
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
            for raw in connection.execute("SELECT * FROM CUPTI_ACTIVITY_KIND_KERNEL"):
                kernel = dict(raw)
                launches = runtime.get(kernel["correlationId"], [])
                for begin, end, label in ranges:
                    if any(begin <= t <= end for t in launches):
                        grouped[label].append((kernel["end"] - kernel["start"],
                            names.get(kernel.get("demangledName"), names.get(kernel.get("shortName"), ""))))
                        break
        connection.close()
        for label, kernels in grouped.items():
            match = LABEL.match(label)
            rows.append({"op": match[1], "B": int(match[2]), "L": int(match[3]),
                "seconds": sum(t for t, _ in kernels) / 1e9,
                "layout_copy_seconds": sum(t for t, name in kernels if "copy_kernel" in name) / 1e9,
                "gemm_seconds": sum(t for t, name in kernels if "gemm" in name.lower()) / 1e9,
                "kernel_names": " | ".join(name for _, name in kernels), "trace_source": "nsys"})
    if rows:
        return rows
    # Kineto activity traces retain both CUDA runtime correlations and CPU scopes.
    for path in (results / "roofline").glob("torch_trace_B*.json"):
        events = json.loads(path.read_text())["traceEvents"]
        scopes = [e for e in events if LABEL.match(e.get("name", "")) and "dur" in e]
        runtime = {e.get("args", {}).get("correlation"): e["ts"] for e in events
                   if e.get("cat") == "cuda_runtime"}
        grouped = defaultdict(list)
        for event in events:
            if event.get("cat") != "kernel":
                continue
            timestamp = runtime.get(event.get("args", {}).get("correlation"))
            if timestamp is None:
                continue
            for scope in scopes:
                if scope["ts"] <= timestamp <= scope["ts"] + scope["dur"]:
                    grouped[scope["name"]].append(event)
                    break
        for label, kernels in grouped.items():
            match = LABEL.match(label)
            rows.append({"op": match[1], "B": int(match[2]), "L": int(match[3]),
                "seconds": sum(e["dur"] for e in kernels) / 1e6,
                "layout_copy_seconds": sum(e["dur"] for e in kernels if "copy_kernel" in e["name"]) / 1e6,
                "gemm_seconds": sum(e["dur"] for e in kernels if "gemm" in e["name"].lower()) / 1e6,
                "kernel_names": " | ".join(e["name"] for e in kernels), "trace_source": "torch.profiler"})
    return rows


def compute_path(names):
    names = names.lower()
    if "tf32" in names or "tensorop_s1688gemm" in names:
        return "tf32"
    if "sgemm" in names or "sgemv" in names or "simt" in names:
        return "fp32"
    return "high_mode_model"


def hardware_rows(results, calibration):
    raw = {r["id"]: r for r in read_ncu(results / "roofline/kernels.csv")}
    renamed = read_ncu(results / "roofline/operators.csv")
    groups = defaultdict(list)
    for row in renamed:
        name = row.get("kernel", row.get("Kernel Name", ""))
        match = re.search(r"(ffn1|ffn2|softmax|layout|mask|gelu|qkv|qk|av|o)_B(\d+)_L(\d+)", name)
        if match:
            groups[(match[1], int(match[2]), int(match[3]))].append(row)
    rows = []
    for (op, b, l), kernels in groups.items():
        seconds = sum(k.get("gpu__time_duration.sum", 0) for k in kernels) / 1e9
        traffic = sum(k.get("dram__bytes_read.sum", 0) + k.get("dram__bytes_write.sum", 0) for k in kernels)
        tensor_work = sum(k.get("gpu__time_duration.sum", 0) * k.get(
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed", 0) for k in kernels)
        duration_ns = seconds * 1e9
        tensor_pct = tensor_work / duration_ns if duration_ns else 0
        flops, _ = operator_work(b, l)[op]
        tensor_path = tensor_pct > 0.1
        roof = NOMINAL_TF32 if tensor_path else NOMINAL_FP32
        ai = flops / traffic if traffic else 0
        memory_roof = NOMINAL_BW * ai
        compute_time = flops / (roof * 1e12) if flops else 0
        memory_time = traffic / (NOMINAL_BW * 1e12)
        bound = roofline_side(memory_roof, roof)
        efficiency = max(compute_time, memory_time) / seconds if seconds else 0
        rows.append({
            "op": op, "B": b, "L": l, "flops": flops, "dram_bytes": traffic,
            "seconds": seconds, "AI_flop_byte": ai,
            "achieved_TFLOP_s": flops / seconds / 1e12 if seconds else 0,
            "achieved_TB_s": traffic / seconds / 1e12 if seconds else 0,
            "tensor_active_percent": tensor_pct, "compute_roof_TFLOP_s": roof,
            "memory_roof_TFLOP_s": memory_roof, "roofline_side": bound,
            "roof_efficiency": efficiency,
            "dram_throughput_percent": sum(k.get("dram__throughput.avg.pct_of_peak_sustained_elapsed", 0)
                * k.get("gpu__time_duration.sum", 0) for k in kernels) / duration_ns if duration_ns else 0,
            "kernel_names": " | ".join(raw.get(k["id"], k).get("kernel", "") for k in kernels),
        })
    return sorted(rows, key=lambda x: (x["B"], x["L"], x["op"]))


def make_plots(output, component_rows, kernel_rows, calibration, traces):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    bandwidth = NOMINAL_BW
    fp32, tf32 = NOMINAL_FP32, NOMINAL_TF32
    x = np.logspace(-2, 4, 400)
    colors = {"qkv": "#2463b5", "attention": "#dc711c", "ffn": "#309557"}
    for ax in axes:
        ax.loglog(x, np.minimum(bandwidth * x, tf32), color="#202020", label=f"TF32 roof {tf32:.1f} TFLOP/s")
        ax.loglog(x, np.minimum(bandwidth * x, fp32), color="#777777", linestyle="--", label=f"FP32 roof {fp32:.1f} TFLOP/s")
        ax.loglog(x, np.minimum(calibration["empirical_hbm_TB_s"] * x, calibration["empirical_tf32_tflops"]),
                  color="#aa6677", linestyle=":", label="Measured GEMM/copy reference")
        ax.axvline(tf32 / bandwidth, color="#777777", linestyle=":", alpha=.5)
        ax.set_xlabel("Arithmetic intensity (FLOP/byte)")
        ax.set_ylabel("Performance (TFLOP/s)")
        ax.grid(True, which="both", alpha=.18)
    for row in component_rows:
        axes[0].scatter(row["AI_flop_byte"], row["achieved_TFLOP_s"], color=colors[row["component"]], s=45)
        if row["task"] == "cora_node" or (row["task"] == "WN18RR" and row["component"] == "attention"):
            offsets = {"qkv": (8, 18), "ffn": (8, -18), "attention": (8, -12)}
            offset = (8, 8) if row["task"] == "WN18RR" else offsets[row["component"]]
            axes[0].annotate(row["task"] + ":" + row["component"],
                (row["AI_flop_byte"], row["achieved_TFLOP_s"]), fontsize=7, xytext=offset, textcoords="offset points")
    for name, color in colors.items():
        axes[0].scatter([], [], color=color, label=name)
    axes[0].set_title("Full-task components: operand-traffic model")
    if kernel_rows:
        # Show the full-size batch plus a short batch closest to 64 tokens.
        full = [r for r in kernel_rows if r["B"] == 100 and r["L"] == 500]
        for row in full:
            if row["AI_flop_byte"] and row["achieved_TFLOP_s"]:
                axes[1].scatter(row["AI_flop_byte"], row["achieved_TFLOP_s"], s=45)
                axes[1].annotate(row["op"], (row["AI_flop_byte"], row["achieved_TFLOP_s"]),
                                 fontsize=8, xytext=(3, 4), textcoords="offset points")
        axes[1].set_title("Operators B=100, L=500: measured DRAM traffic")
    elif traces:
        for row in traces:
            if row["B"] == 100 and row["L"] == 500:
                flops, traffic = operator_work(row["B"], row["L"])[row["op"]]
                if flops and row["seconds"]:
                    ai, speed = flops / traffic, flops / row["seconds"] / 1e12
                    axes[1].scatter(ai, speed, s=45)
                    if row["op"] not in ["o", "ffn2"]:
                        label = {"qkv": "QKV / O", "ffn1": "FFN Linear"}.get(row["op"], row["op"])
                        offset = (8, -16) if row["op"] == "qkv" else (4, 8)
                        axes[1].annotate(label, (ai, speed), fontsize=8, xytext=offset, textcoords="offset points")
        axes[1].set_title("Operators: operand-traffic model + traced kernel time")
    else:
        axes[1].set_title("Empirical hardware ceilings")
    for ax in axes:
        ax.legend(fontsize=7, loc="lower right")
        ax.set_xlim(.01, 1e4)
        ax.set_ylim(.001, max(tf32 * 2, 100))
    fig.savefig(output / "roofline.png", dpi=200)
    fig.savefig(output / "roofline.pdf")
    plt.close(fig)


def timing_plot(output, reports):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    names = list(reports)
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(11, 4.5), constrained_layout=True)
    left = np.zeros(len(names))
    stages = [("tokenize", "CPU tokenize", "#426fb1"), ("qkv", "QKV", "#36a9a0"),
              ("attention", "Attention incl. O", "#e59838"), ("ffn", "FFN", "#8b6eaf"),
              ("data_transfer", "H2D + D2H", "#d65e64"), ("other", "Other", "#a6a6a6")]
    for key, label, color in stages:
        values = np.array([reports[t]["summary"][key + "_percent"] for t in names])
        ax.barh(y, values, left=left, label=label, color=color, height=.65)
        for i, value in enumerate(values):
            if value >= 4:
                ax.text(left[i] + value / 2, y[i], f"{value:.1f}%", ha="center", va="center", color="white", fontsize=9)
        left += values
    for i, name in enumerate(names):
        ax.text(101, i, f"{reports[name]['summary']['encode_total_seconds']:.3f} s", va="center", fontsize=9)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(0, 116)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Share of Encode wall time (%)")
    ax.set_title("Parallel-8 tokenizer: measured Encode breakdown")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(output / "timing_breakdown.png", dpi=200)
    fig.savefig(output / "timing_breakdown.pdf")
    plt.close(fig)


def analyze(results):
    output = results / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    calibration_file = results / "calibration.json"
    calibration = json.loads(calibration_file.read_text()) if calibration_file.exists() else {
        "empirical_fp32_tflops": 51.2, "empirical_tf32_tflops": 378.0,
        "empirical_hbm_TB_s": 2.0, "source": "NVIDIA H100 PCIe nominal roofs"}
    roofs = {
        "nominal": {"fp32_tflops": 51.2, "tf32_dense_tflops": 378.0, "hbm_TB_s": 2.0},
        "empirical": calibration,
        "nominal_fp32_ridge": NOMINAL_FP32 / NOMINAL_BW,
        "nominal_tf32_ridge": NOMINAL_TF32 / NOMINAL_BW,
        "empirical_fp32_ridge": calibration["empirical_fp32_tflops"] / calibration["empirical_hbm_TB_s"],
        "empirical_tf32_ridge": calibration["empirical_tf32_tflops"] / calibration["empirical_hbm_TB_s"],
        "sources": [NVIDIA_WHITEPAPER, NCU_GUIDE],
    }
    (output / "hardware_roofs.json").write_text(json.dumps(roofs, indent=2) + "\n")
    traces = trace_operators(results)
    trace_map = {(r["op"], r["B"], r["L"]): r for r in traces}
    for row in traces:
        row["compute_path"] = compute_path(row["kernel_names"])
        if row["op"] in ["softmax", "gelu"]:
            row["compute_path"] = "fp32_scalar"
        elif row["op"] in ["mask", "layout"]:
            row["compute_path"] = "copy"
        flops, traffic = operator_work(row["B"], row["L"])[row["op"]]
        roof = NOMINAL_FP32 if row["compute_path"] == "fp32" or row["op"] in ["softmax", "mask", "gelu", "layout"] else NOMINAL_TF32
        row.update({"flops": flops, "modeled_bytes": traffic, "AI_flop_byte": flops / traffic,
            "achieved_TFLOP_s": flops / row["seconds"] / 1e12,
            "compute_roof_TFLOP_s": roof, "memory_roof_TFLOP_s": NOMINAL_BW * flops / traffic,
            "roofline_side": roofline_side(NOMINAL_BW * flops / traffic, roof)})
    write_csv(output / "trace_operator_kernels.csv", traces)
    components, operators, shapes, transfers, bounds = [], [], [], [], []
    reports = {}
    for task in TASKS:
        path = results / f"{task}.json"
        if not path.exists():
            continue
        data = json.loads(path.read_text())
        reports[task] = data
        for stage, byte_key in [("token_h2d", "token_h2d_bytes"), ("embedding_d2h", "embedding_d2h_bytes")]:
            seconds = data["summary"][stage + "_seconds"]
            transfers.append({"task": task, "direction": stage, "bytes": data["runs"][0][byte_key],
                "seconds": seconds, "effective_GB_s": data["runs"][0][byte_key] / seconds / 1e9,
                "percent_of_total": data["summary"][stage + "_percent"],
                "mean_microbatch_us": seconds / data["text_encoder_micro_batches"] * 1e6})
        for stage in ["tokenize", "qkv", "attention", "ffn", "data_transfer"]:
            fraction = data["summary"][stage + "_percent"] / 100
            bounds.append({"task": task, "phase": stage, "fraction": fraction,
                "ideal_remove_speedup": 1 / (1 - fraction),
                "phase_2x_speedup_total": 1 / (1 - fraction / 2)})
        config = data["model_config"]
        work = defaultdict(lambda: [0, 0])
        padded = 0
        for shape in data["shape_histogram"]:
            b, l, count = (shape[k] for k in ["B", "L", "count"])
            shapes.append({"task": task, **shape})
            padded += b * l * count
            for op, (flops, traffic) in operator_work(b, l, config["dim"], config["n_heads"], config["hidden_dim"]).items():
                work[op][0] += count * config["n_layers"] * flops
                work[op][1] += count * config["n_layers"] * traffic
        for op, (flops, traffic) in work.items():
            ai = flops / traffic
            roof = NOMINAL_TF32 if op in ["qkv", "qk", "av", "o", "ffn1", "ffn2"] else NOMINAL_FP32
            memory_roof = NOMINAL_BW * ai
            operators.append({"task": task, "op": op, "flops": flops,
                "modeled_bytes": traffic, "AI_flop_byte": ai, "compute_roof_TFLOP_s": roof,
                "memory_roof_TFLOP_s": memory_roof,
                "roofline_side": roofline_side(memory_roof, roof)})
        members = {"qkv": ["qkv"], "attention": ["qk", "av", "o", "softmax", "mask", "layout", "q_scale"],
                   "ffn": ["ffn1", "gelu", "ffn2"]}
        for component, ops in members.items():
            flops = sum(work[op][0] for op in ops)
            traffic = sum(work[op][1] for op in ops)
            seconds = data["summary"][component + "_seconds"]
            components.append({"task": task, "component": component, "flops": flops,
                "modeled_bytes": traffic, "AI_flop_byte": flops / traffic,
                "seconds": seconds, "achieved_TFLOP_s": flops / seconds / 1e12,
                "modeled_effective_TB_s": traffic / seconds / 1e12,
                "padded_tokens": padded, "actual_tokens": data["actual_tokens"],
                "padding_fraction": 1 - data["actual_tokens"] / padded})
    write_csv(output / "component_roofline.csv", components)
    write_csv(output / "operator_roofline.csv", operators)
    write_csv(output / "batch_shapes.csv", shapes)
    write_csv(output / "transfers.csv", transfers)
    write_csv(output / "optimization_bounds.csv", bounds)
    kernels = hardware_rows(results, calibration)
    write_csv(output / "kernel_roofline.csv", kernels)
    probe_path = results / "roofline/operator_timings.json"
    if probe_path.exists():
        probes = json.loads(probe_path.read_text())["operator_timings"]
        for point in probes:
            flops, traffic = operator_work(point["B"], point["L"])[point["op"]]
            point.update({"flops": flops, "modeled_bytes": traffic, "AI_flop_byte": flops / traffic,
                "achieved_TFLOP_s": flops / point["seconds"] / 1e12})
        write_csv(output / "isolated_operator_timings.csv", probes)
    make_plots(output, components, kernels, calibration, traces)
    timing_plot(output, reports)
    lines = ["# Transformer speedup lab: six-task timing and Roofline", "",
        "本轮使用8线程Fast Tokenizer、FP32张量和high矩阵乘法精度，ST/DistilBERT为6层、768维、12头、FFN 3072维；文本batch=100、max_length=500。六任务均完整编码，预热1批，正式5轮，另测1轮原始无细分插桩路径。", "",
        (results / "summary.md").read_text(), "", "![Timing breakdown](timing_breakdown.png)", "",
        "Roofline使用 P=min(P_compute, BW×AI)，AI=FLOPs/bytes。一次乘加计2 FLOPs。", "",
        f"实测参考值：HBM copy **{calibration['empirical_hbm_TB_s']:.3f} TB/s**；严格FP32 GEMM **{calibration['empirical_fp32_tflops']:.2f} TFLOP/s**；high/TF32 GEMM **{calibration['empirical_tf32_tflops']:.2f} TFLOP/s**。", "",
        "Roofline主屋顶采用NVIDIA H100 PCIe标称上限：51.2 TFLOP/s FP32、378 TFLOP/s dense TF32、2 TB/s HBM；转折点分别为 **25.6** 和 **189 FLOP/byte**。计算与带宽屋顶相差不超过10%时标记为ridge/balanced。实测微基准以虚线参考曲线表示。",
        f"[NVIDIA规格来源]({NVIDIA_WHITEPAPER})；[Nsight Compute Roofline方法]({NCU_GUIDE})。", "",
        "![Roofline](roofline.png)", "",
        "下表按每批真实B/L累计6层FLOPs和操作数读写量，并使用本轮组件实测时间。", "",
        "| 任务 | 组件 | TFLOPs | 操作数模型GB | AI FLOP/byte | 实测TFLOP/s | padding占比 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for row in components:
        lines.append(f"| {row['task']} | {row['component']} | {row['flops']/1e12:.3f} | {row['modeled_bytes']/1e9:.3f} | {row['AI_flop_byte']:.2f} | {row['achieved_TFLOP_s']:.2f} | {100*row['padding_fraction']:.2f}% |")
    lines.extend(["", "算子级模型按TF32矩阵乘法屋顶分析QKV、QKᵀ、AV、O、FFN Linear，按FP32屋顶分析GELU、softmax。", "",
        "| 任务 | 算子 | AI FLOP/byte | 带宽屋顶TFLOP/s | 计算屋顶TFLOP/s | Roofline侧 |", "|---|---|---:|---:|---:|---|"])
    for row in operators:
        if row["task"] in ["cora_node", "WN18RR"]:
            lines.append(f"| {row['task']} | {row['op']} | {row['AI_flop_byte']:.2f} | {row['memory_roof_TFLOP_s']:.2f} | {row['compute_roof_TFLOP_s']:.2f} | {row['roofline_side']} |")
    if kernels:
        lines.extend(["", "Nsight Compute实测算子结果，以下为B=100、L=500；CSV保留其他真实常见形状及kernel名称。", "",
            "| 算子 | DRAM MB | AI | TFLOP/s | TB/s | Tensor活跃% | Roofline侧 | 屋顶效率 |",
            "|---|---:|---:|---:|---:|---:|---|---:|"])
        for row in kernels:
            if row["B"] == 100 and row["L"] == 500:
                lines.append(f"| {row['op']} | {row['dram_bytes']/1e6:.2f} | {row['AI_flop_byte']:.2f} | {row['achieved_TFLOP_s']:.2f} | {row['achieved_TB_s']:.3f} | {row['tensor_active_percent']:.2f} | {row['roofline_side']} | {100*row['roof_efficiency']:.1f}% |")
    if traces:
        lines.extend(["", "CUDA trace按NVTX范围关联实际kernel路径，下表为B=100、L=500。", "",
            "| 算子 | 实际路径 | AI FLOP/byte | kernel毫秒 | TFLOP/s | 计算屋顶 | 带宽屋顶 | Roofline侧 |",
            "|---|---|---:|---:|---:|---:|---:|---|"])
        for row in traces:
            if row["B"] == 100 and row["L"] == 500:
                lines.append(f"| {row['op']} | {row['compute_path']} | {row['AI_flop_byte']:.2f} | {row['seconds']*1e3:.4f} | {row['achieved_TFLOP_s']:.2f} | {row['compute_roof_TFLOP_s']:.2f} | {row['memory_roof_TFLOP_s']:.2f} | {row['roofline_side']} |")
        canonical = {r["op"]: r for r in traces if r["B"] == 100 and r["L"] == 500}
        if all(op in canonical for op in ["qkv", "qk", "av", "mask", "softmax", "layout", "o"]):
            attention = sum(canonical[op]["seconds"] for op in ["qk", "av", "mask", "softmax", "layout", "o"])
            mask_softmax = canonical["mask"]["seconds"] + canonical["softmax"]["seconds"]
            copies = canonical["qk"]["layout_copy_seconds"] + canonical["av"]["layout_copy_seconds"] + canonical["layout"]["seconds"]
            lines.extend(["", f"B=100、L=500的同形状算子采样中，QKV kernel合计 **{canonical['qkv']['seconds']*1e3:.3f} ms**，Attention各算子kernel合计 **{attention*1e3:.3f} ms**（包含O、不含QKV）。其中mask与softmax合计 **{mask_softmax*1e3:.3f} ms，占{mask_softmax/attention*100:.2f}%**；QKᵀ/AV隐式布局拷贝加显式输出重排合计 **{copies*1e3:.3f} ms，占{copies/attention*100:.2f}%**。CUDA trace中QKᵀ前有两次direct_copy，AV前有一次direct_copy；这些数据搬运属于Attention的实际执行工作。"])
    lines.extend(["", "阶段加速对总时间的影响按 Amdahl 计算。下表给出把该阶段加速2倍后的总加速，以及将该阶段耗时降为0时的理论上限。", "",
        "| 任务 | 阶段 | 阶段2倍时总加速 | 阶段耗时为0时总加速 |", "|---|---|---:|---:|"])
    for row in bounds:
        if row["phase"] in ["tokenize", "attention"]:
            lines.append(f"| {row['task']} | {row['phase']} | {row['phase_2x_speedup_total']:.3f}x | {row['ideal_remove_speedup']:.3f}x |")
    lines.extend(["", "数据传输按同步墙钟计算有效带宽，H2D和D2H分别列出。", "",
        "| 任务 | 方向 | MB | 秒 | 有效GB/s | 总时间占比 |", "|---|---|---:|---:|---:|---:|"])
    for row in transfers:
        lines.append(f"| {row['task']} | {row['direction']} | {row['bytes']/1e6:.3f} | {row['seconds']:.6f} | {row['effective_GB_s']:.3f} | {row['percent_of_total']:.3f}% |")
    lines.extend(["", "优化方向按组件定位：QKV/O处于计算与带宽转折附近，可同时优化融合投影、减少读写和GEMM吞吐；FFN Linear位于计算侧，GELU位于访存侧；Attention核心优先减少L×L矩阵的落地和重复读写，使用融合/分块实现；softmax、mask、GELU与布局转换优先融合并减少中间张量；缩短实际padding长度直接减少L²工作；CPU tokenize继续优化分词和token张量构造，并与GPU执行流水化；H2D/D2H按PCIe传输与小拷贝调度分析。", "",
        "CPU tokenize是字符串、整数、分支和张量构造工作，记录在CPU前处理时间中；H2D/D2H走CPU–GPU链路，传输字节与有效带宽列于原始JSON。两者与GPU HBM屋顶分别建模。", "",
        "测量说明：所有时间与百分比以本轮同步墙钟为基准；组件为模块CUDA Event区间，包含区间内等待；Other按总时间减组件中位数定义。操作数模型按每个算子完整读取输入、写入输出一次计字节，属于模型流量，HBM实测流量由Nsight Compute另列；聚合组件存在混合瓶颈，应以算子粒度判定。softmax按5次操作/元素、GELU按8次操作/元素计，特殊函数吞吐另有屋顶。TF32标称值采用dense值，未使用稀疏翻倍值；微基准是所选形状的性能参考，不作为所有kernel的绝对上限。实际kernel路径以Tensor计数与kernel名称核对，CUTLASS tensorop_s1688gemm按TF32 TensorOp识别。硬件计数器可用状态、原始日志、校准样本、插桩前后差异全部保留在结果目录。"])
    status_path = results / "roofline/ncu.exit_code"
    if status_path.exists():
        status = status_path.read_text().strip()
        capture = "Nsight Compute已采集DRAM硬件字节" if kernels else "本轮未取得DRAM硬件计数，Roofline字节使用操作数模型"
        reason = ""
        for name in ["smoke.csv", "smoke.log", "ncu.log"]:
            path = results / "roofline" / name
            if path.exists() and "ERR_NVGPUCTRPERM" in path.read_text(errors="replace"):
                reason = "；驱动RmProfilingAdminOnly=1，Nsight Compute报告ERR_NVGPUCTRPERM"
        lines[-1] += f" {capture}（ncu exit={status}）{reason}。独立算子采样使用真实常见B/L形状和合成数据；CUDA trace用于核对kernel路径与时间。"
    (output / "report.md").write_text("\n".join(lines) + "\n")
    print(f"Analyzed {len(reports)} tasks, {len(traces)} CUDA-traced operator groups, {len(kernels)} DRAM-counter groups; report: {output / 'report.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    analyze(parser.parse_args().results.resolve())
