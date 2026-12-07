"""Offline, exhaustive vertex-text length audit for the six existing tasks.

Run from the project root with the OFA Python environment. This is an analysis
script, not a training job or a unit test. It never loads Transformer weights.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

os.environ.setdefault("MPLCONFIGDIR", "/tmp/gnn-text-length-matplotlib")
os.environ.setdefault("RAYON_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.ndimage import gaussian_filter1d
from matplotlib.ticker import MaxNLocator, PercentFormatter
import torch
from transformers import AutoTokenizer


ROOT = Path(__file__).resolve().parents[1]
MODEL = "sentence-transformers/multi-qa-distilbert-cos-v1"
DATASETS = {
    "Cora": (2708, ["cora_node", "cora_link"]),
    "Pubmed": (19717, ["pubmed_node", "pubmed_link"]),
    "arxiv": (169343, ["arxiv"]),
    "WN18RR": (40943, ["wn18rr"]),
}
BIN_UPPER = np.array([32, 64, 128, 192, 256, 384, 500])
BIN_LABELS = ["1–32", "33–64", "65–128", "129–192", "193–256", "257–384", "385–500", ">500"]


def sha256_file(path):
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def describe(values):
    return dict(min=int(values.min()), mean=float(values.mean()),
                median=float(np.median(values)), p90=float(np.percentile(values, 90)),
                p95=float(np.percentile(values, 95)), p99=float(np.percentile(values, 99)),
                max=int(values.max()), distinct_lengths=int(len(np.unique(values))))


def analyze_dataset(name, tokenizer, output, batch_size):
    expected, tasks = DATASETS[name]
    source = ROOT / "cache_data" / name / "ST/processed/texts.pkl"
    # These are the exact input strings saved by OFAPygDataset.process(),
    # including the loader's vertex-text prefix. No auxiliary texts are counted.
    texts = torch.load(source, map_location="cpu")[0]
    assert len(texts) == expected and all(isinstance(text, str) for text in texts)
    lengths = np.empty(expected, dtype=np.int32)
    chars = np.fromiter((len(text) for text in texts), dtype=np.int32, count=expected)
    for start in range(0, expected, batch_size):
        encoded = tokenizer(texts[start:start + batch_size], add_special_tokens=True,
                            truncation=False, padding=False, return_attention_mask=False,
                            return_token_type_ids=False, verbose=False)
        lengths[start:start + len(encoded["input_ids"])] = [len(ids) for ids in encoded["input_ids"]]
        if start % (batch_size * 32) == 0:
            print(f"{name}: {min(start + batch_size, expected):,}/{expected:,} vertices", flush=True)
    assert np.all(lengths >= tokenizer.num_special_tokens_to_add(pair=False))
    effective = np.minimum(lengths, 500)
    counts = np.bincount(np.searchsorted(BIN_UPPER, lengths, side="left"), minlength=8)
    assert int(counts.sum()) == expected
    assert int(counts[-1]) == int((lengths > 500).sum())

    # Check that computed effective lengths match actual tokenizer truncation
    # and attention masks, including shortest/longest/threshold-near examples.
    sample = np.unique(np.r_[np.linspace(0, expected - 1, 16, dtype=int),
                             lengths.argmin(), lengths.argmax(), np.abs(lengths - 500).argmin()])
    actual = tokenizer([texts[i] for i in sample], add_special_tokens=True,
                       truncation=True, max_length=500, padding="longest",
                       return_attention_mask=True)
    assert np.array_equal(np.sum(actual["attention_mask"], axis=1), effective[sample])

    with gzip.open(output / f"{name.lower()}_vertex_lengths.csv.gz", "wt", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["node_id", "characters", "tokens_before_truncation", "effective_tokens_max500"])
        writer.writerows(zip(range(expected), chars.tolist(), lengths.tolist(), effective.tolist()))
    result = dict(dataset=name, tasks=tasks, nodes=expected, source=str(source),
                  source_sha256=sha256_file(source), characters=describe(chars),
                  tokens=describe(lengths), effective_tokens_max500=describe(effective),
                  truncated_nodes=int((lengths > 500).sum()),
                  truncated_fraction=float((lengths > 500).mean()),
                  token_bin_counts=counts.tolist(), token_bin_fractions=(counts / expected).tolist(),
                  checked_truncation_nodes=sample.tolist())
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return result


def draw_chart(payload, output):
    font_path = Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
    if font_path.exists():
        font_manager.fontManager.addfont(str(font_path))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({"font.size": 11, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "svg.fonttype": "path"})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.8))
    colors = ["#1e6290", "#ac512d", "#137566", "#6d4c8b"]
    for ax, result, color in zip(axes.flat, payload["datasets"], colors):
        name = result["dataset"]
        with gzip.open(output / f"{name.lower()}_vertex_lengths.csv.gz", "rt") as handle:
            lengths = np.fromiter((int(row["tokens_before_truncation"])
                                   for row in csv.DictReader(handle)), dtype=int)
        assert len(lengths) == result["nodes"] and lengths.max() == result["tokens"]["max"]
        # Gaussian KDE on the integer grid. Reflect at zero and allow a four-bandwidth upper tail.
        bandwidth = max(1.0, lengths.std(ddof=1) * lengths.size ** (-0.2))
        stop = int(lengths.max() + np.ceil(4 * bandwidth)) + 1
        x = np.arange(stop)
        mass = np.bincount(lengths, minlength=stop) / lengths.size
        density = gaussian_filter1d(mass, sigma=bandwidth, mode="reflect")
        ax.fill_between(x, density, color=color, alpha=.14)
        ax.plot(x, density, color=color, linewidth=2.2)
        limit = min(800, stop - 1)
        ax.set_xlim(0, limit)
        ax.set_ylim(0, density.max() * 1.14)
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=2))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_ylabel("概率密度（每 token）")
        ax.set_xlabel("截断前 token 数")
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde3e8", linewidth=.7)
        for side in ("bottom", "left"):
            ax.spines[side].set_color("#acb8c3")
        if limit > 500:
            ax.axvline(500, color="#555e69", linestyle="--", linewidth=1)
        if lengths.max() > limit:
            inset = ax.inset_axes([.67, .58, .30, .28])
            inset.plot(x, density, color=color, linewidth=1.2)
            inset.set(xlim=(0, stop - 1), ylim=(0, density.max() * 1.1), yticks=[])
            inset.set_xticks([0, int(lengths.max())])
            inset.tick_params(labelsize=8, pad=1)
            inset.set_title("完整长度范围", fontsize=8, pad=2)
        ax.set_title(f'{name}   ·   {result["nodes"]:,} 个顶点', loc="left",
                     fontsize=13, fontweight="bold", color=color, pad=10)
    fig.suptitle("顶点文本长度分布", fontsize=21, x=.09, ha="left", y=.98)
    fig.text(.09, .927, "四个数据集分别按顶点数归一化。曲线越高，该长度附近的顶点越集中。",
             fontsize=11, color="#465569")
    fig.text(.09, .027, "虚线为 500 token 截断上限。小图显示完整长尾；核密度曲线使用全部顶点的截断前长度。",
             fontsize=10, color="#465569")
    fig.subplots_adjust(left=.09, right=.97, bottom=.12, top=.85, hspace=.65, wspace=.29)
    for extension in ("png", "svg"):
        fig.savefig(output / f"vertex_token_length_distribution.{extension}", dpi=180,
                    facecolor=fig.get_facecolor())
    plt.close(fig)


def write_report(payload, output):
    rows = []
    for result in payload["datasets"]:
        rows.append(dict(dataset=result["dataset"], tasks=",".join(result["tasks"]), nodes=result["nodes"],
                         **result["tokens"], truncated_nodes=result["truncated_nodes"],
                         truncated_fraction=result["truncated_fraction"]))
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# 六任务顶点文本长度", "", "顶点文本长度不固定。统计全体原图顶点，每个顶点计一次；Cora/Pubmed 的 node/link 任务共用文本。",
             "", "使用现有 ST 模型的 tokenizer；长度包含项目文本前缀和 [CLS]/[SEP]，统计时不截断、不补齐，不包含 NOI、ClassNode、边文本。字符数也保存在逐顶点数据中。",
             "", "六任务现有保存配置均为 max_length=500、encode_batch_size=16。实际编码先截断到最多 500 tokens，再按每个编码 batch 中的最长序列补齐；输出顶点嵌入的维度固定，不代表输入文本长度固定。",
             "", "| 数据集 | 顶点数 | 最短 | 平均 tokens | 中位数 | P95 | 最长 | 超过500的顶点比例 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in payload["datasets"]:
        t = r["tokens"]
        lines.append(f'| {r["dataset"]} | {r["nodes"]:,} | {t["min"]} | {t["mean"]:.1f} | {t["median"]:.0f} | {t["p95"]:.0f} | {t["max"]:,} | {r["truncated_fraction"]:.2%} |')
    lines += ["", "![顶点文本长度分布](vertex_token_length_distribution.png)", "",
              "横轴为截断前 token 数，纵轴为每个数据集单独归一化的概率密度。高斯核带宽使用 Scott 规则，最小为 1 token。主图放大 0–800 token 范围，超出该范围的数据集用小图显示完整长尾。虚线标出 500 token 截断上限。P95 由原始长度计算。",
              "", "来源：cache_data/{数据集}/ST/processed/texts.pkl 的第 0 组，即 OFAPygDataset.process 保存的顶点输入文本；Arxiv 使用已缓存文本，未重新下载标题摘要。每个来源文件的 SHA256 与 tokenizer 指纹保存在 summary.json。",
              "", "文件：PNG/SVG 图片；summary.csv/json 汇总；*_vertex_lengths.csv.gz 保存每个原图 node_id 的字符数、截断前 token 数及截断后有效长度。",
              "", "复现：", "", "```bash",
              "/data1/xxr_data/new_conda/ofa/bin/python -B tests/analyze_vertex_text_lengths.py",
              "```", ""]
    (output / "report.md").write_text("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/vertex_text_lengths_20261112")
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.plot_only:
        payload = json.loads((args.output / "summary.json").read_text())
    else:
        assert args.batch_size > 0
        torch.set_num_threads(2)
        tokenizer = AutoTokenizer.from_pretrained(MODEL, cache_dir=str(ROOT / "cache_data/model"),
                                                 local_files_only=True, add_eos_token=True)
        payload = dict(created_at=datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds"),
                       model=MODEL, tokenizer_class=type(tokenizer).__name__,
                       tokenizer_sha256=hashlib.sha256(tokenizer.backend_tokenizer.to_str().encode()).hexdigest(),
                       special_tokens_per_text=tokenizer.num_special_tokens_to_add(pair=False),
                       model_max_length=tokenizer.model_max_length, encoding_max_length=500,
                       definition="All original vertices, counted once; loader prefix and special tokens included; no truncation/padding/auxiliary nodes when measuring raw tokens.",
                       bin_labels=BIN_LABELS, datasets=[])
        for name in DATASETS:
            payload["datasets"].append(analyze_dataset(name, tokenizer, args.output, args.batch_size))
            (args.output / "summary.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    assert len(payload["datasets"]) == 4
    draw_chart(payload, args.output)
    write_report(payload, args.output)
    print(f"Complete: {args.output}", flush=True)


if __name__ == "__main__":
    main()
