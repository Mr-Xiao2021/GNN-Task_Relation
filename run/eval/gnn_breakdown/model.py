"""独立 FP32 RGCN 推理计时：仅依赖 PyTorch/PyG 和本目录 dataset.py。

随机权重和归一化随机文本向量，保留原推理的张量尺寸、prompt 图和计算顺序。
默认：共享 768→768 输入投影，6 层/5 关系 RGCN，逐层 BN，末层不加 ReLU，
类别节点 MLP 为 768→1536→768→1。仅测试计算耗时，不报告模型准确率。
CUDA 用 events 分段；另用同步墙钟测不插桩 forward。所有结果仅打印到终端。
"""
import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch_geometric.data import Batch
from torch_geometric.nn import MessagePassing

from dataset import load_dataset


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Timer:
    """互不重叠的分段；events 提前初始化，段间不做 CUDA synchronize。"""
    def __init__(self, device, slots):
        self.device, self.events = device, []
        if device.type == "cuda":
            self.events = [(torch.cuda.Event(enable_timing=True),
                            torch.cuda.Event(enable_timing=True)) for _ in range(slots)]
            for start, end in self.events:
                start.record()
                end.record()
            synchronize(device)
        self.reset()

    def reset(self):
        self.names, self.times = [], {}

    @contextmanager
    def section(self, name):
        if self.events:
            start, end = self.events[len(self.names)]
            self.names.append(name)
            start.record()
            yield
            end.record()
        else:
            start = time.perf_counter()
            yield
            elapsed = (time.perf_counter() - start) * 1000
            self.times[name] = self.times.get(name, 0.0) + elapsed

    def finish(self):
        if self.events:
            synchronize(self.device)
            for name, (start, end) in zip(self.names, self.events):
                self.times[name] = self.times.get(name, 0.0) + start.elapsed_time(end)
        return self.times


class RGCNConv(MessagePassing):
    """每关系 mean(relu(x_source + edge_attr))，随后乘该关系的权重。"""
    def __init__(self, width):
        super().__init__(aggr="mean")
        self.width = width
        self.weight = nn.Parameter(torch.empty(5, width, width))
        self.root = nn.Parameter(torch.empty(width, width))
        self.bias = nn.Parameter(torch.zeros(width))
        bound = (3 / width) ** 0.5
        nn.init.uniform_(self.weight, -bound, bound)
        nn.init.uniform_(self.root, -bound, bound)

    def message(self, x_j, xe):
        return (x_j + xe).relu()

    def forward(self, x, xe, edge_index, edge_type, timer=None, prefix=""):
        # 不插桩路径：不创建计时事件/空 context，不在原始输入上重复投影。
        if timer is None:
            out = torch.zeros(x.size(0), self.width, device=x.device)
            for relation in range(5):
                mask = edge_type == relation
                h = self.propagate(edge_index[:, mask], x=x, xe=xe[mask])
                out += h @ self.weight[relation]
            out += x @ self.root
            out += self.bias
            return out
        with timer.section(prefix + ".output_init"):
            out = torch.zeros(x.size(0), self.width, device=x.device)
        for relation in range(5):
            with timer.section(prefix + ".edge_selection"):
                mask = edge_type == relation
                selected_edges = edge_index[:, mask]
                selected_features = xe[mask]
            with timer.section(prefix + ".message_aggregate"):
                # 保留 PyG 的 gather/message/mean 聚合算子，而非改写成其他算法。
                h = self.propagate(selected_edges, x=x, xe=selected_features)
            with timer.section(prefix + ".relation_matmul"):
                out += h @ self.weight[relation]
        with timer.section(prefix + ".root_bias"):
            out += x @ self.root
            out += self.bias
        return out


class Net(nn.Module):
    def __init__(self, input_dim=768, hidden_dim=768, layers=6):
        super().__init__()
        self.projection = nn.Linear(input_dim, hidden_dim)
        self.convs = nn.ModuleList([RGCNConv(hidden_dim) for _ in range(layers)])
        self.norms = nn.ModuleList([nn.BatchNorm1d(hidden_dim) for _ in range(layers)])
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 2), nn.BatchNorm1d(hidden_dim * 2), nn.ReLU(),
            nn.Linear(hidden_dim * 2, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.timer_slots = 5 + layers * 18  # 含单独计时的 argmax。

    def forward(self, graph, timer=None):
        if timer is None:
            x, edge_attr = self.projection(graph.x), self.projection(graph.edge_attr)
            h_list = []
            for layer, conv in enumerate(self.convs):
                x = self.norms[layer](conv(x, edge_attr, graph.edge_index, graph.edge_type))
                if layer != len(self.convs) - 1:
                    x = F.relu(x)
                h_list.append(x)
            return self.mlp(h_list[-1][graph.true_nodes_mask])
        with timer.section("input.node_projection"):
            x = self.projection(graph.x)
        with timer.section("input.edge_projection"):
            edge_attr = self.projection(graph.edge_attr)
        h_list = []
        for layer, conv in enumerate(self.convs):
            prefix = f"layer{layer + 1}"
            x = conv(x, edge_attr, graph.edge_index, graph.edge_type, timer, prefix)
            with timer.section(prefix + ".norm_activation"):
                x = self.norms[layer](x)
                if layer != len(self.convs) - 1:
                    x = F.relu(x)
            h_list.append(x)
        with timer.section("readout.class_selection"):
            class_emb = h_list[-1][graph.true_nodes_mask]
        with timer.section("readout.mlp"):
            logits = self.mlp(class_emb)
        return logits


def profile(model, dataset, args, device):
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=0, collate_fn=Batch.from_data_list,
                        pin_memory=device.type == "cuda")
    limit = len(loader) if args.batches == 0 else min(args.batches, len(loader))
    if not limit:
        raise ValueError("Test split is empty")
    timer = Timer(device, model.timer_slots)
    iterator = iter(loader)
    totals, baseline_ms = {}, 0.0
    samples = nodes = edges = 0
    max_error = 0.0
    with torch.no_grad():
        for _ in range(limit):
            # 采样、拼图和设备搬运全部在计时外。
            graph = next(iterator).to(device)
            samples += graph.num_graphs
            nodes += graph.num_nodes
            edges += graph.num_edges
            expected = model(graph)
            timer.reset()
            actual = model(graph, timer)
            timer.finish()
            torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
            max_error = max(max_error, (actual - expected).abs().max().item())
            for _ in range(args.warmup):
                model(graph)
                timer.reset()
                model(graph, timer)
                timer.finish()
            synchronize(device)
            start = time.perf_counter()
            for _ in range(args.repeats):
                model(graph)
            synchronize(device)
            baseline_ms += (time.perf_counter() - start) * 1000
            for _ in range(args.repeats):
                timer.reset()
                logits = model(graph, timer)
                with timer.section("readout.argmax"):
                    logits.reshape(graph.num_graphs, dataset.num_classes).argmax(-1)
                for name, elapsed in timer.finish().items():
                    totals[name] = totals.get(name, 0.0) + elapsed
    measured = limit * args.repeats
    print(f"Task: {args.task} | Device: {device} | FP32 | random weights/features")
    print(f"Input/hidden: {args.input_dim}/{args.hidden_dim} | Layers: {args.layers} | "
          f"Hop: {args.hop} | Max neighbors/hop: {args.max_nodes_per_hop}")
    print(f"Test batches: {limit}/{len(loader)} | samples: {samples} | "
          f"batch size: {args.batch_size} | warmup/batch: {args.warmup} | repeats: {args.repeats}")
    print(f"Mean sampled nodes/edges per batch: {nodes / limit:.1f}/{edges / limit:.1f}")
    print(f"Plain/timed logits: PASS (max absolute error {max_error:.3g})")
    print(f"Plain forward wall time: {baseline_ms / measured:.3f} ms/batch | "
          f"{baseline_ms / (samples * args.repeats):.6f} ms/sample (amortized)")
    print("Breakdown: " + ("CUDA stream event intervals" if device.type == "cuda" else "CPU wall intervals"))
    print("Percentages use the instrumented stage sum; instrumentation/dispatch gaps affect timing.")
    print(f"{'Stage':<34} {'ms/batch':>12} {'share':>9}")
    total = sum(totals.values())
    for name, elapsed in totals.items():
        print(f"{name:<34} {elapsed / measured:>12.3f} {100 * elapsed / total:>8.2f}%")
    print(f"{'Instrumented sum (+argmax)':<34} {total / measured:>12.3f}")
    print("Excluded: encoding, loading, sampling/collation, H2D/D2H and accuracy metrics.")


def main(task):
    parser = argparse.ArgumentParser(description=f"{task}: standalone GNN inference breakdown")
    parser.add_argument("--data-root", type=Path, default=Path(__file__).resolve().parents[3],
                        help="含 data/ 与 cache_data/ 的数据根目录；不会导入其中的代码")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda:0, cuda:1")
    parser.add_argument("--batch-size", "--batch_size", type=int, default=128)
    parser.add_argument("--batches", type=int, default=5, help="前多少个测试 batch；0=全部")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--hidden-dim", type=int, default=768)
    parser.add_argument("--hop", type=int, default=2)
    parser.add_argument("--max-nodes-per-hop", type=int, default=100)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    args.task, args.input_dim = task, 768
    if not 0 <= args.seed < 2**32 - 10000:
        parser.error("seed must satisfy 0 <= seed < 2**32 - 10000")
    if min(args.batches, args.warmup, args.hop) < 0:
        parser.error("batches/warmup/hop must be nonnegative")
    if min(args.batch_size, args.repeats, args.layers, args.hidden_dim,
           args.max_nodes_per_hop, args.threads) < 1:
        parser.error("batch size, repeats, layers, hidden dim, neighbor cap and threads must be positive")
    args.data_root = args.data_root.expanduser().resolve()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed + 10000)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        choice = "cuda:0" if torch.cuda.is_available() else "cpu"
        device = torch.device(choice if args.device == "auto" else args.device)
        if device.type not in ("cpu", "cuda"):
            raise ValueError("Only cpu/cuda devices are supported")
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise ValueError("CUDA is unavailable; use --device cpu")
            device = torch.device("cuda", 0 if device.index is None else device.index)
            torch.cuda.set_device(device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    dataset = load_dataset(task, args)
    model = Net(args.input_dim, args.hidden_dim, args.layers).to(device).eval()
    profile(model, dataset, args, device)
