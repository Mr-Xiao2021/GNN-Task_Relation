"""FP32 / HEAT experiments using the original task data and GNN models."""
import argparse
import gc
import math
import os
from pathlib import Path
import re
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch

from gp.utils.utils import load_yaml, set_random_seed
from models.heat_quant import STQuantizer
from run.cora_node_train import build_model
from run.quant.tasks import TASKS, TaskData, calibration_vertices
from run.quant.training import evaluate
from utils import SentenceEncoder

# 一个候选包含关键/普通顶点的两组位宽；每个候选独立完成全部训练轮次。
DEFAULT_CONFIGS = [
    "A8W8_A6W6",
    "A8W8_A4W4",
    "A8W8_A2W4",
    "A10W8_A6W6",
    "A10W8_A4W4",
    "A10W8_A2W4",
]


# A 为激活位宽，W 为权重位宽；前一组用于关键顶点，后一组用于普通顶点。
def parse_heat_config(value):
    match = re.fullmatch(r"A(\d+)W(\d+)_A(\d+)W(\d+)", value)
    if match is None:
        raise ValueError("Use high/low bits such as A10W8_A6W6")
    high_a, high_w, low_a, low_w = map(int, match.groups())
    if not (
        8 <= high_a <= 10 and 8 <= high_w <= 10 and 2 <= low_a <= 7 and 2 <= low_w <= 7
    ):
        raise ValueError("HEAT high bits must be 8..10 and low bits 2..7")
    return high_a, high_w, low_a, low_w


# 每次调用都重新编码；顶点特征按原 ID 排列，辅助文本使用高精度配置。
# 不保存编码缓存或编码耗时，保留理论权重/激活压缩比和位运算量。
def encode_features(task:TaskData, encoder:SentenceEncoder, quantizer:STQuantizer, key_ids, high=None, low=None):
    quantizer.cost.clear()
    quantizer.record_cost = True

    # 切换位宽和冻结 scale；state=None 表示 FP32。
    def encode(state, texts):
        quantizer.configure(state)
        return encoder.encode(texts) if texts else torch.empty((0, 768))

    try:
        if low is None:
            nodes = encode(high, task.texts[0])
        else:
            nodes = torch.empty((task.graph.num_nodes, 768))
            key_mask = torch.zeros(task.graph.num_nodes, dtype=torch.bool)
            key_mask[key_ids] = True
            other_ids = (~key_mask).nonzero().flatten()
            for ids, state in ((key_ids, high), (other_ids, low)):
                texts = [task.texts[0][i] for i in ids.tolist()]
                nodes[ids] = encode(state, texts)
        groups = [nodes.numpy()]
        for texts in task.texts[1:]:
            groups.append(encode(high, texts).numpy())
    finally:
        quantizer.record_cost = False

    states = [state for state in (high, low) if state is not None]
    summary = quantizer.compression(states)
    summary["frontend_bits"] = [
        {"abits": state["abits"], "wbits": state["wbits"]} for state in states
    ]
    print(
        f"ST theoretical weight_compression={summary['theoretical_weight_compression_ratio']:.3f}x "
        f"activation_compression={summary['theoretical_activation_compression_ratio']:.3f}x "
        f"normalized_bitops={summary['normalized_bitops']:.6f}",
        flush=True,
    )
    return task.prepare(groups), summary


# 两遍 FP32 前向：先确定激活范围，再统计直方图；所有候选共享本次统计。
def calibrate(encoder, quantizer, texts, node_ids):
    corpus = [texts[0][i] for i in node_ids.tolist()]
    corpus += [text for group in texts[1:] for text in group]
    for phase in ("range", "histogram"):
        print(f"calibration {phase}: {len(corpus)} texts", flush=True)
        quantizer.phase = phase
        encoder.encode(corpus)
        if phase == "range":
            for histogram in quantizer.histograms.values():
                histogram.finish_range()
    statistics = {
        name: histogram.export() for name, histogram in quantizer.histograms.items()
    }
    quantizer.histograms.clear()
    quantizer.configure()
    return statistics


# 直接打印整集准确率、Link AUC 和评估耗时；Fig.4、Fig.12 与重载推理使用相同口径。
def print_evaluation(label, validation, test, inference_seconds):
    message = (
        f"{label} val_accuracy={validation['accuracy'] * 100:.4f}% "
        f"test_accuracy={test['accuracy'] * 100:.4f}%"
    )
    if "auc" in test:
        message += (
            f" val_auc={validation['auc'] * 100:.4f}% test_auc={test['auc'] * 100:.4f}%"
        )
    print(f"{message} inference_seconds={inference_seconds:.2f}", flush=True)


# 只负责准备模型、数据和计时；训练直接调用对应任务原有的 train_<task>()。
# 原函数含最终验证/测试，因此计为 train_eval_seconds；随后统一补齐 Fig.12 的 Accuracy/AUC。
def train_method(task:TaskData, dataset, name, params, device):
    train_params = SimpleNamespace(**vars(params))
    train_params.exp_name = name
    train_params.exp_dir = str(Path(params.output) / "artifacts" / name)
    train_params.offline_log = True
    directory = Path(train_params.exp_dir)
    directory.mkdir(exist_ok=True)
    print(
        f"TRAIN {params.task} {name} epochs={train_params.num_epochs}",
        flush=True,
    )

    set_random_seed(params.seed)
    model = build_model(train_params, device)
    # => SubgraphHierDataset / SubgraphLinkHierDataset/ SubgraphKGHierDataset
    datasets = task.build(train_params, prepared=dataset)
    train_fn = getattr(task.module, f"train_{task.task}")
    started = time.perf_counter()
    train_fn(model, datasets, train_params, device)
    train_eval_seconds = time.perf_counter() - started

    # 原 Link 函数只报告 AUC；训练后对所有方法按同一采样种子补充评估，不再更新权重。
    started = time.perf_counter()
    validation = evaluate(model, datasets["val"], train_params, device)
    test = evaluate(model, datasets["test"], train_params, device)
    print_evaluation(
        f"FIG12 {params.task} {name} train_eval_seconds={train_eval_seconds:.2f}",
        validation, test, time.perf_counter() - started,
    )
    return model, datasets


# Fig.4：固定最佳 FP32 模型，分别清零最低/最高度数 10% 顶点的特征，不改变图或重训。
def masking(model, datasets, params, device, degree):
    count = math.ceil(0.1 * len(degree))
    lowest = torch.argsort(degree, stable=True)[:count]
    highest = torch.argsort(degree, descending=True, stable=True)[:count]
    graph = datasets["test"].g
    original = graph.node_text_feat
    try:
        for label, ids in (
            ("No mask", []),
            ("Lowest-degree 10%", lowest),
            ("Highest-degree 10%", highest),
        ):
            graph.node_text_feat = original.copy()
            if len(ids):
                graph.node_text_feat[ids.numpy()] = 0
            started = time.perf_counter()
            validation = evaluate(model, datasets["val"], params, device)
            test = evaluate(model, datasets["test"], params, device)
            print_evaluation(
                f"FIG4 {params.task} {label} masked_nodes={len(ids)}",
                validation,
                test,
                time.perf_counter() - started,
            )
    finally:
        graph.node_text_feat = original


# 实验主线：FP32 基线与遮蔽 → ST 校准 → 逐个 HEAT 配置编码并完整训练原 FP32 GNN。
def main(params):
    output = Path(params.output)
    artifacts = output / "artifacts"
    artifacts.mkdir(parents=True, exist_ok=True)
    task = TaskData(params.task, ROOT, params.seed)
    params.num_classes = task.classes
    params.metric_name = task.metric
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # --- HEAT 顶点分组：按训练拓扑度数降序分为"关键"与"普通"两组 ---
    # argsort 返回按度数从高到低的节点下标；stable=True 保证同度节点保持原有相对顺序。
    order = torch.argsort(task.degree, descending=True, stable=True)
    # key_count: 关键顶点数量。alpha=0.1 表示度数最高的前 10% 顶点使用高精度编码。
    key_count = math.ceil(params.alpha * task.graph.num_nodes)
    # key_ids: 关键顶点 ID（排序后的列表）。高精度 ST 量化，如 A10W8。
    key_ids = order[:key_count].sort().values
    # other_ids: 普通顶点 ID（排序后的列表）。低精度 ST 量化，如 A6W6。
    other_ids = order[key_count:].sort().values
    # limit: 校准文本抽样上限。Arxiv 为 169343 个节点，全量校准太慢，默认只抽 2048 个；
    # 其余任务节点较少，limit=0 表示不限制，使用全部节点进行 ST 量化校准。
    limit = params.arxiv_calibration_nodes if params.task == "arxiv" else 0
    # node_ids: 从 key/other 两组按比例抽取的校准节点 ID，用于两遍 FP32 前向（范围 + 直方图）。
    node_ids = calibration_vertices(key_ids, other_ids, limit, params.seed)
    print(
        f"DATA {params.task} nodes={task.graph.num_nodes} classes={task.classes} "
        f"split_counts={task.counts} calibration_nodes={len(node_ids)}",
        flush=True,
    )
    print(
        f"CONFIG seed={params.seed} epochs={params.num_epochs} hop={params.hop} "
        f"batch_size={params.batch_size} encode_batch_size={params.encode_batch_size} "
        f"max_length={params.max_length} workers={params.num_workers} "
        f"alpha={params.alpha} heat_configs={params.heat_configs} backend=FP32 "
        f"run_fp32={not params.skip_fp32} gpu={os.environ.get('CUDA_VISIBLE_DEVICES', 'default')}",
        flush=True,
    )
    torch.save(
        {
            "params": vars(params),
            "split": task.split,
            "negative_edges": task.negative_edges,
            "degree": task.degree,
            "key_ids": key_ids,
            "calibration_ids": node_ids,
        },
        artifacts / "vertices.pt",
    )
    encoder = SentenceEncoder(
        "ST",
        batch_size=params.encode_batch_size,
        max_length=params.max_length,
    )
    quantizer = STQuantizer(encoder.model.model)

    # 双卡分配候选时仅一张卡运行 FP32/Fig.4；另一张卡直接校准并编码其 HEAT 候选。
    if not params.skip_fp32:
        print("encoding FP32", flush=True)
        dataset, _ = encode_features(task, encoder, quantizer, key_ids)
        model, datasets = train_method(task, dataset, "FP32", params, device)
        masking(model, datasets, params, device, task.degree)
        del model, datasets, dataset
        gc.collect()
        torch.cuda.empty_cache()

    # 各配置共享 FP32 校准统计；逐个编码、完整训练并释放数据，不同时驻留六份特征。
    statistics = calibrate(encoder, quantizer, task.texts, node_ids)
    for config in params.heat_configs:
        name = f"HEAT_{config}"
        print(f"encoding {name}", flush=True)
        high_a, high_w, low_a, low_w = parse_heat_config(config)
        high = quantizer.make_state(statistics, high_a, high_w)
        low = quantizer.make_state(statistics, low_a, low_w)
        dataset, _ = encode_features(task, encoder, quantizer, key_ids, high, low)
        directory = artifacts / name
        directory.mkdir()
        torch.save({"states": [high, low]}, directory / "quant_state.pt")
        model, datasets = train_method(task, dataset, name, params, device)
        del model, datasets, dataset, high, low
        gc.collect()
        torch.cuda.empty_cache()


# 加载冻结的位宽/scale，重新编码文本，再使用保存的最佳 GNN 推理。
def evaluate_saved(output, method):
    output = Path(output)
    directory = output / "artifacts" / method
    saved = (
        torch.load(directory / "quant_state.pt", map_location="cpu")
        if method != "FP32"
        else None
    )
    checkpoint = torch.load(directory / "best_model.pt", map_location="cpu")
    vertices = torch.load(output / "artifacts" / "vertices.pt", map_location="cpu")
    params = SimpleNamespace(**vertices["params"])
    task = TaskData(params.task, ROOT, params.seed)
    task.split, task.negative_edges = vertices["split"], vertices["negative_edges"]
    encoder = SentenceEncoder(
        "ST",
        batch_size=params.encode_batch_size,
        max_length=params.max_length,
    )
    quantizer = STQuantizer(encoder.model.model)
    high, low = saved["states"] if saved else (None, None)
    dataset, _ = encode_features(
        task, encoder, quantizer, vertices["key_ids"], high, low
    )

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = build_model(params, device)
    model.load_state_dict(checkpoint["model"])
    datasets = task.build(params, dataset)
    started = time.perf_counter()
    validation = evaluate(model, datasets["val"], params, device)
    test = evaluate(model, datasets["test"], params, device)
    print_evaluation(
        f"INFERENCE {params.task} {method}",
        validation,
        test,
        time.perf_counter() - started,
    )


# 沿用原训练入口的写法：读取 CLI，合并默认训练配置，返回 params。
def parse_params():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--output", help="New experiment directory")
    parser.add_argument(
        "--epochs", type=int, default=50, help="Total GNN epochs per method"
    )
    parser.add_argument(
        "--batch-size", type=int, default=128, help="Prompt graphs per GNN batch"
    )
    parser.add_argument(
        "--encode-batch-size", type=int, default=16, help="Texts per ST batch"
    )
    parser.add_argument(
        "--max-length", type=int, default=500, help="Token limit per text"
    )
    parser.add_argument("--workers", type=int, default=4, help="DataLoader workers")
    parser.add_argument("--seed", type=int, default=1)
    # alpha 控制高精度顶点比例；每个 heat-configs 配置均独立训练完整预算。
    parser.add_argument(
        "--alpha", type=float, default=0.1, help="High-degree vertex fraction"
    )
    parser.add_argument("--heat-configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument(
        "--skip-fp32", action="store_true",
        help="Run only the supplied HEAT candidates; omit FP32 training and Fig.4",
    )
    parser.add_argument(
        "--arxiv-calibration-nodes",
        type=int,
        default=2048,
        help="ST calibration nodes; 0=all",
    )
    parser.add_argument(
        "--evaluate", help="Saved method: FP32 or HEAT_<config>, e.g. HEAT_A10W8_A6W6"
    )
    args = parser.parse_args()
    args.output = str(
        Path(args.output or ROOT / "outputs" / "heat_basic" / args.task).resolve()
    )
    try:
        for config in args.heat_configs:
            parse_heat_config(config)
        if args.evaluate and args.evaluate != "FP32":
            if not args.evaluate.startswith("HEAT_"):
                raise ValueError("Use --evaluate FP32 or HEAT_<config>")
            parse_heat_config(args.evaluate[5:])
    except ValueError as error:
        parser.error(str(error))
    if len(set(args.heat_configs)) != len(args.heat_configs):
        parser.error("Duplicate HEAT candidates")
    if not 0 < args.alpha < 1:
        parser.error("Need 0 < alpha < 1")
    if args.epochs < 1:
        parser.error("Epochs must be positive")
    if (
        min(args.batch_size, args.encode_batch_size) <= 0
        or args.arxiv_calibration_nodes < 0
    ):
        parser.error("Batch sizes must be positive; Arxiv limit must be nonnegative")
    if not args.evaluate and (Path(args.output) / "artifacts").exists():
        parser.error(
            "Use a new --output directory for training, or --evaluate to load a result"
        )

    values = load_yaml(ROOT / "configs/default_config.yaml")
    values.update(vars(args))
    values.update(
        num_epochs=args.epochs,
        eval_batch_size=args.batch_size,
        num_workers=args.workers,
        hop=2,
        llm_name="ST",
        save_model=True,
        load_best=True,
    )
    return SimpleNamespace(**values)


if __name__ == "__main__":
    os.chdir(ROOT)
    params = parse_params()
    os.environ["WANDB_MODE"] = "disabled"
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(4)
    set_random_seed(params.seed)
    if params.evaluate:
        evaluate_saved(params.output, params.evaluate)
    else:
        started = time.perf_counter()
        try:
            main(params)
        except Exception as error:
            print(f"FAILED {params.task}: {error}", flush=True)
            raise
        elapsed = time.perf_counter() - started
        print(f"COMPLETE {params.task}: seconds={elapsed:.2f}", flush=True)
