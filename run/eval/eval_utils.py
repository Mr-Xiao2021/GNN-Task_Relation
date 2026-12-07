"""Shared FP32 checkpoint loading, feature construction and test metrics."""
import argparse
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import binary_auroc

from gp.utils.utils import set_random_seed
from run.cora_node_train import build_model
from utils import SentenceEncoder

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def project_path(value):
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (PROJECT_ROOT / path).resolve()


def parse_eval_params(task_name, default_checkpoint, argv=None, *, task_specs=None):
    if task_specs is None:
        from run.qat.tasks import TASKS as task_specs
    parser = argparse.ArgumentParser(description=f"{task_name}: saved FP32 test inference")
    parser.add_argument("--checkpoint", default=str(default_checkpoint), help="FP32 best/last_model.pt")
    parser.add_argument("--vertices", help="Saved vertices.pt; inferred beside checkpoint or its parent")
    parser.add_argument("--batch_size", type=int, help="Test batch size; default: saved eval_batch_size")
    parser.add_argument("--llm_b_size", type=int, help="ST batch size; default: saved encode_batch_size")
    parser.add_argument("--num_workers", type=int, help="DataLoader workers; default: saved value")
    parser.add_argument("--test_rep", type=int, help="Repeated test sampling; default: saved value")
    parser.add_argument("--device", default="auto", help="auto, cpu or cuda:<index>")
    args = parser.parse_args(argv)

    checkpoint = project_path(args.checkpoint)
    if not checkpoint.is_file():
        parser.error(f"Checkpoint does not exist: {checkpoint}")
    if (checkpoint.parent / "quant_state.pt").is_file():
        parser.error("This entry evaluates FP32 features; select an FP32 checkpoint")
    candidates = [checkpoint.parent / "vertices.pt", checkpoint.parent.parent / "vertices.pt"]
    vertices = project_path(args.vertices) if args.vertices else next(
        (path for path in candidates if path.is_file()), None
    )
    if vertices is None or not vertices.is_file():
        parser.error("Saved params/splits are required; supply --vertices <vertices.pt>")
    saved = torch.load(vertices, map_location="cpu")
    values = dict(saved["params"])
    if values.get("task") != task_name:
        parser.error(f"Metadata task {values.get('task')!r} does not match {task_name!r}")
    if values.get("llm_name") != "ST":
        parser.error("These README FP32 checkpoints require the ST frontend")

    # 架构、hop、邻居上限、文本截断长度和 seed 均恢复自训练记录。
    # 只允许覆盖推理的 batch size、worker、设备和重复次数，不创建训练实验目录。
    values["eval_batch_size"] = args.batch_size if args.batch_size is not None else values.get(
        "eval_batch_size", values["batch_size"]
    )
    values["llm_b_size"] = args.llm_b_size if args.llm_b_size is not None else values["encode_batch_size"]
    values["llm_max_length"] = values["max_length"]
    for name in ("num_workers", "test_rep"):
        if getattr(args, name) is not None:
            values[name] = getattr(args, name)
    if min(values["eval_batch_size"], values["llm_b_size"], values["test_rep"]) < 1:
        parser.error("Batch sizes and test_rep must be positive")
    if values["num_workers"] < 0:
        parser.error("num_workers must be nonnegative")
    try:
        device = torch.device(
            "cuda:0" if torch.cuda.is_available() else "cpu"
        ) if args.device == "auto" else torch.device(args.device)
    except (RuntimeError, ValueError) as error:
        parser.error(str(error))
    if device.type not in ("cpu", "cuda"):
        parser.error("Only cpu/cuda devices are supported")
    values.update(
        checkpoint=checkpoint, vertices=vertices, saved_split=saved["split"],
        saved_negative_edges=saved["negative_edges"], device=str(device),
        num_classes=task_specs[task_name][1], metric_name=task_specs[task_name][2],
    )
    return SimpleNamespace(**values)


def setup_inference(params):
    set_random_seed(params.seed)
    # README 的统一评估使用完整 FP32；关闭 TF32，且不使用 autocast。
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(params.device)
    print(f"Task: {params.task} | Device: {device} | Precision: FP32", flush=True)
    print(f"Checkpoint: {params.checkpoint}", flush=True)
    print(f"Metadata: {params.vertices}", flush=True)
    encoder = SentenceEncoder(
        params.llm_name, batch_size=params.llm_b_size, max_length=params.llm_max_length,
    )
    encoder.device = device
    encoder.model.to(device)
    encoder.model.float().eval()
    return device, encoder


def build_fp32_data(task_name, params, encoder):
    from run.qat.tasks import TaskData
    task = TaskData(task_name, PROJECT_ROOT, params.seed)
    if task.metric == "auc":
        if params.saved_negative_edges is None:
            raise ValueError("Link inference requires the saved fixed negative edges")
        # 不使用独立训练入口默认的随机划分；精确恢复 README 实验的正负边。
        task.split = params.saved_split
        task.negative_edges = params.saved_negative_edges
    else:
        # 节点/关系任务由原 build_data 读取官方划分；检查其与保存记录相同。
        for name, indices in task.split.items():
            if not torch.equal(torch.as_tensor(indices).reshape(-1),
                               torch.as_tensor(params.saved_split[name]).reshape(-1)):
                raise ValueError(f"{task_name} {name} split differs from saved metadata")
    groups = []
    for field, texts in zip(task.fields, task.texts):
        print(f"Encoding FP32 {field}: {len(texts)} texts", flush=True)
        # 不读可能由其他配置产生的旧 ST 特征缓存；保持原始文本顺序与编码 batch。
        features = encoder.encode(texts) if len(texts) else torch.empty((0, params.emb_dim))
        groups.append(features.detach().cpu().float().numpy())
    datasets = task.build(params, task.prepare(groups))
    print(f"Samples: train={len(datasets['train'])} val={len(datasets['val'])} "
          f"test={len(datasets['test'])}", flush=True)
    return datasets


def load_fp32_model(params, device):
    checkpoint = torch.load(params.checkpoint, map_location="cpu")
    model = build_model(params, device)
    model.load_state_dict(checkpoint["model"], strict=True)
    model.float().eval()
    print(f"Checkpoint epoch: {checkpoint['epoch']}", flush=True)
    return model


def evaluate_test(model, dataset, params, device):
    model.eval()
    loader = DataLoader(
        dataset, batch_size=params.eval_batch_size, shuffle=False, drop_last=False,
        num_workers=params.num_workers, collate_fn=dataset.get_collate_fn(),
        pin_memory=device.type == "cuda",
    )
    if len(dataset) == 0:
        raise ValueError("Test split is empty")
    results = []
    with torch.no_grad():
        for repeat in range(params.test_rep):
            # 与 README 的统一测试一致：固定每次重复的邻居采样种子。
            set_random_seed(params.seed + 10000 + repeat)
            predictions, targets = [], []
            for batch in loader:
                batch = batch.to(device, non_blocking=True)
                predictions.append(model(batch).reshape(-1, params.num_classes).cpu())
                targets.append(batch.y.reshape(-1).long().cpu())
            logits, labels = torch.cat(predictions), torch.cat(targets)
            # 全测试集逐样本计数，避免最后一个小 batch 造成平均权重错误。
            result = {"accuracy": (logits.argmax(-1) == labels).double().mean().item()}
            if params.metric_name == "auc":
                result["auc"] = binary_auroc(logits.softmax(-1)[:, 1], labels).item()
            results.append(result)
    return {key: sum(row[key] for row in results) / params.test_rep for key in results[0]}


def print_test_result(task_name, result):
    line = f"{task_name} Test Accuracy: {100 * result['accuracy']:.4f}%"
    if "auc" in result:
        line += f" | Test AUC: {100 * result['auc']:.4f}%"
    print(line, flush=True)
