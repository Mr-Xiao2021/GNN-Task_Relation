"""Full Cora node training with jointly learned Transformer/GNN precision."""
import argparse
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", "/tmp/our-qat-triton")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from gp.utils.utils import set_random_seed
from run.cora_node_train import build_model
from run.our_qat.cora_data import CoraData
from run.our_qat.gnn import JointGNN
from run.our_qat.model import JointModel
from run.our_qat.policy import NodePolicy
from run.our_qat.transformer import QATTransformer

DEFAULT_GNN = ROOT / "outputs/heat_frontend_full_20261017/cora_node/artifacts/FP32/best_model.pt"
MODEL_KEYS = ("scope", "allocation", "policy_features", "candidate_bits", "fixed_bits", "gnn_fixed_bits",
              "high_fraction", "model_name", "num_layers", "emb_dim", "max_length",
              "max_nodes_per_hop", "hop", "seed", "text_batch_size", "precision_layout", "gnn_quantization")
RESUME_KEYS = MODEL_KEYS + ("epochs", "warmup_epochs", "budget_ramp_epochs", "target_ratio", "budget_weight",
                            "batch_size", "eval_batch_size", "train_limit", "eval_limit", "val_interval",
                            "transformer_lr", "gnn_lr", "policy_lr", "clip_lr", "grad_clip", "freeze_bn",
                            "direct_backward")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New directory, or the existing run directory with --resume")
    p.add_argument("--scope", choices=("joint", "frontend", "gnn", "fp32"), default="joint")
    p.add_argument("--precision-layout", choices=("legacy", "nodewise"), default="nodewise")
    p.add_argument("--gnn-quantization", choices=("nodewise", "mega_degree"), default="nodewise",
                   help="MEGA degree-shared activation scales/bits and learned per-output scales for fixed 4-bit weights")
    p.add_argument("--allocation", choices=("learned", "uniform", "degree", "random"), default="learned")
    p.add_argument("--policy-features", choices=("both", "semantic", "topology"), default="both")
    p.add_argument("--candidate-bits", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--fixed-bits", type=int, default=8)
    p.add_argument("--gnn-fixed-bits", type=int)
    p.add_argument("--high-fraction", type=float, default=0.1)
    p.add_argument("--target-ratio", type=float, default=0.08, help="Training batch BitOps / identical FP32 workload")
    p.add_argument("--budget-weight", type=float, default=5.0)
    p.add_argument("--epochs", type=int, default=200, help="Total target epoch count, including epochs already completed on resume")
    p.add_argument("--warmup-epochs", type=int, default=5,
                   help="Use highest Transformer precision; MEGA GNN uses A8/W4, nodewise GNN uses highest precision")
    p.add_argument("--budget-ramp-epochs", type=int, default=20)
    p.add_argument("--val-interval", type=int, default=5)
    p.add_argument("--freeze-bn", action=argparse.BooleanOptionalAction, default=True,
                   help="Freeze pretrained GNN BatchNorm running statistics; affine parameters still train")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--text-batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=500)
    p.add_argument("--max-nodes-per-hop", type=int, default=100)
    p.add_argument("--hop", type=int, default=2)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--emb-dim", type=int, default=768)
    p.add_argument("--transformer-lr", type=float, default=1e-6)
    p.add_argument("--gnn-lr", type=float, default=1e-5)
    p.add_argument("--policy-lr", type=float, default=1e-3)
    p.add_argument("--clip-lr", type=float, default=1e-4)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model-name", default="sentence-transformers/multi-qa-distilbert-cos-v1")
    p.add_argument("--model-cache", type=Path, default=ROOT / "cache_data/model")
    p.add_argument("--init-gnn", default=str(DEFAULT_GNN), help="FP32 GNN warm start; 'none' for random initialization")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--checkpoint", type=Path, help="Evaluate this joint checkpoint with --epochs 0")
    group.add_argument("--resume", type=Path, help="Continue this run's completed-epoch last.pt with optimizer and RNG state")
    p.add_argument("--direct-backward", action="store_true")
    p.add_argument("--train-limit", type=int, default=0, help="Debug only; 0 trains every training target")
    p.add_argument("--eval-limit", type=int, default=0, help="Debug only; 0 evaluates the full split")
    args = p.parse_args(argv)
    if sorted(set(args.candidate_bits)) != args.candidate_bits or any(b < 2 or b > 16 for b in args.candidate_bits):
        p.error("candidate bits must be unique, increasing integers in 2..16")
    if args.fixed_bits not in args.candidate_bits:
        p.error("--fixed-bits must be in --candidate-bits")
    if (args.epochs or (args.gnn_quantization == "mega_degree" and not args.checkpoint)) and 8 not in args.candidate_bits:
        p.error("training/calibration requires an 8-bit candidate for the initial Uniform8 validation reference")
    gnn_bits = range(2, 9) if args.gnn_quantization == "mega_degree" else args.candidate_bits
    if args.gnn_fixed_bits is not None and (args.gnn_fixed_bits not in gnn_bits or args.scope not in ("joint", "gnn")):
        p.error("--gnn-fixed-bits requires joint/gnn scope and a valid GNN bit width")
    if args.gnn_quantization == "mega_degree" and args.precision_layout != "nodewise":
        p.error("--gnn-quantization mega_degree requires --precision-layout nodewise")
    if not 0 < args.target_ratio <= 1 or not 0 <= args.high_fraction <= 1 or args.budget_weight < 0:
        p.error("invalid target ratio, high fraction or budget weight")
    if min(args.epochs, args.train_limit, args.eval_limit, args.warmup_epochs, args.budget_ramp_epochs) < 0:
        p.error("epochs and limits must be nonnegative")
    if min(args.batch_size, args.eval_batch_size, args.text_batch_size, args.max_length,
           args.max_nodes_per_hop, args.num_layers, args.emb_dim, args.threads, args.val_interval,
           args.transformer_lr, args.gnn_lr, args.policy_lr, args.clip_lr, args.grad_clip) <= 0:
        p.error("batch sizes, dimensions, intervals and optimizer parameters must be positive")
    if args.checkpoint and args.epochs:
        p.error("--checkpoint evaluates only: use --epochs 0")
    if args.resume and not args.epochs:
        p.error("--resume requires a positive total --epochs")
    return args


def timestamp():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def write_json(path, value):
    """Atomically replace small state files so monitoring never reads half JSON."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def append_json(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n")


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def capture_rng():
    state = dict(torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(), python_rng=random.getstate())
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng(state):
    torch.set_rng_state(state["torch_rng"])
    np.random.set_state(state["numpy_rng"])
    random.setstate(state["python_rng"])
    if "cuda_rng" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda_rng"])


def evaluate_preserving_rng(model, loader, seed):
    state = capture_rng()
    try:
        return model.evaluate(loader, seed)
    finally:
        restore_rng(state)


def make_optimizer(model, args):
    groups = {name: [] for name in ("transformer", "gnn", "policy", "clip")}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "clip_logits" in name or name.endswith(".scale"):
            group = "clip"
        elif "weight_logits" in name or name.startswith("policy.") or name.endswith(".bit"):
            group = "policy"
        elif name.startswith("transformer."):
            group = "transformer"
        else:
            group = "gnn"
        groups[group].append(parameter)
    return torch.optim.AdamW([
        dict(params=parameters, lr=getattr(args, name + "_lr"), weight_decay=0.0, name=name)
        for name, parameters in groups.items() if parameters
    ])


def is_mega(args):
    return getattr(args, "gnn_quantization", "nodewise") == "mega_degree"


def configure_precision(model, args, epoch):
    """A deterministic, checkpoint-recoverable precision schedule."""
    warmup = args.epochs > 0 and 0 < epoch <= args.warmup_epochs
    model.policy.force_bits = max(args.candidate_bits) if warmup else None
    fixed = max(args.candidate_bits) if warmup else (args.fixed_bits if args.allocation != "learned" else None)
    model.transformer.set_fixed_weight_bits(fixed)
    if is_mega(args):
        # The explicit control overrides both A and W, including during warmup.
        # None for MEGA weights means its normal fixed 4-bit quantizer.
        model.gnn.set_fixed_weight_bits(args.gnn_fixed_bits)
        model.gnn.set_force_activation_bits(args.gnn_fixed_bits if args.gnn_fixed_bits is not None else (8 if warmup else None))
    else:
        model.gnn.set_fixed_weight_bits(args.gnn_fixed_bits if args.gnn_fixed_bits is not None else fixed)
    learned_gnn = is_mega(args) and args.scope in ("joint", "gnn") and args.gnn_fixed_bits is None
    if warmup or (args.allocation != "learned" and not learned_gnn) or args.scope == "fp32":
        weight = 0.0
    else:
        progress = epoch - args.warmup_epochs
        fraction = min(1.0, progress / args.budget_ramp_epochs) if args.budget_ramp_epochs else 1.0
        weight = args.budget_weight * max(0.0, fraction)
    return dict(warmup=warmup, budget_weight=weight, force_bits=model.policy.force_bits)


def restore_precision(model, args, state):
    if "precision_state" in state:
        info = state["precision_state"]
        model.policy.force_bits = info["force_bits"]
        model.transformer.set_fixed_weight_bits(info["transformer_fixed_bits"])
        model.gnn.set_fixed_weight_bits(info["gnn_fixed_bits"])
        if is_mega(args):
            model.gnn.set_force_activation_bits(info["gnn_force_activation_bits"])
    else:
        # Pre-schedule checkpoints used the configured allocation directly.
        model.policy.force_bits = None
        fixed = args.fixed_bits if args.allocation != "learned" else None
        model.transformer.set_fixed_weight_bits(fixed)
        model.gnn.set_fixed_weight_bits(args.gnn_fixed_bits if is_mega(args) or args.gnn_fixed_bits is not None else fixed)
        if is_mega(args):
            model.gnn.set_force_activation_bits(args.gnn_fixed_bits)


def precision_state(model, args):
    forced = model.policy.force_bits
    fixed = forced if forced is not None else (args.fixed_bits if args.allocation != "learned" else None)
    state = dict(force_bits=forced, transformer_fixed_bits=fixed,
                 gnn_fixed_bits=args.gnn_fixed_bits if args.gnn_fixed_bits is not None else fixed)
    if is_mega(args):
        state.update(gnn_fixed_bits=model.gnn.fixed_weight_bits,
                     gnn_force_activation_bits=model.gnn.force_activation_bits)
    return state


def freeze_running_statistics(model):
    for module in model.gnn.modules():
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.eval()


def save_checkpoint(path, model, optimizer, epoch, best_validation, best_epoch, config, args):
    state = dict(model=model.state_dict(), epoch=epoch, epoch_complete=True,
                 best_validation=best_validation, best_epoch=best_epoch,
                 config=config, precision_state=precision_state(model, args), **capture_rng())
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    path = Path(path)
    # Keep immutable best versions: if the process dies between writing best
    # and last, the previous last checkpoint still has its matching best model.
    destination = path
    if path.name == "best.pt":
        destination = path.parent / "best_checkpoints" / f"epoch{epoch:03d}.pt"
        destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(state, temporary)
    os.replace(temporary, destination)
    if path.name == "best.pt":
        point_best(path.parent, epoch)


def point_best(directory, epoch):
    target = Path("best_checkpoints") / f"epoch{epoch:03d}.pt"
    temporary = directory / f"best.pt.link.{os.getpid()}"
    temporary.symlink_to(target)
    os.replace(temporary, directory / "best.pt")


def check_config(saved, current, keys):
    for key in keys:
        old = saved.get(key, {"precision_layout": "legacy", "gnn_quantization": "nodewise"}.get(key))
        if old != current[key]:
            raise ValueError(f"Checkpoint configuration mismatch: {key}; expected {old!r}, got {current[key]!r}")


def export_policy(model, args, directory, suffix=""):
    directory.mkdir(parents=True, exist_ok=True)
    bits = model.policy.export().clone()
    if args.precision_layout == "nodewise":
        names = list(model.policy_site_names)
    else:
        names = ["transformer", "gnn_input"] + [f"gnn_layer_{i}" for i in range(args.num_layers)]
    tf_fixed = getattr(model.transformer, "fixed_weight_bit", getattr(model.transformer, "fixed_bits", None))
    tf_fixed = int(tf_fixed) if tf_fixed is not None else None
    if tf_fixed is not None and tf_fixed < 0:
        tf_fixed = None
    gnn_fixed = getattr(model.gnn, "fixed_weight_bits", getattr(model.gnn, "fixed_bits", None))
    for index, name in enumerate(names):
        frontend = name.startswith("transformer")
        actual_fixed = tf_fixed if frontend else gnn_fixed
        if name.endswith(".w") and actual_fixed is not None:
            bits[:, index] = actual_fixed
        if frontend and args.scope not in ("joint", "frontend"):
            bits[:, index] = 32
        if not frontend and args.scope not in ("joint", "gnn"):
            bits[:, index] = 32
        elif not frontend and args.gnn_fixed_bits is not None:
            bits[:, index] = args.gnn_fixed_bits
    filename = "node_policy" + suffix + ".pt"
    torch.save(dict(node_bits=bits, candidates=args.candidate_bits, stages=names,
                    graph_scope="original Cora vertices only", auxiliary_bits=32,
                    precision_layout=args.precision_layout,
                    policy_scope="transformer_only" if is_mega(args) else "transformer_and_gnn"), directory / filename)
    histograms = {
        name: {str(bit): int((bits[:, index] == bit).sum()) for bit in sorted(set(args.candidate_bits + [32]))}
        for index, name in enumerate(names)
    }
    exported = dict(scope=args.scope, precision_layout=args.precision_layout,
                    gnn_quantization=getattr(args, "gnn_quantization", "nodewise"),
                    node_policy_file=filename, site_histograms=histograms,
                    auxiliary_weight_and_activation_bits=32,
                    weight_semantics="Shared FP32 master weights; each node selects a quantized view at every named .w site",
                    aggregation="FP32", force_bits=model.policy.force_bits)
    if is_mega(args):
        degree_filename = "gnn_degree_policy" + suffix + ".json"
        node_filename = "gnn_node_group_policy" + suffix + ".pt"
        enabled = args.scope in ("joint", "gnn")
        degree_policy = model.gnn.export_policy()
        degree_policy.update(active_in_scope=enabled, disabled_scope_bits=32 if not enabled else None,
                             policy_semantics="One activation scale and bit parameter per layer and full-graph degree group")
        node_bits = model.gnn.node_policy_bits().clone()
        if not enabled:
            node_bits.fill_(32)
        torch.save(dict(node_ids=torch.arange(node_bits.shape[0]),
                        node_to_group=model.gnn.node_to_group.detach().cpu(),
                        degree_values=model.gnn.degree_values.detach().cpu(),
                        stages=list(model.gnn.layer_names), activation_bits=node_bits,
                        weight_bits=degree_policy["weight_bits"] if enabled else {site: 32 for site in degree_policy["weight_bits"]},
                        auxiliary_bits=32, independent_per_node_parameters=False,
                        semantics="Lookup of shared degree-group activation bits, not independent node decisions"), directory / node_filename)
        write_json(directory / degree_filename, degree_policy)
        exported.update(gnn_degree_policy_file=degree_filename, gnn_node_group_lookup_file=node_filename,
                        gnn_policy=degree_policy,
                        weight_semantics="Transformer node-selected views of shared master weights; GNN fixed 4-bit shared weights with learned per-output scales unless explicitly overridden",
                        gnn_policy_semantics="MEGA degree sharing with fixed W4 and FP32 aggregation; no MEGA memory-loss objective or integer aggregation")
    if args.precision_layout == "legacy":
        exported["transformer"] = model.transformer.export_policy()
        exported["gnn"] = model.gnn.export_policy()
        if args.scope not in ("joint", "frontend"):
            exported["transformer"] = {name: 32 for name in exported["transformer"]}
        if args.scope not in ("joint", "gnn"):
            exported["gnn"]["weight_bits"] = {name: 32 for name in exported["gnn"]["weight_bits"]}
    write_json(directory / ("policy" + suffix + ".json"), exported)
    return exported


def initial_references(model, args, valid_loader, calibrate=False):
    """Matched validation references; only new MEGA models calibrate ranges."""
    original_scope, original_gnn_fixed = model.scope, model.gnn_fixed_bits
    original_precision = precision_state(model, args)
    baselines = {}
    try:
        for label in ("fp32", "uniform8"):
            progress_file(args, status="running", phase="calibration_fp32" if calibrate and label == "fp32" else "baseline_" + label,
                          completed_epochs=0)
            model.scope = "fp32" if label == "fp32" else "joint"
            model.gnn_fixed_bits = None
            model.policy.force_bits = 8
            model.transformer.set_fixed_weight_bits(8)
            model.gnn.set_fixed_weight_bits(8)
            if is_mega(args):
                model.gnn.set_force_activation_bits(8)
            if calibrate and label == "fp32":
                model.gnn.begin_calibration()
            baselines[label] = evaluate_preserving_rng(model, valid_loader, args.seed + 10000)
            if calibrate and label == "fp32":
                model.gnn.end_calibration()
                write_json(args.output / "gnn_calibration.json", dict(
                    split="validation_features", samples=baselines[label]["samples"],
                    performed_at=timestamp(), recalibrate_on_load=False,
                    policy=model.gnn.export_policy()))
            write_json(args.output / "baselines.json", baselines)
            print(json.dumps(dict(event="baseline", method=label, validation_accuracy=baselines[label]["accuracy"],
                                  samples=baselines[label]["samples"])), flush=True)
    finally:
        model.scope, model.gnn_fixed_bits = original_scope, original_gnn_fixed
        restore_precision(model, args, {"precision_state": original_precision})
    return baselines


def progress_file(args, **values):
    write_json(args.output / "progress.json", dict(updated_at=timestamp(), pid=os.getpid(),
                                                  target_epochs=args.epochs, **values))


def main(args):
    torch.set_num_threads(args.threads)
    set_random_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; use --device cpu for CPU verification")
    if args.resume:
        if args.resume.resolve() != (args.output / "last.pt").resolve():
            raise ValueError("--resume must point to the existing output directory's last.pt")
        if not (args.output / "best.pt").is_file() or not (args.output / "config.json").is_file():
            raise ValueError("Resume requires this run's config.json and best.pt alongside last.pt")
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(task="cora_node", auxiliary_precision="FP32", aggregation_precision="FP32",
                  quantization="integer STE with node-operation activation and weight choices" if args.precision_layout == "nodewise" else "legacy integer STE",
                  budget_penalty="lambda(epoch) * relu(C / C_fp32 - target_ratio)^2",
                  torch_version=torch.__version__, debug_run=bool(args.train_limit or args.eval_limit),
                  schedule="highest-bit warmup, linear budget ramp, fixed optimizer learning rates",
                  started_at=timestamp(),
                  source_sha256={path.name: fingerprint(path) for path in sorted((ROOT / "run/our_qat").glob("*.py"))})
    if is_mega(args):
        config.update(quantization="Transformer node-operation choices; GNN degree-shared activation scale and integer STE bit in 2..8, fixed W4 with per-output learned scale",
                      mega_alignment="Degree sharing and fixed W4 only; FP32 aggregation and end-to-end BitOps budget, without MEGA memory loss",
                      gnn_calibration="Once on FP32 validation features before training; restored from checkpoint on load",
                      schedule="Transformer highest-bit and GNN A8/W4 warmup, linear BitOps budget ramp, fixed optimizer learning rates")
    loaded = torch.load(args.resume or args.checkpoint, map_location="cpu") if args.resume or args.checkpoint else None
    if loaded:
        check_config(loaded["config"], config, RESUME_KEYS if args.resume else MODEL_KEYS)
        if args.resume and (not loaded.get("epoch_complete") or "optimizer" not in loaded):
            raise ValueError("Resume checkpoint must contain a completed epoch, optimizer and RNG state")
        if args.resume:
            expected_best = args.output / "best_checkpoints" / f"epoch{loaded['best_epoch']:03d}.pt"
            if not expected_best.is_file():
                raise ValueError("The best checkpoint referenced by last.pt is missing")
            best_saved = torch.load(expected_best, map_location="cpu")
            check_config(best_saved["config"], config, MODEL_KEYS)
            if best_saved["epoch"] != loaded["best_epoch"]:
                raise ValueError("Best checkpoint does not match the best epoch recorded in last.pt")
            del best_saved
            point_best(args.output, loaded["best_epoch"])
            config["started_at"] = loaded["config"].get("started_at", timestamp())
            config["resumed_at"] = timestamp()
    if not args.resume:
        write_json(args.output / "config.json", config)
    progress_file(args, status="running", phase="initialization", completed_epochs=loaded["epoch"] if args.resume else 0)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=str(args.model_cache), local_files_only=True)
    pretrained = AutoModel.from_pretrained(args.model_name, cache_dir=str(args.model_cache), local_files_only=True).to(device)
    data = CoraData(ROOT, args, tokenizer)
    config["dataset"] = dict(nodes=int(data.num_nodes), split_counts=data.task.counts,
                              topology_sha256=hashlib.sha256(data.task.topology.cpu().numpy().tobytes()).hexdigest(),
                              split_sha256={key: hashlib.sha256(value.cpu().numpy().tobytes()).hexdigest()
                                            for key, value in data.task.split.items()})
    if args.resume:
        if loaded["config"].get("dataset") != config["dataset"]:
            raise ValueError("Dataset topology or split IDs changed since the saved training checkpoint")
        if loaded["config"].get("source_sha256") != config["source_sha256"]:
            raise ValueError("Training source changed since checkpoint; restore the recorded source snapshot before resuming")
    semantics = data.semantic_descriptors(pretrained.get_input_embeddings(), device)
    params = SimpleNamespace(emb_dim=args.emb_dim, rwpe=None, num_layers=args.num_layers,
                             dropout=0.0, JK="last", llm_name="ST")
    base = build_model(params, device)
    if args.init_gnn.lower() != "none" and loaded is None:
        checkpoint = torch.load(args.init_gnn, map_location="cpu")
        base.load_state_dict(checkpoint["model"], strict=True)
        config["init_gnn_sha256"] = fingerprint(args.init_gnn)
        del checkpoint
    elif loaded:
        config["init_gnn_sha256"] = loaded["config"].get("init_gnn_sha256")
    transformer = QATTransformer(pretrained, tuple(args.candidate_bits))
    if is_mega(args):
        from run.our_qat.mega_gnn import MegaDegreeGNN
        gnn = MegaDegreeGNN(base, data.degree)
    else:
        gnn = JointGNN(base, tuple(args.candidate_bits))
    if args.precision_layout == "nodewise":
        names = ["transformer." + site for site in transformer.policy_sites] + ["gnn." + site for site in gnn.policy_sites]
    else:
        names = ["transformer", "gnn_input"] + [f"gnn_layer_{i}" for i in range(args.num_layers)]
    policy = NodePolicy(semantics, data.degree, len(names), tuple(args.candidate_bits),
                        args.allocation, args.policy_features, args.fixed_bits, args.high_fraction, args.seed,
                        stage_names=names, node_residual=args.precision_layout == "nodewise")
    model = JointModel(transformer, gnn, policy, data, args.text_batch_size, args.scope,
                       args.gnn_fixed_bits, precision_layout=args.precision_layout).to(device)
    optimizer = make_optimizer(model, args)
    start_epoch, best_validation, best_epoch = 1, -1.0, 0
    if loaded:
        model.load_state_dict(loaded["model"], strict=True)
        restore_precision(model, args, loaded)
        best_validation = loaded["best_validation"]
        best_epoch = loaded.get("best_epoch", loaded["epoch"]) if args.resume else loaded["epoch"]
        if args.resume:
            optimizer.load_state_dict(loaded["optimizer"])
            restore_rng(loaded)
            start_epoch = loaded["epoch"] + 1
            if start_epoch > args.epochs + 1:
                raise ValueError("Resume checkpoint exceeds requested total epochs")
        else:
            config["checkpoint_sha256"] = fingerprint(args.checkpoint)
            config["evaluated_checkpoint_epoch"] = loaded["epoch"]
    else:
        configure_precision(model, args, 1 if args.epochs else 0)
    del loaded
    write_json(args.output / "config.json", config)
    train_loader = data.loader("train", args.batch_size, args.train_limit, shuffle=True)
    valid_loader = data.loader("val", args.eval_batch_size, args.eval_limit)
    test_loader = data.loader("test", args.eval_batch_size, args.eval_limit)
    expected_train = min(args.train_limit, data.task.counts["train"]) if args.train_limit else data.task.counts["train"]
    print(json.dumps(dict(event="start", split_counts=data.task.counts, training_targets=expected_train, config=config)), flush=True)
    needs_calibration = is_mega(args) and not args.resume and not args.checkpoint
    if (args.epochs and not args.resume) or needs_calibration:
        # Both references use identical deterministic validation subgraphs and
        # unchanged pretrained parameters. Test labels remain untouched.
        baselines = initial_references(model, args, valid_loader, calibrate=needs_calibration)
        configure_precision(model, args, 1 if args.epochs else 0)
        # Save the actual initial policy as a recoverable epoch-zero checkpoint;
        # the baseline result is reused only when it is exactly that policy.
        if not is_mega(args) and args.scope == "joint" and args.warmup_epochs and max(args.candidate_bits) == 8 and args.gnn_fixed_bits in (None, 8):
            initial = baselines["uniform8"]
        elif not is_mega(args) and args.scope == "fp32":
            initial = baselines["fp32"]
        else:
            progress_file(args, status="running", phase="initial_policy_validation", completed_epochs=0)
            initial = evaluate_preserving_rng(model, valid_loader, args.seed + 10000)
        best_validation = initial["accuracy"]
        write_json(args.output / "initial_policy_validation.json", dict(epoch=0, **initial))
        if args.epochs:
            save_checkpoint(args.output / "best.pt", model, None, 0, best_validation, 0, config, args)
            save_checkpoint(args.output / "last.pt", model, optimizer, 0, best_validation, 0, config, args)
        export_policy(model, args, args.output / "policies", "_epoch000")
    epoch_durations = []
    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.monotonic()
        schedule = configure_precision(model, args, epoch)
        model.train()
        if args.freeze_bn:
            freeze_running_statistics(model)
        samples_seen, weighted_loss, steps = 0, 0.0, 0
        for step, batch in enumerate(train_loader, start=1):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            row = model.training_step(batch, schedule["budget_weight"], args.target_ratio,
                                      recompute=not args.direct_backward)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            if is_mega(args):
                model.gnn.project_parameters()
            count = int(batch.num_graphs)
            samples_seen += count
            weighted_loss += row["task_loss"] * count
            steps += 1
            row.update(epoch=epoch, step=step, samples=count, epoch_samples_seen=samples_seen,
                       gradient_norm=float(norm), budget_weight=schedule["budget_weight"],
                       warmup=schedule["warmup"], timestamp=timestamp(), process_id=os.getpid())
            append_json(args.output / "steps.jsonl", row)
            elapsed = time.monotonic() - epoch_start
            progress_file(args, status="running", phase="train", epoch=epoch, completed_epochs=epoch - 1,
                          step=step, steps_per_epoch=len(train_loader), training_targets=expected_train,
                          epoch_samples_seen=samples_seen, elapsed_epoch_seconds=elapsed,
                          estimated_epoch_training_seconds=elapsed * len(train_loader) / step,
                          last_step=row)
            print(json.dumps(dict(event="step", **row)), flush=True)
        if samples_seen != expected_train:
            raise RuntimeError(f"Epoch {epoch} visited {samples_seen} training targets; expected {expected_train}")
        summary = dict(epoch=epoch, train_loss=weighted_loss / samples_seen, training_targets=samples_seen,
                       steps=steps, warmup=schedule["warmup"], budget_weight=schedule["budget_weight"])
        if epoch % args.val_interval == 0 or epoch == args.epochs:
            progress_file(args, status="running", phase="validation", epoch=epoch, completed_epochs=epoch - 1,
                          training_targets=expected_train, epoch_samples_seen=samples_seen)
            validation = evaluate_preserving_rng(model, valid_loader, args.seed + 10000)
            summary.update(validation_accuracy=validation["accuracy"],
                           validation_bitops=validation["cold_encode_once"]["normalized_fp32"],
                           validation_samples=validation["samples"])
            write_json(args.output / "latest_validation.json", dict(epoch=epoch, **validation))
            export_policy(model, args, args.output / "policies", f"_epoch{epoch:03d}")
            if validation["accuracy"] > best_validation:
                best_validation, best_epoch = validation["accuracy"], epoch
                save_checkpoint(args.output / "best.pt", model, None, epoch, best_validation, best_epoch, config, args)
        summary.update(epoch_seconds=time.monotonic() - epoch_start, timestamp=timestamp(),
                       best_validation=best_validation, best_epoch=best_epoch)
        # The complete-epoch checkpoint is the durable resume boundary.
        save_checkpoint(args.output / "last.pt", model, optimizer, epoch, best_validation, best_epoch, config, args)
        append_json(args.output / "history.jsonl", summary)
        epoch_durations.append(summary["epoch_seconds"])
        progress_file(args, status="running", phase="epoch_complete", completed_epochs=epoch,
                      training_targets=expected_train, epoch_samples_seen=samples_seen,
                      best_validation=best_validation, best_epoch=best_epoch,
                      estimated_remaining_seconds=(args.epochs - epoch) * float(np.mean(epoch_durations)),
                      last_epoch=summary)
        print(json.dumps(dict(event="epoch", **summary)), flush=True)
    last_result = None
    if args.epochs:
        export_policy(model, args, args.output, "_last")
        progress_file(args, status="running", phase="final_last_validation", completed_epochs=args.epochs)
        last_validation = evaluate_preserving_rng(model, valid_loader, args.seed + 10000)
        progress_file(args, status="running", phase="final_last_test", completed_epochs=args.epochs)
        last_test = evaluate_preserving_rng(model, test_loader, args.seed + 10000)
        last_result = dict(epoch=args.epochs, validation=last_validation, test=last_test)
        write_json(args.output / "last_metrics.json", last_result)
        best = torch.load(args.output / "best.pt", map_location="cpu")
        model.load_state_dict(best["model"])
        restore_precision(model, args, best)
        best_epoch = best["epoch"]
        del best
    progress_file(args, status="running", phase="final_validation", completed_epochs=args.epochs, best_epoch=best_epoch)
    model.eval()
    validation = evaluate_preserving_rng(model, valid_loader, args.seed + 10000)
    progress_file(args, status="running", phase="final_test", completed_epochs=args.epochs, best_epoch=best_epoch)
    test = evaluate_preserving_rng(model, test_loader, args.seed + 10000)
    export_policy(model, args, args.output)
    results = dict(config=config, completed_epochs=args.epochs, best_epoch=best_epoch, validation=validation, test=test,
                   last_epoch_model=last_result,
                   conclusions="Compare validation-selected accuracy and achieved BitOps against matched baselines; no automatic superiority claim.",
                   budget_scope="Minibatch encode-once training surrogate; report achieved cold and cached evaluation budgets separately.")
    write_json(args.output / "metrics.json", results)
    progress_file(args, status="complete", phase="done", completed_epochs=args.epochs, best_epoch=best_epoch,
                  validation_accuracy=validation["accuracy"], test_accuracy=test["accuracy"])
    print(json.dumps(dict(event="done", best_epoch=best_epoch, completed_epochs=args.epochs,
                          validation_accuracy=validation["accuracy"], test_accuracy=test["accuracy"],
                          theoretical_fp32_reduction=test["cold_encode_once"]["fp32_reduction"],
                          theoretical_uniform8_reduction=test["cold_encode_once"]["uniform8_reduction"],
                          output=str(args.output))), flush=True)


if __name__ == "__main__":
    arguments = parse_args()
    try:
        main(arguments)
    except BaseException as error:
        # Keep an existing completed result intact if a caller accidentally reuses
        # its output directory without --resume.
        if arguments.output.is_dir() and not (arguments.output / "metrics.json").exists():
            previous = {}
            try:
                previous = json.loads((arguments.output / "progress.json").read_text())
            except (OSError, ValueError):
                pass
            if previous.get("pid") == os.getpid():
                previous.update(status="failed", error=repr(error), updated_at=timestamp())
                write_json(arguments.output / "progress.json", previous)
        raise
