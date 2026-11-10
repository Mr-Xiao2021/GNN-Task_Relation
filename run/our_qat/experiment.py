"""Cora node classification with joint Transformer / GNN mixed-precision QAT."""
import argparse
import hashlib
import json
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace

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


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="New directory; existing runs are never overwritten")
    p.add_argument("--scope", choices=("joint", "frontend", "gnn", "fp32"), default="joint")
    p.add_argument("--allocation", choices=("learned", "uniform", "degree", "random"), default="learned")
    p.add_argument("--policy-features", choices=("both", "semantic", "topology"), default="both")
    p.add_argument("--candidate-bits", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--fixed-bits", type=int, default=8, help="Uniform activation and fixed baseline weight precision")
    p.add_argument("--gnn-fixed-bits", type=int, help="Hold ordinary GNN A/W at this width while comparing frontend policies")
    p.add_argument("--high-fraction", type=float, default=0.1)
    p.add_argument("--target-ratio", type=float, default=0.25, help="Training batch BitOps / identical FP32 workload")
    p.add_argument("--budget-weight", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--text-batch-size", type=int, default=8)
    p.add_argument("--max-length", type=int, default=500)
    p.add_argument("--max-nodes-per-hop", type=int, default=100)
    p.add_argument("--hop", type=int, default=2)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--emb-dim", type=int, default=768)
    p.add_argument("--transformer-lr", type=float, default=1e-5)
    p.add_argument("--gnn-lr", type=float, default=1e-4)
    p.add_argument("--policy-lr", type=float, default=1e-3)
    p.add_argument("--clip-lr", type=float, default=1e-3)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--model-name", default="sentence-transformers/multi-qa-distilbert-cos-v1")
    p.add_argument("--model-cache", type=Path, default=ROOT / "cache_data/model")
    p.add_argument("--init-gnn", default=str(DEFAULT_GNN), help="FP32 GNN warm start; 'none' for random initialization")
    p.add_argument("--checkpoint", type=Path, help="Evaluate this joint checkpoint; must also set --epochs 0")
    p.add_argument("--direct-backward", action="store_true", help="Keep all text activations; uses more memory")
    p.add_argument("--train-limit", type=int, default=0, help="Debug only: first N training targets; 0 is full split")
    p.add_argument("--eval-limit", type=int, default=0, help="Debug only: first N targets in each eval split")
    args = p.parse_args(argv)
    if sorted(set(args.candidate_bits)) != args.candidate_bits or any(b < 2 or b > 16 for b in args.candidate_bits):
        p.error("candidate bits must be unique, increasing integers in 2..16")
    if args.fixed_bits not in args.candidate_bits:
        p.error("--fixed-bits must be in --candidate-bits")
    if args.gnn_fixed_bits is not None and (args.gnn_fixed_bits not in args.candidate_bits or args.scope not in ("joint", "gnn")):
        p.error("--gnn-fixed-bits requires joint/gnn scope and a candidate bit width")
    if not 0 < args.target_ratio <= 1 or not 0 <= args.high_fraction <= 1 or args.budget_weight < 0:
        p.error("invalid target ratio, high fraction or budget weight")
    if args.epochs < 0 or args.train_limit < 0 or args.eval_limit < 0:
        p.error("epochs and sample limits must be nonnegative")
    if min(args.batch_size, args.eval_batch_size, args.text_batch_size, args.max_length,
           args.max_nodes_per_hop, args.num_layers, args.emb_dim, args.threads) <= 0:
        p.error("batch sizes and dimensions must be positive")
    if args.checkpoint and args.epochs:
        p.error("--checkpoint is a reload/evaluation entry: use --epochs 0")
    return args


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def make_optimizer(model, args):
    groups = {name: [] for name in ("transformer", "gnn", "policy", "clip")}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "clip_logits" in name:
            group = "clip"
        elif "weight_logits" in name or name.startswith("policy."):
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


def save_checkpoint(path, model, optimizer, epoch, best_validation, config):
    # The last checkpoint includes optimizer/RNG for future resume support.
    state = dict(model=model.state_dict(), epoch=epoch, best_validation=best_validation,
                 config=config, torch_rng=torch.get_rng_state(), numpy_rng=np.random.get_state(),
                 python_rng=random.getstate())
    if torch.cuda.is_available():
        state["cuda_rng"] = torch.cuda.get_rng_state_all()
    if optimizer is not None:
        state["optimizer"] = optimizer.state_dict()
    torch.save(state, path)


def main(args):
    torch.set_num_threads(args.threads)
    set_random_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available; use --device cpu for CPU verification")
    args.output.mkdir(parents=True, exist_ok=False)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(task="cora_node", auxiliary_precision="FP32", aggregation_precision="FP32",
                  quantization="integer STE, per-token activation / per-output-channel weights",
                  budget_penalty="lambda * relu(C / C_fp32 - target_ratio)^2",
                  torch_version=torch.__version__, debug_run=bool(args.train_limit or args.eval_limit))
    write_json(args.output / "config.json", config)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, cache_dir=str(args.model_cache), local_files_only=True)
    pretrained = AutoModel.from_pretrained(args.model_name, cache_dir=str(args.model_cache), local_files_only=True).to(device)
    data = CoraData(ROOT, args, tokenizer)
    semantics = data.semantic_descriptors(pretrained.get_input_embeddings(), device)
    params = SimpleNamespace(emb_dim=args.emb_dim, rwpe=None, num_layers=args.num_layers,
                             dropout=0.0, JK="last", llm_name="ST")
    base = build_model(params, device)
    if args.init_gnn.lower() != "none" and args.checkpoint is None:
        checkpoint = torch.load(args.init_gnn, map_location="cpu")
        base.load_state_dict(checkpoint["model"], strict=True)
        config["init_gnn_sha256"] = fingerprint(args.init_gnn)
    transformer = QATTransformer(pretrained, tuple(args.candidate_bits))
    gnn = JointGNN(base, tuple(args.candidate_bits))
    policy = NodePolicy(semantics, data.degree, args.num_layers + 2, tuple(args.candidate_bits),
                        args.allocation, args.policy_features, args.fixed_bits,
                        args.high_fraction, args.seed)
    model = JointModel(transformer, gnn, policy, data, args.text_batch_size, args.scope,
                       args.gnn_fixed_bits).to(device)
    if args.allocation != "learned":
        transformer.set_fixed_weight_bits(args.fixed_bits)
        gnn.set_fixed_weight_bits(args.fixed_bits)
    if args.gnn_fixed_bits is not None:
        gnn.set_fixed_weight_bits(args.gnn_fixed_bits)
    if args.checkpoint:
        loaded = torch.load(args.checkpoint, map_location="cpu")
        # Prevent accidentally evaluating the same weights under a different policy or workload.
        for key in ("scope", "allocation", "policy_features", "candidate_bits", "fixed_bits", "gnn_fixed_bits",
                    "high_fraction", "model_name", "num_layers", "emb_dim", "max_length",
                    "max_nodes_per_hop", "hop", "seed", "text_batch_size"):
            if loaded["config"].get(key) != config[key]:
                raise ValueError(f"Checkpoint configuration mismatch: {key}; use {loaded['config'].get(key)!r}")
        model.load_state_dict(loaded["model"], strict=True)
        config["checkpoint_sha256"] = fingerprint(args.checkpoint)
        config["evaluated_checkpoint_epoch"] = loaded["epoch"]
    write_json(args.output / "config.json", config)
    train_loader = data.loader("train", args.batch_size, args.train_limit, shuffle=True)
    valid_loader = data.loader("val", args.eval_batch_size, args.eval_limit)
    test_loader = data.loader("test", args.eval_batch_size, args.eval_limit)
    optimizer = make_optimizer(model, args)
    best_validation = loaded["best_validation"] if args.checkpoint else -1.0
    best_epoch = loaded["epoch"] if args.checkpoint else 0
    print(json.dumps(dict(event="start", split_counts=data.task.counts, config=config)), flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        set_random_seed(args.seed + epoch)
        statistics = []
        for step, batch in enumerate(train_loader, start=1):
            batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            row = model.training_step(batch,
                                      args.budget_weight if args.allocation == "learned" and args.scope != "fp32" else 0,
                                      args.target_ratio, recompute=not args.direct_backward)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            row.update(epoch=epoch, step=step, gradient_norm=float(norm))
            statistics.append(row)
            with (args.output / "steps.jsonl").open("a") as stream:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            print(json.dumps(dict(event="step", **row)), flush=True)
        validation = model.evaluate(valid_loader, args.seed + 10000)
        if validation["accuracy"] > best_validation:
            best_validation, best_epoch = validation["accuracy"], epoch
            save_checkpoint(args.output / "best.pt", model, None, epoch, best_validation, config)
        summary = dict(epoch=epoch, train_loss=float(np.mean([x["task_loss"] for x in statistics])),
                       validation_accuracy=validation["accuracy"],
                       validation_bitops=validation["cold_encode_once"]["normalized_fp32"])
        with (args.output / "history.jsonl").open("a") as stream:
            stream.write(json.dumps(summary) + "\n")
        print(json.dumps(dict(event="epoch", **summary)), flush=True)
    if args.epochs:
        save_checkpoint(args.output / "last.pt", model, optimizer, args.epochs, best_validation, config)
        model.load_state_dict(torch.load(args.output / "best.pt", map_location="cpu")["model"])
    model.eval()
    validation = model.evaluate(valid_loader, args.seed + 10000)
    # Test labels are accessed for this final evaluation only, after validation selection.
    test = model.evaluate(test_loader, args.seed + 10000)
    bits = model.policy.export()
    effective_bits = bits.clone()
    if args.scope not in ("joint", "frontend"):
        effective_bits[:, 0] = 32
    if args.scope not in ("joint", "gnn"):
        effective_bits[:, 1:] = 32
    elif args.gnn_fixed_bits is not None:
        effective_bits[:, 1:] = args.gnn_fixed_bits
    torch.save(dict(node_bits=effective_bits, candidates=args.candidate_bits,
                    stages=["transformer", "gnn_input"] + [f"gnn_layer_{i}" for i in range(args.num_layers)],
                    graph_scope="original Cora vertices only", auxiliary_bits=32), args.output / "node_policy.pt")
    exported = dict(transformer=transformer.export_policy(), gnn=gnn.export_policy(),
                    stage_histograms=[{str(bit): int((effective_bits[:, i] == bit).sum())
                                       for bit in sorted(set(args.candidate_bits + [32]))}
                                      for i in range(effective_bits.shape[1])])
    if args.scope not in ("joint", "frontend"):
        exported["transformer"] = {name: 32 for name in exported["transformer"]}
    if args.scope not in ("joint", "gnn"):
        exported["gnn"]["weight_bits"] = {name: 32 for name in exported["gnn"]["weight_bits"]}
    exported["scope"] = args.scope
    exported["auxiliary_weight_and_activation_bits"] = 32
    write_json(args.output / "policy.json", exported)
    results = dict(config=config, best_epoch=best_epoch, validation=validation, test=test,
                   conclusions="Development result; no claim of superiority to HEAT without matched-budget multi-seed comparisons.",
                   budget_scope="Minibatch encode-once training surrogate; report achieved cold and cached evaluation budgets separately.")
    write_json(args.output / "metrics.json", results)
    print(json.dumps(dict(event="done", validation_accuracy=validation["accuracy"], test_accuracy=test["accuracy"],
                          theoretical_fp32_reduction=test["cold_encode_once"]["fp32_reduction"],
                          theoretical_uniform8_reduction=test["cold_encode_once"]["uniform8_reduction"],
                          output=str(args.output))), flush=True)


if __name__ == "__main__":
    main(parse_args())
