"""Shared offline-feature RGAT trainer for the six original task builders."""
import argparse
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import random
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchmetrics.functional.classification import binary_auroc
from run.rgat_train.offline_data import load_data
from run.rgat_train.model import build_model


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(timespec="seconds")


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    temp.replace(path)


def save_checkpoint(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])


def early_stop_update(epoch, improved, bad_epochs, start=200, patience=10):
    """Begin counting at start+1; compare to the all-time validation best."""
    bad_epochs = 0 if epoch <= start or improved else bad_epochs + 1
    return bad_epochs, epoch > start and bad_epochs >= patience


def parse_args(task, argv=None):
    p = argparse.ArgumentParser(description=f"Train {task} RGAT with cached FP32 text features")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", "--num_epochs", type=int, default=300)
    p.add_argument("--early-stop-start", type=int, default=200)
    p.add_argument("--early-stop-patience", type=int, default=10)
    p.add_argument("--batch-size", "--batch_size", type=int, default=16)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--accumulation-steps", type=int, default=8)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument("--num-layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--hop", type=int, default=2)
    p.add_argument("--max-nodes-per-hop", type=int, default=100)
    p.add_argument("--feature-root", type=Path, default=ROOT / "run/mix_precision_exp/fp32")
    p.add_argument("--progress-every", type=int, default=25)
    p.add_argument("--memory-gb", type=float, default=10)
    p.add_argument("--resume", type=Path)
    p.add_argument("--preflight", action="store_true")
    a = p.parse_args(argv)
    if min(a.epochs, a.batch_size, a.eval_batch_size, a.accumulation_steps, a.threads,
           a.num_layers, a.heads, a.progress_every) < 1 or a.num_workers < 0:
        p.error("Epochs, batch sizes, accumulation, threads and dimensions must be positive")
    if a.memory_gb <= 0 or a.lr <= 0:
        p.error("Memory and learning rate must be positive")
    if a.early_stop_start < 0 or a.early_stop_patience < 1:
        p.error("Early-stop start must be nonnegative and patience positive")
    a.output = a.output.resolve()
    a.feature_root = a.feature_root.resolve()
    a.task = task
    a.emb_dim, a.llm_name, a.rwpe, a.JK, a.dropout = 768, "ST", None, "last", 0.0
    a.share_att, a.add_self_loops = False, False
    a.load_texts = a.load_text = False
    a.train_sample_size = a.eval_sample_size = -1
    return a


def run(a):
    a.output.mkdir(parents=True, exist_ok=True)
    if not a.resume and (a.output / "last_model.pt").exists():
        raise ValueError("Output already contains a training run; use --resume or another --output")
    started = time.monotonic()
    status = dict(task=a.task, pid=os.getpid(), backend="RGAT", started_at=now(), stage="loading",
                  epoch=0, total_epochs=a.epochs, step=0, train_samples=0, output=str(a.output))

    def progress(**updates):
        status.update(updates, updated_at=now(), elapsed_seconds=round(time.monotonic()-started, 2))
        write_json(a.output / "status.json", status)
        print(json.dumps(status, ensure_ascii=False), flush=True)

    progress()
    try:
        torch.set_num_threads(a.threads)
        torch.set_float32_matmul_precision("high")  # Matches existing standalone training entries.
        device = torch.device(a.device)
        if device.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("CUDA requested but unavailable")
            torch.cuda.set_device(device)
            total = torch.cuda.get_device_properties(device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(a.memory_gb*1024**3/total, .95), device)
        seed_all(a.seed)
        datasets, metadata = load_data(a.task, a)
        a.num_classes = metadata["num_classes"]
        model = build_model(a, device)
        optimizer = torch.optim.Adam(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=15, gamma=.5)
        params = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
        write_json(a.output / "config.json", dict(params=params, architecture=model.architecture_config,
                   data=metadata["summary"], matmul_precision="high", precision="FP32 parameters/features",
                   effective_batch_size=a.batch_size*a.accumulation_steps,
                   batchnorm_batch_size=a.batch_size, torch_version=torch.__version__))
        torch.save(dict(params=params, **metadata), a.output / "data_metadata.pt")
        loaders = {name: DataLoader(ds, batch_size=a.batch_size if name == "train" else a.eval_batch_size,
                   shuffle=name == "train", drop_last=False, num_workers=a.num_workers,
                   collate_fn=ds.get_collate_fn(), pin_memory=device.type == "cuda")
                   for name, ds in datasets.items()}

        def batch_loss(batch):
            logits = model(batch).reshape(-1, a.num_classes)
            labels = batch.bin_labels[batch.true_nodes_mask].reshape_as(logits)
            valid = torch.isfinite(labels)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[valid], labels[valid])
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("Non-finite BCE loss")
            return logits, loss

        if a.preflight:
            model.train()
            # Real train, validation and test graph shapes, without a full epoch.
            loss_values = {}
            for name, ds in datasets.items():
                batch = ds.get_collate_fn()([ds[i] for i in range(min(2, len(ds)))]).to(device)
                if name == "train":
                    optimizer.zero_grad(set_to_none=True)
                    _, loss = batch_loss(batch)
                    loss.backward()
                    attention_gradients = {n: float(p.grad.abs().sum()) for n, p in model.named_parameters()
                                           if n.endswith(".att") and p.grad is not None}
                    assert attention_gradients and any(v > 0 for v in attention_gradients.values())
                    assert all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters())
                    optimizer.step()
                    model.eval()
                else:
                    with torch.no_grad():
                        _, loss = batch_loss(batch)
                loss_values[name] = float(loss.detach())
            report = dict(task=a.task, status="passed", architecture=model.architecture_config,
                          full_split_counts=metadata["counts"], tested_items_per_split=2,
                          losses=loss_values, attention_gradient_l1=attention_gradients,
                          max_memory_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
            write_json(a.output / "preflight.json", report)
            progress(stage="preflight_complete", **report)
            return

        first_epoch, best_score, best_epoch, bad_epochs = 1, -math.inf, 0, 0
        if a.resume:
            checkpoint = torch.load(a.resume, map_location="cpu", weights_only=False)
            assert checkpoint["backend"] == "RGAT" and checkpoint["task"] == a.task
            assert checkpoint["feature_sha256"] == metadata["feature_sha256"]
            assert checkpoint["architecture"] == model.architecture_config
            model.load_state_dict(checkpoint["model"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            first_epoch = checkpoint["epoch"] + 1
            best_score, best_epoch = checkpoint["best_score"], checkpoint["best_epoch"]
            bad_epochs = checkpoint.get("early_stop_bad_epochs", 0)
            restore_rng(checkpoint["rng_state"])
            if not (a.output / "best_model.pt").exists():
                source_best = a.resume.parent / "best_model.pt"
                if not source_best.exists():
                    raise ValueError("Resume requires best_model.pt beside last checkpoint")
                import shutil
                shutil.copyfile(source_best, a.output / "best_model.pt")

        def evaluate(name, epoch):
            saved_rng = rng_state()
            seed_all(a.seed + (10000 if name == "val" else 20000))
            model.eval()
            seen, correct, total_loss = 0, 0, 0.0
            scores, targets = [], []
            try:
                with torch.no_grad():
                    for step, batch in enumerate(loaders[name], 1):
                        batch = batch.to(device)
                        logits, loss = batch_loss(batch)
                        target = batch.y.reshape(-1).long()
                        size = batch.num_graphs
                        seen += size
                        total_loss += float(loss) * size
                        if metadata["metric"] == "auc":
                            scores.append(logits.softmax(-1)[:, 1].cpu())
                            targets.append(target.cpu())
                        else:
                            correct += int((logits.argmax(-1) == target).sum())
                        if step == 1 or step % 100 == 0:
                            progress(stage="validation" if name == "val" else "testing", epoch=epoch,
                                     eval_step=step, eval_samples=seen, eval_total=len(datasets[name]))
                assert seen == len(datasets[name])
                score = float(binary_auroc(torch.cat(scores), torch.cat(targets))) if scores else correct / seen
                if not math.isfinite(score):
                    raise FloatingPointError("Non-finite evaluation metric")
                return dict(score=score, loss=total_loss / seen, samples=seen)
            finally:
                restore_rng(saved_rng)

        metrics_file = a.output / "metrics.csv"
        fields = ["epoch", "train_loss", "train_samples", "optimizer_steps", "valid_score", "valid_loss",
                  "metric", "best_score", "best_epoch", "lr", "epoch_seconds", "early_stop_bad_epochs"]
        stopped_early, completed_epochs = False, first_epoch - 1
        for epoch in range(first_epoch, a.epochs + 1):
            epoch_started = time.monotonic()
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss, seen, updates = 0.0, 0, 0
            progress(stage="training", epoch=epoch, step=0, total_steps=len(loaders["train"]),
                     train_samples=0, train_total=len(datasets["train"]), best_score=best_score if best_epoch else None)
            for step, batch in enumerate(loaders["train"]):
                batch = batch.to(device)
                _, loss = batch_loss(batch)
                size = batch.num_graphs
                window_start = (step // a.accumulation_steps) * a.accumulation_steps * a.batch_size
                window_samples = min(a.batch_size*a.accumulation_steps, len(datasets["train"])-window_start)
                (loss * size / window_samples).backward()
                total_loss += float(loss.detach()) * size
                seen += size
                if (step+1) % a.accumulation_steps == 0 or step+1 == len(loaders["train"]):
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    updates += 1
                if step == 0 or (step+1) % a.progress_every == 0 or step+1 == len(loaders["train"]):
                    progress(stage="training", epoch=epoch, step=step+1, train_samples=seen,
                             train_loss=total_loss/seen, optimizer_steps=updates,
                             peak_memory_gib=torch.cuda.max_memory_allocated(device)/1024**3 if device.type == "cuda" else None)
            assert seen == len(datasets["train"])
            valid = evaluate("val", epoch)
            improved = valid["score"] > best_score
            if improved:
                best_score, best_epoch = valid["score"], epoch
            bad_epochs, stop = early_stop_update(epoch, improved, bad_epochs,
                                                 a.early_stop_start, a.early_stop_patience)
            scheduler.step()
            checkpoint = dict(backend="RGAT", task=a.task, epoch=epoch, model=model.state_dict(),
                              optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                              best_score=best_score, best_epoch=best_epoch, valid_score=valid["score"],
                              architecture=model.architecture_config, params=params,
                              feature_sha256=metadata["feature_sha256"], rng_state=rng_state(),
                              early_stop_bad_epochs=bad_epochs, early_stopped=stop)
            if improved:
                save_checkpoint(a.output / "best_model.pt", checkpoint)
            save_checkpoint(a.output / "last_model.pt", checkpoint)
            row = dict(epoch=epoch, train_loss=total_loss/seen, train_samples=seen, optimizer_steps=updates,
                       valid_score=valid["score"], valid_loss=valid["loss"], metric=metadata["metric"],
                       best_score=best_score, best_epoch=best_epoch, lr=optimizer.param_groups[0]["lr"],
                       epoch_seconds=time.monotonic()-epoch_started, early_stop_bad_epochs=bad_epochs)
            exists = metrics_file.exists()
            with metrics_file.open("a", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=fields)
                if not exists:
                    writer.writeheader()
                writer.writerow(row)
            progress(stage="epoch_complete", **row)
            completed_epochs = epoch
            if stop:
                stopped_early = True
                progress(stage="early_stopped", epoch=epoch, early_stop_bad_epochs=bad_epochs)
                break
        best = torch.load(a.output / "best_model.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(best["model"], strict=True)
        del best
        test = evaluate("test", best_epoch)
        result = dict(task=a.task, backend="RGAT", completed_epochs=completed_epochs, best_epoch=best_epoch,
                      metric=metadata["metric"], best_valid_score=best_score, test=test,
                      load_texts=False, early_stopped=stopped_early, early_stop_bad_epochs=bad_epochs,
                      checkpoint=str(a.output / "best_model.pt"), full_split_counts=metadata["counts"])
        write_json(a.output / "result.json", result)
        progress(stage="completed", epoch=completed_epochs, **result)
    except BaseException as error:
        progress(stage="failed", error=str(error), traceback=traceback.format_exc())
        raise


def main(task, argv=None):
    args = parse_args(task, argv)
    os.chdir(ROOT)
    run(args)
