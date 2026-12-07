"""Bounded CPU integration checks of training, resume, metrics, and early stop.

Uses tiny synthetic PyG datasets only inside this test. Real RGAT layers and
the production training loop are exercised. Temporary checkpoints stay under
run/rgat_train/checks and are removed after the checks finish.
"""
import csv
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("TRITON_CACHE_DIR", str(HERE / "checks" / "triton"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("WANDB_MODE", "disabled")

import torch
from torch_geometric.data import Batch, Data
from run.rgat_train import trainer


class SmallDataset:
    def __init__(self, count, classes, split, seed):
        self.graphs, self.visited = [], []
        generator = torch.Generator().manual_seed(seed)
        nodes = classes + 3
        for sample in range(count):
            edges, types = [], []
            for relation in range(5):
                for dst in range(nodes):
                    for offset in (1, 2):
                        edges.append(((dst + offset + relation) % nodes, dst))
                        types.append(relation)
            label = sample % classes
            mask = torch.tensor([False] * 3 + [True] * classes)
            labels = torch.zeros(nodes)
            labels[3 + label] = 1
            self.graphs.append(Data(
                x=torch.randn(nodes, 768, generator=generator),
                edge_attr=torch.randn(len(edges), 768, generator=generator),
                edge_index=torch.tensor(edges, dtype=torch.long).T.contiguous(),
                edge_type=torch.tensor(types), true_nodes_mask=mask,
                bin_labels=labels, y=torch.tensor([[label]]),
                sample_id=torch.tensor([sample]),
            ))

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        self.visited.append(int(index))
        return self.graphs[index].clone()

    def get_collate_fn(self):
        return Batch.from_data_list


def small_data(task, params):
    classes = 2 if task.endswith("link") else 7
    datasets = {name: SmallDataset(count, classes, name, 100 + index)
                for index, (name, count) in enumerate((("train", 5), ("val", 3), ("test", 4)))}
    metadata = dict(num_classes=classes, metric="auc" if classes == 2 else "accuracy",
                    counts={name: len(ds) for name, ds in datasets.items()},
                    feature_sha256="synthetic-cpu-integration-v1", summary={"synthetic": True})
    return datasets, metadata


def early_stopping_checks():
    bad, stop_epoch = 0, None
    for epoch in range(1, 301):
        bad, stop = trainer.early_stop_update(epoch, epoch == 1, bad)
        if epoch <= 200:
            assert bad == 0 and not stop
        if stop:
            stop_epoch = epoch
            break
    assert stop_epoch == 210
    bad, improved_stop = 0, None
    for epoch in range(1, 301):
        bad, stop = trainer.early_stop_update(epoch, epoch in (1, 205), bad)
        if epoch == 205:
            assert bad == 0
        if stop:
            improved_stop = epoch
            break
    assert improved_stop == 215
    bad = 7  # State saved after epoch 207.
    resumed_stops = []
    for epoch in range(208, 211):
        bad, stop = trainer.early_stop_update(epoch, False, bad)
        if stop:
            resumed_stops.append(epoch)
    assert resumed_stops == [210]
    return dict(no_stop_through_epoch=200, no_improvement_stop_epoch=210,
                improvement_at_205_stop_epoch=215, resumed_counter_stop_epoch=210)


def arguments(task, output, epochs, resume=None):
    argv = ["--output", str(output), "--device", "cpu", "--epochs", str(epochs),
            "--num-layers", "1", "--batch-size", "2", "--eval-batch-size", "2",
            "--accumulation-steps", "2", "--threads", "2", "--seed", "7"]
    if resume:
        argv += ["--resume", str(resume)]
    return trainer.parse_args(task, argv)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=False)


def read_metrics(path):
    with path.open() as handle:
        return list(csv.DictReader(handle))


def check_run(output, epochs, expected_metric):
    result = json.loads((output / "result.json").read_text())
    assert result["completed_epochs"] == epochs
    assert result["full_split_counts"] == {"train": 5, "val": 3, "test": 4}
    assert result["test"]["samples"] == 4
    assert result["metric"] == expected_metric
    assert 0 <= result["test"]["score"] <= 1
    rows = read_metrics(output / "metrics.csv")
    assert [int(row["epoch"]) for row in rows] == list(range(1, epochs + 1))
    assert all(int(row["train_samples"]) == 5 and int(row["optimizer_steps"]) == 2 for row in rows)
    last = load_checkpoint(output / "last_model.pt")
    best = load_checkpoint(output / "best_model.pt")
    assert last["epoch"] == epochs and last["backend"] == "RGAT"
    assert best["epoch"] == result["best_epoch"]
    return result


def main():
    torch.set_num_threads(2)
    checks = dict(early_stopping=early_stopping_checks())
    print("Early-stopping sequences passed", flush=True)
    directory = HERE / "checks"
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="training_integration_", dir=directory) as temporary:
        root = Path(temporary)
        continuous, resumed, auc = (root / name for name in ("continuous", "resumed", "auc"))
        # Two CPU RGAT runs must produce exactly the same last checkpoint:
        # uninterrupted two epochs versus one epoch + checkpoint resume.
        with patch.object(trainer, "load_data", side_effect=small_data):
            trainer.run(arguments("cora_node", continuous, 2))
            continuous_result = check_run(continuous, 2, "accuracy")
            trainer.run(arguments("cora_node", resumed, 1))
            trainer.run(arguments("cora_node", resumed, 2, resumed / "last_model.pt"))
            resumed_result = check_run(resumed, 2, "accuracy")
            trainer.run(arguments("cora_link", auc, 1))
            auc_result = check_run(auc, 1, "auc")
        a = load_checkpoint(continuous / "last_model.pt")
        b = load_checkpoint(resumed / "last_model.pt")
        assert a["model"].keys() == b["model"].keys()
        assert all(torch.equal(a["model"][key], b["model"][key]) for key in a["model"])
        for key in ("epoch", "best_score", "best_epoch", "valid_score", "early_stop_bad_epochs"):
            assert a[key] == b[key], key
        assert a["scheduler"] == b["scheduler"]
        assert continuous_result["test"] == resumed_result["test"]
        # Exact sample-normalization oracle: with 5 graphs, the actual last
        # accumulation window has one graph. Assert its backward loss scale is
        # 1, while the first two microbatches each receive scale 1/2. Capture
        # the autograd seed at BCE outputs, independent of the loop's formula.
        backward_scales = []
        original_bce = torch.nn.functional.binary_cross_entropy_with_logits

        def observe_bce(*args, **kwargs):
            loss = original_bce(*args, **kwargs)
            if loss.requires_grad:
                loss.register_hook(lambda gradient: backward_scales.append(float(gradient)))
            return loss

        scaling = root / "scaling"
        with patch.object(trainer, "load_data", side_effect=small_data), \
             patch.object(torch.nn.functional, "binary_cross_entropy_with_logits", side_effect=observe_bce):
            trainer.run(arguments("cora_link", scaling, 1))
        assert backward_scales == [0.5, 0.5, 1.0], backward_scales
        checks.update(
            status="passed", real_rgat_layers=1, feature_dimension=768,
            accuracy_path=True, auc_path=True,
            full_split_counts={"train": 5, "val": 3, "test": 4},
            train_microbatch_size=2, accumulation_steps=2, optimizer_steps_per_epoch=2,
            observed_backward_loss_scales=backward_scales,
            continuous_vs_resume_state_dict_exact=True,
            continuous_vs_resume_scheduler_and_metrics_exact=True,
            best_and_last_checkpoint_saved=True, temporary_checkpoints_removed=True,
            accuracy_test=continuous_result["test"], auc_test=auc_result["test"],
        )
    (directory / "training_cpu.json").write_text(json.dumps(checks, indent=2) + "\n")
    print(json.dumps(checks), flush=True)


if __name__ == "__main__":
    main()
