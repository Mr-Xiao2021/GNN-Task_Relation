"""Trainer invariants for long-running joint QAT jobs (offline CPU tests)."""
import copy
import json
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from run.our_qat.experiment import (
    capture_rng, check_config, configure_precision, evaluate_preserving_rng,
    export_policy, freeze_running_statistics, parse_args, point_best,
    restore_precision, restore_rng, save_checkpoint,
)


class PrecisionModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([0.2, -0.5]))
        self.norm = nn.BatchNorm1d(2)
        self.fixed_bits = None

    def set_fixed_weight_bits(self, bits):
        self.fixed_bits = bits


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.force_bits = None

    def export(self):
        return torch.tensor([[2, 4, 8, 2], [4, 8, 2, 4]])


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.transformer = PrecisionModule()
        self.gnn = PrecisionModule()
        self.policy = TinyPolicy()
        self.policy_site_names = ["transformer.layer0_q.a", "transformer.layer0_q.w",
                                  "gnn.projection.a", "gnn.projection.w"]

    def evaluate(self, loader, seed):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        return dict(value=float(torch.rand(())))


def arguments(**overrides):
    values = dict(epochs=200, warmup_epochs=5, budget_ramp_epochs=20,
                  candidate_bits=[2, 4, 8], allocation="learned", fixed_bits=8,
                  gnn_fixed_bits=None, scope="joint", budget_weight=5.0,
                  precision_layout="nodewise", num_layers=1)
    values.update(overrides)
    return SimpleNamespace(**values)


def random_step(model, optimizer):
    optimizer.zero_grad(set_to_none=True)
    target = torch.randn(2) + float(np.random.rand()) + random.random()
    loss = ((model.transformer.weight - target) ** 2).sum() + model.gnn.weight.square().sum()
    loss.backward()
    optimizer.step()


class TrainingStateTests(unittest.TestCase):
    def test_full_run_defaults_and_checkpoint_mode_validation(self):
        args = parse_args(["--output", "/tmp/unused-joint-trainer-test", "--device", "cpu"])
        self.assertEqual((args.epochs, args.train_limit, args.eval_limit), (200, 0, 0))
        self.assertEqual((args.max_length, args.max_nodes_per_hop), (500, 100))
        self.assertEqual(args.precision_layout, "nodewise")
        self.assertTrue(args.freeze_bn)

    def test_warmup_and_budget_ramp_have_recoverable_boundaries(self):
        model, args = TinyModel(), arguments()
        phase = configure_precision(model, args, 5)
        self.assertEqual(phase["budget_weight"], 0)
        self.assertEqual(model.policy.force_bits, 8)
        self.assertEqual(model.transformer.fixed_bits, 8)
        phase = configure_precision(model, args, 6)
        self.assertEqual(phase["budget_weight"], 0.25)
        self.assertIsNone(model.policy.force_bits)
        self.assertIsNone(model.gnn.fixed_bits)
        self.assertEqual(configure_precision(model, args, 25)["budget_weight"], 5)
        self.assertEqual(configure_precision(model, args, 200)["budget_weight"], 5)
        fixed = arguments(gnn_fixed_bits=4)
        configure_precision(model, fixed, 5)
        self.assertEqual(model.gnn.fixed_bits, 4)

    def test_validation_preserves_training_rng(self):
        model = TinyModel()
        torch.manual_seed(17)
        np.random.seed(17)
        random.seed(17)
        before = capture_rng()
        evaluate_preserving_rng(model, None, 555)
        actual = (torch.rand(4), np.random.rand(4), random.random())
        restore_rng(before)
        expected = (torch.rand(4), np.random.rand(4), random.random())
        self.assertTrue(torch.equal(actual[0], expected[0]))
        np.testing.assert_array_equal(actual[1], expected[1])
        self.assertEqual(actual[2], expected[2])

    def test_resume_restores_optimizer_rng_and_preserves_old_best_after_interruption(self):
        torch.manual_seed(11)
        np.random.seed(11)
        random.seed(11)
        model, args = TinyModel(), arguments()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        configure_precision(model, args, 1)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            save_checkpoint(directory / "best.pt", model, None, 0, 0.5, 0, {}, args)
            random_step(model, optimizer)
            save_checkpoint(directory / "last.pt", model, optimizer, 1, 0.5, 0, {}, args)
            state = torch.load(directory / "last.pt", map_location="cpu")
            random_step(model, optimizer)
            random_step(model, optimizer)
            expected = copy.deepcopy(model.state_dict())
            expected_rng_next = (torch.rand(4), np.random.rand(4), random.random())
            # Simulate death after a newer best file but before the last commit.
            save_checkpoint(directory / "best.pt", model, None, 3, 0.7, 3, {}, args)
            self.assertTrue((directory / "best_checkpoints/epoch000.pt").is_file())
            point_best(directory, state["best_epoch"])
            self.assertEqual(torch.load(directory / "best.pt")["epoch"], 0)
            resumed = TinyModel()
            resumed.load_state_dict(state["model"])
            resumed_optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.9)
            resumed_optimizer.load_state_dict(state["optimizer"])
            restore_rng(state)
            restore_precision(resumed, args, state)
            self.assertEqual(resumed.policy.force_bits, 8)
            random_step(resumed, resumed_optimizer)
            random_step(resumed, resumed_optimizer)
            for name, tensor in expected.items():
                self.assertTrue(torch.equal(tensor, resumed.state_dict()[name]), name)
            actual_rng_next = (torch.rand(4), np.random.rand(4), random.random())
            self.assertTrue(torch.equal(expected_rng_next[0], actual_rng_next[0]))
            np.testing.assert_array_equal(expected_rng_next[1], actual_rng_next[1])
            self.assertEqual(expected_rng_next[2], actual_rng_next[2])

    def test_bn_freeze_only_stops_gnn_running_statistics(self):
        model = TinyModel().train()
        freeze_running_statistics(model)
        self.assertFalse(model.gnn.norm.training)
        self.assertTrue(model.gnn.norm.weight.requires_grad)
        self.assertTrue(model.transformer.norm.training)

    def test_nodewise_export_reports_effective_scope_and_weight_choices(self):
        model, args = TinyModel(), arguments(scope="frontend")
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            export_policy(model, args, directory)
            saved = torch.load(directory / "node_policy.pt")
            self.assertTrue(torch.equal(saved["node_bits"][:, :2], model.policy.export()[:, :2]))
            self.assertTrue((saved["node_bits"][:, 2:] == 32).all())
            report = json.loads((directory / "policy.json").read_text())
            self.assertEqual(report["site_histograms"]["transformer.layer0_q.w"]["4"], 1)
            self.assertEqual(report["site_histograms"]["gnn.projection.w"]["32"], 2)

    def test_export_uses_actual_fixed_weights_in_degree_baseline(self):
        model, args = TinyModel(), arguments(allocation="degree")
        model.transformer.set_fixed_weight_bits(8)
        model.gnn.set_fixed_weight_bits(4)
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            export_policy(model, args, directory)
            bits = torch.load(directory / "node_policy.pt")["node_bits"]
            self.assertTrue((bits[:, 1] == 8).all())
            self.assertTrue((bits[:, 3] == 4).all())
            self.assertTrue(torch.equal(bits[:, 0], model.policy.export()[:, 0]))
            self.assertTrue(torch.equal(bits[:, 2], model.policy.export()[:, 2]))

    def test_legacy_checkpoints_cannot_silently_load_as_nodewise(self):
        check_config({}, {"precision_layout": "legacy"}, ["precision_layout"])
        with self.assertRaisesRegex(ValueError, "precision_layout"):
            check_config({}, {"precision_layout": "nodewise"}, ["precision_layout"])


if __name__ == "__main__":
    unittest.main()
