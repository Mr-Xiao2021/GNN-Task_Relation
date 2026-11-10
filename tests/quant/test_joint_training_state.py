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
    initial_references, make_optimizer, precision_state,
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
        self.assertEqual(args.gnn_quantization, "nodewise")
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
        check_config({}, {"gnn_quantization": "nodewise"}, ["gnn_quantization"])
        with self.assertRaisesRegex(ValueError, "gnn_quantization"):
            check_config({}, {"gnn_quantization": "mega_degree"}, ["gnn_quantization"])


class MegaTrainerModel(TinyModel):
    """Small real GNN so trainer checks exercise calibration and parameters."""

    def __init__(self):
        super().__init__()
        from torch_geometric.data import Data
        from models.model import BinGraphModel, PyGRGCNEdge
        from run.our_qat.mega_gnn import MegaDegreeGNN

        base = BinGraphModel(PyGRGCNEdge(2, 5, 8, 8), "ST", 8, 1)
        base.llm_proj = nn.Linear(6, 8)
        self.gnn = MegaDegreeGNN(base, torch.tensor([3, 3]))
        self.graph = Data(
            x=torch.randn(5, 6),
            edge_index=torch.tensor([[0, 1, 0, 2, 2, 3, 2, 4], [1, 0, 2, 0, 3, 2, 4, 2]]),
            edge_type=torch.tensor([0, 0, 1, 2, 3, 4, 3, 4]),
            edge_attr=torch.randn(8, 6),
            feat_node_mask=torch.tensor([True, True, False, False, False]),
            true_nodes_mask=torch.tensor([False, False, False, True, True]),
        )
        self.groups = torch.tensor([0, 0, -1, -1, -1])
        self.scope, self.gnn_fixed_bits = "joint", None
        self.policy_site_names = self.policy_site_names[:2]
        self.calls = []

    def evaluate(self, loader, seed):
        self.eval()
        self.calls.append((self.scope, self.gnn.calibrating, self.gnn.force_activation_bits,
                           self.gnn.fixed_weight_bits))
        groups = self.groups if self.scope != "fp32" or self.gnn.calibrating else None
        with torch.no_grad():
            output = self.gnn(self.graph, groups)
        return dict(accuracy=float(torch.isfinite(output).float().mean()), samples=2)


class MegaTrainingStateTests(unittest.TestCase):
    def args(self, **overrides):
        return arguments(gnn_quantization="mega_degree", seed=1, transformer_lr=1e-6,
                         gnn_lr=1e-5, policy_lr=1e-3, clip_lr=1e-4, **overrides)

    def test_mega_warmup_and_explicit_fixed_override_roundtrip(self):
        model, args = MegaTrainerModel(), self.args()
        configure_precision(model, args, 1)
        self.assertEqual(model.gnn.force_activation_bits, 8)
        self.assertEqual(model.gnn.fixed_weight_bits, 4)
        saved = precision_state(model, args)
        configure_precision(model, args, 6)
        self.assertIsNone(model.gnn.force_activation_bits)
        self.assertEqual(model.gnn.fixed_weight_bits, 4)
        restore_precision(model, args, {"precision_state": saved})
        self.assertEqual(model.gnn.force_activation_bits, 8)
        self.assertEqual(model.gnn.fixed_weight_bits, 4)
        fixed = self.args(gnn_fixed_bits=3)
        configure_precision(model, fixed, 1)
        self.assertEqual((model.gnn.force_activation_bits, model.gnn.fixed_weight_bits), (3, 3))
        configure_precision(model, fixed, 6)
        self.assertEqual((model.gnn.force_activation_bits, model.gnn.fixed_weight_bits), (3, 3))

    def test_optimizer_routes_megas_bits_and_scales_separately(self):
        model, args = MegaTrainerModel(), self.args()
        optimizer = make_optimizer(model, args)
        assignments = {id(parameter): (group["name"], group["lr"])
                       for group in optimizer.param_groups for parameter in group["params"]}
        for name, parameter in model.named_parameters():
            if name.endswith(".bit"):
                self.assertEqual(assignments[id(parameter)], ("policy", args.policy_lr))
            elif name.endswith(".scale"):
                self.assertEqual(assignments[id(parameter)], ("clip", args.clip_lr))
            elif name.startswith("gnn.base."):
                self.assertEqual(assignments[id(parameter)], ("gnn", args.gnn_lr))

    def test_calibration_baselines_restore_warmup_and_checkpoint_preserves_ranges(self):
        model, args = MegaTrainerModel(), self.args()
        configure_precision(model, args, 1)
        with tempfile.TemporaryDirectory() as directory:
            args.output = Path(directory)
            initial_references(model, args, None, calibrate=True)
            self.assertEqual(model.calls, [("fp32", True, 8, 8), ("joint", False, 8, 8)])
            self.assertEqual((model.gnn.force_activation_bits, model.gnn.fixed_weight_bits), (8, 4))
            self.assertTrue(bool(model.gnn.calibration_complete))
            report = json.loads((args.output / "gnn_calibration.json").read_text())
            self.assertEqual(report["split"], "validation_features")
            self.assertEqual(report["samples"], 2)
            self.assertGreater(sum(row["calibration_observations"] for row in
                                   report["policy"]["degree_groups"]["projection"]), 0)
            saved = dict(model=copy.deepcopy(model.state_dict()), precision_state=precision_state(model, args))
            restored = MegaTrainerModel()
            restored.load_state_dict(saved["model"])
            restore_precision(restored, args, saved)
            before = restored.gnn.calibration_observations.clone()
            initial_references(restored, args, None, calibrate=False)
            self.assertTrue(torch.equal(before, restored.gnn.calibration_observations))
            self.assertEqual(restored.calls[0], ("fp32", False, 8, 8))
            self.assertEqual((restored.gnn.force_activation_bits, restored.gnn.fixed_weight_bits), (8, 4))

    def test_export_keeps_frontend_table_separate_from_group_lookup(self):
        model, args = MegaTrainerModel(), self.args()
        configure_precision(model, args, 1)
        with tempfile.TemporaryDirectory() as directory:
            args.output = Path(directory)
            initial_references(model, args, None, calibrate=True)
            configure_precision(model, args, 6)
            with torch.no_grad():
                model.gnn.activation_quantizers["projection"].bit.fill_(3.2)
            # TinyPolicy has four columns; the real MEGA policy only has frontend sites.
            model.policy.export = lambda: torch.tensor([[2, 4], [4, 8]])
            export_policy(model, args, args.output)
            frontend = torch.load(args.output / "node_policy.pt")
            lookup = torch.load(args.output / "gnn_node_group_policy.pt")
            self.assertEqual(frontend["policy_scope"], "transformer_only")
            self.assertEqual(frontend["node_bits"].shape, (2, 2))
            self.assertFalse(lookup["independent_per_node_parameters"])
            self.assertEqual(lookup["node_to_group"].tolist(), [0, 0])
            self.assertEqual(lookup["activation_bits"][:, 0].tolist(), [3, 3])
            self.assertEqual(set(lookup["weight_bits"].values()), {4})
            args.scope = "frontend"
            export_policy(model, args, args.output, "_disabled")
            disabled = torch.load(args.output / "gnn_node_group_policy_disabled.pt")
            self.assertTrue((disabled["activation_bits"] == 32).all())


if __name__ == "__main__":
    unittest.main()
