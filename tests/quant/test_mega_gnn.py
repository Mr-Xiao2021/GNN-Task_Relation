"""MEGA sharing on RGCN preserves FP32 paths and differentiable accounting."""

import copy
import unittest

import torch
from torch import nn
from torch_geometric.data import Data

from models.model import BinGraphModel, PyGRGCNEdge
from run.our_qat.core import CostLedger
from run.our_qat.mega_gnn import MegaDegreeGNN


def fixture(layers=2):
    torch.manual_seed(11)
    base = BinGraphModel(PyGRGCNEdge(layers, 5, 8, 8), "ST", 8, 1)
    base.llm_proj = nn.Linear(6, 8)
    graph = Data(
        x=torch.randn(6, 6),
        edge_index=torch.tensor([[0, 1, 1, 2, 0, 3, 3, 4, 3, 5],
                                 [1, 0, 2, 1, 3, 0, 4, 3, 5, 3]]),
        edge_type=torch.tensor([0, 0, 0, 0, 1, 2, 3, 4, 3, 4]),
        edge_attr=torch.randn(10, 6),
        feat_node_mask=torch.tensor([True, True, True, False, False, False]),
        true_nodes_mask=torch.tensor([False, False, False, False, True, True]),
    )
    # Node 3 is an original graph node absent from this sampled prompt graph.
    # Its degree group must be preserved and explicitly marked as unobserved.
    model = MegaDegreeGNN(base, torch.tensor([3, 3, 5, 8])).eval()
    groups = torch.tensor([0, 0, 1, -1, -1, -1])
    return model, graph, groups


def calibrate(model, graph, groups):
    model.begin_calibration()
    with torch.no_grad():
        model(graph, groups)
    return model.end_calibration()


class MegaGNNTests(unittest.TestCase):
    def test_fp32_and_calibration_match_original_without_mutating_batch(self):
        model, graph, groups = fixture()
        expected = model.base(graph.clone())
        inputs = graph.x.clone()
        ledger = CostLedger()
        torch.testing.assert_close(model(graph, ledger=ledger), expected, atol=1e-7, rtol=1e-6)
        model.begin_calibration()
        actual = model(graph, groups)
        model.end_calibration()
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
        torch.testing.assert_close(graph.x, inputs, atol=0, rtol=0)
        self.assertEqual(ledger.summary()["fp32_reduction"], 1)

    def test_exact_degree_sharing_per_layer_includes_relation_and_root(self):
        model, graph, groups = fixture()
        exported = calibrate(model, graph, groups)
        self.assertEqual(model.policy_sites, [])
        self.assertEqual(len(model.weight_logits), 0)
        self.assertEqual(list(model.activation_quantizers), ["projection", "layer0", "layer1"])
        self.assertEqual(model.node_to_group.tolist(), [0, 0, 1, 2])
        self.assertEqual(model.degree_counts.tolist(), [2, 1, 1])
        self.assertEqual(model._site_layers["layer0_root"], model._site_layers["layer0_relation4"])
        self.assertIsNot(model.activation_quantizers["layer0"], model.activation_quantizers["layer1"])
        for name, values in exported["degree_groups"].items():
            self.assertEqual([value["calibration_fallback"] for value in values], [False, False, True])
            self.assertEqual([value["observed_during_calibration"] for value in values], [True, True, False])
            self.assertAlmostEqual(values[2]["scale"], max(values[0]["scale"], values[1]["scale"]))
            quantizer = model.activation_quantizers[name]
            with torch.no_grad():
                quantizer.bit.copy_(torch.tensor([3.1, 5.2, 7.1]))
            scales = quantizer.effective_scales(model.node_to_group)
            self.assertEqual(float(scales[0]), float(scales[1]))
        table = model.node_policy_bits()
        self.assertEqual(table.tolist(), [[3, 3, 3], [3, 3, 3], [5, 5, 5], [7, 7, 7]])

    def test_quantized_projection_and_bitops_use_group_bits_and_fixed_four_weights(self):
        model, graph, groups = fixture()
        calibrate(model, graph, groups)
        activation = model.activation_quantizers["projection"]
        with torch.no_grad():
            activation.bit.copy_(torch.tensor([3.1, 5.1, 7.1]))
        weight = model.base.llm_proj.weight.T
        ledger = CostLedger()
        actual = model._matmul(graph.x, weight, groups, graph.feat_node_mask, "projection", ledger)
        qx = activation(graph.x[:3], groups[:3])
        qw = model.weight_quantizers["projection"](weight.T)
        expected = torch.cat((qx @ qw.T, graph.x[3:] @ weight))
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        ordinary = ledger.summary()["operators"]["gnn.projection.ordinary"]
        self.assertEqual(ordinary["macs"], 3 * 6 * 8)
        self.assertEqual(ordinary["bitops"], 6 * 8 * (2 * (3 * 4 + 32) + (5 * 4 + 32)))
        protected = ledger.summary()["operators"]["gnn.projection.protected"]
        self.assertEqual(protected["bitops"], 3 * 6 * 8 * 1056)

    def test_task_and_cost_gradients_reach_shared_bits_scales_and_master_weights(self):
        # Three message-passing layers let ordinary-node GNN updates reach the
        # class node through the intermediary auxiliary node in this fixture.
        model, graph, groups = fixture(layers=3)
        calibrate(model, graph, groups)
        # Low bits with the calibrated 8-bit step produce saturation, so the
        # MEGA/A2Q task surrogate has a meaningful nonzero bit derivative.
        with torch.no_grad():
            for quantizer in model.activation_quantizers.values():
                quantizer.bit.fill_(3)
        graph.x.requires_grad_()
        model(graph, groups).square().mean().backward()
        for name in ("projection", "layer0"):
            quantizer = model.activation_quantizers[name]
            self.assertGreater(float(quantizer.bit.grad[:2].abs().sum()), 0)
            self.assertGreater(float(quantizer.scale.grad[:2].abs().sum()), 0)
            self.assertEqual(float(quantizer.bit.grad[2]), 0)
        self.assertGreater(float(graph.x.grad.abs().sum()), 0)
        self.assertGreater(float(model.base.model.conv[0].root.grad.abs().sum()), 0)
        self.assertGreater(float(model.weight_quantizers["projection"].scale.grad.abs().sum()), 0)
        model.zero_grad(set_to_none=True)
        ledger = CostLedger()
        model(graph, groups, ledger)
        ledger.normalized_cost().backward()
        for quantizer in model.activation_quantizers.values():
            self.assertGreater(float(quantizer.bit.grad[:2].abs().sum()), 0)
            self.assertEqual(float(quantizer.bit.grad[2]), 0)
        self.assertTrue(all(quantizer.scale.grad is None for quantizer in model.weight_quantizers.values()))
        # The original node receiving an auxiliary message remains FP32 for
        # that relation, exactly as in the pre-existing JointGNN adapter.
        protected = ledger.summary()["operators"]["gnn.layer0_relation2.protected"]
        self.assertEqual(protected["macs"], 4 * 8 * 8)
        self.assertEqual(protected["bitops"], protected["fp32_bitops"])

    def test_auxiliary_only_graph_needs_no_calibration_or_quantized_parameters(self):
        model, graph, groups = fixture()
        graph.feat_node_mask.zero_()
        groups.fill_(-1)
        ledger = CostLedger()
        torch.testing.assert_close(model(graph, groups, ledger), model(graph), atol=0, rtol=0)
        self.assertEqual(ledger.summary()["fp32_reduction"], 1)
        self.assertEqual(ledger.summary()["uniform8_reduction"], 1)

    def test_overrides_are_explicit_and_export_actual_precision_and_scale(self):
        model, graph, groups = fixture()
        calibrate(model, graph, groups)
        model.set_force_activation_bits(8)
        model.set_fixed_weight_bits(8)
        ledger = CostLedger()
        model(graph, groups, ledger)
        exported = model.export_policy()
        self.assertEqual(set(exported["weight_bits"].values()), {8})
        self.assertEqual(model.node_policy_bits().unique().tolist(), [8])
        self.assertEqual(ledger.summary()["uniform8_reduction"], 1)
        for site, quantizer in model.weight_quantizers.items():
            torch.testing.assert_close(torch.tensor(exported["weight_scales"][site]),
                                       quantizer.scale.detach().abs() * 7 / 127)
        model.set_fixed_weight_bits(None)
        model.set_force_activation_bits(None)
        self.assertEqual(model.fixed_weight_bits, 4)
        self.assertIsNone(model.force_activation_bits)

    def test_state_roundtrip_preserves_groups_scales_and_output(self):
        model, graph, groups = fixture()
        calibrate(model, graph, groups)
        state = copy.deepcopy(model.state_dict())
        restored, _, _ = fixture()
        restored.load_state_dict(state)
        torch.testing.assert_close(restored(graph, groups), model(graph, groups), atol=0, rtol=0)
        self.assertEqual(restored.export_policy(), model.export_policy())

    def test_policy_rejects_auxiliary_degree_ids_and_missing_calibration(self):
        model, graph, groups = fixture()
        with self.assertRaisesRegex(RuntimeError, "calibration"):
            model(graph, groups)
        calibrate(model, graph, groups)
        bad = groups.clone()
        bad[-1] = 0
        with self.assertRaisesRegex(ValueError, "auxiliaries"):
            model(graph, bad)
        with self.assertRaisesRegex(ValueError, "torch.long"):
            model(graph, groups.float())
        with self.assertRaisesRegex(ValueError, "per node"):
            model(graph, groups[:-1])


if __name__ == "__main__":
    unittest.main()
