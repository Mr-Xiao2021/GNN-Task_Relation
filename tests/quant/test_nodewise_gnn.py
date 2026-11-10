"""Per-node/per-operation GNN A/W precision and full-precision boundaries."""
import copy
import unittest

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.data import Data

from models.model import BinGraphModel, PyGRGCNEdge
from run.our_qat.core import CostLedger, hard_gates
from run.our_qat.gnn import JointGNN


def fixture():
    torch.manual_seed(11)
    base = BinGraphModel(PyGRGCNEdge(2, 5, 8, 8), "ST", 8, 1)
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
    return JointGNN(base), graph


def gates_for(model, count=6):
    logits = {site: torch.randn(count, 3, requires_grad=True) for site in model.policy_sites}
    return logits, {site: hard_gates(value) for site, value in logits.items()}


class NodewiseGNNTests(unittest.TestCase):
    def test_node_specific_a_and_w_match_independent_matmuls_and_exact_cost(self):
        model, graph = fixture()
        model.eval()
        a_indices = torch.tensor([0, 1, 2, 0, 1, 2])
        w_indices = torch.tensor([2, 0, 1, 2, 0, 1])
        activation = F.one_hot(a_indices, 3).float()
        weights = F.one_hot(w_indices, 3).float()
        master = model.base.llm_proj.weight.T
        ledger = CostLedger()
        actual = model._matmul(graph.x, master, activation, graph.feat_node_mask,
                               "projection", ledger, weights)
        expected = []
        for row in range(6):
            if graph.feat_node_mask[row]:
                qx = model.activation_quantizers["projection"](
                    graph.x[row:row + 1], activation[row:row + 1])
                qw = model.weight_quantizers["projection"].quantize_weight(
                    master, weights[row], out_axis=1)
                expected.append(qx @ qw)
            else:
                expected.append(graph.x[row:row + 1] @ master)
        torch.testing.assert_close(actual, torch.cat(expected), atol=1e-7, rtol=1e-6)
        ordinary = ledger.summary()["operators"]["gnn.projection.ordinary"]
        protected = ledger.summary()["operators"]["gnn.projection.protected"]
        self.assertEqual(ordinary["macs"], 3 * 6 * 8)
        self.assertEqual(ordinary["bitops"], 6 * 8 * ((2 * 8 + 32) + (4 * 2 + 32) + (8 * 4 + 32)))
        self.assertEqual(protected["bitops"], 3 * 6 * 8 * 1056)

    def test_task_and_budget_gradients_reach_node_weights_with_auxiliary_zero(self):
        model, graph = fixture()
        model.train()
        logits, gates = gates_for(model)
        ledger = CostLedger()
        output = model(graph, gates, ledger)
        output.square().mean().backward()
        for site in ("projection.a", "projection.w", "layer0_root.a", "layer0_root.w"):
            self.assertIsNotNone(logits[site].grad, site)
            self.assertGreater(float(logits[site].grad[graph.feat_node_mask].abs().sum()), 0, site)
        for site, value in logits.items():
            self.assertEqual(int(torch.count_nonzero(value.grad[~graph.feat_node_mask])), 0, site)
        self.assertTrue(all(value.grad is None for value in model.weight_logits.values()))
        self.assertGreater(float(model.base.model.conv[0].root.grad.abs().sum()), 0)
        self.assertIsNone(model.export_policy()["weight_bits"])

        model.zero_grad(set_to_none=True)
        logits, gates = gates_for(model)
        ledger = CostLedger()
        model(graph, gates, ledger)
        ledger.normalized_cost().backward()
        for site, value in logits.items():
            self.assertGreater(float(value.grad[graph.feat_node_mask].abs().sum()), 0, site)
            self.assertEqual(int(torch.count_nonzero(value.grad[~graph.feat_node_mask])), 0, site)
        # Relation 2 receives an auxiliary message at ordinary node 0.
        for suffix in ("a", "w"):
            self.assertEqual(int(torch.count_nonzero(logits[f"layer0_relation2.{suffix}"].grad[0])), 0)
        record = ledger.summary()["operators"]["gnn.layer0_relation2.protected"]
        self.assertEqual(record["macs"], 4 * 8 * 8)
        self.assertEqual(record["bitops"], record["fp32_bitops"])

    def test_nodewise_low_bit_policy_cannot_quantize_auxiliary_only_graph(self):
        model, graph = fixture()
        model.eval()
        graph.feat_node_mask.zero_()
        gates = {site: F.one_hot(torch.zeros(6, dtype=torch.long), 3).float()
                 for site in model.policy_sites}
        ledger = CostLedger()
        actual = model(graph, gates, ledger)
        expected = model(graph)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        self.assertEqual(ledger.summary()["fp32_reduction"], 1)
        self.assertEqual(ledger.summary()["uniform8_reduction"], 1)

    def test_fixed8_weights_override_all_node_weight_policies(self):
        model, graph = fixture()
        model.eval()
        model.set_fixed_weight_bits(8)
        logits, gates = gates_for(model)
        changed_gates = {site: (F.one_hot(torch.full((6,), 2, dtype=torch.long), 3).float()
                                if site.endswith(".w") else gates[site])
                         for site in model.policy_sites}
        actual = model(graph, gates)
        expected = model(graph, changed_gates)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        actual.square().mean().backward()
        self.assertGreater(float(logits["projection.a"].grad.abs().sum()), 0)
        self.assertTrue(all(value.grad is None for site, value in logits.items() if site.endswith(".w")))
        self.assertEqual(set(model.export_policy()["weight_bits"].values()), {8})

    def test_missing_operation_policy_is_rejected(self):
        model, graph = fixture()
        _, gates = gates_for(model)
        del gates["layer0_relation0.w"]
        with self.assertRaisesRegex(ValueError, "policy_sites"):
            model(graph, gates)


if __name__ == "__main__":
    unittest.main()
