"""Checks for FP32 preservation, gradient flow and conservative aux accounting."""

import copy
import unittest

import torch
from torch import nn
from torch_geometric.data import Data

from models.model import BinGraphModel, PyGRGCNEdge
from run.our_qat.core import CostLedger, hard_gates
from run.our_qat.gnn import JointGNN


def model_and_graph():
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
    return base, graph


def test_fp32_wrapper_matches_original_and_does_not_mutate_batch():
    base, graph = model_and_graph()
    wrapped = JointGNN(copy.deepcopy(base)).eval()
    base.eval()
    original_features = graph.x.clone()
    expected = base(graph.clone())
    ledger = CostLedger()
    actual = wrapped(graph, ledger=ledger)
    torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)
    torch.testing.assert_close(graph.x, original_features, atol=0, rtol=0)
    assert ledger.summary()["fp32_reduction"] == 1.0


def test_auxiliary_only_workload_never_uses_low_precision_weights():
    base, graph = model_and_graph()
    graph.feat_node_mask.zero_()
    wrapped = JointGNN(base).eval()
    gates = torch.zeros(6, 3, 3)
    gates[..., 0] = 1  # Even deliberately low candidate assignments are ignored.
    wrapped.set_fixed_weight_bits(2)
    ledger = CostLedger()
    quantized = wrapped(graph, gates, ledger)
    fp32 = wrapped(graph)
    torch.testing.assert_close(quantized, fp32, atol=0, rtol=0)
    assert ledger.summary()["fp32_reduction"] == 1.0
    assert ledger.summary()["uniform8_reduction"] == 1.0


def test_task_loss_reaches_weights_activations_and_precision_policy():
    base, graph = model_and_graph()
    wrapped = JointGNN(base).train()
    graph.x.requires_grad_()
    logits = torch.randn(6, 3, 3, requires_grad=True)
    gates = hard_gates(logits)
    ledger = CostLedger()
    output = wrapped(graph, gates, ledger)
    output.square().mean().backward()
    assert graph.x.grad is not None and graph.x.grad.abs().sum() > 0
    assert logits.grad is not None and logits.grad[graph.feat_node_mask].abs().sum() > 0
    assert torch.count_nonzero(logits.grad[~graph.feat_node_mask]) == 0
    assert base.model.conv[0].root.grad is not None
    assert base.model.conv[0].root.grad.abs().sum() > 0
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in wrapped.weight_logits.values())
    assert ledger.summary()["fp32_reduction"] > 1
    # Relation 2 has an auxiliary source sending to original node zero: that
    # destination must also bypass weight/activation quantization.
    record = ledger.summary()["operators"]["gnn.layer0_relation2.protected"]
    assert record["macs"] == 4 * 8 * 8
    assert record["bitops"] == record["fp32_bitops"]


def test_cost_gradient_reaches_activation_and_weight_policies():
    base, graph = model_and_graph()
    wrapped = JointGNN(base).train()
    logits = torch.randn(6, 3, 3, requires_grad=True)
    ledger = CostLedger()
    wrapped(graph, hard_gates(logits), ledger)
    ledger.normalized_cost().backward()
    assert logits.grad is not None and logits.grad.abs().sum() > 0
    assert torch.count_nonzero(logits.grad[~graph.feat_node_mask]) == 0
    assert wrapped.weight_logits["projection"].grad.abs().sum() > 0


def load_tests(loader, tests, pattern):
    return unittest.TestSuite(
        unittest.FunctionTestCase(function)
        for name, function in globals().items() if name.startswith("test_")
    )


if __name__ == "__main__":
    unittest.main()
