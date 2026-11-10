"""Independent node/operator A/W selection and shared-weight task gradients."""
import copy
import unittest

import torch
from torch.nn import functional as F
from transformers import DistilBertConfig, DistilBertModel

from run.our_qat.core import CostLedger, MixedQuantizer, hard_gates, mixed_linear
from run.our_qat.transformer import QATTransformer


class NodewiseLinearTests(unittest.TestCase):
    def test_candidate_output_mixing_matches_explicit_per_node_weights_and_gradients(self):
        torch.manual_seed(4)
        source = dict(x=torch.randn(3, 4, 5), weight=torch.randn(7, 5), bias=torch.randn(7),
                      a=torch.randn(3, 3), w=torch.randn(3, 3))
        direct = {name: value.clone().requires_grad_() for name, value in source.items()}
        reference = {name: value.clone().requires_grad_() for name, value in source.items()}
        qa, qw = MixedQuantizer(), MixedQuantizer(weight=True)
        reference_qa, reference_qw = copy.deepcopy(qa), copy.deepcopy(qw)
        actual = mixed_linear(direct["x"], direct["weight"], direct["bias"],
                              hard_gates(direct["a"]), hard_gates(direct["w"]), qa, qw)
        a_gate, w_gate = hard_gates(reference["a"]), hard_gates(reference["w"])
        qx = reference_qa(reference["x"], a_gate)
        # Tiny reference intentionally materializes the effective matrix per
        # node, independently checking the output-mixing implementation.
        expected = torch.stack([
            F.linear(qx[node], reference_qw.quantize_weight(reference["weight"], w_gate[node]),
                     reference["bias"]) for node in range(3)
        ])
        torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
        objective = torch.randn_like(actual)
        (actual * objective).sum().backward()
        (expected * objective).sum().backward()
        for name in direct:
            torch.testing.assert_close(direct[name].grad, reference[name].grad, atol=2e-5, rtol=2e-5,
                                       msg=lambda message, key=name: f"{key}: {message}")
        self.assertTrue((direct["w"].grad.abs().sum(-1) > 0).all())
        self.assertTrue((direct["a"].grad.abs().sum(-1) > 0).all())

    def test_grouped_frozen_execution_matches_learnable_hard_gates(self):
        torch.manual_seed(9)
        x, weight, bias = torch.randn(3, 5, 4), torch.randn(6, 4), torch.randn(6)
        a = torch.tensor([[2., 0., 0.], [0., 2., 0.], [0., 0., 2.]], requires_grad=True)
        w = torch.tensor([[0., 0., 2.], [2., 0., 0.], [0., 2., 0.]], requires_grad=True)
        qa, qw = MixedQuantizer(), MixedQuantizer(weight=True)
        learned = mixed_linear(x, weight, bias, hard_gates(a), hard_gates(w), qa, qw)
        frozen = mixed_linear(x, weight, bias, hard_gates(a).detach(), hard_gates(w).detach(), qa, qw)
        torch.testing.assert_close(learned, frozen, atol=2e-6, rtol=2e-6)


class NodewiseTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.model = QATTransformer(DistilBertModel(DistilBertConfig(
            n_layers=2, dim=24, hidden_dim=48, n_heads=3, vocab_size=53,
            max_position_embeddings=16, dropout=0., attention_dropout=0.,
        ))).eval()
        self.tokens = {"input_ids": torch.tensor([[4, 2, 9, 0, 0], [7, 3, 1, 8, 6]]),
                       "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]])}
        self.policy = {site: self.gates(8, 8) for site in self.model.policy_sites}

    @staticmethod
    def gates(*bits):
        return F.one_hot(torch.tensor([(2, 4, 8).index(bit) for bit in bits]), 3).float()

    def test_each_layer_qkv_attention_ffn_has_distinct_named_node_controls(self):
        self.assertEqual(len(self.model.policy_sites), 32)
        for layer in range(2):
            for operator in ("q", "k", "v", "out", "ff1", "ff2"):
                for operand in ("a", "w"):
                    self.assertIn(f"layer{layer}_{operator}.{operand}", self.model.policy_sites)
            for operand in ("q", "k", "p", "v"):
                self.assertIn(f"layer{layer}_attn_{operand}.a", self.model.policy_sites)
        changed = dict(self.policy)
        changed["layer0_q.w"] = self.gates(2, 8)
        changed["layer1_ff1.a"] = self.gates(4, 8)
        with torch.no_grad():
            baseline = self.model(self.tokens, self.policy)
            altered = self.model(self.tokens, changed)
        torch.testing.assert_close(baseline[1], altered[1], atol=1e-6, rtol=1e-6)
        self.assertGreater(float((baseline[0] - altered[0]).abs().max()), 1e-5)

    def test_attention_and_linear_bitops_use_independent_node_operand_bits(self):
        self.policy.update({"layer0_q.a": self.gates(2, 8), "layer0_q.w": self.gates(8, 4),
                            "layer0_attn_q.a": self.gates(2, 4), "layer0_attn_k.a": self.gates(8, 2),
                            "layer0_attn_p.a": self.gates(4, 8), "layer0_attn_v.a": self.gates(2, 4)})
        ledger = CostLedger()
        with torch.no_grad():
            self.model(self.tokens, self.policy, ledger)
        operators = ledger.summary()["operators"]
        self.assertEqual(operators["transformer.layer0_q"]["bitops"], 5 * 24 * 24 * (16 + 32 + 32 + 32))
        self.assertEqual(operators["transformer.layer0_qk"]["bitops"], 5 * 5 * 24 * (16 + 32 + 8 + 32))
        self.assertEqual(operators["transformer.layer0_pv"]["bitops"], 5 * 5 * 24 * (8 + 32 + 32 + 32))

    def test_task_loss_reaches_every_node_weight_and_activation_policy(self):
        self.model.train()
        logits = {site: torch.randn(2, 3, requires_grad=True) for site in self.model.policy_sites}
        gates = {site: hard_gates(value) for site, value in logits.items()}
        embedding = self.model(self.tokens, gates)
        classifier = torch.randn(24, 3)
        F.cross_entropy(embedding @ classifier, torch.tensor([1, 2])).backward()
        for site, value in logits.items():
            self.assertIsNotNone(value.grad, site)
            self.assertTrue(torch.isfinite(value.grad).all(), site)
            self.assertGreater(float(value.grad.abs().sum()), 0., site)
        self.assertGreater(float(self.model.model.transformer.layer[0].attention.q_lin.weight.grad.abs().sum()), 0.)
        # New node dictionaries do not secretly rely on legacy shared logits.
        self.assertTrue(all(parameter.grad is None for parameter in self.model.weight_logits.values()))

    def test_incomplete_node_policy_is_rejected(self):
        invalid = dict(self.policy)
        del invalid["layer0_q.w"]
        with self.assertRaisesRegex(ValueError, "policy_sites"):
            self.model(self.tokens, invalid)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
