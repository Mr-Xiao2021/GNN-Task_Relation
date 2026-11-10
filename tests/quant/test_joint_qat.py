"""Offline CPU checks for joint QAT arithmetic, gradients and cost accounting.

The Transformer is randomly initialized and tiny; these checks establish
implementation properties, not Cora accuracy or an advantage over HEAT.
"""

import copy
import unittest

import torch
from torch.nn import functional as F
from transformers import DistilBertConfig, DistilBertModel

from run.our_qat.core import (
    CostLedger,
    MixedQuantizer,
    fake_quant,
    gate_bits,
    hard_gates,
)
from run.our_qat.transformer import QATTransformer


class QuantizerAndCostTests(unittest.TestCase):
    def test_zero_rows_and_saturation_have_finite_gradients(self):
        x = torch.zeros(3, 7, requires_grad=True)
        output = fake_quant(x, 2)
        self.assertTrue(torch.isfinite(output).all())
        torch.testing.assert_close(output, torch.zeros_like(output))
        output.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(float(x.grad.abs().sum()), 0)

        x = torch.tensor([[-1.0, -0.4, 0.1, 0.8]], requires_grad=True)
        output = fake_quant(x, 2)
        torch.testing.assert_close(output, torch.tensor([[-1.0, 0.0, 0.0, 1.0]]))
        output.square().sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_hard_forward_preserves_policy_gradient(self):
        logits = torch.tensor([[2.0, 0.0, -1.0], [-1.0, 0.0, 2.0]], requires_grad=True)
        train_gates = hard_gates(logits, training=True)
        eval_gates = hard_gates(logits, training=False)
        torch.testing.assert_close(train_gates, eval_gates)
        torch.testing.assert_close(gate_bits(eval_gates, (2, 4, 8)), torch.tensor([2.0, 8.0]))
        gate_bits(train_gates, (2, 4, 8)).sum().backward()
        self.assertGreater(float(logits.grad.abs().sum()), 0)
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertLess(float(logits.grad[:, 0].sum()), 0)
        self.assertGreater(float(logits.grad[:, -1].sum()), 0)

    def test_row_policy_and_auxiliary_bypass(self):
        quantizer = MixedQuantizer((2, 4, 8))
        x = torch.tensor([[1.0, 0.31, -0.69], [0.21, -0.51, 1.0]], requires_grad=True)
        gates = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        output = quantizer(x, gates)
        separately = torch.cat([
            quantizer(x[:1], gates[0]), quantizer(x[1:], gates[1]),
        ])
        torch.testing.assert_close(output, separately)
        self.assertIs(quantizer(x, None), x)
        weight = torch.tensor([[0.11, -1.0], [0.35, 0.41], [-0.2, 0.73]])
        torch.testing.assert_close(
            quantizer.quantize_weight(weight, gates[0], out_axis=1),
            quantizer.quantize_weight(weight.T, gates[0], out_axis=0).T,
        )

    def test_unsigned_attention_preserves_nonzero_rows_and_mask_zeros(self):
        probability = torch.tensor([[0.01, 0.02, 0.03, 0.0], [0.0, 0.0, 0.0, 0.0]])
        quantized = fake_quant(probability, 2, signed=False)
        self.assertGreater(float(quantized[0].sum()), 0)
        self.assertEqual(float(quantized[0, -1]), 0)
        torch.testing.assert_close(quantized[1], torch.zeros(4))

    def test_cost_is_operation_weighted_and_keeps_fp32_paths(self):
        ledger = CostLedger()
        ledger.add_matmul("transformer.linear", 100, torch.tensor([2.0, 4.0]), 8)
        ledger.add_matmul("gnn.auxiliary", 50, quantized=False)
        ledger.add_fp32("gnn.aggregation", 10)
        summary = ledger.summary()
        # Independently enumerate two ordinary rows, one protected operation
        # group, and fixed-precision aggregation. A MAC includes a 32-bit add.
        self.assertEqual(summary["total_bitops"], 100 * (2 * 8 + 32) + 100 * (4 * 8 + 32) + 50 * 1056 + 10 * 32)
        self.assertEqual(summary["fp32_bitops"], 250 * 1056 + 10 * 32)
        self.assertEqual(summary["uniform8_bitops"], 200 * 96 + 50 * 1056 + 10 * 32)
        self.assertEqual(summary["operators"]["transformer.linear"]["macs"], 200)
        self.assertEqual(summary["by_stage"]["gnn"]["bitops"], 50 * 1056 + 10 * 32)

    def test_cost_gradient_reaches_precision_logits(self):
        logits = torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], requires_grad=True)
        ledger = CostLedger()
        bits = gate_bits(hard_gates(logits), (2, 4, 8))
        ledger.add_matmul("transformer.attention", torch.tensor([10.0, 20.0]), bits, bits)
        ledger.normalized_cost().backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)


class TinyTransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        config = DistilBertConfig(
            n_layers=2, dim=24, hidden_dim=48, n_heads=3, vocab_size=53,
            max_position_embeddings=16, dropout=0.0, attention_dropout=0.0,
        )
        self.reference = DistilBertModel(config).eval()
        self.model = QATTransformer(copy.deepcopy(self.reference), (2, 4, 8)).eval()
        self.tokens = {
            "input_ids": torch.tensor([[4, 2, 9, 0, 0], [7, 3, 1, 8, 6]]),
            "attention_mask": torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]),
        }
        self.gates = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])

    def test_fp32_auxiliary_path_matches_huggingface_even_with_low_weight_policy(self):
        self.model.set_fixed_weight_bits(2)
        mask = self.tokens["attention_mask"].unsqueeze(-1)
        with torch.no_grad():
            hidden = self.reference(**self.tokens).last_hidden_state
            expected = F.normalize((hidden * mask).sum(1) / mask.sum(1), p=2, dim=1)
            actual = self.model(self.tokens, activation_gates=None)
        torch.testing.assert_close(actual, expected, atol=1e-7, rtol=1e-6)

    def test_padding_values_do_not_change_pooled_quantized_embedding(self):
        changed = {name: value.clone() for name, value in self.tokens.items()}
        changed["input_ids"][0, 3:] = torch.tensor([31, 42])
        with torch.no_grad():
            original = self.model(self.tokens, self.gates)
            modified = self.model(changed, self.gates)
        torch.testing.assert_close(original, modified, atol=1e-6, rtol=1e-6)
        self.assertTrue(torch.isfinite(original).all())

    def test_attention_uses_activation_pair_bits_and_counts_executed_padding(self):
        self.model.set_fixed_weight_bits(8)
        ledger = CostLedger()
        with torch.no_grad():
            self.model(self.tokens, self.gates, ledger=ledger)
        operators = ledger.summary()["operators"]
        # Both texts execute the padded length 5. Attention has A2*A2 and
        # A4*A4 operands, whereas linear projections have A2*W8 and A4*W8.
        for name in ("transformer.layer0_qk", "transformer.layer0_pv"):
            self.assertEqual(operators[name]["macs"], 2 * 5 * 5 * 24)
            self.assertEqual(operators[name]["bitops"], 5 * 5 * 24 * ((2 * 2 + 32) + (4 * 4 + 32)))
            self.assertEqual(operators[name]["uniform8_bitops"], 2 * 5 * 5 * 24 * 96)
        self.assertEqual(
            operators["transformer.layer0_q"]["bitops"],
            5 * 24 * 24 * ((2 * 8 + 32) + (4 * 8 + 32)),
        )

    def test_auxiliary_reference_keeps_all_transformer_operations_fp32(self):
        self.model.set_fixed_weight_bits(2)
        auxiliary, ordinary = CostLedger(), CostLedger()
        with torch.no_grad():
            self.model(self.tokens, None, ledger=auxiliary, auxiliary=True)
            self.model(self.tokens, None, ledger=ordinary)
        protected = auxiliary.summary()
        self.assertEqual(protected["total_bitops"], protected["fp32_bitops"])
        self.assertEqual(protected["uniform8_bitops"], protected["fp32_bitops"])
        self.assertEqual(ordinary.summary()["total_bitops"], protected["total_bitops"])
        self.assertLess(ordinary.summary()["uniform8_bitops"], protected["uniform8_bitops"])
        with self.assertRaises(ValueError):
            self.model(self.tokens, self.gates, auxiliary=True)

    def test_empty_attention_rows_are_rejected(self):
        invalid = {name: value.clone() for name, value in self.tokens.items()}
        invalid["attention_mask"][0].zero_()
        with self.assertRaisesRegex(ValueError, "unmasked token"):
            self.model(invalid, self.gates)

    def test_task_gradient_reaches_encoder_and_node_policy(self):
        self.model.train()
        logits = torch.tensor([[1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]], requires_grad=True)
        embedding = self.model(self.tokens, hard_gates(logits, training=True))
        # A nonconstant downstream linear classifier supplies a real task loss;
        # squared norm would be constant after sentence-embedding normalization.
        classifier = torch.arange(24 * 3, dtype=torch.float32).reshape(24, 3).sin()
        loss = F.cross_entropy(embedding @ classifier, torch.tensor([0, 2]))
        loss.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertGreater(float(logits.grad.abs().sum()), 0)
        encoder_grads = [
            parameter.grad for name, parameter in self.model.named_parameters()
            if "q_lin" in name and "weight" in name and parameter.grad is not None
        ]
        self.assertTrue(encoder_grads, "No attention-projection weight gradient reached the encoder")
        self.assertTrue(all(torch.isfinite(gradient).all() for gradient in encoder_grads))
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in encoder_grads), 0)
        policy_grads = [
            parameter.grad for name, parameter in self.model.named_parameters()
            if "weight_logits" in name and parameter.grad is not None
        ]
        self.assertTrue(policy_grads, "Transformer weight policy is not registered or has no task gradient")
        self.assertGreater(sum(float(gradient.abs().sum()) for gradient in policy_grads), 0)

    def test_hard_eval_and_training_forward_agree_without_dropout(self):
        logits = torch.tensor([[1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]])
        self.model.train()
        with torch.no_grad():
            train_output = self.model(self.tokens, hard_gates(logits, training=True))
            self.model.eval()
            eval_output = self.model(self.tokens, hard_gates(logits, training=False))
        torch.testing.assert_close(train_output, eval_output, atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
