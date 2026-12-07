"""CPU checks for balanced PTQ calibration and frozen-state inference."""
import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "run/mix_precision_exp/node-llm-quant")]

import torch
from torch.nn import functional as F
from transformers import DistilBertConfig, DistilBertModel

from encoder_runtime import install_effective_state
from encoding_cost import measure_encoding_cost
from quantization import PTQQuantizer, dynamic_row_quantize, equivalent_input_scale


class ToyEncoder:
    def __init__(self, model, ids, mask):
        self.model, self.ids, self.mask = model, ids, mask

    def encode(self, texts):
        if len(texts) != len(self.ids):
            raise ValueError("Test text population changed")
        return self.model(input_ids=self.ids, attention_mask=self.mask).last_hidden_state


class PTQTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(19)
        self.model = DistilBertModel(DistilBertConfig(
            vocab_size=37, dim=8, hidden_dim=16, n_layers=2, n_heads=2,
            dropout=0., attention_dropout=0., max_position_embeddings=16,
        )).eval()
        self.ids = torch.tensor([[1, 2, 3, 0, 0], [4, 5, 6, 7, 8]])
        self.mask = (self.ids != 0).long()

    def forward(self, model):
        with torch.no_grad():
            return model(input_ids=self.ids, attention_mask=self.mask).last_hidden_state

    def calibrated(self):
        q = PTQQuantizer(self.model)
        stats = q.collect_statistics(ToyEncoder(self.model, self.ids, self.mask), ["a", "b"])
        state = q.make_state(stats, min_percent=95, weight_min_percent=95)
        return q, stats, state

    def test_disabled_matches_original_and_preserves_parameter_objects(self):
        before = self.forward(self.model)
        original = {n: p for n, p in self.model.named_parameters()}
        q = PTQQuantizer(self.model)
        torch.testing.assert_close(self.forward(self.model), before, rtol=0, atol=0)
        self.assertEqual(set(original), set(dict(self.model.named_parameters())))
        for name, parameter in self.model.named_parameters():
            self.assertIs(parameter, original[name])
        self.assertEqual(q.phase, "off")

    def test_calibration_excludes_padding_and_never_changes_weights(self):
        before = {n: p.detach().clone() for n, p in self.model.named_parameters()}
        fp32 = self.forward(self.model)
        q, stats, state = self.calibrated()
        self.assertEqual(stats["layer.0.attention.q_lin.input"]["elements"], 8 * 8)
        self.assertEqual(stats["layer.0.attention.probability"]["elements"], 2 * (3**2 + 5**2))
        self.assertEqual(set(q.channel_absmax), set(q.linears))
        self.assertTrue(all(v.device.type == "cpu" for v in q.channel_absmax.values()))
        self.assertEqual(q.phase, "off")
        q.configure(state)
        self.assertTrue(bool(torch.isfinite(self.forward(self.model)).all()))
        q.configure(None)
        for name, parameter in self.model.named_parameters():
            torch.testing.assert_close(parameter, before[name], rtol=0, atol=0)

        self.assertIsNone(q.effective_state)
        torch.testing.assert_close(self.forward(self.model), fp32, rtol=0, atol=0)

    def test_equivalent_balancing_and_state_immutability(self):
        q, _, state = self.calibrated()
        original = copy.deepcopy(state)
        q.configure(state)
        self.forward(self.model)
        for group in ("activations", "weights"):
            for name in original[group]:
                torch.testing.assert_close(state[group][name]["scale"],
                                           original[group][name]["scale"], rtol=0, atol=0)
        x, w, b = torch.randn(2, 5, 8), torch.randn(12, 8), torch.randn(12)
        scale = equivalent_input_scale(x.abs().amax(dim=(0, 1)), w)
        torch.testing.assert_close(F.linear(x / scale, w * scale, b), F.linear(x, w, b))

    def test_frozen_effective_state_reproduces_balanced_forward(self):
        q, stats, _ = self.calibrated()
        for abits, wbits in ((8, 8), (8, 4), (4, 4)):
            with self.subTest(abits=abits, wbits=wbits):
                state = q.make_state(stats, abits, wbits, min_percent=95, weight_min_percent=95)
                q.configure(state)
                expected = self.forward(self.model)
                frozen = copy.deepcopy(q.effective_state)
                q.configure(None)
                install_effective_state(q, frozen)
                torch.testing.assert_close(self.forward(self.model), expected, rtol=0, atol=0)

    def test_incompatible_frozen_policy_is_rejected(self):
        q, _, state = self.calibrated()
        q.configure(state)
        frozen = q.effective_state
        for change in (dict(variant="unknown"), dict(dynamic_linear=False), dict(dynamic_probability=True)):
            with self.subTest(change=change), self.assertRaises(ValueError):
                install_effective_state(q, {**frozen, **change})

    def test_failed_precision_switch_keeps_installed_weights_and_scales(self):
        q, stats, state = self.calibrated()
        q.configure(q.make_state(stats, 4, 4))
        incomplete = copy.deepcopy(q.effective_state)
        del incomplete["weights"]["layer.1.ffn.lin2"]
        q.configure(state)
        before = self.forward(self.model)
        with self.assertRaises(ValueError):
            install_effective_state(q, incomplete)
        torch.testing.assert_close(self.forward(self.model), before, rtol=0, atol=0)

    def test_wider_search_cannot_increase_same_histogram_error(self):
        q, stats, narrow = self.calibrated()
        wide = q.make_state(stats, min_percent=20, weight_min_percent=95)
        for name, entry in narrow["activations"].items():
            self.assertLessEqual(wide["activations"][name]["mse"], entry["mse"] + 1e-10)
        for name in narrow["weights"]:
            torch.testing.assert_close(narrow["weights"][name]["scale"],
                                       wide["weights"][name]["scale"], rtol=0, atol=0)

    def test_dynamic_rows_are_independent_and_zero_is_exact(self):
        x = torch.tensor([[0., 0., 0.], [.001, -.002, .003], [10., -20., 30.]])
        all_rows = dynamic_row_quantize(x, 8)
        self.assertTrue(torch.equal(all_rows[0], x[0]))
        for row in range(3):
            self.assertTrue(torch.equal(all_rows[row], dynamic_row_quantize(x[row:row + 1], 8)[0]))
        self.assertTrue(torch.isfinite(all_rows).all())

    def test_cost_tracks_each_actual_operand(self):
        q, stats, _ = self.calibrated()
        for abits, wbits in ((8, 8), (8, 4), (4, 4)):
            with self.subTest(abits=abits, wbits=wbits):
                q.configure(q.make_state(stats, abits, wbits))
                with measure_encoding_cost(q) as cost:
                    self.forward(self.model)
                recorded = dict(cost)
                self.forward(self.model)
                self.assertEqual(dict(cost), recorded)
                self.assertEqual(cost["linear_bitops"], cost["linear_macs"] * abits * wbits)
                self.assertEqual(cost["qk_bitops"], cost["qk_macs"] * abits**2)
                self.assertEqual(cost["pv_bitops"], cost["pv_macs"] * abits**2)
                self.assertEqual(cost["bitops"], cost["linear_bitops"] + cost["qk_bitops"] + cost["pv_bitops"])
                self.assertEqual(cost["macs"], cost["linear_macs"] + cost["qk_macs"] + cost["pv_macs"])
                self.assertEqual(cost["dynamic_scale_rows"], len(q.linears) * self.ids.numel())


if __name__ == "__main__":
    unittest.main()
