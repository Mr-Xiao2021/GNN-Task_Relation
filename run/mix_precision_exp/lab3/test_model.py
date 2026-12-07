"""CPU semantic checks; run with the repository's OFA Python environment.

The reference check uses the real Cora checkpoint and a saved test batch.
These tests validate FP32 execution and quantize/dequantize semantics. They do
not demonstrate integer kernels, integer accumulation, or inference speedup.
"""
from pathlib import Path
import json
import os
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
PROJECT_ROOT = Path(__file__).resolve().parents[3]
# The repository's data/ is a namespace package. Leaving this script's
# directory on sys.path would let lab3/data.py shadow it during the optional
# original-trainer comparison.
sys.path[:] = [value for value in sys.path if Path(value or ".").resolve() != Path(__file__).resolve().parent]
sys.path.insert(0, str(PROJECT_ROOT))
# Importing the historical trainer also imports DeepSpeed, whose atexit
# autotuning cache otherwise writes under the user's home directory.
_triton_cache = tempfile.TemporaryDirectory(prefix=".test-triton-", dir=Path(__file__).parent)
os.environ["TRITON_CACHE_DIR"] = _triton_cache.name

import torch

from run.mix_precision_exp.lab3.data import INPUTS, iter_batches, load_task
from run.mix_precision_exp.lab3.model import (
    QuantizedLinear, QuantizedRGCNEdgeConv, build_model, symmetric_qdq,
)


class QuantizerTests(unittest.TestCase):
    def test_zero_empty_and_extreme_finite_inputs(self):
        for granularity in ("tensor", "row"):
            with self.subTest(granularity=granularity):
                zero = torch.zeros(3, 5)
                torch.testing.assert_close(symmetric_qdq(zero, granularity), zero)
                empty = torch.empty(0, 5)
                self.assertEqual(symmetric_qdq(empty, granularity).shape, empty.shape)
                info = torch.finfo(torch.float32)
                values = torch.tensor([
                    [info.max, -info.max, 0., info.max / 2],
                    [info.tiny, -info.tiny, 0., info.tiny / 2],
                    [0., 0., 0., 0.],
                ])
                before = values.clone()
                result = symmetric_qdq(values, granularity)
                self.assertTrue(torch.isfinite(result).all().item())
                self.assertEqual(result.dtype, torch.float32)
                torch.testing.assert_close(values, before)

    def test_row_scale_is_independent_of_other_rows(self):
        values = torch.tensor([[1., .5, -.2], [1000., 0., -1000.]])
        row = symmetric_qdq(values, "row")
        tensor = symmetric_qdq(values, "tensor")
        scale = values.abs().amax(-1, keepdim=True) / 127
        expected = torch.round(values / scale).clamp(-127, 127) * scale
        torch.testing.assert_close(row, expected)
        torch.testing.assert_close(row[:1], symmetric_qdq(values[:1], "row"))
        self.assertGreater((row - tensor).abs().max().item(), .1)
        self.assertLess((row[0] - values[0]).abs().max().item(), 1 / 127)
        self.assertEqual(tensor[0].abs().max().item(), 0.)

    def test_weight_scale_follows_output_axis(self):
        # nn.Linear stores [out, in]; RGCN stores [in, out]. The transpose
        # relationship catches accidental use of the same axis for both.
        linear = torch.tensor([[1., .5, -.2], [1000., 500., -200.]])
        expected = symmetric_qdq(linear, "row")
        torch.testing.assert_close(
            symmetric_qdq(linear, "channel", weight_axis=0), expected,
        )
        torch.testing.assert_close(
            symmetric_qdq(linear.T, "channel", weight_axis=1), expected.T,
        )
        wrong_axis = symmetric_qdq(linear, "channel", weight_axis=1)
        self.assertGreater((wrong_axis - expected).abs().max().item(), .1)
        zero_channel = torch.cat([linear, torch.zeros_like(linear[:1])])
        self.assertTrue(torch.isfinite(symmetric_qdq(
            zero_channel, "channel", weight_axis=0,
        )).all().item())

    def test_linear_really_uses_w8_cache_and_preserves_fp32_bias(self):
        layer = QuantizedLinear(3, 2, "a8w8_row").eval()
        weight = torch.tensor([[1., .5, -.2], [1000., 500., -200.]])
        bias = torch.tensor([.01234, -5.6789])
        with torch.no_grad():
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
            x = torch.eye(3)
            actual = layer(x)
        expected_weight = symmetric_qdq(weight, "channel", weight_axis=0)
        expected = torch.nn.functional.linear(x, expected_weight, bias)
        torch.testing.assert_close(actual, expected)
        self.assertGreater((expected_weight - weight).abs().max().item(), 0.)
        torch.testing.assert_close(layer._qdq_weights["weight"][1], expected_weight)
        torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)
        torch.testing.assert_close(layer.bias, bias, rtol=0, atol=0)

    def test_relation_scales_are_independent_and_cache_updates_after_load(self):
        conv = QuantizedRGCNEdgeConv(3, 2, "a8w8_row").eval()
        base = torch.tensor([[1., .2, 7.], [.5, .3, 5.], [-.2, -.4, 3.]])
        weights = torch.stack([base, base * 1000])
        root = base.T
        with torch.no_grad():
            conv.weight.copy_(weights)
            conv.root.copy_(root)
        conv.prepare_weights()
        expected = torch.stack([
            symmetric_qdq(weight, "channel", weight_axis=1) for weight in weights
        ])
        torch.testing.assert_close(conv._qdq_weights["weight"][1], expected)
        torch.testing.assert_close(conv._qdq_weights["root"][1], symmetric_qdq(
            root, "channel", weight_axis=1,
        ))
        # A different checkpoint loaded into an existing model must not keep
        # the old quantized tensor despite identical parameter identity.
        old = conv._qdq_weights["weight"][1].clone()
        replacement = {name: value.clone() for name, value in conv.state_dict().items()}
        replacement["weight"] *= 2
        conv.load_state_dict(replacement, strict=True)
        conv.prepare_weights()
        torch.testing.assert_close(conv._qdq_weights["weight"][1], old * 2)


class CheckpointModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        cls.bundle = load_task("cora_node")
        _, _, cls.graph = next(iter_batches(cls.bundle, batch_size=2, max_batches=1))
        cls.graph = cls.graph.cpu()

    def test_fp32_matches_original_checkpoint_and_preserves_input(self):
        from run.cora_node_train import build_model as original_build_model

        params, state = self.bundle["params"], self.bundle["state"]
        model = build_model(params, state, "fp32", torch.device("cpu")).eval()
        reference = original_build_model(params, torch.device("cpu")).eval()
        reference.load_state_dict(state, strict=True)
        original_x, original_edges = self.graph.x.clone(), self.graph.edge_attr.clone()
        with torch.no_grad():
            expected = reference(self.graph.clone())
            actual = model(self.graph)
            repeated = model(self.graph)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(repeated, actual, rtol=0, atol=0)
        torch.testing.assert_close(self.graph.x, original_x, rtol=0, atol=0)
        torch.testing.assert_close(self.graph.edge_attr, original_edges, rtol=0, atol=0)
        # Each class node gets one logit; NOI nodes are intermediary graph
        # nodes. Cora has seven class nodes, so NOI readout cannot pass this.
        self.assertEqual(actual.shape, (int(self.graph.true_nodes_mask.sum()), 1))
        self.assertEqual(actual.numel(), self.graph.num_graphs * 7)

    def test_all_six_real_checkpoints_load_strictly(self):
        for task in ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr"):
            with self.subTest(task=task):
                config = json.loads((INPUTS / task / "config.json").read_text())
                saved = torch.load(config["launch"]["vertices"], map_location="cpu", weights_only=False)
                state = torch.load(config["launch"]["checkpoint"], map_location="cpu", weights_only=False)["model"]
                model = build_model(
                    saved["params"], state, "fp32", torch.device("cpu"),
                )
                # A second strict load explicitly checks all original key names
                # and tensor shapes, independent of the factory's load policy.
                result = model.load_state_dict(state, strict=True)
                self.assertFalse(result.missing_keys)
                self.assertFalse(result.unexpected_keys)
                del model, state, saved

    def test_both_a8w8_modes_change_logits_without_mutating_graph(self):
        params, state = self.bundle["params"], self.bundle["state"]
        original_x, original_edges = self.graph.x.clone(), self.graph.edge_attr.clone()
        outputs = {}
        with torch.no_grad():
            for mode in ("fp32", "a8w8_tensor", "a8w8_row"):
                model = build_model(params, state, mode, torch.device("cpu")).eval()
                outputs[mode] = model(self.graph)
                torch.testing.assert_close(model(self.graph), outputs[mode], rtol=0, atol=0)
                self.assertEqual(outputs[mode].dtype, torch.float32)
                self.assertTrue(torch.isfinite(outputs[mode]).all().item())
                self.assertEqual(outputs[mode].shape, outputs["fp32"].shape)
                torch.testing.assert_close(self.graph.x, original_x, rtol=0, atol=0)
                torch.testing.assert_close(self.graph.edge_attr, original_edges, rtol=0, atol=0)
        for mode in ("a8w8_tensor", "a8w8_row"):
            self.assertGreater((outputs[mode] - outputs["fp32"]).abs().max().item(), 1e-6)
        self.assertGreater((outputs["a8w8_row"] - outputs["a8w8_tensor"]).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
