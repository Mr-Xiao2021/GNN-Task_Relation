"""CPU checks of real RGAT checkpoints and attention quantization semantics."""
from pathlib import Path
import os
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
# lab3/data.py must not shadow the repository's data namespace package when
# the historical model factory is imported for numerical comparison.
sys.path[:] = [entry for entry in sys.path if Path(entry or ".").resolve() != HERE]
sys.path.insert(0, str(ROOT))
_triton_cache = tempfile.TemporaryDirectory(prefix=".test-rgat-triton-", dir=HERE)
os.environ["TRITON_CACHE_DIR"] = _triton_cache.name
os.environ["HF_HUB_OFFLINE"] = os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from torch.nn import functional as F
from torch_geometric.utils import softmax as pyg_softmax

from run.mix_precision_exp.lab3.model import symmetric_qdq
from run.mix_precision_exp.lab3.rgat_data import CHECKPOINT_ROOT, iter_batches, load_task
from run.mix_precision_exp.lab3 import rgat_model
from run.mix_precision_exp.lab3.rgat_model import (
    QuantizedRGATEdgeConv, build_model, edge_activation,
)


class AttentionSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_row_activation_uses_whole_768_vector_and_handles_empty_edges(self):
        values = torch.ones(2, 8, 96)
        values[0, 0, 0], values[1, 0, 0] = 1000., 7.
        expected = symmetric_qdq(values.reshape(2, 768), "row").reshape_as(values)
        actual = edge_activation(values, "a8w8_row")
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(actual[1:], edge_activation(values[1:], "a8w8_row"))
        per_head = symmetric_qdq(values, "row")
        self.assertEqual(actual[0, 1, 0].item(), 0.)
        self.assertEqual(per_head[0, 1, 0].item(), 1.)
        for mode in ("fp32", "a8w8_tensor", "a8w8_row"):
            self.assertEqual(edge_activation(torch.empty(0, 8, 96), mode).shape, (0, 8, 96))

    def test_attention_and_edge_projection_use_actual_w8_values(self):
        conv = QuantizedRGATEdgeConv(16, 2, "a8w8_row", heads=8).eval()
        amplitudes = torch.arange(1, 17, dtype=torch.float32).reshape(2, 8, 1)
        attention = amplitudes * torch.tensor([1., .23]).reshape(1, 1, 2)
        weights = torch.linspace(-.7, 2.1, 256).reshape(16, 16)
        bias = torch.linspace(-.1234, .5678, 16)
        with torch.no_grad():
            conv.att.copy_(attention)
            conv.lin_edge.weight.copy_(weights)
            conv.lin_edge.bias.copy_(bias)
            conv.prepare_weights()
            actual_projection = conv.lin_edge(torch.eye(16))
        expected_attention = symmetric_qdq(attention.reshape(16, 2), "row").reshape_as(attention)
        expected_weights = symmetric_qdq(weights, "channel", weight_axis=0)
        torch.testing.assert_close(conv._qdq_weights["att"][1], expected_attention)
        torch.testing.assert_close(conv.lin_edge._qdq_weights["weight"][1], expected_weights)
        torch.testing.assert_close(actual_projection, F.linear(torch.eye(16), expected_weights, bias))
        self.assertGreater((expected_attention - attention).abs().max().item(), 0.)
        self.assertGreater((expected_weights - weights).abs().max().item(), 0.)
        torch.testing.assert_close(conv.att, attention, rtol=0, atol=0)
        torch.testing.assert_close(conv.lin_edge.bias, bias, rtol=0, atol=0)

        # Inspect the scores passed to softmax, so a cache that is populated
        # but accidentally bypassed by the attention dot product cannot pass.
        source = torch.linspace(-1.3, 2.1, 4 * 8 * 2).reshape(4, 8, 2)
        indices = torch.tensor([0, 0, 1, 1])
        recorded = []

        def record(scores, *args, **kwargs):
            recorded.append(scores.detach().clone())
            return pyg_softmax(scores, *args, **kwargs)

        with torch.no_grad(), patch.object(rgat_model, "softmax", side_effect=record):
            conv.message(source, torch.zeros_like(source), 1, indices, None, 2)
        quantized_source = edge_activation(F.leaky_relu(source), "a8w8_row")
        expected_scores = (quantized_source * expected_attention[1:2]).sum(-1)
        torch.testing.assert_close(recorded[0], expected_scores)
        self.assertGreater((recorded[0] - (quantized_source * attention[1:2]).sum(-1)).abs().max().item(), 1e-5)

    def test_softmax_normalizes_per_destination_relation_and_head(self):
        conv = QuantizedRGATEdgeConv(16, 2, "fp32", heads=8).eval()
        heads = torch.arange(1, 9, dtype=torch.float32)
        with torch.no_grad():
            conv.att.zero_()
            conv.att[0, :, 0] = heads / 8
            conv.att[1, :, 0] = -heads / 5
        source = torch.ones(4, 8, 2)
        source[:, :, 0] = torch.tensor([-2., 1., 3., 4.]).reshape(4, 1)
        destination = torch.tensor([0, 0, 1, 1])
        outputs = []
        for relation in (0, 1):
            scores = (F.leaky_relu(source) * conv.att[relation]).sum(-1)
            expected_alpha = torch.empty_like(scores)
            for dst in (0, 1):
                group = destination == dst
                expected_alpha[group] = scores[group].softmax(dim=0)
            with torch.no_grad():
                actual = conv.message(source, torch.zeros_like(source), relation, destination, None, 2)
            torch.testing.assert_close(actual, source * expected_alpha.unsqueeze(-1))
            # The value path retains negative entries; only the attention
            # score path uses leaky-ReLU. The second feature equals alpha.
            self.assertTrue((actual[0, :, 0] < 0).all().item())
            for dst in (0, 1):
                torch.testing.assert_close(actual[destination == dst, :, 1].sum(0), torch.ones(8))
            outputs.append(actual)
        self.assertGreater((outputs[0] - outputs[1]).abs().max().item(), .1)
        self.assertNotEqual(outputs[0][0, 0, 1].item(), outputs[0][0, 7, 1].item())

    def test_forward_keeps_relations_separate_and_allows_empty_relation(self):
        conv = QuantizedRGATEdgeConv(16, 3, "fp32", heads=8).eval()
        with torch.no_grad():
            conv.weight.copy_(torch.eye(16).repeat(3, 1, 1))
            conv.root.zero_()
            conv.bias.zero_()
            conv.lin_edge.weight.zero_()
            conv.lin_edge.bias.zero_()
            conv.att.zero_()
            conv.att[:, :, 0] = torch.arange(1, 9) / 8
        nodes = torch.ones(4, 8, 2)
        nodes[:, :, 0] = torch.tensor([-2., 1., 4., 0.]).reshape(4, 1)
        edges = torch.tensor([[0, 1, 2], [3, 3, 3]])
        relations = torch.tensor([0, 0, 1])
        score = (F.leaky_relu(nodes[:2]) * conv.att[0]).sum(-1)
        expected = (nodes[:2] * score.softmax(0).unsqueeze(-1)).sum(0) + nodes[2]
        with torch.no_grad():
            actual = conv(nodes.reshape(4, 16), torch.zeros(3, 16), edges, relations)
        torch.testing.assert_close(actual[:3], torch.zeros(3, 16))
        torch.testing.assert_close(actual[3], expected.reshape(16))
        self.assertTrue(torch.isfinite(actual).all().item())


class RealCheckpointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision("highest")
        cls.bundle = load_task("cora_node")
        _, _, cls.graph = next(iter_batches(cls.bundle, batch_size=2, max_batches=1))
        cls.graph = cls.graph.cpu()

    def test_fp32_matches_original_factory_on_real_fixed_cora_batch(self):
        from run.rgat_train.model import build_model as original_build_model

        model = build_model(self.bundle["params"], self.bundle["state"], "fp32", "cpu")
        reference = original_build_model(self.bundle["params"], torch.device("cpu")).eval()
        reference.load_state_dict(self.bundle["state"], strict=True)
        before_x, before_edges = self.graph.x.clone(), self.graph.edge_attr.clone()
        with torch.no_grad():
            expected = reference(self.graph.clone())
            actual = model(self.graph)
            repeated = model(self.graph)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual, repeated, rtol=0, atol=0)
        torch.testing.assert_close(self.graph.x, before_x, rtol=0, atol=0)
        torch.testing.assert_close(self.graph.edge_attr, before_edges, rtol=0, atol=0)
        self.assertEqual(actual.shape, (int(self.graph.true_nodes_mask.sum()), 1))
        self.assertEqual(actual.numel(), self.graph.num_graphs * 7)
        print(f"RGAT real Cora FP32 maximum absolute logit error: {(actual - expected).abs().max().item():.9g}")

    def test_all_six_checkpoint_names_shapes_and_eight_heads_load_strictly(self):
        for task in ("cora_node", "cora_link", "pubmed_node", "pubmed_link", "arxiv", "wn18rr"):
            with self.subTest(task=task):
                checkpoint = torch.load(CHECKPOINT_ROOT / task / "best_model.pt", map_location="cpu", weights_only=False)
                params = SimpleNamespace(**checkpoint["params"])
                model = build_model(params, checkpoint["model"], "fp32", "cpu")
                loaded = model.load_state_dict(checkpoint["model"], strict=True)
                self.assertFalse(loaded.missing_keys)
                self.assertFalse(loaded.unexpected_keys)
                self.assertEqual(len(model.model.conv), 6)
                for conv in model.model.conv:
                    self.assertEqual(conv.heads, 8)
                    self.assertEqual(conv.d_model, 96)
                    self.assertEqual(conv.att.shape, (5, 8, 96))
                    self.assertEqual(conv.lin_edge.weight.shape, (768, 768))
                    self.assertEqual(conv.aggr, "sum")
                del checkpoint, model

    def test_a8w8_logits_change_remain_finite_and_do_not_mutate_inputs(self):
        outputs = {}
        before_x, before_edges = self.graph.x.clone(), self.graph.edge_attr.clone()
        with torch.no_grad():
            for mode in ("fp32", "a8w8_tensor", "a8w8_row"):
                model = build_model(self.bundle["params"], self.bundle["state"], mode, "cpu")
                outputs[mode] = model(self.graph)
                torch.testing.assert_close(model(self.graph), outputs[mode], rtol=0, atol=0)
                self.assertTrue(torch.isfinite(outputs[mode]).all().item())
                self.assertEqual(outputs[mode].dtype, torch.float32)
                torch.testing.assert_close(self.graph.x, before_x, rtol=0, atol=0)
                torch.testing.assert_close(self.graph.edge_attr, before_edges, rtol=0, atol=0)
        for mode in ("a8w8_tensor", "a8w8_row"):
            self.assertEqual(outputs[mode].shape, outputs["fp32"].shape)
            self.assertGreater((outputs[mode] - outputs["fp32"]).abs().max().item(), 1e-6)
        self.assertGreater((outputs["a8w8_row"] - outputs["a8w8_tensor"]).abs().max().item(), 1e-6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
