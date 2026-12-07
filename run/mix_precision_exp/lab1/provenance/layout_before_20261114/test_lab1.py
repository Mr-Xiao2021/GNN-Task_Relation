"""Independent CPU tests of degree interventions and whole-test metrics."""
import copy
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

import torch
import torch.nn.functional as F
from torch_geometric.data import Batch, Data


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("lab1_independent_evaluate", HERE / "evaluate.py")
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)


class Lab1Semantics(unittest.TestCase):
    def test_rank_bins_balance_2708_nodes_stable_ties_and_full_coverage(self):
        degree = torch.randint(0, 17, (2708,), generator=torch.Generator().manual_seed(20261113))
        membership, groups = lab.degree_bins(degree, binning="rank")
        expected_sizes = [271] * 8 + [270] * 2
        self.assertEqual([g["group_size"] for g in groups], expected_sizes)
        self.assertEqual([g["bin_id"] for g in groups], list(range(1, 11)))
        all_ids = torch.cat([g["node_ids"] for g in groups])
        self.assertEqual(len(all_ids), 2708)
        self.assertEqual(len(torch.unique(all_ids)), 2708)
        self.assertEqual(all_ids.sort().values.tolist(), list(range(2708)))
        # Python's explicit (-degree, original ID) order is independent of the
        # implementation's torch stable-sort and tensor-split operations.
        ordered_ids = sorted(range(2708), key=lambda node: (-int(degree[node]), node))
        offset = 0
        for group_index, (group, size) in enumerate(zip(groups, expected_sizes)):
            expected_ids = ordered_ids[offset:offset + size]
            self.assertEqual(sorted(group["node_ids"].tolist()), sorted(expected_ids))
            self.assertTrue(bool((membership[expected_ids] == group_index).all()))
            self.assertEqual(group["degree_max"], int(degree[expected_ids[0]]))
            self.assertEqual(group["degree_min"], int(degree[expected_ids[-1]]))
            offset += size
        # Equal degree values can cross a bin boundary. Their original IDs
        # must still appear in increasing order across those bins.
        for value in torch.unique(degree):
            tied_ids = (degree == value).nonzero(as_tuple=True)[0]
            tied_bins = membership[tied_ids]
            self.assertTrue(bool((tied_bins[1:] >= tied_bins[:-1]).all()))
        self.assertTrue(any(left["degree_min"] == right["degree_max"]
                            for left, right in zip(groups, groups[1:])))

    def test_rank_constant_degrees_split_by_original_node_id(self):
        membership, groups = lab.degree_bins(torch.full((23,), 5), binning="rank")
        self.assertEqual([g["group_size"] for g in groups], [3, 3, 3, 2, 2, 2, 2, 2, 2, 2])
        self.assertEqual(torch.cat([g["node_ids"] for g in groups]).tolist(), list(range(23)))
        self.assertTrue(all(g["degree_min"] == g["degree_max"] == 5 for g in groups))
        self.assertEqual(len(torch.unique(membership)), 10)

    def test_numeric_bins_boundaries_ties_and_empty_intervals(self):
        degree = torch.tensor([0, 9, 10, 10, 19, 20, 90, 99, 100])
        membership, groups = lab.degree_bins(degree, binning="degree_width")
        self.assertEqual(membership.tolist(), [9, 9, 8, 8, 8, 7, 0, 0, 0])
        self.assertEqual(len(groups), 10)
        self.assertEqual([g["bin_id"] for g in groups], list(range(1, 11)))
        self.assertEqual(sum(g["group_size"] for g in groups), len(degree))
        self.assertEqual(groups[0]["degree_interval_min"], 90)
        self.assertEqual(groups[0]["degree_interval_max"], 100)
        self.assertTrue(all(g["empty"] for g in groups[1:7]))
        for g in groups:
            ids = g["node_ids"]
            if len(ids):
                self.assertTrue(bool((degree[ids] >= g["degree_interval_min"]).all()))
                self.assertTrue(bool((degree[ids] <= g["degree_interval_max"]).all()))

    def test_constant_degrees_never_split_ties(self):
        membership, groups = lab.degree_bins(torch.full((23,), 5), binning="degree_width")
        self.assertEqual(len(groups), 10)
        self.assertEqual(len(torch.unique(membership)), 1)
        self.assertEqual(sum(g["empty"] for g in groups), 9)
        self.assertEqual(sum(g["group_size"] for g in groups), 23)

    def test_all_occurrences_replaced_auxiliaries_and_original_immutable(self):
        table = torch.arange(30, dtype=torch.float32).reshape(10, 3)
        original = table.clone()
        alternative = table[:6] + 100
        # Node 1 occurs as both a target and a neighbor in different queries.
        graphs = []
        for ids, target in (([1, 4, 7], 0), ([0, 1, 7], 0)):
            graph = Data(x=torch.tensor(ids).reshape(-1, 1),
                         edge_index=torch.tensor([[0, 1], [1, 0]]),
                         edge_attr=torch.tensor([[8], [9]]))
            graph.target_node_mask = torch.tensor([i == target for i in range(3)])
            graphs.append(graph)
        batch = Batch.from_data_list(graphs)
        original_ids = batch.x.clone()
        for condition in ("a8w8", "a4w4", "zero"):
            changed = lab.condition_table(table, alternative, torch.tensor([1, 4]), condition)
            hydrated = lab.hydrate_batch(batch, changed, "cpu")
            expected = original[original_ids.reshape(-1)].clone()
            selected = (original_ids.reshape(-1) == 1) | (original_ids.reshape(-1) == 4)
            expected[selected] = 0 if condition == "zero" else alternative[original_ids.reshape(-1)[selected]]
            torch.testing.assert_close(hydrated.x, expected, rtol=0, atol=0)
            torch.testing.assert_close(hydrated.edge_attr, original[batch.edge_attr.reshape(-1)], rtol=0, atol=0)
            torch.testing.assert_close(changed[6:], original[6:], rtol=0, atol=0)
            # Real models mutate graph x/edge_attr in initial_projection.
            hydrated.x.zero_()
            hydrated.edge_attr.zero_()
            torch.testing.assert_close(batch.x, original_ids, rtol=0, atol=0)
            torch.testing.assert_close(table, original, rtol=0, atol=0)
            for graph, ids in zip(graphs, ([1, 4, 7], [0, 1, 7])):
                self.assertEqual(graph.x.reshape(-1).tolist(), ids)

    def test_bce_denominator_and_uneven_final_batch(self):
        logits = torch.tensor([[9., -9., -9.], [2., 1., -4.], [0., 0., 0.],
                               [-2., 1., 2.], [4., -2., 3.]])
        labels = torch.tensor([0, 1, 2, 2, 0])
        targets = F.one_hot(labels, 3).float()
        table = logits.reshape(-1, 1)
        graphs = []
        for i in range(len(labels)):
            graph = Data(x=torch.arange(i * 3, (i + 1) * 3).reshape(-1, 1),
                         edge_index=torch.empty((2, 0), dtype=torch.long),
                         edge_attr=torch.empty((0, 1), dtype=torch.long),
                         y=labels[i].reshape(1),
                         bin_labels=targets[i], true_nodes_mask=torch.ones(3, dtype=torch.bool))
            graphs.append(graph)

        class MutatingModel(torch.nn.Module):
            def forward(self, batch):
                result = batch.x[batch.true_nodes_mask].clone()
                batch.x.zero_()
                return result

        model = MutatingModel()
        expected_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").double().sum().item()
        expected_correct = int((logits.argmax(-1) == labels).sum())
        for batch_size in (1, 2, 4, 5):
            params = SimpleNamespace(eval_batch_size=batch_size, num_classes=3)
            result = lab._evaluate_graphs(model, graphs, Batch.from_data_list, table, params, "cpu")
            self.assertEqual(result["total"], 5)
            self.assertEqual(result["loss_count"], 15)
            self.assertEqual(result["correct"], expected_correct)
            self.assertAlmostEqual(result["loss_sum"], expected_loss, places=7)
            self.assertAlmostEqual(result["loss"], expected_loss / 15, places=7)
            self.assertAlmostEqual(result["accuracy"], expected_correct / 5, places=7)

    def test_evaluate_only_rejects_mixed_precision_cache_origins(self):
        import encode
        params = SimpleNamespace(emb_dim=3, llm_max_length=32, llm_b_size=2)
        task = SimpleNamespace(task="cora_node", fields=("node_text_feat", "aux"),
                               texts=[["node 0", "node 1", "node 2"], ["auxiliary"]],
                               graph=SimpleNamespace(num_nodes=3))
        identity = {"schema_version": 1, "task": task.task, "fields": list(task.fields),
                    "group_sizes": [3, 1], "text_sha256": encode._json_hash(task.texts),
                    "embedding_dim": 3, "max_length": 32, "encode_batch_size": 2,
                    "model_weights_sha256": "test-model-A"}
        fingerprint = encode._json_hash(identity)
        with tempfile.TemporaryDirectory(prefix="lab1-independent-cache-") as directory:
            root = Path(directory)
            encode._atomic_save({"statistics": "not a feature cache"},
                                root / "calibration" / "cora" / "cora_node.pt")
            payloads = {}
            for precision in ("fp32", "a8w8", "a4w4"):
                abits, wbits = encode.PRECISIONS[precision]
                path = root / precision / "cora" / "cora_node.pt"
                state_hash = None
                if precision != "fp32":
                    state_path = path.parent / "cora_node_quant_state.pt"
                    encode._atomic_save({"schema_version": 1, "precision": precision,
                                         "metadata": {"identity": identity, "identity_sha256": fingerprint},
                                         "state": {"abits": abits, "wbits": wbits}}, state_path)
                    state_hash = encode._file_hash(state_path)
                payload = {"schema_version": 1, "task": task.task, "fields": list(task.fields),
                           "node_ids": torch.arange(3),
                           "features": [torch.zeros((3, 3)), torch.zeros((1, 3))],
                           "metadata": {"identity": identity, "identity_sha256": fingerprint,
                                        "precision": precision, "abits": abits, "wbits": wbits,
                                        "auxiliary_precision": precision, "quant_state_sha256": state_hash}}
                encode._atomic_save(payload, path)
                payloads[precision] = payload
            caches, _ = lab._read_caches(task, root, params)
            self.assertEqual(set(caches), {"fp32", "a8w8", "a4w4"})
            path = root / "a4w4" / "cora" / "cora_node.pt"
            mixed = copy.deepcopy(payloads["a4w4"])
            mixed["metadata"]["identity"]["model_weights_sha256"] = "test-model-B"
            mixed["metadata"]["identity_sha256"] = encode._json_hash(mixed["metadata"]["identity"])
            encode._atomic_save(mixed, path)
            with self.assertRaisesRegex(ValueError, "identity mismatch"):
                lab._read_caches(task, root, params)
            wrong_order = copy.deepcopy(payloads["a4w4"])
            wrong_order["node_ids"] = torch.tensor([2, 1, 0])
            encode._atomic_save(wrong_order, path)
            with self.assertRaisesRegex(ValueError, "node ordering"):
                lab._read_caches(task, root, params)
            encode._atomic_save(payloads["a4w4"], path)
            task.texts[0][0] = "changed node text"
            with self.assertRaisesRegex(ValueError, "text_sha256"):
                lab._read_caches(task, root, params)
            task.texts[0][0] = "node 0"
            with (root / "a4w4" / "cora" / "cora_node_quant_state.pt").open("ab") as stream:
                stream.write(b"altered")
            with self.assertRaisesRegex(ValueError, "quantization state"):
                lab._read_caches(task, root, params)


if __name__ == "__main__":
    unittest.main(verbosity=2)
