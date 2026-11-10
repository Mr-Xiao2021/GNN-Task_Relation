"""Inference checks: saved splits, checkpoint restore and whole-test metrics."""
import importlib
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Data

from data.single_graph.gen_data import SingleGraphOFADataset
from run.eval.eval_utils import build_fp32_data, load_fp32_model, parse_eval_params
from run.qat.tasks import TASKS, fixed_link_split


class LogitDataset:
    def __init__(self, classes):
        self.logits = torch.zeros(5, classes)
        self.logits[:, 0] = torch.tensor([3., -1., 2., 1., 4.])
        self.labels = torch.tensor([0, 1, 0, 1, 1])

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.logits[index], self.labels[index]

    def get_collate_fn(self):
        def collate(rows):
            return Data(x=torch.stack([row[0] for row in rows]),
                        y=torch.stack([row[1] for row in rows]))
        return collate


class LogitModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, batch):
        assert not self.training and not torch.is_grad_enabled()
        return batch.x * self.weight


class FP32EvalTests(unittest.TestCase):
    def test_six_entries_use_full_test_accuracy_and_link_auc(self):
        # 五条样本、batch=3：3/5 正确，不能取两个 batch 准确率的算术平均。
        # Link 的正类分数排名对应 AUC=2/3；两个 task 都必须输出它。
        for task, (_, classes, metric) in TASKS.items():
            with self.subTest(task=task):
                entry = importlib.import_module(f"run.eval.{task}_eval")
                params = SimpleNamespace(eval_batch_size=3, num_workers=0,
                                         test_rep=2, seed=1, num_classes=classes,
                                         metric_name=metric)
                model = LogitModel().train()
                state = {key: value.clone() for key, value in model.state_dict().items()}
                result = getattr(entry, f"eval_{task}")(
                    model, {"test": LogitDataset(classes)}, params, torch.device("cpu"))
                self.assertAlmostEqual(result["accuracy"], 3 / 5)
                if metric == "auc":
                    self.assertAlmostEqual(result["auc"], 2 / 3, places=6)
                else:
                    self.assertNotIn("auc", result)
                self.assertFalse(model.training)
                for key, value in model.state_dict().items():
                    torch.testing.assert_close(value, state[key], rtol=0, atol=0)

    def test_checkpoint_restores_saved_architecture_and_parameters(self):
        with tempfile.TemporaryDirectory() as root:
            directory = Path(root) / "artifacts/FP32"
            directory.mkdir(parents=True)
            original = torch.nn.Linear(2, 1)
            path = directory / "best_model.pt"
            torch.save({"epoch": 87, "model": original.state_dict()}, path)
            saved_params = dict(task="pubmed_node", llm_name="ST", batch_size=128,
                                eval_batch_size=128, encode_batch_size=16,
                                max_length=500, num_workers=0, test_rep=1,
                                num_layers=6, max_nodes_per_hop=100, seed=1)
            torch.save({"params": saved_params, "split": {"test": torch.arange(5)},
                        "negative_edges": None}, directory.parent / "vertices.pt")
            params = parse_eval_params("pubmed_node", path, ["--device", "cpu", "--batch_size", "3"])
            self.assertEqual(params.num_layers, 6)
            self.assertEqual(params.max_nodes_per_hop, 100)
            self.assertEqual(params.eval_batch_size, 3)
            self.assertEqual(params.llm_b_size, 16)
            self.assertEqual(params.llm_max_length, 500)
            with patch("run.eval.eval_utils.build_model", return_value=torch.nn.Linear(2, 1)):
                restored = load_fp32_model(params, torch.device("cpu"))
            x = torch.randn(4, 2)
            torch.testing.assert_close(restored(x), original(x), rtol=0, atol=0)
            with self.assertRaises(SystemExit):
                parse_eval_params("cora_node", path, ["--device", "cpu"])

    def test_link_build_restores_saved_edges_instead_of_resampling(self):
        edges = torch.tensor([[i for i in range(20)], [i + 1 for i in range(20)]])
        edges = torch.cat([edges, edges.flip(0)], dim=1)
        graph = Data(edge_index=edges, num_nodes=30)
        texts = [[f"node {i}" for i in range(30)], ["edge"], ["noi"], ["absent", "present"], ["prompt"]]
        prompt = {"e2e_link": {field: [field, [0, 1] if field == "class_node_text_feat" else [0]]
                               for field in ("noi_node_text_feat", "class_node_text_feat", "prompt_edge_text_feat")}}
        split, negatives = fixed_link_split(edges, 30, seed=29)
        params = SimpleNamespace(seed=1, saved_split=split, saved_negative_edges=negatives,
                                 max_nodes_per_hop=4, hop=2, emb_dim=768)
        encoder = SimpleNamespace(encode=lambda group: torch.ones(len(group), 768))
        with tempfile.TemporaryDirectory() as root:
            with patch.object(SingleGraphOFADataset, "gen_data", return_value=([graph], texts, prompt)):
                raw = SingleGraphOFADataset("Cora", load_texts=True, root=root)
            with patch("run.qat.tasks.SingleGraphOFADataset", return_value=raw):
                datasets = build_fp32_data("cora_link", params, encoder)
        for output_name, saved_name in (("train", "train"), ("val", "valid"), ("test", "test")):
            dataset = datasets[output_name]
            np.testing.assert_array_equal(dataset.edges, edges[:, split[saved_name]].T.numpy())
            np.testing.assert_array_equal(dataset.neg_edges, negatives[saved_name].numpy())
            self.assertEqual(len(dataset), 2 * len(split[saved_name]))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
