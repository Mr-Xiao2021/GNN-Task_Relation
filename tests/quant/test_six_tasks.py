"""Checks for split integrity, calibration and reuse of the original trainers."""
import importlib
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch_geometric.data import Data

from data.single_graph.gen_data import SingleGraphOFADataset
from gp.utils.utils import set_random_seed
from ofa_datasets import SubgraphHierDataset
from run.cora_link_train import process_label
from run.cora_node_train import build_model
from run.quant.tasks import TASKS, calibration_vertices, fixed_link_split
from run.quant.experiment import train_method


# 检查候选共用的划分、采样规则及各任务原训练函数的调用。
class SixTaskTests(unittest.TestCase):
    # 文本模式必须每次读取原数据，即使旧 processed 文件存在，也不能读它们或覆盖它们。
    def test_text_dataset_ignores_processed_files(self):
        with tempfile.TemporaryDirectory(prefix="heat-text-source-") as root:
            processed = Path(root) / "Cora/raw/processed"
            processed.mkdir(parents=True)
            paths = [processed / name for name in
                     ("geometric_data_processed.pt", "texts.pkl", "data.pt")]
            for path in paths:
                path.write_bytes(b"stale processed file")
            for text in ("first source text", "updated source text"):
                graph = Data(edge_index=torch.empty((2, 0), dtype=torch.long), num_nodes=1)
                texts = [[text], [], [], [], []]
                with patch.object(SingleGraphOFADataset, "gen_data",
                                  return_value=([graph], texts, {})) as generate:
                    dataset = SingleGraphOFADataset("Cora", load_texts=True, root=root)
                generate.assert_called_once()
                self.assertEqual(dataset.texts[0], [text])
                self.assertEqual(dataset[0].node_text_feat.tolist(), [text])
            for path in paths:
                self.assertEqual(path.read_bytes(), b"stale processed file")

    # 验证正反向边同组、正负边互斥、负边跨划分互斥，以及相同 seed 下划分可重复。
    def test_pair_split_and_negatives_are_disjoint_and_reproducible(self):
        forward = torch.tensor([[i for i in range(20)], [i+1 for i in range(20)]])
        edges = torch.cat((forward, forward.flip(0)), dim=1)
        split, negatives = fixed_link_split(edges, 30, 7)
        again, again_neg = fixed_link_split(edges, 30, 7)
        positives = {tuple(sorted(pair)) for pair in edges.T.tolist()}
        positive_sets, negative_sets = [], []
        for name, indices in split.items():
            torch.testing.assert_close(indices, again[name])
            torch.testing.assert_close(negatives[name], again_neg[name])
            self.assertEqual(len(indices), len(negatives[name]))
            positive_sets.append({tuple(sorted(pair)) for pair in edges[:, indices].T.tolist()})
            negative_sets.append({tuple(sorted(pair)) for pair in negatives[name].tolist()})
            self.assertFalse(negative_sets[-1] & positives)
            self.assertTrue(all(u != v for u, v in negative_sets[-1]))
        for i in range(3):
            for j in range(i):
                self.assertFalse(positive_sets[i] & positive_sets[j])
                self.assertFalse(negative_sets[i] & negative_sets[j])
        self.assertEqual(sum(len(x) for x in split.values()), edges.shape[1])

    # 检查校准顶点按关键/普通两组的人数比例抽样。
    def test_calibration_is_bounded_and_contains_both_strata(self):
        ids = calibration_vertices(torch.arange(10), torch.arange(10, 100), 20, 3)
        self.assertEqual(len(ids), 20)
        self.assertEqual(int((ids < 10).sum()), 2)

    # 六个原训练函数都保留采样数、验证间隔、重复评估及旧返回值，不依赖量化入口运行。
    def test_all_original_trainers_keep_their_training_options(self):
        with tempfile.TemporaryDirectory(prefix="heat-original-trainers-") as root:
            for name, (_, classes, metric) in TASKS.items():
                with self.subTest(task=name):
                    set_random_seed(19)
                    graph = Data(
                        edge_index=torch.tensor([[0, 1, 1, 2, 2, 3], [1, 0, 2, 1, 3, 2]]),
                        y=torch.tensor([0, 1, 0, 1]), num_nodes=4,
                    )
                    graph.node_text_feat = np.random.randn(4, 768).astype(np.float32)
                    graph.edge_text_feat = np.random.randn(1, 768).astype(np.float32)
                    dataset = SubgraphHierDataset(
                        graph, np.random.randn(classes, 768).astype(np.float32),
                        np.random.randn(1, 768).astype(np.float32),
                        np.random.randn(1, 768).astype(np.float32), torch.arange(4),
                        process_label_func=process_label, to_undirected=True,
                        prompt_edge_list={"f2n": [1, [0]], "n2f": [3, [0]],
                                          "n2c": [2, [0]], "c2n": [4, [0]]},
                        walk_length=None, single_prompt_edge=False, max_nodes_per_hop=2,
                    )
                    path = Path(root) / name
                    path.mkdir()
                    params = SimpleNamespace(
                        emb_dim=8, rwpe=None, num_layers=2, dropout=0., JK="last",
                        llm_name="ST", seed=19, batch_size=2,
                        eval_batch_size=3, num_workers=0, lr=.001, l2=0,
                        num_epochs=2, num_classes=classes, metric_name=metric,
                        exp_dir=str(path), exp_name=name, train_sample_size=5,
                        val_interval=2, test_rep=2, save_model=True,
                        load_best=True, offline_log=True,
                    )
                    model = build_model(params, torch.device("cpu"))
                    calls = {True: 0, False: 0}

                    # 用真实前向次数核对有放回训练采样和验证/测试的重复次数。
                    def count_forward(module, args):
                        calls[module.training] += 1

                    handle = model.register_forward_pre_hook(count_forward)
                    module = importlib.import_module(f"run.{name}_train")
                    with patch.object(module.wandb, "init"):
                        result = getattr(module, f"train_{name}")(
                            model, dict(train=dataset, val=dataset, test=dataset),
                            params, torch.device("cpu"),
                        )
                    handle.remove()
                    self.assertEqual(calls, {True: 6, False: 10})
                    self.assertEqual(tuple(map(len, result)), (2, 2))
                    checkpoint = torch.load(path / "best_model.pt")
                    self.assertEqual(checkpoint["epoch"], 2)

                    # 实验入口必须调用本任务原函数，且额外评估不能增加训练步数。
                    calls = {True: 0, False: 0}
                    params.output, params.task = str(path), name
                    (path / "artifacts").mkdir()
                    task = SimpleNamespace(
                        task=name, module=module,
                        build=lambda params, prepared: dict(train=dataset, val=dataset, test=dataset),
                    )
                    handle = model.register_forward_pre_hook(count_forward)
                    with patch.object(module.wandb, "init"), \
                         patch.object(module, f"train_{name}", wraps=getattr(module, f"train_{name}")) as native, \
                         patch("run.quant.experiment.build_model", return_value=model):
                        train_method(task, None, "HEAT_A10W8_A6W6", params, torch.device("cpu"))
                    handle.remove()
                    native.assert_called_once()
                    self.assertEqual(calls, {True: 6, False: 18})
                    saved = torch.load(path / "artifacts/HEAT_A10W8_A6W6/last_model.pt")
                    self.assertEqual(saved["epoch"], 2)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
