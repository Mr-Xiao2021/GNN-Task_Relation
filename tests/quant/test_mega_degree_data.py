"""MEGA degree groups follow the complete original Cora message graph."""
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from run.our_qat.cora_data import CoraData, original_graph_in_degrees


class MegaDegreeDataTests(unittest.TestCase):
    def test_storage_orientation_does_not_change_message_degrees(self):
        # Star plus an isolated vertex: the center's degree is three regardless
        # of how an undirected edge happened to be stored.
        edges = torch.tensor([[0, 0, 0], [1, 2, 3]])
        expected = torch.tensor([3, 1, 1, 1, 0])
        torch.testing.assert_close(original_graph_in_degrees(edges, 5), expected)
        torch.testing.assert_close(original_graph_in_degrees(edges.flip(0), 5), expected)
        mixed = torch.tensor([[1, 0, 3], [0, 2, 0]])
        torch.testing.assert_close(original_graph_in_degrees(mixed, 5), expected)

    def test_bidirectional_and_duplicate_inputs_preserve_the_same_graph(self):
        edges = torch.tensor([[0, 1, 2], [1, 2, 0]])
        repeated = torch.cat((edges, edges.flip(0), edges, edges.flip(0)), dim=1)
        expected = torch.tensor([2, 2, 2, 0])
        torch.testing.assert_close(original_graph_in_degrees(repeated, 4), expected)
        torch.testing.assert_close(original_graph_in_degrees(edges, 4), expected)
        torch.testing.assert_close(original_graph_in_degrees(torch.empty(2, 0, dtype=torch.long), 3),
                                   torch.zeros(3, dtype=torch.long))

    def test_data_uses_full_original_graph_before_prompt_subgraph_construction(self):
        original = torch.tensor([[0, 0, 0], [1, 2, 3]])
        prompt_subgraph = torch.tensor([[0, 4, 4, 5], [4, 0, 5, 4]])
        task = SimpleNamespace(graph=SimpleNamespace(num_nodes=4), topology=original,
                               texts=(["center", "leaf1", "leaf2", "leaf3"], ["prompt", "class"]))
        task.prepare = lambda groups: groups
        task.build = lambda params, groups: {"train": SimpleNamespace(edge_index=prompt_subgraph)}
        tokenizer = lambda texts, **kwargs: {"input_ids": [[1] for _ in texts]}
        with patch("run.our_qat.cora_data.TaskData", return_value=task):
            data = CoraData(Path("/unused"), SimpleNamespace(seed=1, max_length=16), tokenizer)
        # The sampled prompt graph misses three original edges and includes
        # auxiliary IDs. Neither sampling nor added prompt edges defines groups.
        self.assertEqual(data.gnn_degree.tolist(), [3, 1, 1, 1])
        self.assertEqual(data.degree.tolist(), [0, 1, 1, 1])
        self.assertEqual(data.gnn_degree.numel(), 4)
        self.assertIs(data.datasets["train"].edge_index, prompt_subgraph)


if __name__ == "__main__":
    unittest.main()
