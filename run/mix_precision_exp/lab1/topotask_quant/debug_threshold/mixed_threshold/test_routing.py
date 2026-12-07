"""Verify actual PyG batch routing preserves auxiliary nodes and edge features."""
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Batch, Data

from routing import assign_precisions, make_collate


class RoutingTests(unittest.TestCase):
    def test_odd_budget_duplicates_and_ties(self):
        desc = dict(node_ids=np.array([0,1,2]), row_node_ids=np.array([0,1,2,0]))
        codes, counts = assign_precisions(desc, np.ones(3), 50)
        self.assertEqual(codes.tolist(), [0,0,2,0])
        self.assertEqual(counts['high_unique_nodes'], 2)
        self.assertEqual(counts['medium_unique_nodes'], 0)
        self.assertEqual(counts['high_node_occurrences'], 3)

    def test_batch_lookup_preserves_auxiliary_and_edges(self):
        graph1 = Data(x=torch.tensor([[0],[1],[2],[3]]),
                      edge_index=torch.tensor([[0,1],[1,2]]), edge_attr=torch.tensor([[4],[4]]))
        graph2 = Data(x=torch.tensor([[2],[0],[3]]),
                      edge_index=torch.tensor([[0],[1]]), edge_attr=torch.tensor([[4]]))
        table = torch.arange(22, dtype=torch.float32).reshape(11,2)
        def hydrate(batch, values, device):
            return SimpleNamespace(x=values[batch.x.reshape(-1)],
                                   edge_attr=values[batch.edge_attr.reshape(-1)])
        context = dict(collate_fn=Batch.from_data_list, ev=SimpleNamespace(hydrate_batch=hydrate))
        routes = [(np.array([0,1,2]), np.array([[0,1,2]], dtype=np.uint8)),
                  (np.array([0,1]), np.array([[1,0]], dtype=np.uint8))]
        collate = make_collate(context, routes, 0, 5, 3, torch.device('cpu'), table)
        result = collate([graph1, graph2])
        self.assertEqual(result.x.reshape(-1).tolist(), [5,1,10,3,2,5,3])
        self.assertEqual(result.edge_attr.reshape(-1).tolist(), [4,4,4])
        # Native Data objects remain suitable for the next alpha condition.
        self.assertEqual(graph1.x.reshape(-1).tolist(), [0,1,2,3])


if __name__ == '__main__':
    unittest.main()
