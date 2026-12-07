"""Mechanism checks for topology extraction, calibration, and row budgets."""
from types import SimpleNamespace
import unittest

import numpy as np
import torch

from topology import describe_graph, feature_matrix, fit_linear, probe_nodes, select_high


def make_graph(ids, edges, targets):
    mask = torch.zeros(len(ids), dtype=torch.bool)
    mask[targets] = True
    return SimpleNamespace(x=torch.tensor(ids, dtype=torch.long).reshape(-1, 1),
                           edge_index=torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T,
                           target_node_mask=mask)


class TopologyTests(unittest.TestCase):
    def test_duplicates_auxiliaries_and_input_immutability(self):
        graph = make_graph([0, 1, 1, 2, 4, 5],
                           [(0, 1), (1, 0), (0, 2), (2, 0), (1, 3), (3, 1),
                            (2, 3), (3, 2), (0, 4), (4, 0), (4, 5), (5, 4)], [0])
        original_ids, original_edges = graph.x.clone(), graph.edge_index.clone()
        desc = describe_graph(graph, 4, np.array([10, 20, 30, 0]))
        np.testing.assert_array_equal(desc["node_ids"], [0, 1, 2])
        np.testing.assert_array_equal(desc["multiplicity"], [1, 2, 1])
        np.testing.assert_array_equal(desc["local_degree"], [1, 2, 1])
        np.testing.assert_array_equal(desc["step"], [1, 2, 3])
        np.testing.assert_array_equal(desc["ordinary_rows"], [0, 1, 2, 3])
        np.testing.assert_array_equal(desc["row_node_ids"], [0, 1, 1, 2])
        self.assertTrue(desc["is_bidirectional"])
        self.assertTrue(torch.equal(graph.x, original_ids))
        self.assertTrue(torch.equal(graph.edge_index, original_edges))

    def test_directed_distance_cannot_use_prompt_shortcuts(self):
        graph = make_graph([0, 1, 2, 3, 4], [(1, 0), (2, 1), (0, 3), (4, 3), (3, 4)], [0])
        desc = describe_graph(graph, 4, [1, 2, 1, 1])
        np.testing.assert_array_equal(desc["step"], [1, 2, 3, 0])
        self.assertFalse(desc["is_bidirectional"])
        self.assertEqual(feature_matrix(desc, 2, 2)[3, 2], 0)

    def test_two_targets(self):
        graph = make_graph([0, 1, 2, 3], [(2, 0), (3, 1)], [0, 1])
        desc = describe_graph(graph, 4, [1, 1, 1, 1])
        np.testing.assert_array_equal(desc["step"], [1, 1, 2, 2])
        self.assertEqual(probe_nodes(desc, 1, np.random.default_rng(1)), [0, 1])

    def test_fixed_scales_and_zero_degree(self):
        graph = make_graph([0, 1], [], [0])
        desc = describe_graph(graph, 1, [0])
        np.testing.assert_array_equal(feature_matrix(desc, 0, 0), [[0, 0, 1]])
        desc["local_degree"][0] = 4
        self.assertEqual(feature_matrix(desc, 1, 2)[0, 1], 2)

    def test_grouped_greedy_budget_and_tie_break(self):
        desc = {"node_ids": np.array([0, 1, 2, 3]), "multiplicity": np.array([1, 3, 1, 1])}
        chosen, info = select_high(desc, [3, 10, 3, 2], 0.2)
        self.assertEqual(chosen, [0, 2])
        self.assertEqual(info["budget_occurrences"], 2)
        self.assertEqual(info["high_occurrences"], 2)
        self.assertEqual(info["skipped_oversized_groups"], 1)
        self.assertEqual(select_high(desc, [-3, -1, -4, -5], 0)[0], [])
        self.assertEqual(set(select_high(desc, [-3, -1, -4, -5], 1)[0]), {0, 1, 2, 3})

    def test_probe_determinism_and_no_duplicate_ids(self):
        graph = make_graph([0, 1, 2, 3, 4, 5, 6, 7],
                           [(1, 0), (2, 0), (3, 0), (4, 1), (5, 1), (6, 2), (7, 2)], [0])
        desc = describe_graph(graph, 8, [3, 3, 3, 1, 1, 1, 1, 1])
        a = probe_nodes(desc, 6, np.random.default_rng(42))
        b = probe_nodes(desc, 6, np.random.default_rng(42))
        self.assertEqual(a, b)
        self.assertEqual(len(set(a)), 6)
        self.assertEqual(a[0], 0)
        self.assertTrue({2, 3}.issubset(set(desc["step"][a])))

    def test_signed_linear_recovery_at_small_loss_scale(self):
        rng = np.random.default_rng(45)
        features = rng.uniform(0, 1, size=(100, 3))
        coefficients = np.array([-2e-7, 3e-7, 4e-7])
        benefit = features @ coefficients - 1e-7
        fit = fit_linear(features, benefit)
        np.testing.assert_allclose(fit["weights"], coefficients, atol=1e-18, rtol=1e-10)
        self.assertAlmostEqual(fit["bias"], -1e-7, places=15)
        self.assertEqual(fit["rank"], 4)
        self.assertAlmostEqual(fit["r2"], 1)

    def test_distance_coefficient_bound_and_zero_targets(self):
        rng = np.random.default_rng(19)
        features = rng.uniform(0, 1, size=(100, 3))
        benefit = features @ np.array([1, -2, -5]) + 1
        fit = fit_linear(features, benefit)
        self.assertGreaterEqual(fit["weights"][2], 0)
        self.assertTrue(fit["distance_constraint_active"])
        np.testing.assert_array_equal(fit_linear(features, np.zeros(100))["weights"], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
