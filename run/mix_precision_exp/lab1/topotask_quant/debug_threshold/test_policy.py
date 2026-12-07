"""Check rank boundaries, duplicate rows, and disjoint precision assignments."""
import unittest

import numpy as np

from policy import ALPHA_PERCENTAGES, assign_precisions


class PrecisionAssignmentTest(unittest.TestCase):
    def test_three_intervals_in_existing_rank_order(self):
        desc = {"node_ids": np.arange(10), "row_node_ids": np.arange(10)}
        scores = np.arange(10, 0, -1)
        for alpha in ALPHA_PERCENTAGES:
            with self.subTest(alpha=alpha):
                codes, counts = assign_precisions(desc, scores, alpha)
                size = alpha // 10
                expected = [0] * size + [1] * (10 - 2 * size) + [2] * size
                np.testing.assert_array_equal(codes, expected)
                self.assertEqual(codes.dtype, np.uint8)
                self.assertEqual(counts["high_unique_nodes"], size)
                self.assertEqual(counts["low_unique_nodes"], size)

    def test_duplicate_rows_share_precision_and_count_separately(self):
        desc = {
            "node_ids": np.array([8, 2, 6, 1]),
            "row_node_ids": np.array([8, 2, 8, 6, 1, 2, 1]),
        }
        # Equal scores use ascending ID, even when the input IDs are unsorted.
        codes, counts = assign_precisions(desc, np.ones(4), 50)
        np.testing.assert_array_equal(codes, [2, 0, 2, 2, 0, 0, 0])
        self.assertEqual(counts["ordinary_unique_nodes"], 4)
        self.assertEqual(counts["total_node_occurrences"], 7)
        self.assertEqual(counts["high_node_occurrences"], 4)
        self.assertEqual(counts["low_node_occurrences"], 3)
        self.assertEqual(counts["medium_node_occurrences"], 0)

    def test_odd_and_small_graphs_have_no_middle_at_half(self):
        for count in (1, 2, 3, 7, 21):
            with self.subTest(count=count):
                desc = {"node_ids": np.arange(count), "row_node_ids": np.arange(count)}
                codes, counts = assign_precisions(desc, np.zeros(count), 50)
                self.assertEqual(counts["high_unique_nodes"], (count + 1) // 2)
                self.assertEqual(counts["low_unique_nodes"], count // 2)
                self.assertFalse(np.any(codes == 1))

    def test_rounding_and_groups_grow_monotonically(self):
        for count in (1, 3, 7, 13, 27):
            desc = {"node_ids": np.arange(count), "row_node_ids": np.arange(count)}
            previous_high, previous_low = set(), set()
            for alpha in ALPHA_PERCENTAGES:
                codes, counts = assign_precisions(desc, -np.arange(count), alpha)
                high, low = set(np.flatnonzero(codes == 0)), set(np.flatnonzero(codes == 2))
                self.assertTrue(previous_high <= high)
                self.assertTrue(previous_low <= low)
                self.assertFalse(high & low)
                self.assertEqual(counts["high_unique_nodes"], (alpha * count + 99) // 100)
                self.assertEqual(counts["low_unique_nodes"], alpha * count // 100)
                self.assertEqual(sum(counts[f"{name}_node_occurrences"]
                                     for name in ("high", "medium", "low")), count)
                previous_high, previous_low = high, low

    def test_invalid_inputs_are_rejected(self):
        desc = {"node_ids": [1, 2], "row_node_ids": [1, 2]}
        for alpha in (0, 9, 25, 51):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                assign_precisions(desc, [1, 2], alpha)
        with self.assertRaises(ValueError):
            assign_precisions(desc, [1, np.nan], 10)
        with self.assertRaises(ValueError):
            assign_precisions({"node_ids": [1, 2], "row_node_ids": [1, 3]}, [1, 2], 10)
        with self.assertRaises(ValueError):
            assign_precisions({"node_ids": [1, 1], "row_node_ids": [1]}, [1, 2], 10)


if __name__ == "__main__":
    unittest.main()
