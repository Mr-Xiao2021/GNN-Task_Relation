"""Check all three precision pairs and preserved auxiliary text rows."""
import unittest
import torch

from conditions import PAIRS, feature_table, high_precision_mask


class PrecisionRoutingTests(unittest.TestCase):
    def test_all_pairs_use_original_node_ids_and_preserve_auxiliaries(self):
        fp32 = torch.arange(18, dtype=torch.float32).reshape(6, 3)
        alternatives = {name: torch.full((4, 3), value, dtype=torch.float32)
                        for name, value in (('a8w8', 88), ('a8w4', 84), ('a4w4', 44))}
        bins = torch.tensor([7, 0, 3, 0])
        original = fp32.clone()
        for condition, (high, low) in PAIRS.items():
            with self.subTest(condition=condition):
                table = feature_table(fp32, alternatives, bins, condition)
                torch.testing.assert_close(table[[1, 3]], alternatives[high][[1, 3]])
                torch.testing.assert_close(table[[0, 2]], alternatives[low][[0, 2]])
                self.assertTrue(torch.equal(table[4:], fp32[4:]))
                self.assertTrue(torch.equal(fp32, original))

    def test_missing_or_wrong_sized_cache_is_rejected(self):
        fp32 = torch.zeros(5, 3)
        bins = torch.tensor([0, 1, 2, 3])
        with self.assertRaises(ValueError):
            feature_table(fp32, {'a8w8': torch.zeros(3, 3), 'a8w4': torch.zeros(4, 3)},
                          bins, 'a8w8_a8w4')

    def test_alpha_sweep_accumulates_degree_groups_for_every_pair(self):
        bins = torch.tensor([9, 0, 4, 1, 7, 2, 3, 5, 6, 8])
        fp32 = torch.arange(36, dtype=torch.float32).reshape(12, 3)
        original = fp32.clone()
        alternatives = {name: torch.full((10, 3), value, dtype=torch.float32)
                        for name, value in (('a8w8', 88), ('a8w4', 84), ('a4w4', 44))}
        for alpha in (10, 20, 30, 40, 50, 100):
            expected = torch.zeros(10, dtype=torch.bool)
            expected[[1, 3, 5, 6, 2, 7, 8, 4, 9, 0][:alpha // 10]] = True
            self.assertTrue(torch.equal(high_precision_mask(bins, alpha), expected))
            for condition, (high, low) in PAIRS.items():
                with self.subTest(alpha=alpha, condition=condition):
                    result = feature_table(fp32, alternatives, bins, condition, alpha)
                    self.assertTrue(torch.equal(result[:10][expected], alternatives[high][expected]))
                    self.assertTrue(torch.equal(result[:10][~expected], alternatives[low][~expected]))
                    self.assertTrue(torch.equal(result[10:], original[10:]))
                    self.assertTrue(torch.equal(fp32, original))

    def test_invalid_alpha_and_degree_group_are_rejected(self):
        for alpha in (0, 15, 110):
            with self.subTest(alpha=alpha), self.assertRaises(ValueError):
                high_precision_mask(torch.arange(10), alpha)
        with self.assertRaises(ValueError):
            high_precision_mask(torch.tensor([0, 10]), 20)


if __name__ == '__main__':
    unittest.main()
