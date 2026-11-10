"""Degree sharing, learned scales, and A²Q-compatible MEGA surrogates."""

import copy
import math
import unittest

import torch

from run.our_qat.mega import ChannelWeightQuantizer, DegreeSharedQuantizer, SCALE_EPS


class DegreeQuantizerTests(unittest.TestCase):
    def test_equal_degree_rows_share_scale_bits_independent_of_input_statistics(self):
        quantizer = DegreeSharedQuantizer([0, 2, 5])
        quantizer.calibrate_ranges(torch.tensor([1.0, 2.0, 4.0]))
        with torch.no_grad():
            quantizer.bit.copy_(torch.tensor([3.1, 4.8, 7.1]))
        groups = torch.tensor([1, 2, 1, 0])
        x = torch.tensor([[0.2, -0.4], [1.2, -0.8], [0.2, -0.4], [0.01, 0.02]])
        before = quantizer(x, groups)
        scales = quantizer.effective_scales(groups)
        torch.testing.assert_close(scales[0], scales[2], rtol=0, atol=0)
        torch.testing.assert_close(before[0], before[2], rtol=0, atol=0)
        self.assertEqual(quantizer.bits(groups).tolist(), [5, 7, 5, 3])
        saved_scale = quantizer.scale.detach().clone()
        quantizer(x * 10000, groups)
        torch.testing.assert_close(saved_scale, quantizer.scale, rtol=0, atol=0)
        torch.testing.assert_close(quantizer(x, groups), before, rtol=0, atol=0)

    def test_forward_does_not_implicitly_calibrate(self):
        quantizer = DegreeSharedQuantizer([0, 1])
        initial = copy.deepcopy(quantizer.state_dict())
        quantizer(torch.randn(3, 5), torch.tensor([0, 1, 0]))
        for name, value in quantizer.state_dict().items():
            torch.testing.assert_close(initial[name], value, rtol=0, atol=0)
        self.assertFalse(bool(quantizer.initialized))

    def test_group_range_calibration_and_unobserved_fallback(self):
        quantizer = DegreeSharedQuantizer([0, 2, 5, 8])
        quantizer.calibrate_ranges(torch.tensor([2.0, 999.0, 4.0, 0.0]),
                                  torch.tensor([True, False, True, False]))
        torch.testing.assert_close(quantizer.scale,
                                   torch.tensor([2.0, 4.0, 4.0, 4.0]) / 127)
        self.assertTrue(bool(quantizer.initialized))
        self.assertEqual(quantizer.observed_groups.tolist(), [True, False, True, False])
        exported = quantizer.export()
        self.assertFalse(exported[1]["observed_during_calibration"])
        self.assertEqual(exported[2]["degree"], 5)
        with self.assertRaises(ValueError):
            quantizer.calibrate_ranges(torch.ones(4), torch.zeros(4, dtype=torch.bool))

    def test_row_calibration_uses_one_maximum_for_the_degree_group(self):
        quantizer = DegreeSharedQuantizer([0, 3, 7], init_bits=4)
        quantizer.calibrate(torch.tensor([[0.2, -2.0], [4.0, 0.0], [0.5, -1.0]]),
                            torch.tensor([1, 1, 2]))
        torch.testing.assert_close(quantizer.scale, torch.tensor([4.0, 4.0, 1.0]) / 7)
        self.assertEqual(quantizer.observed_groups.tolist(), [False, True, True])

    def test_measured_task_gradients_match_a2q_saturation_and_group_reduction(self):
        quantizer = DegreeSharedQuantizer([1, 9], init_bits=2)
        with torch.no_grad():
            quantizer.scale.copy_(torch.tensor([0.1, 0.2]))
        x = torch.tensor([[0.04, 2.0], [-0.21, 4.0], [0.13, -0.01]], requires_grad=True)
        groups = torch.tensor([0, 0, 1])
        upstream = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])
        output = quantizer(x, groups)
        (output * upstream).sum().backward()
        torch.testing.assert_close(output, torch.tensor([[0., 0.1], [-0.1, 0.1], [0.2, 0.]]))
        torch.testing.assert_close(x.grad, upstream)
        # Group 0: (-.4)*1 + 1*2 - 1*3 + 1*4 = 2.6.
        # Group 1: (1-.65)*5 + (0+.05)*6 = 2.05.
        torch.testing.assert_close(quantizer.scale.grad, torch.tensor([2.6, 2.05]))
        expected_bit = torch.tensor([0.2 * math.log(2) * (2 - 3 + 4), 0.0])
        torch.testing.assert_close(quantizer.bit.grad, expected_bit)

    def test_cost_bit_gradient_counts_nodes_and_can_leave_initial_eight(self):
        quantizer = DegreeSharedQuantizer([0, 2, 4])
        quantizer.bits(torch.tensor([0, 1, 1, 2, 1])).sum().backward()
        torch.testing.assert_close(quantizer.bit.grad, torch.tensor([1.0, 3.0, 1.0]))
        optimizer = torch.optim.SGD(quantizer.parameters(), lr=0.1)
        optimizer.step()
        quantizer.project_parameters()
        torch.testing.assert_close(quantizer.bit, torch.tensor([7.9, 7.7, 7.9]))

    def test_signed_range_rounding_and_bit_clipping(self):
        quantizer = DegreeSharedQuantizer([0, 2, 3], init_bits=4)
        with torch.no_grad():
            quantizer.bit.copy_(torch.tensor([-1.0, 3.6, 99.0]))
        groups = torch.tensor([0, 1, 2])
        x = torch.tensor([[-1000., -0.5, 0.5, 1000.]]).expand(3, -1)
        output = quantizer(x, groups)
        torch.testing.assert_close(output, torch.tensor([
            [-1., -1., 1., 1.], [-7., -1., 1., 7.], [-127., -1., 1., 127.],
        ]))
        self.assertEqual(quantizer.bits().tolist(), [2, 4, 8])

    def test_force_bits_preserves_reference_range_and_freezes_bit_gradient(self):
        quantizer = DegreeSharedQuantizer([0, 2], init_bits=8)
        with torch.no_grad():
            quantizer.bit.fill_(3.2)
            quantizer.scale.fill_(0.1)
        torch.testing.assert_close(quantizer.effective_scales(), torch.tensor([0.1, 0.1]))
        quantizer.force_bits = 4
        expected = torch.full((2,), 0.1 * 127 / 7)
        torch.testing.assert_close(quantizer.effective_scales(), expected)
        self.assertFalse(quantizer.bits().requires_grad)
        x = torch.ones(2, 2, requires_grad=True)
        quantizer(x, torch.tensor([0, 1])).sum().backward()
        self.assertIsNone(quantizer.bit.grad)
        self.assertIsNotNone(quantizer.scale.grad)
        self.assertAlmostEqual(quantizer.export()[0]["scale"], float(expected[0]), places=6)
        self.assertEqual(quantizer.export()[0]["forced_bits"], 4)
        quantizer.force_bits = 1
        with self.assertRaises(ValueError):
            quantizer.bits()

    def test_projection_and_state_roundtrip_include_calibration_coverage(self):
        quantizer = DegreeSharedQuantizer([0, 4, 7])
        quantizer.calibrate_ranges(torch.tensor([1.0, 2.0, 0.0]),
                                  torch.tensor([True, True, False]))
        with torch.no_grad():
            quantizer.scale[0] = -0.3
            quantizer.scale[1] = 0
            quantizer.bit.copy_(torch.tensor([-1.0, 3.5, 10.0]))
        quantizer.project_parameters()
        self.assertTrue(bool((quantizer.scale >= SCALE_EPS).all()))
        self.assertEqual(quantizer.bit.tolist(), [2, 3.5, 8])
        restored = DegreeSharedQuantizer([0, 4, 7])
        restored.load_state_dict(quantizer.state_dict())
        self.assertEqual(quantizer.export(), restored.export())
        x = torch.randn(5, 6)
        groups = torch.tensor([0, 1, 2, 0, 2])
        torch.testing.assert_close(quantizer(x, groups), restored(x, groups))


class ChannelWeightQuantizerTests(unittest.TestCase):
    def test_four_bit_channel_scale_and_identity_weight_gradient(self):
        quantizer = ChannelWeightQuantizer(2)
        weight = torch.tensor([[0.0, 0.25, 1.0], [-0.5, 0.0, 2.0]], requires_grad=True)
        quantizer.calibrate(weight)
        torch.testing.assert_close(quantizer.scale, torch.tensor([1 / 7, 2 / 7]))
        output = quantizer(weight)
        torch.testing.assert_close(output, torch.tensor([[0., 2 / 7, 1.], [-4 / 7, 0., 2.]]))
        output.sum().backward()
        torch.testing.assert_close(weight.grad, torch.ones_like(weight))
        self.assertGreater(float(quantizer.scale.grad.abs().sum()), 0)
        self.assertEqual(quantizer.export()["bits"], 4)

    def test_weight_override_preserves_clip_range_without_changing_learned_scale(self):
        quantizer = ChannelWeightQuantizer(2)
        weight = torch.tensor([[0.0, 0.25, 1.0], [-0.5, 0.0, 2.0]])
        quantizer.calibrate(weight)
        stored = quantizer.scale.detach().clone()
        q4 = quantizer(weight)
        q8 = quantizer(weight, bits_override=8)
        torch.testing.assert_close(quantizer.effective_scales(8) * 127, stored * 7)
        self.assertLess(float((q8 - weight).square().sum()), float((q4 - weight).square().sum()))
        torch.testing.assert_close(quantizer.scale, stored, rtol=0, atol=0)
        quantizer.force_bits = 8
        torch.testing.assert_close(quantizer(weight), q8)
        self.assertEqual(quantizer.export()["bits"], 8)
        self.assertEqual(quantizer.export()["reference_bits"], 4)

    def test_channel_forward_never_calibrates_and_state_roundtrip(self):
        quantizer = ChannelWeightQuantizer(3)
        quantizer(torch.randn(3, 4))
        self.assertFalse(bool(quantizer.initialized))
        torch.testing.assert_close(quantizer.scale, torch.ones(3))
        weight = torch.randn(3, 5)
        quantizer.calibrate(weight)
        restored = ChannelWeightQuantizer(3)
        restored.load_state_dict(quantizer.state_dict())
        torch.testing.assert_close(quantizer(weight), restored(weight))
        self.assertEqual(quantizer.export(), restored.export())


if __name__ == "__main__":
    unittest.main()
