"""CPU checks for frontend quantization; no pretrained model downloads."""
import copy
import unittest

import torch
from transformers import DistilBertConfig, DistilBertModel

from run.mix_precision_exp.heat_quant import (STQuantizer, Histogram, numeric_grid, quantize,
                               search_quantizer)


# 小规模 CPU 数值检查：验证量化算术、ST 接入等价性和冻结状态，不下载预训练模型。
class QuantizationTests(unittest.TestCase):
    # 检查多种有符号/无符号位宽的刻度数量，以及超出范围时的裁剪端点。
    def test_integer_levels_and_clipping(self):
        torch.testing.assert_close(numeric_grid(4, True), torch.arange(-8, 8) / 7)
        torch.testing.assert_close(numeric_grid(2, False), torch.arange(4) / 3)
        for bits in (2, 4, 6, 8, 10):
            for signed in (True, False):
                grid = numeric_grid(bits, signed)
                self.assertEqual(grid.numel(), 2 ** bits)
                self.assertTrue(torch.isfinite(grid).all())
                state = dict(bits=bits, signed=signed, scale=torch.tensor(1.))
                extremes = quantize(torch.tensor([-100., 100.]), state)
                torch.testing.assert_close(extremes, grid[[0, -1]])

    # 用独立的最近刻度枚举核对舍入结果，并确认不同输出通道各自拥有 scale。
    def test_nearest_grid_and_per_channel_mse(self):
        x = torch.tensor([[-8., -.2, .3, 7.], [-.8, -.02, .03, .7]])
        state = search_quantizer(x, 4, per_channel=True)
        result = quantize(x, state)
        # Independent brute-force nearest-grid oracle, ignoring exact midpoint ties.
        distances = (x.unsqueeze(-1) / state["scale"].unsqueeze(-1) - state["grid"]).abs()
        expected = state["grid"][distances.argmin(-1)] * state["scale"]
        torch.testing.assert_close(result, expected)
        self.assertEqual(state["scale"].shape, (2, 1))

    # 检查分批累计后样本总数守恒，并确认精确零值被单独计数。
    def test_histogram_counts_and_zero(self):
        histogram = Histogram(32)
        batches = (torch.tensor([-2., 0, 1.]), torch.tensor([0., 0., 3.]))
        for x in batches:
            histogram.observe(x, "range")
        histogram.finish_range()
        for x in batches:
            histogram.observe(x, "histogram")
        state = histogram.export()
        self.assertEqual(state["counts"].sum(), 6)
        self.assertEqual(state["counts"][-1], 3)

    # 用小型 DistilBERT 验证关闭量化的等价性、padding 排除、量化覆盖及冻结状态重载。
    def test_transformer_bypass_coverage_and_frozen_reload(self):
        torch.manual_seed(7)
        model = DistilBertModel(DistilBertConfig(n_layers=2, dim=24, hidden_dim=48,
                                              n_heads=3, vocab_size=50, dropout=0, attention_dropout=0)).eval()
        tokens = dict(input_ids=torch.randint(0, 50, (2, 5)),
                      attention_mask=torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]))
        with torch.no_grad():
            reference = model(**tokens).last_hidden_state
            control = STQuantizer(model)
            torch.testing.assert_close(model(**tokens).last_hidden_state, reference, atol=0, rtol=0)
            for phase in ("range", "histogram"):
                control.phase = phase
                model(**tokens)
                if phase == "range":
                    for histogram in control.histograms.values():
                        histogram.finish_range()
            stats = {name: h.export() for name, h in control.histograms.items()}
            self.assertEqual(len(stats), 20)
            self.assertEqual(stats["layer.0.attention.q_lin.input"]["elements"], 8 * 24)
            self.assertEqual(stats["layer.0.attention.probability"]["elements"], (3*3+5*5)*3)
            state = control.make_state(stats, 4, 4)
            original_state = copy.deepcopy(state)
            control.configure(state)
            quantized = model(**tokens).last_hidden_state
            self.assertFalse(torch.allclose(quantized, reference))
            control.configure(original_state)
            torch.testing.assert_close(model(**tokens).last_hidden_state, quantized, atol=0, rtol=0)
            self.assertTrue(torch.isfinite(quantized).all())



if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
