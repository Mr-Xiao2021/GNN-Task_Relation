"""Collect FP32 statistics and choose scales for the balanced DistilBERT encoder."""
from contextlib import ExitStack
from functools import partial
from types import MethodType, SimpleNamespace

import torch

from run.mix_precision_exp.heat_quant import Histogram, move_state, numeric_grid, quantize


@torch.no_grad()
def search_quantizer(values, bits, counts=None, per_channel=False, signed=None,
                     min_percent=20, max_percent=100):
    """Choose the clipping endpoint with the lowest MSE on the given grid."""
    if not 1 <= min_percent <= max_percent <= 100:
        raise ValueError("Clipping search must satisfy 1 <= min <= max <= 100")
    if signed is None:
        signed = bool(values.min() < 0)
    if counts is not None and (bool((counts < 0).any()) or float(counts.sum()) <= 0):
        raise ValueError("Histogram counts must be nonnegative with positive mass")
    maxima = (values.abs().amax(dim=1, keepdim=True) if per_channel
              else values.abs().max()).clamp_min(1e-12)
    error = torch.full_like(maxima, float("inf"))
    scales = maxima.clone()
    fraction = torch.ones_like(maxima)
    # 用最大绝对值的不同百分比作为裁剪端点。端点越小，量化的步长越细，但超过端点的大值会被截断。
    # 比较舍入和截断带来的总误差。权重按输出通道逐行选端点，激活按直方图里的出现次数给误差加权。
    for percent in range(min_percent, max_percent + 1):
        candidate = maxima * (percent / 100)
        state = dict(bits=bits, signed=signed, scale=candidate)
        squared = (quantize(values, state) - values).square()
        if per_channel:
            mse = squared.mean(dim=1, keepdim=True)
        elif counts is not None:
            mse = (squared * counts).sum() / counts.sum()
        else:
            mse = squared.mean()
        improved = mse < error
        scales = torch.where(improved, candidate, scales)
        fraction = torch.where(improved, percent / 100, fraction)
        error = torch.minimum(error, mse)
    return dict(bits=bits, signed=signed, kind="int", scale=scales,
                grid=numeric_grid(bits, signed, values.device),
                mse=float(error.mean()), clipping_fraction=fraction,
                search_min_percent=min_percent, search_max_percent=max_percent)


def equivalent_input_scale(channel_absmax, weight, alpha=0.5):
    """S for F.linear(X/S, W*S), computed from calibration channel maxima."""
    if not 0 <= alpha <= 1:
        raise ValueError("Balance alpha must lie in [0, 1]")
    a = channel_absmax.to(device=weight.device, dtype=weight.dtype).clamp_min(1e-8)
    if a.ndim != 1 or a.numel() != weight.shape[1]:
        raise ValueError("Input-channel statistics do not match the Linear weight")
    # 输入的第 j 个通道对应权重矩阵的第 j 列。两边的峰值一起决定这个通道的均衡因子 S[j]。
    w = weight.detach().abs().amax(dim=0).clamp_min(1e-8)
    return (a.pow(alpha) / w.pow(1 - alpha)).clamp(1e-5, 1e5)


@torch.no_grad()
def make_state(self, statistics, abits=8, wbits=8, min_percent=20,
               weight_min_percent=None):
    """Calibrate activation and weight clipping for one A/W precision."""
    device = next(self.transformer.parameters()).device
    activations, weights = {}, {}
    # 静态注意力量化会使用这里选出的端点。Linear 输入沿用这里的位宽和符号，在推理时按 token 求步长。
    for name, histogram in statistics.items():
        entry = search_quantizer(
            histogram["values"].to(device), abits,
            counts=histogram["counts"].to(device), signed=histogram["signed"],
            min_percent=min_percent)
        activations[name] = move_state(entry, "cpu")
    lower = weight_min_percent
    if lower is None:
        lower = 95 if wbits > 6 else 20
    for name, linear in self.linears.items():
        entry = search_quantizer(linear.weight.detach(), wbits, per_channel=True,
                                 signed=True, min_percent=lower)
        weights[name] = move_state(entry, "cpu")
    return dict(abits=abits, wbits=wbits, activations=activations, weights=weights,
                calibration=dict(activation_search_min_percent=min_percent,
                                 weight_search_min_percent=weight_min_percent))


@torch.no_grad()
def prepare_effective_state(quantizer, state, channels, balance_alpha):
    """Recalibrate each weight row after folding its input-channel scales."""
    if set(state["weights"]) != set(quantizer.linears) or set(channels) != set(quantizer.linears):
        raise ValueError("Calibration requires weights and input maxima for every Linear")
    input_scales, weight_states = {}, {}
    for name, linear in quantizer.linears.items():
        weight = linear.weight.detach()
        scale = equivalent_input_scale(channels[name], weight, balance_alpha)
        input_scales[name] = scale
        entry = state["weights"][name]
        bits = entry["bits"]
        # 均衡会改变同一权重行里各列的幅值，因此部署用的每行端点要在均衡后的权重上重新选取。
        weight_states[name] = search_quantizer(
            weight * scale.unsqueeze(0), bits, per_channel=True, signed=True,
            min_percent=entry.get("search_min_percent", 95 if bits > 6 else 20))
    return dict(variant="balanced_token_dynamic", abits=state["abits"], wbits=state["wbits"],
                dynamic_linear=True, dynamic_probability=False, activations=state["activations"],
                weights=weight_states, input_scales=input_scales)


@torch.no_grad()
def collect_statistics(quantizer, encoder, texts, progress=None, *, attention_forward):
    """Observe only nonpadding operands in two FP32 passes, then remove the probes."""
    if len(texts) == 0:
        raise ValueError("Calibration text list is empty")
    quantizer.configure(None)
    transformer = quantizer.transformer
    channels, histograms = {}, {}
    mask = None

    def capture_mask(module, args, kwargs):
        nonlocal mask
        mask = kwargs["attention_mask"].bool()

    def observe(name, values):
        if name not in histograms:
            histograms[name] = Histogram()
        histograms[name].observe(values, phase)

    def linear_input(name, module, args):
        rows = args[0][mask]
        if phase == "range" and rows.numel():
            maximum = rows.detach().abs().amax(dim=0)
            if name in channels:
                maximum = torch.maximum(channels[name], maximum)
            channels[name] = maximum
        observe(name + ".input", rows)

    def attention_operand(name, operand, x):
        # Q、K、V 的一行属于一个 token。P 的一个元素对应一对查询和键，只有两端都有效才计入统计。
        if operand == "probability":
            pairs = mask[:, :, None] & mask[:, None, :]
            values = x.permute(0, 2, 3, 1)[pairs]
        else:
            values = x.transpose(1, 2)[mask]
        observe(name + "." + operand, values)
        return x

    with ExitStack() as cleanup:
        cleanup.callback(transformer.train, transformer.training)
        transformer.eval()
        cleanup.enter_context(transformer.register_forward_pre_hook(capture_mask, with_kwargs=True))
        for name, linear in quantizer.linears.items():
            cleanup.enter_context(linear.register_forward_pre_hook(partial(linear_input, name)))
        for name, attn in quantizer.attentions.items():
            # 临时切换到能观察 Q、K、P、V 的前向函数。退出校准时恢复该层原先的实现。
            original = attn.__dict__.get("forward")
            if original is None:
                cleanup.callback(delattr, attn, "forward")
            else:
                cleanup.callback(setattr, attn, "forward", original)
            attn.forward = MethodType(attention_forward, attn)
            attn.operand_quantizers = SimpleNamespace(**{
                operand: partial(attention_operand, name, operand)
                for operand in ("q", "k", "v", "probability")
            })
            cleanup.callback(delattr, attn, "operand_quantizers")

        # 同一批校准文本用 FP32 编码两遍。第一遍测量各处激活的范围，由此固定直方图的分箱边界，
        # 并记下 Linear 每个输入通道的最大绝对值。第二遍按固定边界计数，供后续比较裁剪端点的误差。
        for phase in ("range", "histogram"):
            if progress:
                progress(phase, texts=len(texts))
            encoder.encode(texts)
            if phase == "range":
                for histogram in histograms.values():
                    histogram.finish_range()
    quantizer.channel_absmax = {name: value.cpu() for name, value in channels.items()}
    return {name: histogram.export() for name, histogram in histograms.items()}
