"""HEAT integer fake quantization for the DistilBERT frontend.

Activation scales use FP32 histograms; weight scales use per-channel MSE.
These calibration choices are local conventions, not specified by HEAT.
"""
import math
from collections import Counter
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F


# 生成指定位宽的整数表示刻度，以正数最大刻度归一化；signed 决定是否保留符号位。
def numeric_grid(bits, signed, device="cpu"):
    """Uniform integer levels, normalized by the positive clipping endpoint."""
    if not 2 <= bits <= 16:
        raise ValueError("Integer fake quantization needs 2..16 bits")
    magnitude_bits = bits - int(signed)
    lo = -(2**magnitude_bits) if signed else 0
    return torch.arange(lo, 2**magnitude_bits, dtype=torch.float32, device=device) / (
        2**magnitude_bits - 1
    )


# 使用冻结的位宽与 clipping scale 完成舍入、裁剪和反量化，返回浮点表示的量化值。
# state['scale'] 是正向裁剪端点；除以 qmax 后才是相邻量化值之间的步长。
def quantize(x, state):
    magnitude = state["bits"] - int(state["signed"])
    qmax = 2**magnitude - 1
    qmin = -(2**magnitude) if state["signed"] else 0
    step = state["scale"] / qmax
    return (x / step).round().clamp(qmin, qmax) * step


# 固定位宽后枚举裁剪范围，选择量化 MSE 最小的 scale；该校准规则是本地实现约定。
# 激活用直方图 counts 加权，权重在 per_channel=True 时为每个输出通道独立选择 scale。
def search_quantizer(values, bits, counts=None, per_channel=False, signed=None):
    """Uniform integers with independent clipping scales for output channels."""
    if signed is None:
        signed = bool(values.min() < 0)
    maxima = (
        values.abs().amax(dim=1, keepdim=True) if per_channel else values.abs().max()
    )
    maxima = maxima.clamp_min(1e-12)
    # Retain the previous integer calibration so cleanup does not silently
    # change the low-bit arithmetic. This range is an implementation choice.
    fractions = range(95 if bits > 6 else 20, 101)
    grid = numeric_grid(bits, signed, values.device)
    error = torch.full_like(maxima, float("inf"))
    scales = maxima.clone()
    with torch.no_grad():
        for percent in fractions:
            scale = maxima * (percent / 100)
            state = dict(bits=bits, signed=signed, kind="int", grid=grid, scale=scale)
            squared = (quantize(values, state) - values).square()
            if per_channel:
                mse = squared.mean(dim=1, keepdim=True)
            elif counts is not None:
                mse = (squared * counts).sum() / counts.sum()
            else:
                mse = squared.mean()
            improved = mse < error
            scales = torch.where(improved, scale, scales)
            error = torch.minimum(error, mse)
    return dict(
        bits=bits,
        signed=signed,
        kind="int",
        grid=grid,
        scale=scales,
        mse=error.mean().item(),
    )


# 仅移动量化状态中的张量，保留位宽、符号和误差等标量，用于 CPU 保存与 GPU 编码切换。
def move_state(state, device):
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value
        for key, value in state.items()
    }


# 两遍收集 FP32 激活分布：先确定范围，再累计直方图，供所有位宽候选共享。
class Histogram:
    # 初始化统计容器；精确为零的值单独计数，避免被直方图中心近似为非零值。
    def __init__(self, bins=4096):
        self.bins = bins
        self.minimum = None
        self.maximum = None
        self.counts = None
        self.zeros = None
        self.elements = 0

    # 累计当前激活的范围或分箱计数；调用方须先排除 padding 位置。
    def observe(self, x, phase):
        x = x.detach().float().reshape(-1)
        if not x.numel():
            return
        if phase == "range":
            lo, hi = x.aminmax()
            self.minimum = (
                lo if self.minimum is None else torch.minimum(self.minimum, lo)
            )
            self.maximum = (
                hi if self.maximum is None else torch.maximum(self.maximum, hi)
            )
        else:
            # Keep exact zeros separate: especially important for softmax masks.
            zero_count = (x == 0).sum()
            counts = torch.histc(x, bins=self.bins, min=self.lo, max=self.hi)
            zero_bin = min(
                self.bins - 1,
                max(0, int((0 - self.lo) / (self.hi - self.lo) * self.bins)),
            )
            counts[zero_bin] -= zero_count
            self.counts = counts if self.counts is None else self.counts + counts
            self.zeros = zero_count if self.zeros is None else self.zeros + zero_count
            self.elements += x.numel()

    # 第一遍结束后固定直方图边界，确保包含零且上界非零，供第二遍统计使用。
    def finish_range(self):
        self.lo = min(0.0, self.minimum.item())
        self.hi = max(1e-12, self.maximum.item())

    # 导出 CPU 上的分箱中心和频数，并附加精确零项，作为后续 MSE 搜索的输入。
    def export(self):
        centers = torch.linspace(
            self.lo, self.hi, self.bins + 1, device=self.counts.device
        )
        centers = (centers[:-1] + centers[1:]) * 0.5
        return {
            "values": torch.cat((centers, centers.new_zeros(1))).cpu(),
            "counts": torch.cat((self.counts, self.zeros.view(1))).cpu(),
            "signed": self.lo < 0,
            "elements": self.elements,
            "minimum": self.lo,
            "maximum": self.hi,
        }


# 包装原 Linear：保留原参数对象，只在前向时替换输入激活和权重的数值精度。
class QuantLinear(nn.Module):
    # 记录控制器与模块名，使同一层的校准统计、冻结状态和编码位置一一对应。
    def __init__(self, linear, controller, name):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias
        self.in_features = linear.in_features
        self.out_features = linear.out_features
        self.controller = controller
        self.name = name

    # 由控制器决定激活是否量化，并取当前配置的权重视图；bias 和 GEMM 累加仍为浮点。
    def forward(self, x):
        c = self.controller
        x = c.activation(self.name + ".input", x, "token")
        weight = c.weights.get(self.name, self.weight)
        if c.record_cost:
            c.add_cost(x.numel() * self.out_features, "linear", x.numel())
        return F.linear(x, weight, self.bias)


# 复用 DistilBERT attention 计算顺序，在 QKᵀ 与 PV 的四个输入处插入激活量化。
# Softmax、mask 和缩放仍为浮点；P 表示 Softmax 后的注意力概率，低位量化可能使其归零。
def attention_forward(
    self, query, key, value, mask, head_mask=None, output_attentions=False
):
    """HF 4.36 DistilBERT forward, with four explicit operand quantizers."""
    c, name = self._quant_controller, self._quant_name
    bs, q_length, dim = query.size()
    k_length = key.size(1)
    dim_per_head = self.dim // self.n_heads

    # 将 [B, L, D] 拆成 [B, heads, L, D/heads]，供多头注意力矩阵乘法使用。
    def shape(x):
        return x.view(bs, -1, self.n_heads, dim_per_head).transpose(1, 2)

    q = shape(self.q_lin(query)) / math.sqrt(dim_per_head)
    k = shape(self.k_lin(key))
    v = shape(self.v_lin(value))
    q = c.activation(name + ".q", q, "head")
    k = c.activation(name + ".k", k, "head")
    scores = torch.matmul(q, k.transpose(2, 3))
    padding = (mask == 0).view(bs, 1, 1, k_length).expand_as(scores)
    scores = scores.masked_fill(padding, torch.finfo(scores.dtype).min)
    weights = self.dropout(F.softmax(scores, dim=-1))
    if head_mask is not None:
        weights = weights * head_mask
    original_weights = weights
    weights = c.activation(name + ".probability", weights, "pair")
    v = c.activation(name + ".v", v, "head")
    context = torch.matmul(weights, v)
    if c.record_cost:
        macs = bs * self.n_heads * q_length * k_length * dim_per_head
        c.add_cost(
            macs * 2, "attention", q.numel() + k.numel() + v.numel() + weights.numel()
        )
    context = context.transpose(1, 2).contiguous().view(bs, q_length, dim)
    context = self.out_lin(context)
    return (context, original_weights) if output_attentions else (context,)


# ST 前端量化控制器：共享一份预训练模型，在 FP32、校准和冻结量化状态之间切换。
class STQuantizer:
    # 包装每层的六个 Linear 并接入 attention；只替换计算入口，不重新实现整套 ST。
    def __init__(self, transformer):
        self.transformer = transformer
        self.phase = "off"
        self.mask = None
        self.histograms = {}
        self.activations = {}
        self.weights = {}
        self.record_cost = False
        self.cost = Counter()
        self.calls = Counter()
        self.abits = self.wbits = 32
        self.linears = {}
        for i, layer in enumerate(transformer.transformer.layer):
            for parent, names, prefix in [
                (
                    layer.attention,
                    ("q_lin", "k_lin", "v_lin", "out_lin"),
                    f"layer.{i}.attention",
                ),
                (layer.ffn, ("lin1", "lin2"), f"layer.{i}.ffn"),
            ]:
                for attr in names:
                    path = prefix + "." + attr
                    wrapped = QuantLinear(getattr(parent, attr), self, path)
                    setattr(parent, attr, wrapped)
                    self.linears[path] = wrapped
            layer.attention._quant_controller = self
            layer.attention._quant_name = f"layer.{i}.attention"
            layer.attention.forward = MethodType(attention_forward, layer.attention)
        transformer.register_forward_pre_hook(self._set_mask, with_kwargs=True)

    # 在 Transformer 前向前记录有效 token，供各层校准统计排除 padding。
    def _set_mask(self, module, args, kwargs):
        self.mask = kwargs["attention_mask"].bool()

    # 校准时按 token/head/pair 布局提取有效值；编码时应用冻结 scale；关闭时原样返回。
    def activation(self, name, x, layout):
        self.calls[name] += 1
        if self.phase in ("range", "histogram"):
            if layout == "token":
                valid = x[self.mask]
            elif layout == "head":
                valid = x.transpose(1, 2)[self.mask]
            else:
                valid_mask = self.mask[:, :, None] & self.mask[:, None, :]
                valid = x.permute(0, 2, 3, 1)[valid_mask]
            self.histograms.setdefault(name, Histogram()).observe(valid, self.phase)
        elif self.phase == "quant":
            return quantize(x, self.activations[name])
        return x

    # 累计理论成本：Linear 按 A×W、attention 按 A×A 位运算计数，不代表实测硬件加速。
    def add_cost(self, macs, kind, elements):
        self.cost["macs"] += macs
        self.cost["bitops"] += (
            macs * self.abits * (self.wbits if kind == "linear" else self.abits)
        )
        self.cost["activation_elements"] += elements
        self.cost["activation_bits"] += elements * self.abits

    # 切换当前编码精度：None 恢复 FP32，否则加载激活状态并从原权重生成反量化权重视图。
    def configure(self, state=None):
        self.weights = {}
        self.activations = {}
        if state is None:
            self.phase = "off"
            self.abits = self.wbits = 32
            return
        self.abits, self.wbits = state["abits"], state["wbits"]
        device = next(self.transformer.parameters()).device
        self.activations = {
            n: move_state(s, device) for n, s in state["activations"].items()
        }
        self.weights = {
            n: quantize(self.linears[n].weight.detach(), move_state(s, device))
            for n, s in state["weights"].items()
        }
        self.phase = "quant"

    # 根据共享的 FP32 激活统计和预训练权重，为指定 A/W 位宽生成可保存的冻结量化状态。
    # 激活逐张量、权重逐输出通道校准；高低位状态分别从原始 FP32 数据构造。
    def make_state(self, statistics, abits, wbits):
        device = next(self.transformer.parameters()).device
        activations, weights = {}, {}
        for name, histogram in statistics.items():
            state = search_quantizer(
                histogram["values"].to(device),
                abits,
                counts=histogram["counts"].to(device),
                signed=histogram["signed"],
            )
            activations[name] = move_state(state, "cpu")
        for name, linear in self.linears.items():
            state = search_quantizer(
                linear.weight.detach(), wbits, per_channel=True, signed=True
            )
            weights[name] = move_state(state, "cpu")
        return dict(abits=abits, wbits=wbits, activations=activations, weights=weights)

    # 估算整个 ST 的理论权重/激活压缩比，计入保留的浮点参数及不同高低位权重视图。
    # 编码特征仍为 FP32，权重也未真正低位打包，因此这些比值不等于磁盘文件压缩比。
    def compression(self, states):
        total = sum(p.numel() for p in self.transformer.parameters())
        quantized = sum(m.weight.numel() for m in self.linears.values())
        # 高低位各保留一份量化权重，未量化的 embedding/norm/bias 仍按 FP32 计数。
        packed_bits = (total - quantized) * 32
        for state in states:
            for name, entry in state["weights"].items():
                packed_bits += self.linears[name].weight.numel() * entry["bits"]
                packed_bits += (
                    entry["scale"].numel() + entry["grid"].numel()
                ) * 32 + 64
        cost = self.cost
        return dict(
            theoretical_weight_compression_ratio=total * 32 / packed_bits
            if states
            else 1.0,
            weight_storage_assumption="high_low_quantized_weights_plus_float_parameters_and_metadata",
            theoretical_activation_compression_ratio=32
            * cost["activation_elements"]
            / max(1, cost["activation_bits"]),
            normalized_bitops=cost["bitops"] / max(1, cost["macs"] * 64),
            compression_scope="frontend_only",
            cost=dict(cost),
        )
