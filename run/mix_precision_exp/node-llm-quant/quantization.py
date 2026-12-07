"""Deploy the calibrated balanced-token PTQ state on a DistilBERT encoder."""
import math
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

from run.mix_precision_exp.heat_quant import quantize

if __package__:
    from . import calibration
else:
    import calibration

search_quantizer = calibration.search_quantizer
equivalent_input_scale = calibration.equivalent_input_scale


def _integer_bounds(bits, signed):
    magnitude = bits - int(signed)
    return -(2**magnitude) if signed else 0, 2**magnitude - 1


def _round_to_grid(x, step, qmin, qmax):
    # 先把浮点值换算成整数刻度，舍入并截断，再乘回步长。返回的浮点值已经带有量化误差。
    return (x / step).round().clamp(qmin, qmax) * step


def _quantize_rows(x, qmin, qmax):
    # 一行是一个 token。用它自己的最大绝对值定步长，例如有符号 A4 的步长为本行峰值除以 7。
    endpoint = x.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    return _round_to_grid(x, endpoint / qmax, qmin, qmax)


def dynamic_row_quantize(x, bits, signed=True):
    """Quantize each input row using its maximum absolute value."""
    return _quantize_rows(x, *_integer_bounds(bits, signed))


class PTQLinear(nn.Module):
    """A balanced Linear with a precomputed weight and a dynamic token scale."""

    def __init__(self, original, input_state, weight_state, input_scale):
        super().__init__()
        self.in_features = original.in_features
        self.out_features = original.out_features
        self.weight = original.weight
        self.bias = original.bias
        self.train(original.training)
        device = self.weight.device
        if input_scale.shape != (self.in_features,):
            raise ValueError("Input-channel scale does not match Linear input width")
        if weight_state["scale"].shape != (self.out_features, 1):
            raise ValueError("Weight scale does not match Linear output width")
        self.qmin, self.qmax = _integer_bounds(input_state["bits"], input_state["signed"])
        self.register_buffer("input_scale", input_scale.to(device), persistent=False)
        # input_scale 是校准得到的通道均衡因子 S。权重每列乘以对应的 S，再用每行各自的裁剪端点做量化。
        # 这一档的权重只在加载时准备一次，同一层处理后续所有 token 时都读取这份权重。
        balanced_weight = self.weight.detach() * self.input_scale.unsqueeze(0)
        weight = quantize(balanced_weight, {**weight_state, "scale": weight_state["scale"].to(device)})
        self.register_buffer("quantized_weight", weight, persistent=False)

    def forward(self, x):
        # 输入通道除以对应的 S，与权重列的缩放配对。随后按均衡后的每个 token 重新计算激活步长。
        x = _quantize_rows(x / self.input_scale, self.qmin, self.qmax)
        return F.linear(x, self.quantized_weight, self.bias)


class StaticOperand(nn.Module):
    """A fixed scalar step for one attention operand."""

    def __init__(self, state, device):
        super().__init__()
        if state["scale"].ndim != 0:
            raise ValueError("Attention operands require a scalar clipping endpoint")
        self.qmin, self.qmax = _integer_bounds(state["bits"], state["signed"])
        # 每层的 Q、K、V 和概率 P 各有一个校准端点。由端点换算出的步长供该张量的所有头和 token 共用。
        self.register_buffer("step", state["scale"].to(device) / self.qmax, persistent=False)

    def forward(self, x):
        return _round_to_grid(x, self.step, self.qmin, self.qmax)


def attention_forward(self, query, key, value, mask, head_mask=None, output_attentions=False):
    """Apply this attention layer's four operand transforms at the two matmuls."""
    batch_size, query_length, dim = query.size()
    key_length = key.size(1)
    dim_per_head = self.dim // self.n_heads
    operands = self.operand_quantizers

    def split_heads(x):
        return x.view(batch_size, -1, self.n_heads, dim_per_head).transpose(1, 2)

    # 三个投影先各自运行 Linear。拆成多头后先缩放 Q，再分别量化 Q、K，用点积求注意力分数。
    q = split_heads(self.q_lin(query)) / math.sqrt(dim_per_head)
    k = split_heads(self.k_lin(key))
    v = split_heads(self.v_lin(value))
    q = operands.q(q)
    k = operands.k(k)
    scores = torch.matmul(q, k.transpose(2, 3))
    # 给补齐的键位置填上极小分数，使它们在 softmax 后的概率为零。
    padding = (mask == 0).view(batch_size, 1, 1, key_length).expand_as(scores)
    scores = scores.masked_fill(padding, torch.finfo(scores.dtype).min)
    probabilities = self.dropout(F.softmax(scores, dim=-1))
    if head_mask is not None:
        probabilities = probabilities * head_mask
    # P 是非负概率，量化到无符号整数刻度；V 可以有正有负，量化到有符号刻度。
    # 用量化后的 P 对 V 加权求和。调用方要求返回注意力时，另行返回量化前的概率。
    p = operands.probability(probabilities)
    v = operands.v(v)
    context = torch.matmul(p, v)
    context = context.transpose(1, 2).contiguous().view(batch_size, query_length, dim)
    context = self.out_lin(context)
    return (context, probabilities) if output_attentions else (context,)


class PTQQuantizer:
    """Install a frozen policy or restore the encoder's original modules."""

    make_state = calibration.make_state

    def __init__(self, transformer):
        self.transformer = transformer
        self.linears = {}
        self.attentions = {}
        self._linear_locations = {}
        self._forward_overrides = {}
        self.channel_absmax = {}
        self.effective_state = None
        self.abits = self.wbits = 32
        self.phase = "off"
        for i, block in enumerate(transformer.transformer.layer):
            prefix = f"layer.{i}.attention"
            self.attentions[prefix] = block.attention
            self._forward_overrides[prefix] = block.attention.__dict__.get("forward")
            for parent, name, fields in (
                (block.attention, prefix, ("q_lin", "k_lin", "v_lin", "out_lin")),
                (block.ffn, f"layer.{i}.ffn", ("lin1", "lin2")),
            ):
                for field in fields:
                    site = f"{name}.{field}"
                    self.linears[site] = getattr(parent, field)
                    self._linear_locations[site] = parent, field

    def collect_statistics(self, encoder, texts, progress=None):
        return calibration.collect_statistics(self, encoder, texts, progress, attention_forward=attention_forward)

    @torch.no_grad()
    def install_effective_state(self, state):
        if (state.get("variant") != "balanced_token_dynamic" or state.get("dynamic_linear") is not True
                or state.get("dynamic_probability") is not False):
            raise ValueError("Expected a frozen balanced_token_dynamic state")
        abits, wbits = state["abits"], state["wbits"]
        activations, weights = state["activations"], state["weights"]
        input_scales = state["input_scales"]
        operands = ("q", "k", "v", "probability")
        sites = {f"{name}.input" for name in self.linears}
        sites.update(f"{name}.{operand}" for name in self.attentions for operand in operands)
        if set(activations) != sites or weights.keys() != self.linears.keys() or input_scales.keys() != weights.keys():
            raise ValueError("Frozen quantization sites differ from the loaded Transformer")
        if any(a["bits"] != abits for a in activations.values()) or any(w["bits"] != wbits for w in weights.values()):
            raise ValueError("Frozen per-site bit widths differ from the declared precision")

        # 先准备好新精度档的全部层，再替换模型里的模块。这样准备某一层失败时，模型仍可按原配置运行。
        linears = {name: PTQLinear(original, activations[f"{name}.input"], weights[name], input_scales[name])
                   for name, original in self.linears.items()}
        attention_sites = {}
        for name, attention in self.attentions.items():
            device = attention.q_lin.weight.device
            attention_sites[name] = nn.ModuleDict({
                operand: StaticOperand(activations[f"{name}.{operand}"], device) for operand in operands
            })
        for name, linear in linears.items():
            parent, field = self._linear_locations[name]
            setattr(parent, field, linear)
        for name, attention in self.attentions.items():
            attention.operand_quantizers = attention_sites[name]
            attention.forward = MethodType(attention_forward, attention)
        self.effective_state = state
        self.abits, self.wbits = abits, wbits
        self.phase = "quant"

    def configure(self, state=None, *, channel_absmax=None, balance_alpha=0.5):
        if state is not None:
            channels = self.channel_absmax if channel_absmax is None else channel_absmax
            effective = calibration.prepare_effective_state(self, state, channels, balance_alpha)
            self.install_effective_state(effective)
        elif self.effective_state is not None:
            for name, original in self.linears.items():
                parent, field = self._linear_locations[name]
                original.train(getattr(parent, field).training)
                setattr(parent, field, original)
            for name, attention in self.attentions.items():
                del attention.operand_quantizers
                if self._forward_overrides[name] is None:
                    del attention.forward
                else:
                    attention.forward = self._forward_overrides[name]
            self.effective_state = None
            self.abits = self.wbits = 32
            self.phase = "off"
