"""Differentiable integer fake quantization and an explicit BitOps proxy.

The forward pass always uses a single discrete bit width. Gradients through the
gate and rounding operations are straight-through surrogates; the tensors and
accumulators remain FP32. This module does not implement integer kernels.
"""

from collections import defaultdict
from typing import Optional

import torch
from torch import nn


def hard_gates(logits, training=True, temperature=1.0):
    """One-hot in forward; softmax derivative during training."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    probabilities = (logits / temperature).softmax(dim=-1)
    hard = torch.nn.functional.one_hot(
        probabilities.argmax(dim=-1), probabilities.shape[-1]
    ).to(probabilities.dtype)
    return hard + (probabilities - probabilities.detach()) if training else hard


def gate_bits(gates, candidates):
    if gates is None:
        return 32.0
    return (gates * gates.new_tensor(candidates)).sum(dim=-1)


def fake_quant(x, bits, axis=-1, signed=True, clip_ratio=1.0):
    """Symmetric signed or nonnegative unsigned quantization with STE rounding.

    ``axis`` denotes the reduction dimension(s) used to determine the scale.
    A detached dynamic maximum prevents the observer from becoming an alternate
    gradient path. ``clip_ratio`` can still learn an appropriate clipping range.
    Per-row unsigned scaling preserves at least one nonzero entry in every
    nonzero attention-probability row, including at two bits.
    """
    if bits == 32 or x.numel() == 0:
        return x
    if not isinstance(bits, int) or bits < (2 if signed else 1) or bits > 16:
        raise ValueError("integer fake quantization supports 2..16 signed bits")
    qmax = (1 << (bits - 1)) - 1 if signed else (1 << bits) - 1
    qmin = -qmax if signed else 0
    maximum = x.detach().abs().amax(dim=axis, keepdim=True)
    clip = maximum.clamp_min(1e-8) * clip_ratio
    step = clip / qmax
    scaled = (x / step).clamp(qmin, qmax)
    rounded = scaled + (scaled.round() - scaled).detach()
    return rounded * step


class MixedQuantizer(nn.Module):
    """Candidate fake quantizers combined by a discrete straight-through gate."""

    def __init__(self, candidates=(2, 4, 8), weight=False, signed=True):
        super().__init__()
        self.candidates = tuple(int(bit) for bit in candidates)
        if not self.candidates or len(set(self.candidates)) != len(self.candidates):
            raise ValueError("bit candidates must be nonempty and unique")
        if any(bit < 2 or bit > 16 for bit in self.candidates):
            raise ValueError("candidate bit widths must be in 2..16")
        self.weight = weight
        self.signed = signed
        # Restrict clipping to [0.05, 1]. Initial value is approximately 0.99.
        self.clip_logits = nn.Parameter(torch.full((len(self.candidates),), 4.5433))

    def _combine(self, x, gates, reduction_axes, row_axis):
        if gates is None or x.numel() == 0:
            return x
        if gates.shape[-1] != len(self.candidates):
            raise ValueError("gate width does not match quantizer candidates")
        if gates.ndim not in (1, 2):
            raise ValueError("gates must have shape [K] or [N, K]")
        row_axis %= x.ndim
        if gates.ndim == 2 and gates.shape[0] != x.shape[row_axis]:
            raise ValueError("per-row gates do not match the selected tensor axis")
        ratios = 0.05 + 0.95 * self.clip_logits.sigmoid()
        # Gates are discrete in forward. Frozen/evaluation gates need no
        # counterfactual candidates, whereas learnable gates need all values
        # for the straight-through policy derivative.
        if not gates.requires_grad or not torch.is_grad_enabled():
            if gates.ndim == 1:
                selected = int(gates.argmax())
                return fake_quant(x, self.candidates[selected], axis=reduction_axes,
                                  signed=self.signed, clip_ratio=ratios[selected])
            axes = (reduction_axes,) if isinstance(reduction_axes, int) else reduction_axes
            if row_axis not in tuple(axis % x.ndim for axis in axes):
                selected = gates.argmax(-1)
                result = torch.zeros_like(x)
                for index, bits in enumerate(self.candidates):
                    rows = (selected == index).nonzero(as_tuple=True)[0]
                    if rows.numel():
                        part = fake_quant(x.index_select(row_axis, rows), bits,
                                          axis=reduction_axes, signed=self.signed,
                                          clip_ratio=ratios[index])
                        result = result.index_copy(row_axis, rows, part)
                return result
        result = torch.zeros_like(x)
        for index, bits in enumerate(self.candidates):
            quantized = fake_quant(
                x, bits, axis=reduction_axes, signed=self.signed,
                clip_ratio=ratios[index],
            )
            coefficient = gates[..., index]
            if gates.ndim == 2:
                shape = [1] * x.ndim
                shape[row_axis] = x.shape[row_axis]
                coefficient = coefficient.reshape(shape)
            result = result + quantized * coefficient
        return result

    def forward(self, x, gates, row_axis=0):
        if self.weight:
            return self.quantize_weight(x, gates, out_axis=row_axis)
        return self._combine(x, gates, reduction_axes=-1, row_axis=row_axis)

    def quantize_weight(self, weight, gates, out_axis=0):
        """Per-output-channel scale; a single gate selects the weight precision."""
        if gates is not None and gates.ndim != 1:
            raise ValueError("weight precision must be shared across rows")
        axes = tuple(axis for axis in range(weight.ndim) if axis != out_axis % weight.ndim)
        return self._combine(weight, gates, reduction_axes=axes, row_axis=out_axis)


def mixed_linear(x, weight, bias, activation_gates, weight_gates,
                 activation_quantizer, weight_quantizer):
    """Linear with independently selected activation/weight bits for each node.

    ``weight`` retains the usual [output, input] layout and one shared FP32
    master parameter. Per-node weight gates have shape [nodes, candidates].
    Training mixes candidate *outputs*, not node-sized copies of the weight
    tensor; this supplies task gradients for unselected candidate gates too.
    Frozen gates run only the selected weight views, grouped by node precision.
    ``x`` may have token or other dimensions between its node and feature axes.
    """
    qx = activation_quantizer(x, activation_gates)
    if weight_gates is None or weight_gates.ndim == 1:
        qw = weight_quantizer.quantize_weight(weight, weight_gates)
        return torch.nn.functional.linear(qx, qw, bias)
    if weight_gates.ndim != 2 or weight_gates.shape != (x.shape[0], len(weight_quantizer.candidates)):
        raise ValueError("node weight gates must have shape [nodes, candidates]")
    output = x.new_zeros((*x.shape[:-1], weight.shape[0]))
    ratios = 0.05 + 0.95 * weight_quantizer.clip_logits.sigmoid()
    learn_gates = torch.is_grad_enabled() and weight_gates.requires_grad
    selections = None if learn_gates else weight_gates.argmax(-1)
    for index, bits in enumerate(weight_quantizer.candidates):
        if learn_gates:
            qw = fake_quant(weight, bits, axis=-1, signed=weight_quantizer.signed,
                            clip_ratio=ratios[index])
            candidate = torch.nn.functional.linear(qx, qw, None)
            coefficient = weight_gates[:, index].reshape(-1, *([1] * (candidate.ndim - 1)))
            output = output + coefficient * candidate
        else:
            rows = (selections == index).nonzero(as_tuple=True)[0]
            if rows.numel():
                qw = fake_quant(weight, bits, axis=-1, signed=weight_quantizer.signed,
                                clip_ratio=ratios[index])
                candidate = torch.nn.functional.linear(qx.index_select(0, rows), qw, None)
                output = output.index_copy(0, rows, candidate)
    return output if bias is None else output + bias


class CostLedger:
    """Operation-weighted theoretical cost with unchanged FP32 accumulation.

    Each MAC contributes ``bA*bW + 32`` proxy bit operations. FP32-only scalar
    operations contribute 32 each. The reference workloads have identical
    operation counts and retain FP32 auxiliary paths. Neither ratio predicts
    latency, energy or conventional FLOPs. Nonlinear operation counts supplied
    by callers are explicitly an arithmetic approximation, not gate counts.
    """

    def __init__(self):
        self.records = {}
        self.total = 0.0
        self.fp32_total = 0.0
        self.uniform8_total = 0.0

    @staticmethod
    def _number(value):
        return float(value.detach().cpu()) if torch.is_tensor(value) else float(value)

    def _record(self, name, cost, fp32, uniform8, macs=0.0, fp32_operations=0.0):
        self.total = self.total + cost
        self.fp32_total += fp32
        self.uniform8_total += uniform8
        if name not in self.records:
            self.records[name] = dict(
                bitops=0.0, fp32_bitops=0.0, uniform8_bitops=0.0,
                macs=0.0, fp32_operations=0.0,
            )
        record = self.records[name]
        record["bitops"] = record["bitops"] + cost
        record["fp32_bitops"] += fp32
        record["uniform8_bitops"] += uniform8
        record["macs"] += macs
        record["fp32_operations"] += fp32_operations

    def add_matmul(self, name, macs, a_bits=32, w_bits=32, quantized=True):
        """Add scalar or broadcast-compatible per-row MAC and precision counts."""
        product = a_bits * w_bits if quantized else 32 * 32
        # Wide model totals exceed FP32's exact-integer range. Count in FP64
        # while preserving the derivative back to the FP32 policy parameters.
        if torch.is_tensor(product):
            product = product.double()
        if torch.is_tensor(macs):
            macs = macs.double()
        cost = macs * (product + 32)
        cost = cost.sum() if torch.is_tensor(cost) else float(cost)
        # Broadcasting can repeat a scalar MAC count over a vector of gates.
        if torch.is_tensor(product):
            count = torch.broadcast_tensors(torch.as_tensor(macs, device=product.device), product)[0].sum()
        else:
            count = macs.sum() if torch.is_tensor(macs) else macs
        count = self._number(count)
        self._record(name, cost, count * 1056, count * (96 if quantized else 1056), macs=count)
        return cost

    def add_fp32(self, name, operations):
        count = self._number(operations.sum() if torch.is_tensor(operations) else operations)
        cost = count * 32
        self._record(name, cost, cost, cost, fp32_operations=count)
        return cost

    def merge(self, other):
        for name, record in other.records.items():
            self._record(
                name, record["bitops"], record["fp32_bitops"], record["uniform8_bitops"],
                record["macs"], record["fp32_operations"],
            )
        return self

    def normalized_cost(self):
        value = self.total / max(self.fp32_total, 1.0)
        return value if torch.is_tensor(value) else torch.tensor(value)

    def summary(self):
        total = self._number(self.total)
        stages = defaultdict(lambda: dict(bitops=0.0, fp32_bitops=0.0, uniform8_bitops=0.0, macs=0.0, fp32_operations=0.0))
        operators = {}
        for name, record in self.records.items():
            values = {key: self._number(value) for key, value in record.items()}
            operators[name] = values
            for key, value in values.items():
                stages[name.split(".", 1)[0]][key] += value
        return dict(
            total_bitops=total, fp32_bitops=self.fp32_total,
            uniform8_bitops=self.uniform8_total,
            fp32_reduction=self.fp32_total / total if total else None,
            uniform8_reduction=self.uniform8_total / total if total else None,
            normalized_fp32=total / self.fp32_total if self.fp32_total else None,
            by_stage=dict(stages), operators=operators,
            assumptions=[
                "MAC proxy = activation_bits * weight_bits + 32-bit accumulation",
                "FP32-only arithmetic proxy = 32 per scalar operation",
                "Uniform8 reference retains the same FP32-only paths",
                "Counts reflect padded token execution and supplied graph workload",
                "Nonlinear scalar counts are approximate; lookup, packing, scale metadata, memory traffic and quantizer overhead are excluded",
                "Ratios are theoretical BitOps reductions, not latency, energy or FLOPs reductions",
            ],
        )
