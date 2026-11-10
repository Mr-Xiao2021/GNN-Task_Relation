"""MEGA's degree-shared feature quantization and fixed-bit channel weights.

The sharing rule and signed uniform quantizer follow MEGA section IV. The
surrogate derivatives follow the bundled A²Q task-gradient kernels: tensor
values have an identity STE, scales receive rounding/saturation gradients, and
bits receive saturation gradients. This module only simulates quantization;
it does not provide integer aggregation or the MEGA accelerator.

Calibration is explicit. Forward never changes a scale, even on its first
call, so gradient recomputation observes exactly the same quantizer state.
"""

from __future__ import annotations

import math

import torch
from torch import nn


SCALE_EPS = 1e-8


class _UniformQuantize(torch.autograd.Function):
    """A²Q's signed half-away-from-zero quantizer without in-place gradients."""

    @staticmethod
    def forward(ctx, values, scales, bits):
        qmax = torch.pow(2.0, bits - 1) - 1
        divided = values / scales
        clipped = torch.maximum(torch.minimum(divided, qmax), -qmax)
        integer = clipped.sign() * torch.floor(clipped.abs() + 0.5)
        ctx.save_for_backward(values, divided, integer, scales, qmax)
        return integer * scales

    @staticmethod
    def backward(ctx, grad_output):
        values, divided, integer, scales, qmax = ctx.saved_tensors
        inside = values.abs() <= scales * qmax
        scale_derivative = torch.where(inside, integer - divided, values.sign() * qmax)
        bit_derivative = torch.where(
            inside, torch.zeros_like(values),
            values.sign() * (qmax + 1) * math.log(2.0) * scales,
        )
        # index_select outside this function accumulates node gradients into
        # their common degree group. A2Q also leaves saturated x/W gradients
        # unclipped; use a fresh expression rather than mutating grad_output.
        return (
            grad_output,
            (grad_output * scale_derivative).sum_to_size(scales.shape),
            (grad_output * bit_derivative).sum_to_size(qmax.shape),
        )


def _round_ste(value):
    return value + (value.round() - value).detach()


def _validate_override(bits):
    if bits is not None and (isinstance(bits, bool) or int(bits) != bits or not 2 <= bits <= 8):
        raise ValueError("Signed precision override must be an integer in 2..8")


class DegreeSharedQuantizer(nn.Module):
    """One scalar scale and continuous bit parameter per exact degree group.

    ``degree_values`` contains the distinct original-graph in-degrees. The
    caller supplies each row's index into this table, excluding auxiliary
    nodes. A module represents one layer and can be reused across that layer's
    relation/root matrices. A normal bit update changes the clipping range
    while keeping its independently learned scale. A forced precision instead
    rescales from the initial precision to preserve the reference range; it is
    intended for warmup and controlled fixed-precision evaluations.
    """

    def __init__(self, degree_values, init_bits=8.0, min_bits=2, max_bits=8):
        super().__init__()
        degrees = torch.as_tensor(degree_values, dtype=torch.long).detach().clone()
        if degrees.ndim != 1 or not degrees.numel() or bool((degrees < 0).any()):
            raise ValueError("degree_values must be a nonempty nonnegative vector")
        if not torch.equal(degrees, torch.unique(degrees, sorted=True)):
            raise ValueError("degree_values must be sorted and unique")
        if not (2 <= min_bits <= init_bits <= max_bits <= 8):
            raise ValueError("Feature bit bounds must satisfy 2 <= min <= init <= max <= 8")
        if int(min_bits) != min_bits or int(max_bits) != max_bits:
            raise ValueError("Bit bounds must be integers")
        self.min_bits, self.max_bits = int(min_bits), int(max_bits)
        self.register_buffer("degree_values", degrees)
        self.register_buffer("reference_bits", torch.tensor(float(round(init_bits))))
        self.register_buffer("initialized", torch.tensor(False))
        self.register_buffer("observed_groups", torch.zeros_like(degrees, dtype=torch.bool))
        self.scale = nn.Parameter(torch.ones(degrees.numel()))
        self.bit = nn.Parameter(torch.full((degrees.numel(),), float(init_bits)))
        self.force_bits = None

    def bits(self, group_indices=None):
        """Actual integer forward precision, with the continuous bit gradient."""
        _validate_override(self.force_bits)
        if self.force_bits is None:
            result = _round_ste(self.bit.clamp(self.min_bits, self.max_bits))
        else:
            result = torch.full_like(self.bit, float(self.force_bits))
        return result if group_indices is None else result.index_select(0, group_indices)

    def effective_scales(self, group_indices=None):
        result = self.scale.abs().clamp_min(SCALE_EPS)
        if self.force_bits is not None:
            _validate_override(self.force_bits)
            reference_qmax = torch.pow(2.0, self.reference_bits - 1) - 1
            result = result * reference_qmax / (2 ** (self.force_bits - 1) - 1)
        return result if group_indices is None else result.index_select(0, group_indices)

    def forward(self, x, group_indices):
        if x.ndim != 2 or group_indices.ndim != 1 or x.shape[0] != group_indices.numel():
            raise ValueError("Expected x [rows, features] and group_indices [rows]")
        if group_indices.dtype != torch.long:
            raise TypeError("group_indices must have dtype torch.long")
        if not x.numel():
            return x
        return _UniformQuantize.apply(
            x, self.effective_scales(group_indices).unsqueeze(1),
            self.bits(group_indices).unsqueeze(1),
        )

    @torch.no_grad()
    def calibrate_ranges(self, ranges, observed=None):
        """Set all scales once from an explicitly collected group absmax table.

        Unseen groups receive the largest observed range. Their coverage flag
        remains false, so a fallback cannot be mistaken for observed data.
        Calling this method again is an explicit recalibration, never an
        implicit running observer update.
        """
        ranges = torch.as_tensor(ranges, device=self.scale.device, dtype=self.scale.dtype)
        if ranges.shape != self.scale.shape:
            raise ValueError("ranges must contain one absmax per degree group")
        if not bool(torch.isfinite(ranges).all()) or bool((ranges < 0).any()):
            raise ValueError("Calibration ranges must be finite and nonnegative")
        observed = (torch.ones_like(self.observed_groups) if observed is None else
                    torch.as_tensor(observed, device=self.scale.device, dtype=torch.bool))
        if observed.shape != self.observed_groups.shape:
            raise ValueError("observed must contain one flag per degree group")
        if not bool(observed.any()):
            raise ValueError("Calibration requires at least one observed degree group")
        fallback = ranges[observed].amax()
        selected = torch.where(observed, ranges, fallback)
        reference_qmax = torch.pow(2.0, self.reference_bits - 1) - 1
        self.scale.copy_((selected / reference_qmax).clamp_min(SCALE_EPS))
        self.observed_groups.copy_(observed)
        self.initialized.fill_(True)

    @torch.no_grad()
    def calibrate(self, x, group_indices):
        if x.ndim != 2 or group_indices.shape != (x.shape[0],) or not x.numel():
            raise ValueError("Calibration requires nonempty x [rows, features] and row groups")
        if group_indices.dtype != torch.long:
            raise TypeError("group_indices must have dtype torch.long")
        ranges = x.new_zeros(self.scale.shape)
        ranges.scatter_reduce_(0, group_indices, x.abs().amax(dim=1),
                               reduce="amax", include_self=True)
        observed = torch.zeros_like(self.observed_groups)
        observed.index_fill_(0, group_indices, True)
        self.calibrate_ranges(ranges, observed)

    @torch.no_grad()
    def project_parameters(self):
        self.scale.abs_().clamp_(min=SCALE_EPS)
        self.bit.clamp_(self.min_bits, self.max_bits)

    @torch.no_grad()
    def export(self):
        return [
            {"degree": int(degree), "scale": float(scale),
             "stored_scale": float(stored_scale), "bit_parameter": float(bit),
             "bits": int(bits), "observed_during_calibration": bool(observed),
             "reference_bits": int(self.reference_bits), "forced_bits": self.force_bits}
            for degree, scale, stored_scale, bit, bits, observed in zip(
                self.degree_values, self.effective_scales(), self.scale,
                self.bit.clamp(self.min_bits, self.max_bits), self.bits(), self.observed_groups,
            )
        ]


class ChannelWeightQuantizer(nn.Module):
    """Fixed 4-bit MEGA weights with a learned scale per output channel.

    Master weights are passed as [out_features, in_features] and retain their
    identity STE gradient. ``bits_override`` is a controlled baseline only,
    preserving the stored 4-bit clipping range while changing its step size.
    """

    def __init__(self, channels, bits=4):
        super().__init__()
        if not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be a positive integer")
        _validate_override(bits)
        if bits is None:
            raise ValueError("Weight precision must be fixed")
        self.fixed_bits = int(bits)
        self.scale = nn.Parameter(torch.ones(channels))
        self.register_buffer("initialized", torch.tensor(False))
        self.force_bits = None

    def effective_bits(self, bits_override=None):
        result = self.force_bits if bits_override is None else bits_override
        _validate_override(result)
        return self.fixed_bits if result is None else int(result)

    def effective_scales(self, bits_override=None):
        bits = self.effective_bits(bits_override)
        return self.scale.abs().clamp_min(SCALE_EPS) * (
            (2 ** (self.fixed_bits - 1) - 1) / (2 ** (bits - 1) - 1)
        )

    def forward(self, weight, bits_override=None):
        if weight.ndim != 2 or weight.shape[0] != self.scale.numel():
            raise ValueError("Expected a weight matrix [output channels, input features]")
        bits = self.effective_bits(bits_override)
        return _UniformQuantize.apply(
            weight, self.effective_scales(bits_override).unsqueeze(1),
            weight.new_full((weight.shape[0], 1), float(bits)),
        )

    @torch.no_grad()
    def calibrate(self, weight):
        if weight.ndim != 2 or weight.shape[0] != self.scale.numel() or not weight.numel():
            raise ValueError("Expected a nonempty weight matrix [output channels, input features]")
        if not bool(torch.isfinite(weight).all()):
            raise ValueError("Calibration weights must be finite")
        qmax = 2 ** (self.fixed_bits - 1) - 1
        self.scale.copy_((weight.abs().amax(dim=1) / qmax).clamp_min(SCALE_EPS))
        self.initialized.fill_(True)

    @torch.no_grad()
    def project_parameters(self):
        self.scale.abs_().clamp_(min=SCALE_EPS)

    @torch.no_grad()
    def export(self):
        return {"bits": self.effective_bits(), "reference_bits": self.fixed_bits,
                "forced_bits": self.force_bits,
                "scales": self.effective_scales().cpu().tolist(),
                "stored_scales": self.scale.cpu().tolist(),
                "initialized": bool(self.initialized)}
