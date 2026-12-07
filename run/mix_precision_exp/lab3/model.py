"""Checkpoint-compatible RGCN inference with dynamic A8W8 QDQ simulation.

The Transformer features supplied by the caller stay FP32. Quantized modes
simulate signed symmetric INT8 values with FP32 tensors and FP32 arithmetic;
they do not use INT8 kernels or measure INT8 performance. Weights use an
independent absmax scale per output channel (and per relation). Activations
use one scale per operator tensor or per last-dimension vector. Bias,
BatchNorm, relation/root accumulation, and final classifier logits stay FP32.
"""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.inits import glorot, zeros


MODES = ("fp32", "a8w8_tensor", "a8w8_row")


def symmetric_qdq(x, granularity="tensor", weight_axis=None):
    """Round/clamp/dequantize to [-127, 127], without changing tensor dtype.

    ``tensor`` shares a scale across all entries; ``row`` shares a scale
    across each last-dimension vector. ``channel`` preserves ``weight_axis``
    as the output-channel axis and reduces all other axes. For RGCN weights
    call this separately for each relation, whose matrix is [input, output].
    Empty inputs pass through; all-zero groups stay zero. The computation
    normalizes by absmax before multiplying by 127, which is algebraically
    the usual absmax/127 scale while avoiding overflow/underflow at finite
    floating-point extremes.
    """
    if granularity not in ("tensor", "row", "channel"):
        raise ValueError(f"Unknown quantization granularity: {granularity!r}")
    if granularity == "channel":
        if weight_axis is None or x.ndim < 1:
            raise ValueError("Channel quantization requires weight_axis and a non-scalar tensor")
        if not -x.ndim <= weight_axis < x.ndim:
            raise ValueError(f"Invalid output-channel axis {weight_axis} for shape {tuple(x.shape)}")
        weight_axis %= x.ndim
    elif weight_axis is not None:
        raise ValueError("weight_axis is only valid for channel quantization")
    if not x.is_floating_point():
        raise TypeError("QDQ input must be floating point")
    if x.numel() == 0:
        return x
    if granularity == "tensor" or x.ndim == 0:
        peak = x.abs().amax()
    elif granularity == "row":
        peak = x.abs().amax(dim=-1, keepdim=True)
    else:
        axes = tuple(axis for axis in range(x.ndim) if axis != weight_axis)
        peak = x.abs().amax(dim=axes, keepdim=True) if axes else x.abs()
    safe_peak = torch.where(peak > 0, peak, torch.ones_like(peak))
    integer = torch.round((x / safe_peak) * 127.0).clamp(-127, 127)
    return (integer / 127.0) * peak


def _activation(x, mode):
    if mode == "fp32":
        return x
    return symmetric_qdq(x, "tensor" if mode == "a8w8_tensor" else "row")


class _WeightCache:
    """Cache QDQ weights outside state_dict, invalidating after parameter edits."""

    def _cached_weight(self, name, parameter, output_axis):
        cache = self.__dict__.setdefault("_qdq_weights", {})
        signature = (id(parameter), parameter._version, parameter.device, parameter.dtype)
        entry = cache.get(name)
        if entry is None or entry[0] != signature:
            with torch.no_grad():
                value = symmetric_qdq(parameter.detach(), "channel", output_axis)
            cache[name] = (signature, value)
        return cache[name][1]


class QuantizedLinear(_WeightCache, nn.Linear):
    def __init__(self, in_features, out_features, mode):
        super().__init__(in_features, out_features)
        self.mode = mode

    def forward(self, x):
        if self.mode == "fp32":
            return F.linear(x, self.weight, self.bias)
        weight = self._cached_weight("weight", self.weight, 0)
        return F.linear(_activation(x, self.mode), weight, self.bias)

    def prepare_weights(self):
        if self.mode != "fp32":
            self._cached_weight("weight", self.weight, 0)


class QuantizedRGCNEdgeConv(_WeightCache, MessagePassing):
    """Same relation-wise mean propagation/order as gp's RGCNEdgeConv."""

    def __init__(self, channels, num_relations, mode):
        super().__init__(aggr="mean")
        self.in_channels = self.out_channels = channels
        self.num_relations = num_relations
        self.mode = mode
        self.weight = nn.Parameter(torch.empty(num_relations, channels, channels))
        self.root = nn.Parameter(torch.empty(channels, channels))
        self.bias = nn.Parameter(torch.empty(channels))
        self.reset_parameters()

    def reset_parameters(self):
        super().reset_parameters()
        if hasattr(self, "weight"):
            glorot(self.weight)
            glorot(self.root)
            zeros(self.bias)

    def _relation_weights(self):
        # Cache the stacked tensor as a whole so repeated indexing views do
        # not defeat cache identity/version checks.
        cache = self.__dict__.setdefault("_qdq_weights", {})
        signature = (id(self.weight), self.weight._version, self.weight.device, self.weight.dtype)
        entry = cache.get("weight")
        if entry is None or entry[0] != signature:
            with torch.no_grad():
                value = torch.stack([
                    symmetric_qdq(weight, "channel", 1)
                    for weight in self.weight.detach()
                ])
            cache["weight"] = (signature, value)
        return cache["weight"][1]

    def prepare_weights(self):
        if self.mode != "fp32":
            self._relation_weights()
            self._cached_weight("root", self.root, 1)

    def forward(self, x, xe, edge_index, edge_type):
        out = torch.zeros(x.size(0), self.out_channels, device=x.device)
        weight = self.weight if self.mode == "fp32" else self._relation_weights()
        for relation in range(self.num_relations):
            mask = edge_type == relation
            h = self.propagate(edge_index[:, mask], x=x, xe=xe[mask])
            # Mean aggregation produces a distinct activation tensor. Its
            # scale is dynamic and independent of the message scale.
            h = _activation(h, self.mode)
            out += h @ weight[relation]
        root = self.root if self.mode == "fp32" else self._cached_weight("root", self.root, 1)
        out += _activation(x, self.mode) @ root
        out += self.bias
        return out

    def message(self, x_j, xe):
        return _activation((x_j + xe).relu(), self.mode)


class RGCN(nn.Module):
    def __init__(self, num_layers, channels, dropout, mode):
        super().__init__()
        self.num_layers = num_layers
        self.drop_ratio = dropout
        self.mode = mode
        self.batch_norm = nn.ModuleList([nn.BatchNorm1d(channels) for _ in range(num_layers)])
        self.conv = nn.ModuleList([
            QuantizedRGCNEdgeConv(channels, 5, mode) for _ in range(num_layers)
        ])

    def forward(self, x, edge_attr, edge_index, edge_type):
        for layer, conv in enumerate(self.conv):
            x = self.batch_norm[layer](conv(x, edge_attr, edge_index, edge_type))
            if layer != self.num_layers - 1:
                x = F.relu(x)
            if self.drop_ratio is not None:
                x = F.dropout(x, p=self.drop_ratio, training=self.training)
            x = _activation(x, self.mode)
        return x


class ClassifierMLP(nn.Module):
    def __init__(self, channels, mode):
        super().__init__()
        self.mode = mode
        widths = (channels, 2 * channels, channels, 1)
        self.lins = nn.ModuleList([
            QuantizedLinear(before, after, mode) for before, after in zip(widths[:-1], widths[1:])
        ])
        self.norms = nn.ModuleList([nn.BatchNorm1d(2 * channels), nn.BatchNorm1d(channels)])

    def forward(self, x):
        for lin, norm in zip(self.lins, self.norms):
            x = _activation(F.relu(norm(lin(x))), self.mode)
        # Classification logits and bias additions are FP32. The final
        # linear's input and weights still undergo A8/W8 QDQ.
        return self.lins[-1](x)


class PromptRGCN(nn.Module):
    def __init__(self, num_layers, channels, dropout, mode):
        super().__init__()
        self.mode = mode
        self.model = RGCN(num_layers, channels, dropout, mode)
        self.llm_proj = QuantizedLinear(768, channels, mode)
        self.mlp = ClassifierMLP(channels, mode)

    def forward(self, graph):
        # Use locals so the same FP32 batch can be evaluated by all modes.
        # Every node role and every edge feature passes through this GNN
        # quantization boundary, including NOI and candidate class nodes.
        x = _activation(self.llm_proj(graph.x), self.mode)
        edge_attr = _activation(self.llm_proj(graph.edge_attr), self.mode)
        embeddings = self.model(x, edge_attr, graph.edge_index, graph.edge_type)
        return self.mlp(embeddings[graph.true_nodes_mask])

    def prepare_weights(self):
        for module in self.modules():
            if isinstance(module, (QuantizedLinear, QuantizedRGCNEdgeConv)):
                module.prepare_weights()


def build_model(params, state, mode="fp32", device="cpu"):
    """Strictly load a six-task FP32 state_dict into a frozen inference model.

    ``params`` may be a saved parameter dict or namespace. ``state`` may be
    the raw state_dict or the full checkpoint containing ``model``. Only the
    architecture used by these six checkpoints is supported: ST input,
    6-layer RGCN, JK=last, and no random-walk positional embeddings.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    values = params if isinstance(params, Mapping) else vars(params)
    if values.get("llm_name") != "ST":
        raise ValueError("Lab 3 requires FP32 ST features (768 dimensions)")
    if values.get("JK") != "last" or values.get("rwpe") is not None:
        raise ValueError("Lab 3 supports JK='last' and rwpe=None only")
    if values.get("num_layers") != 6 or values.get("emb_dim") != 768:
        raise ValueError("Lab 3 supports the six-layer 768-dimensional RGCN checkpoints only")
    if isinstance(state, Mapping) and "model" in state:
        state = state["model"]
    model = PromptRGCN(6, 768, values.get("dropout", 0.0), mode)
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    model.prepare_weights()
    return model
