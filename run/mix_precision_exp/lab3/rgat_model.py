"""Checkpoint-compatible RGAT with the same A8W8 protocol as Lab 3 RGCN.

All node/edge activation vectors use a single scale across their full 768
features in row mode, including attention tensors temporarily split into
eight heads. Matrix weights use one scale per mathematical output column.
Each relation/head attention vector is a [96, 1] dot-product weight and has
one W8 scale across its 96 entries. Softmax and its probabilities remain
FP32, as do BatchNorm, bias, accumulation, and final class-node logits.
This is QDQ accuracy simulation with FP32 kernels, not integer inference.
"""

from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.nn.inits import glorot
from torch_geometric.utils import softmax

from run.mix_precision_exp.lab3.model import (
    MODES, ClassifierMLP, QuantizedLinear, QuantizedRGCNEdgeConv,
    _activation, symmetric_qdq,
)


def edge_activation(x, mode):
    """QDQ [edges/nodes, heads, head_dim] with ONE scale per complete row.

    Flattening the two feature axes before row QDQ is deliberate: using
    ``symmetric_qdq(x, 'row')`` directly would create a scale per head.
    Empty relations are supported without an ambiguous reshape(0, -1).
    """
    if mode == "fp32":
        return x
    if x.ndim != 3:
        raise ValueError("Expected [rows, heads, head_dim] activation tensor")
    shape = x.shape
    flat = x.reshape(shape[0], shape[1] * shape[2])
    return _activation(flat, mode).reshape(shape)


class QuantizedRGATEdgeConv(QuantizedRGCNEdgeConv):
    """Preserve RGATEdgeConv's PyG propagation and relation loop exactly."""

    def __init__(self, channels, num_relations, mode, heads=8):
        # RGAT propagates [N, H, D] tensors and sums incoming messages. The
        # inherited RGCN initializer uses mean and node_dim=-2, so initialize
        # MessagePassing explicitly while reusing its weight-cache methods.
        MessagePassing.__init__(self, aggr="sum", node_dim=0)
        self.in_channels = self.out_channels = channels
        self.num_relations = num_relations
        self.mode = mode
        self.heads = heads
        self.d_model = channels // heads
        self.share_att = False
        self.add_self_loops = False
        self.weight = nn.Parameter(torch.empty(num_relations, channels, channels))
        self.root = nn.Parameter(torch.empty(channels, channels))
        self.bias = nn.Parameter(torch.empty(channels))
        self.reset_parameters()
        self.lin_edge = QuantizedLinear(channels, channels, mode)
        self.att = nn.Parameter(torch.empty(num_relations, heads, self.d_model))
        glorot(self.att)

    def _attention_weights(self):
        cache = self.__dict__.setdefault("_qdq_weights", {})
        signature = (id(self.att), self.att._version, self.att.device, self.att.dtype)
        entry = cache.get("att")
        if entry is None or entry[0] != signature:
            with torch.no_grad():
                # Every [head_dim, 1] attention dot product has one output
                # column. Independent relation/head scales reduce head_dim.
                value = symmetric_qdq(self.att.detach(), "row")
            cache["att"] = (signature, value)
        return cache["att"][1]

    def prepare_weights(self):
        super().prepare_weights()
        if self.mode != "fp32":
            self._attention_weights()
        self.lin_edge.prepare_weights()

    def forward(self, x, xe, edge_index, edge_type):
        out = torch.zeros((x.size(0), self.out_channels), device=x.device)
        # The edge projection is shared by all relations, as in the original
        # model. Its output is quantized across the full edge feature row.
        x_heads = x.view(-1, self.heads, self.d_model)
        edge_heads = _activation(self.lin_edge(xe), self.mode).view(-1, self.heads, self.d_model)
        weight = self.weight if self.mode == "fp32" else self._relation_weights()
        for relation in range(self.num_relations):
            mask = edge_type == relation
            h = self.propagate(edge_index[:, mask], x=x_heads,
                               xe=edge_heads[mask], rel_index=relation)
            # The sum accumulates in FP32. Quantize each full node vector
            # before its relation-specific matrix multiplication.
            h = edge_activation(h, self.mode).view(-1, self.in_channels)
            out += h @ weight[relation]
        root = self.root if self.mode == "fp32" else self._cached_weight("root", self.root, 1)
        out += _activation(x, self.mode) @ root
        out += self.bias
        return out

    def message(self, x_j, xe, rel_index, index, ptr, size_i):
        attention_input = edge_activation(F.leaky_relu(x_j + xe), self.mode)
        attention = self.att if self.mode == "fp32" else self._attention_weights()
        attention = attention[rel_index:rel_index + 1]
        alpha = (attention_input * attention).sum(dim=-1)
        # Standard destination-wise, per-head softmax is a special FP32 op.
        # Do not quantize probabilities or alter their normalization.
        alpha = softmax(alpha, index, ptr, size_i)
        # Original RGAT uses the raw sum here, rather than the leaky-ReLU
        # tensor used to score attention. Preserve that value path exactly.
        return edge_activation((x_j + xe) * alpha.unsqueeze(-1), self.mode)


class RGAT(nn.Module):
    def __init__(self, num_layers, channels, dropout, mode, heads=8):
        super().__init__()
        self.num_layers = num_layers
        self.drop_ratio = dropout
        self.mode = mode
        self.batch_norm = nn.ModuleList([nn.BatchNorm1d(channels) for _ in range(num_layers)])
        self.conv = nn.ModuleList([
            QuantizedRGATEdgeConv(channels, 5, mode, heads) for _ in range(num_layers)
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


class PromptRGAT(nn.Module):
    def __init__(self, num_layers, channels, dropout, mode, heads=8):
        super().__init__()
        self.mode = mode
        self.model = RGAT(num_layers, channels, dropout, mode, heads)
        self.llm_proj = QuantizedLinear(768, channels, mode)
        self.mlp = ClassifierMLP(channels, mode)

    def forward(self, graph):
        # All native, NOI, candidate class, and edge vectors are inside the
        # GNN quantization scope. The caller's FP32 batch is not modified.
        x = _activation(self.llm_proj(graph.x), self.mode)
        edge_attr = _activation(self.llm_proj(graph.edge_attr), self.mode)
        embedding = self.model(x, edge_attr, graph.edge_index, graph.edge_type)
        return self.mlp(embedding[graph.true_nodes_mask])

    def prepare_weights(self):
        for module in self.modules():
            if isinstance(module, (QuantizedLinear, QuantizedRGATEdgeConv)):
                module.prepare_weights()


def build_model(params, state, mode="fp32", device="cpu"):
    """Strictly load the six-task RGAT checkpoint into frozen QDQ inference.

    ``params`` accepts a dict or namespace; ``state`` accepts a raw state_dict
    or a checkpoint with a ``model`` key. Unsupported architectures fail
    explicitly rather than changing their computation or readout.
    """
    if mode not in MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {MODES}")
    values = params if isinstance(params, Mapping) else vars(params)
    if values.get("llm_name", "ST") != "ST":
        raise ValueError("Lab 3 RGAT requires FP32 ST features (768 dimensions)")
    if values.get("JK", "last") != "last" or values.get("rwpe") is not None:
        raise ValueError("Lab 3 RGAT supports JK='last' and rwpe=None only")
    if values.get("num_layers", 6) != 6 or values.get("emb_dim", 768) != 768:
        raise ValueError("Lab 3 RGAT supports six layers and 768 features only")
    if values.get("heads", 8) != 8 or values.get("share_att", False) or values.get("add_self_loops", False):
        raise ValueError("Lab 3 RGAT requires 8 heads, share_att=False, add_self_loops=False")
    if isinstance(state, Mapping) and "model" in state:
        state = state["model"]
    model = PromptRGAT(6, 768, values.get("dropout", 0.0), mode, heads=8)
    model.load_state_dict(state, strict=True)
    model.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
    model.prepare_weights()
    return model
