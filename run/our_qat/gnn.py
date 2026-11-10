"""Mixed precision QAT for the repository's edge-aware RGCN.

The original layer computes ``mean(relu(x_j + edge)) @ W_r`` for each
relation, then adds a root projection. This adapter retains that order.
Aggregation, edge projections, normalization and the class head stay FP32.
Only original graph nodes participate in activation and weight precision selection.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .core import MixedQuantizer, gate_bits, hard_gates, mixed_linear


class JointGNN(nn.Module):
    """Wrap an existing ``BinGraphModel`` without changing its parameters.

    ``node_gates`` is a dictionary keyed by ``policy_sites``. Every projection,
    relation matrix and root matrix has independent ``.a`` and ``.w`` gates of
    shape ``[nodes, candidates]``. Nodes select quantized views of one shared
    master weight; no independent copy of the trained matrix is stored per node.
    The legacy tensor ``[nodes, layers + 1, candidates]`` remains accepted for
    older baselines, with shared per-matrix weight gates. Gates are ignored for
    auxiliary nodes, including both activation and weight paths.
    A relation's destination also uses FP32 when an auxiliary source sends
    it a message. Passing ``None`` reproduces the original FP32 model.

    This is combination QAT with FP32 aggregation; it does not claim an
    integer aggregation implementation or packed low-bit weight storage.
    """

    def __init__(self, base, candidates=(2, 4, 8)):
        super().__init__()
        if getattr(base, "rwpe", None) is not None:
            raise ValueError("JointGNN currently requires rwpe=None")
        if base.model.JK not in ("last", "sum", "mean"):
            raise ValueError("JointGNN supports JK=last/sum/mean, not attention pooling")
        if any(type(conv).__name__ != "RGCNEdgeConv" for conv in base.model.conv):
            raise TypeError("JointGNN supports RGCNEdgeConv only")
        if any(conv.aggr != "mean" for conv in base.model.conv):
            raise ValueError("JointGNN requires the original mean aggregation")
        self.base = base
        self.candidates = tuple(int(bit) for bit in candidates)
        self.num_layers = len(base.model.conv)
        self.temperature = 1.0
        self.fixed_weight_bits = None
        self._last_nodewise_policy = False
        sites = ["projection"]
        for layer, conv in enumerate(base.model.conv):
            sites += [f"layer{layer}_relation{relation}" for relation in range(conv.num_relations)]
            sites += [f"layer{layer}_root"]
        self.policy_sites = [f"{site}.{operand}" for site in sites for operand in ("a", "w")]
        self.weight_logits = nn.ParameterDict()
        self.activation_quantizers = nn.ModuleDict()
        self.weight_quantizers = nn.ModuleDict()
        for site in sites:
            logits = torch.zeros(len(self.candidates))
            logits[self.candidates.index(max(self.candidates))] = 2.0
            self.weight_logits[site] = nn.Parameter(logits)
            self.activation_quantizers[site] = MixedQuantizer(self.candidates)
            self.weight_quantizers[site] = MixedQuantizer(self.candidates, weight=True)

    def set_fixed_weight_bits(self, bits=None):
        """Use a fixed weight policy for controlled baselines; None learns it."""
        if bits is not None and bits not in self.candidates:
            raise ValueError(f"Weight bitwidth {bits} is absent from {self.candidates}")
        self.fixed_weight_bits = bits

    def _weight_gates(self, site):
        logits = self.weight_logits[site]
        if self.fixed_weight_bits is not None:
            result = torch.zeros_like(logits)
            result[self.candidates.index(self.fixed_weight_bits)] = 1.0
            return result
        return hard_gates(logits, training=self.training, temperature=self.temperature)

    def export_policy(self):
        return {
            "weight_bits": {
                site: int(self.fixed_weight_bits if self.fixed_weight_bits is not None
                          else self.candidates[int(logits.detach().argmax())])
                for site, logits in self.weight_logits.items()
            } if not self._last_nodewise_policy or self.fixed_weight_bits is not None else None,
            "weight_selection": "node-wise quantized views of shared FP32 master matrices"
                                if self._last_nodewise_policy else "legacy shared per-matrix precision",
            "nodewise_policy_sites": self.policy_sites,
            "aggregation": "FP32 mean(ReLU(source + edge)); no integer aggregation claim",
            "auxiliary_nodes": "FP32 activation and weight operations",
            "auxiliary_incident_relations": "FP32 destination combination",
            "edge_projection_and_class_head": "FP32",
            "weight_storage": "FP32 master weights retained for auxiliary operations",
        }

    def _site_gates(self, node_gates, site, legacy_stage):
        if node_gates is None:
            return None, None
        if isinstance(node_gates, dict):
            activation = node_gates[f"{site}.a"]
            weight = node_gates[f"{site}.w"]
            if self.fixed_weight_bits is not None:
                weight = self._weight_gates(site)
            return activation, weight
        return node_gates[:, legacy_stage], self._weight_gates(site)

    def _matmul(self, x, weight, gates, eligible, site, ledger, weight_gates=None):
        """Execute only the selected row subsets; weight is [in, out]."""
        nrows, input_dim = x.shape
        output_dim = weight.shape[1]
        quantized = eligible if gates is not None else torch.zeros_like(eligible)
        regular_indices = quantized.nonzero(as_tuple=True)[0]
        full_indices = (~quantized).nonzero(as_tuple=True)[0]
        result = x.new_zeros((nrows, output_dim))
        if regular_indices.numel():
            selected = gates.index_select(0, regular_indices)
            qw_gates = self._weight_gates(site) if weight_gates is None else weight_gates
            if qw_gates.ndim == 2:
                qw_gates = qw_gates.index_select(0, regular_indices)
            values = mixed_linear(
                x.index_select(0, regular_indices), weight.T, None,
                selected, qw_gates, self.activation_quantizers[site],
                self.weight_quantizers[site],
            )
            result = result.index_copy(0, regular_indices, values)
            if ledger is not None:
                ledger.add_matmul(
                    f"gnn.{site}.ordinary", input_dim * output_dim,
                    gate_bits(selected, self.candidates),
                    gate_bits(qw_gates, self.candidates), quantized=True,
                )
        if full_indices.numel():
            result = result.index_copy(0, full_indices, x.index_select(0, full_indices) @ weight)
            if ledger is not None:
                # Preserve the same uniform-8 reference scope in FP32 runs:
                # eligible ordinary rows are hypothetically quantizable.
                n_ordinary = int(eligible[full_indices].sum())
                n_protected = full_indices.numel() - n_ordinary
                if n_ordinary:
                    ledger.add_matmul(
                        f"gnn.{site}.ordinary", n_ordinary * input_dim * output_dim,
                        32, 32, quantized=True,
                    )
                if n_protected:
                    ledger.add_matmul(
                        f"gnn.{site}.protected", n_protected * input_dim * output_dim,
                        32, 32, quantized=False,
                    )
        return result

    def _head(self, x, ledger):
        # The auxiliary class-node head is always the original FP32 module.
        if ledger is not None:
            rows = x.shape[0]
            for index, linear in enumerate(self.base.mlp.lins):
                name = f"gnn.class_head.linear{index}"
                ledger.add_matmul(
                    name, rows * linear.in_features * linear.out_features,
                    quantized=False,
                )
                if linear.bias is not None:
                    ledger.add_fp32(f"{name}.bias", rows * linear.out_features)
            for index, norm in enumerate(self.base.mlp.norms):
                size = rows * self.base.mlp.lins[index].out_features
                if isinstance(norm, nn.BatchNorm1d):
                    ledger.add_fp32(f"gnn.class_head.norm{index}", 4 * size)
                if self.base.mlp.act is not None:
                    ledger.add_fp32(f"gnn.class_head.activation{index}", size)
        return self.base.mlp(x)

    def _validate_policy(self, node_gates, nrows):
        """Validate the policy representation independently of graph execution."""
        self._last_nodewise_policy = isinstance(node_gates, dict)
        if self._last_nodewise_policy:
            if set(node_gates) != set(self.policy_sites):
                raise ValueError("node_gates dictionary must contain exactly JointGNN.policy_sites")
            expected_shape = (nrows, len(self.candidates))
            if any(gates.shape != expected_shape for gates in node_gates.values()):
                raise ValueError("each node-wise A/W gate must have shape [nodes, candidates]")
        elif node_gates is not None and node_gates.shape != (
                nrows, self.num_layers + 1, len(self.candidates)):
            raise ValueError("legacy node_gates must have shape [nodes, GNN layers + 1, candidates]")

    def forward(self, batch, node_gates=None, ledger=None):
        x, edges = batch.x, batch.edge_attr
        if x.dtype != torch.float32 or edges.dtype != torch.float32:
            raise TypeError("JointGNN expects FP32 fake-quantized tensors; disable AMP")
        ordinary = batch.feat_node_mask.to(device=x.device, dtype=torch.bool)
        if ordinary.shape != (x.shape[0],):
            raise ValueError("feat_node_mask must contain one flag per node")
        self._validate_policy(node_gates, x.shape[0])
        projection = self.base.llm_proj
        gates, weight_gates = self._site_gates(node_gates, "projection", 0)
        x = self._matmul(x, projection.weight.T, gates, ordinary, "projection", ledger, weight_gates)
        if projection.bias is not None:
            x = x + projection.bias
            if ledger is not None:
                ledger.add_fp32("gnn.projection.bias", x.numel())
        edge_features = projection(edges)
        if ledger is not None:
            ledger.add_matmul(
                "gnn.edge_projection", edges.shape[0] * projection.in_features * projection.out_features,
                quantized=False,
            )
            if projection.bias is not None:
                ledger.add_fp32("gnn.edge_projection.bias", edge_features.numel())

        representations = []
        for layer, conv in enumerate(self.base.model.conv):
            output = x.new_zeros((x.shape[0], conv.out_channels))
            for relation in range(conv.num_relations):
                mask = batch.edge_type == relation
                edge_index = batch.edge_index[:, mask]
                # Preserve PyG's original reduction and source/target order.
                aggregated = conv.propagate(edge_index, x=x, xe=edge_features[mask])
                eligible = ordinary.clone()
                if edge_index.shape[1]:
                    auxiliary_source = ~ordinary[edge_index[0]]
                    eligible[edge_index[1, auxiliary_source]] = False
                site = f"layer{layer}_relation{relation}"
                gates, weight_gates = self._site_gates(node_gates, site, layer + 1)
                output = output + self._matmul(
                    aggregated, conv.weight[relation], gates, eligible, site, ledger, weight_gates
                )
                if ledger is not None:
                    n, e, d = x.shape[0], edge_index.shape[1], x.shape[1]
                    # Message add/ReLU, scatter additions, mean division,
                    # then the relation's output accumulation, all FP32.
                    ledger.add_fp32(f"gnn.{site}.message_and_mean", (3 * e + n) * d)
                    ledger.add_fp32(f"gnn.{site}.output_add", output.numel())
            site = f"layer{layer}_root"
            gates, weight_gates = self._site_gates(node_gates, site, layer + 1)
            output = output + self._matmul(x, conv.root, gates, ordinary, site, ledger, weight_gates)
            output = output + conv.bias
            if ledger is not None:
                ledger.add_fp32(f"gnn.layer{layer}.root_and_bias_add", 2 * output.numel())
            if self.base.model.batch_norm is not None:
                output = self.base.model.batch_norm[layer](output)
                if ledger is not None:
                    ledger.add_fp32(f"gnn.layer{layer}.batch_norm", 4 * output.numel())
            if layer != self.num_layers - 1:
                output = F.relu(output)
                if ledger is not None:
                    ledger.add_fp32(f"gnn.layer{layer}.relu", output.numel())
            if self.base.model.drop_ratio is not None:
                output = F.dropout(output, self.base.model.drop_ratio, training=self.training)
            x = output
            representations.append(x)

        if self.base.model.JK == "last":
            representation = representations[-1]
        else:
            representation = sum(representations)
            if ledger is not None:
                ledger.add_fp32("gnn.jumping_knowledge.sum", (self.num_layers - 1) * x.numel())
            if self.base.model.JK == "mean":
                representation = representation / self.num_layers
                if ledger is not None:
                    ledger.add_fp32("gnn.jumping_knowledge.mean", x.numel())
        return self._head(representation[batch.true_nodes_mask], ledger)
