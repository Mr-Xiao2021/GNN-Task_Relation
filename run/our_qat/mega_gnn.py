"""MEGA degree-group parameter sharing for the existing edge-aware RGCN.

Equal original-graph in-degrees share one activation scale and one bit parameter
per layer. Relation and root combinations in that layer use the same pair.
Weights use fixed four-bit quantization with a learned scale per output channel.
The RGCN's edge/ReLU/mean aggregation remains FP32: this is an adaptation of
MEGA's parameter sharing, not its GCN integer-aggregation execution order.
"""

from __future__ import annotations

import torch
from torch import nn

from .gnn import JointGNN
from .mega import ChannelWeightQuantizer, DegreeSharedQuantizer


class MegaDegreeGNN(JointGNN):
    """Degree sharing is keyed by stable original node IDs, never sampled degree.

    ``node_gates`` contains one degree-group index per batch row, with ``-1``
    for auxiliary nodes. ``None`` selects the original FP32 computation. An
    explicit calibration pass still receives group indices, but computes every
    operation in FP32 while collecting ranges. Normal forwards never observe
    ranges or update quantization state implicitly.
    """

    quantization_mode = "mega_degree"

    def __init__(self, base, degrees, init_bits=8.0, min_bits=2, max_bits=8):
        super().__init__(base)
        degrees = torch.as_tensor(degrees)
        if degrees.ndim != 1 or not degrees.numel() or bool((degrees < 0).any()):
            raise ValueError("degrees must be a nonempty vector of nonnegative original in-degrees")
        if not torch.equal(degrees, degrees.long().to(degrees.dtype)):
            raise ValueError("degrees must contain integers")
        values, indices, counts = torch.unique(
            degrees.long(), sorted=True, return_inverse=True, return_counts=True,
        )
        self.register_buffer("degree_values", values)
        self.register_buffer("node_to_group", indices)
        self.register_buffer("degree_counts", counts)
        sites = list(self.weight_quantizers)
        self.layer_names = ["projection"] + [f"layer{i}" for i in range(self.num_layers)]
        self._site_layers = {site: "projection" if site == "projection" else site.split("_")[0]
                             for site in sites}
        self.policy_sites = []
        self.weight_logits = nn.ParameterDict()
        self.activation_quantizers = nn.ModuleDict({
            name: DegreeSharedQuantizer(values, init_bits, min_bits, max_bits)
            for name in self.layer_names
        })
        self.weight_quantizers = nn.ModuleDict({
            site: ChannelWeightQuantizer(self._master_weight(site).shape[0], bits=4)
            for site in sites
        })
        self.fixed_weight_bits = 4
        self.calibrating = False
        self.register_buffer("calibration_ranges", torch.zeros(len(self.layer_names), len(values)))
        self.register_buffer("calibration_observations", torch.zeros(
            len(self.layer_names), len(values), dtype=torch.long))
        self.register_buffer("calibration_complete", torch.tensor(False))
        for site, quantizer in self.weight_quantizers.items():
            quantizer.calibrate(self._master_weight(site))

    def _master_weight(self, site):
        """Return the shared master matrix in [output, input] layout."""
        if site == "projection":
            return self.base.llm_proj.weight
        layer, operand = site.split("_")
        conv = self.base.model.conv[int(layer[5:])]
        return (conv.root if operand == "root" else conv.weight[int(operand[8:])]).T

    @property
    def force_activation_bits(self):
        return self.activation_quantizers["projection"].force_bits

    def set_force_activation_bits(self, bits=None):
        if bits is not None and (not isinstance(bits, int) or not 2 <= bits <= 8):
            raise ValueError("Forced activation precision must be an integer in 2..8")
        for quantizer in self.activation_quantizers.values():
            quantizer.force_bits = bits

    def set_fixed_weight_bits(self, bits=None):
        """None restores MEGA's four-bit weights; overrides are controlled baselines."""
        if bits is not None and (not isinstance(bits, int) or not 2 <= bits <= 8):
            raise ValueError("Fixed weight precision must be an integer in 2..8")
        self.fixed_weight_bits = 4 if bits is None else bits

    @torch.no_grad()
    def begin_calibration(self):
        self.calibration_ranges.zero_()
        self.calibration_observations.zero_()
        self.calibration_complete.fill_(False)
        self.calibrating = True

    @torch.no_grad()
    def end_calibration(self):
        if not self.calibrating:
            raise RuntimeError("begin_calibration must precede end_calibration")
        if bool((self.calibration_observations.sum(dim=1) == 0).any()):
            raise RuntimeError("Calibration needs at least one ordinary input in every GNN layer")
        for index, name in enumerate(self.layer_names):
            observed = self.calibration_observations[index] > 0
            ranges = self.calibration_ranges[index]
            # Some rare degrees may not occur in the sampled training/validation
            # workload. Record the fallback explicitly instead of fitting test data.
            fallback = ranges.max().clamp_min(1e-8)
            complete_ranges = torch.where(observed, ranges, fallback)
            self.activation_quantizers[name].calibrate_ranges(complete_ranges, observed=observed)
        self.calibration_complete.fill_(True)
        self.calibrating = False
        return self.export_policy()

    @torch.no_grad()
    def project_parameters(self):
        for quantizer in self.activation_quantizers.values():
            quantizer.project_parameters()
        for quantizer in self.weight_quantizers.values():
            quantizer.project_parameters()

    def _validate_policy(self, node_gates, nrows):
        self._last_nodewise_policy = False
        if node_gates is None:
            if self.calibrating:
                raise ValueError("Calibration requires original degree-group indices")
            return
        if not torch.is_tensor(node_gates) or node_gates.shape != (nrows,):
            raise ValueError("MEGA policy must contain one degree-group index per node")
        if node_gates.dtype != torch.long:
            raise ValueError("MEGA degree-group indices must be torch.long")
        if bool(((node_gates < -1) | (node_gates >= len(self.degree_values))).any()):
            raise ValueError("MEGA degree-group index is out of range")

    def forward(self, batch, node_gates=None, ledger=None):
        self._validate_policy(node_gates, batch.x.shape[0])
        if node_gates is not None:
            ordinary = batch.feat_node_mask.bool()
            if bool((node_gates[ordinary] < 0).any()) or bool((node_gates[~ordinary] != -1).any()):
                raise ValueError("Only ordinary nodes may have degree-group indices; auxiliaries require -1")
            if bool(ordinary.any()) and not self.calibrating and not bool(self.calibration_complete):
                raise RuntimeError("MEGA activation scales require explicit begin/end_calibration before QAT")
        return super().forward(batch, node_gates, ledger)

    def _site_gates(self, node_gates, site, legacy_stage):
        return node_gates, None

    @torch.no_grad()
    def _observe(self, x, groups, eligible, site):
        rows = eligible.nonzero(as_tuple=True)[0]
        if not rows.numel():
            return
        index = self.layer_names.index(self._site_layers[site])
        selected_groups = groups.index_select(0, rows)
        maxima = x.index_select(0, rows).abs().amax(dim=1)
        self.calibration_ranges[index].scatter_reduce_(
            0, selected_groups, maxima, reduce="amax", include_self=True)
        self.calibration_observations[index].scatter_add_(
            0, selected_groups, torch.ones_like(selected_groups))

    def _matmul(self, x, weight, gates, eligible, site, ledger, weight_gates=None):
        if self.calibrating:
            self._observe(x, gates, eligible, site)
        quantized = eligible if gates is not None and not self.calibrating else torch.zeros_like(eligible)
        regular_indices = quantized.nonzero(as_tuple=True)[0]
        full_indices = (~quantized).nonzero(as_tuple=True)[0]
        nrows, input_dim = x.shape
        output_dim = weight.shape[1]
        result = x.new_zeros((nrows, output_dim))
        if regular_indices.numel():
            groups = gates.index_select(0, regular_indices)
            activation = self.activation_quantizers[self._site_layers[site]]
            qx = activation(x.index_select(0, regular_indices), groups)
            qw = self.weight_quantizers[site](weight.T, bits_override=self.fixed_weight_bits)
            result = result.index_copy(0, regular_indices, qx @ qw.T)
            if ledger is not None:
                ledger.add_matmul(f"gnn.{site}.ordinary", input_dim * output_dim,
                                  activation.bits(groups), self.fixed_weight_bits, quantized=True)
        if full_indices.numel():
            result = result.index_copy(0, full_indices, x.index_select(0, full_indices) @ weight)
            if ledger is not None:
                n_ordinary = int(eligible[full_indices].sum())
                n_protected = full_indices.numel() - n_ordinary
                if n_ordinary:
                    ledger.add_matmul(f"gnn.{site}.ordinary", n_ordinary * input_dim * output_dim,
                                      32, 32, quantized=True)
                if n_protected:
                    ledger.add_matmul(f"gnn.{site}.protected", n_protected * input_dim * output_dim,
                                      32, 32, quantized=False)
        return result

    @torch.no_grad()
    def export_node_bits(self):
        return torch.stack([quantizer.bits(self.node_to_group)
                            for quantizer in self.activation_quantizers.values()], dim=1).long().cpu()

    def node_policy_bits(self):
        """Return actual per-original-node bits in ``layer_names`` order."""
        return self.export_node_bits()

    @torch.no_grad()
    def export_policy(self):
        groups = {}
        for index, (name, quantizer) in enumerate(self.activation_quantizers.items()):
            values = quantizer.export()
            for group, record in enumerate(values):
                record.update(nodes=int(self.degree_counts[group]),
                              calibration_observations=int(self.calibration_observations[index, group]),
                              calibration_fallback=not bool(self.calibration_observations[index, group]))
            groups[name] = values
        return {
            "mechanism": "MEGA degree-shared activation scale and bitwidth; default 4-bit channel-scaled weights",
            "degree_source": "original graph in-degree; no prompt edges/subgraph degrees",
            "degree_groups": groups,
            "activation_sites": self.layer_names,
            "sharing": "one pair per layer and exact in-degree, shared across all relation/root combinations",
            "activation_force_bits": self.force_activation_bits,
            "weight_bits": {site: self.fixed_weight_bits for site in self.weight_quantizers},
            "weight_scales": {site: quantizer.effective_scales(self.fixed_weight_bits).cpu().tolist()
                              for site, quantizer in self.weight_quantizers.items()},
            "stored_weight_scales": {site: quantizer.scale.detach().cpu().tolist()
                                     for site, quantizer in self.weight_quantizers.items()},
            "nodewise_policy_sites": [],
            "calibrated": bool(self.calibration_complete),
            "calibration_fallback": "unobserved degree groups use the maximum observed range in their layer",
            "aggregation": "FP32 mean(ReLU(source + edge)); no MEGA integer aggregation claim",
            "auxiliary_nodes": "FP32 activation and weight operations",
            "auxiliary_incident_relations": "FP32 destination combination",
            "edge_projection_and_class_head": "FP32",
            "weight_storage": "FP32 master weights retained for training and auxiliary operations",
        }
