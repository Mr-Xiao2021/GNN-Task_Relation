"""Trainable DistilBERT with node- and operator-specific A/W precision.

This is an integer QAT research implementation, not ANT/flint or a hardware
kernel. The explicit forward preserves DistilBERT's eager computation order and
shares its original trainable parameters. Embeddings, nonlinearities, residuals,
normalization and accumulation remain FP32.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn

from .core import MixedQuantizer, gate_bits, hard_gates, mixed_linear


class QATTransformer(nn.Module):
    def __init__(self, model, candidates=(2, 4, 8)):
        super().__init__()
        if getattr(model.config, "model_type", None) != "distilbert":
            raise ValueError("QATTransformer currently supports DistilBertModel only")
        self.model = model
        self.candidates = tuple(candidates)
        self.temperature = 1.0
        self.weight_logits = nn.ParameterDict()
        self.activation_quantizers = nn.ModuleDict()
        self.weight_quantizers = nn.ModuleDict()
        self.attention_quantizers = nn.ModuleDict()
        self.policy_sites = []
        self.weight_policy_mode = "legacy_per_matrix"
        self.register_buffer("fixed_weight_bit", torch.tensor(-1, dtype=torch.long))
        for index, _ in enumerate(model.transformer.layer):
            for suffix in ("q", "k", "v", "out", "ff1", "ff2"):
                name = f"layer{index}_{suffix}"
                initial = torch.zeros(len(self.candidates))
                initial[self.candidates.index(max(self.candidates))] = 2.0
                self.weight_logits[name] = nn.Parameter(initial)
                self.activation_quantizers[name] = MixedQuantizer(self.candidates)
                self.weight_quantizers[name] = MixedQuantizer(self.candidates, weight=True)
                self.policy_sites.extend((f"{name}.a", f"{name}.w"))
            for suffix in ("q", "k", "v", "p"):
                self.attention_quantizers[f"layer{index}_{suffix}"] = MixedQuantizer(
                    self.candidates, signed=suffix != "p"
                )
                self.policy_sites.append(f"layer{index}_attn_{suffix}.a")

    def set_fixed_weight_bits(self, bits):
        if bits is not None and bits not in self.candidates:
            raise ValueError(f"weight bit width {bits} is not in {self.candidates}")
        self.fixed_weight_bit.fill_(-1 if bits is None else bits)

    def weight_gate(self, name):
        logits = self.weight_logits[name]
        fixed = int(self.fixed_weight_bit.item())
        if fixed >= 0:
            return F.one_hot(
                torch.tensor(self.candidates.index(fixed), device=logits.device),
                len(self.candidates),
            ).to(logits.dtype)
        return hard_gates(logits, self.training, self.temperature)

    def policy_parameters(self):
        return self.weight_logits.parameters()

    def export_policy(self):
        return {
            name: int(self.candidates[int(self.weight_gate(name).detach().argmax())])
            for name in self.weight_logits
        }

    @staticmethod
    def _activation_gate(gates, site):
        return gates[site] if isinstance(gates, dict) else gates

    def _linear(self, name, layer, x, policy, ledger, auxiliary):
        gates = self._activation_gate(policy, f"{name}.a")
        if isinstance(policy, dict):
            weight_gates = policy[f"{name}.w"]
            if int(self.fixed_weight_bit.item()) >= 0:
                weight_gates = self.weight_gate(name).expand(x.shape[0], -1)
        else:
            weight_gates = self.weight_gate(name) if gates is not None else None
        result = mixed_linear(x, layer.weight, layer.bias, gates, weight_gates,
                              self.activation_quantizers[name], self.weight_quantizers[name])
        if ledger is not None:
            rows = math.prod(x.shape[1:-1])
            macs = x.new_full((x.shape[0],), rows * layer.in_features * layer.out_features)
            ledger.add_matmul(
                f"transformer.{name}", macs,
                gate_bits(gates, self.candidates), gate_bits(weight_gates, self.candidates),
                quantized=not auxiliary,
            )
            if layer.bias is not None:
                ledger.add_fp32(f"transformer.{name}.bias", result.numel())
        return result

    def forward(self, tokens, activation_gates=None, ledger=None, auxiliary=False):
        """Return normalized masked mean embeddings with intact autograd.

        ``activation_gates`` is a dictionary keyed by ``policy_sites``, each
        value [batch, candidates]. Every node can independently select A/W
        precision at every projection and each attention operand. Legacy
        [batch, candidates] input retains one activation bit width per text and
        module-level weight policies for checkpoint/test compatibility.
        ``None`` bypasses *both* activation and weight fake quantization.
        ``auxiliary=True`` additionally preserves FP32 in the Uniform8 reference;
        ordinary FP32 baselines should leave ``auxiliary=False``.
        """
        if auxiliary and activation_gates is not None:
            raise ValueError("auxiliary texts must bypass activation and weight quantization")
        ids = tokens["input_ids"]
        mask = tokens.get("attention_mask", torch.ones_like(ids))
        if ids.ndim != 2 or mask.shape != ids.shape:
            raise ValueError("input_ids and attention_mask must have the same [batch, length] shape")
        if (mask.sum(dim=-1) == 0).any():
            raise ValueError("each text must contain at least one unmasked token")
        expected_shape = (ids.shape[0], len(self.candidates))
        if isinstance(activation_gates, dict):
            if set(activation_gates) != set(self.policy_sites):
                raise ValueError("node policy must provide exactly the Transformer policy_sites")
            if any(gates.shape != expected_shape for gates in activation_gates.values()):
                raise ValueError("every Transformer node gate must have shape [batch, candidates]")
            self.weight_policy_mode = "nodewise_per_operator"
        elif activation_gates is not None and activation_gates.shape != expected_shape:
            raise ValueError("activation_gates must have shape [batch, candidates]")
        hidden = self.model.embeddings(input_ids=ids)
        batch, length, dim = hidden.shape
        if ledger is not None:
            # Positional addition and an 8-op-per-element LayerNorm proxy.
            ledger.add_fp32("transformer.embedding", 9 * hidden.numel())

        for index, block in enumerate(self.model.transformer.layer):
            prefix = f"layer{index}"
            attention = block.attention
            heads = attention.n_heads
            head_dim = dim // heads

            def shape(value):
                return value.view(batch, length, heads, head_dim).transpose(1, 2)

            query = shape(self._linear(f"{prefix}_q", attention.q_lin, hidden, activation_gates, ledger, auxiliary))
            key = shape(self._linear(f"{prefix}_k", attention.k_lin, hidden, activation_gates, ledger, auxiliary))
            value = shape(self._linear(f"{prefix}_v", attention.v_lin, hidden, activation_gates, ledger, auxiliary))
            query = query / math.sqrt(head_dim)
            q_gates = self._activation_gate(activation_gates, f"{prefix}_attn_q.a")
            k_gates = self._activation_gate(activation_gates, f"{prefix}_attn_k.a")
            p_gates = self._activation_gate(activation_gates, f"{prefix}_attn_p.a")
            v_gates = self._activation_gate(activation_gates, f"{prefix}_attn_v.a")
            query = self.attention_quantizers[f"{prefix}_q"](query, q_gates)
            key = self.attention_quantizers[f"{prefix}_k"](key, k_gates)
            scores = torch.matmul(query, key.transpose(-1, -2))
            scores = scores.masked_fill(mask[:, None, None, :] == 0, torch.finfo(scores.dtype).min)
            probability = attention.dropout(scores.softmax(dim=-1))
            # Per-query unsigned scales retain nonzero probability at low bits.
            probability = self.attention_quantizers[f"{prefix}_p"](probability, p_gates)
            value = self.attention_quantizers[f"{prefix}_v"](value, v_gates)
            context = torch.matmul(probability, value)
            context = context.transpose(1, 2).contiguous().view(batch, length, dim)
            attended = self._linear(f"{prefix}_out", attention.out_lin, context, activation_gates, ledger, auxiliary)
            attended = block.sa_layer_norm(attended + hidden)
            ff = self._linear(f"{prefix}_ff1", block.ffn.lin1, attended, activation_gates, ledger, auxiliary)
            ff = block.ffn.activation(ff)
            ff = self._linear(f"{prefix}_ff2", block.ffn.lin2, ff, activation_gates, ledger, auxiliary)
            ff = block.ffn.dropout(ff)
            hidden = block.output_layer_norm(ff + attended)
            if ledger is not None:
                attention_macs = hidden.new_full((batch,), length * length * dim)
                for operation, first, second in (("qk", q_gates, k_gates), ("pv", p_gates, v_gates)):
                    ledger.add_matmul(
                        f"transformer.{prefix}_{operation}", attention_macs,
                        gate_bits(first, self.candidates), gate_bits(second, self.candidates),
                        quantized=not auxiliary,
                    )
                ledger.add_fp32(f"transformer.{prefix}.query_scale", batch * length * dim)
                ledger.add_fp32(f"transformer.{prefix}.softmax", 5 * batch * heads * length * length)
                # Two residual additions, two LayerNorms, GELU (8-op proxy).
                ledger.add_fp32(f"transformer.{prefix}.residual_norm", 18 * hidden.numel())
                ledger.add_fp32(f"transformer.{prefix}.activation", 8 * batch * length * block.ffn.lin1.out_features)

        valid = mask.to(hidden.dtype).unsqueeze(-1)
        pooled = (hidden * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
        output = F.normalize(pooled, p=2, dim=1)
        if ledger is not None:
            ledger.add_fp32("transformer.pooling", 2 * hidden.numel() + batch * length + 5 * batch * dim)
        return output
