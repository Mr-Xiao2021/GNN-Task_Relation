"""Task-trained precision allocation with label-free node descriptors."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .core import hard_gates


class NodePolicy(nn.Module):
    def __init__(self, semantics, degree, stages, candidates=(2, 4, 8),
                 allocation="learned", features="both", fixed_bits=8,
                 high_fraction=0.1, seed=1, stage_names=None, node_residual=False):
        super().__init__()
        self.candidates = tuple(candidates)
        self.stages = stages
        self.stage_names = list(stage_names) if stage_names is not None else [str(i) for i in range(stages)]
        if len(self.stage_names) != stages or len(set(self.stage_names)) != stages:
            raise ValueError("stage_names must contain one unique name per precision site")
        self.node_residual = node_residual
        self.allocation = allocation
        self.temperature = 1.0
        self.force_bits = None  # Fixed high precision during the QAT warmup.
        degree = torch.log1p(degree.float()).unsqueeze(-1)
        degree = (degree - degree.mean()) / degree.std(unbiased=False).clamp_min(1e-6)
        descriptors = {"semantic": semantics, "topology": degree,
                       "both": torch.cat((semantics, degree), dim=-1)}[features]
        self.register_buffer("descriptors", descriptors)
        self.network = nn.Sequential(nn.Linear(descriptors.shape[1], 32), nn.Tanh(),
                                     nn.Linear(32, stages * len(candidates)))
        nn.init.normal_(self.network[-1].weight, std=0.001 if node_residual else 0.01)
        with torch.no_grad():
            self.network[-1].bias.zero_()
            self.network[-1].bias.view(stages, -1)[:, -1] = 2.0 if node_residual else 0.5
        count = len(degree)
        # Independent node/site offsets allow equal-degree, similar-text nodes
        # to learn different precision from the task gradients they receive.
        self.node_logits = (nn.Parameter(torch.zeros(count, stages, len(candidates)))
                            if node_residual else None)
        indices = torch.full((count, stages), self.candidates.index(fixed_bits), dtype=torch.long)
        if allocation in ("degree", "random"):
            order = (torch.argsort(degree.flatten(), descending=True, stable=True)
                     if allocation == "degree" else
                     torch.randperm(count, generator=torch.Generator().manual_seed(seed)))
            indices.fill_(0)
            indices[order[:math.ceil(high_fraction * count)]] = len(candidates) - 1
        self.register_buffer("fixed_indices", indices)
        if allocation != "learned":
            self.network.requires_grad_(False)
            if self.node_logits is not None:
                self.node_logits.requires_grad_(False)

    def forward(self, ids):
        if self.force_bits is not None:
            index = self.candidates.index(self.force_bits)
            return F.one_hot(torch.full((len(ids), self.stages), index, dtype=torch.long,
                                        device=ids.device), len(self.candidates)).float()
        if self.allocation != "learned":
            return F.one_hot(self.fixed_indices[ids], len(self.candidates)).float()
        logits = self.network(self.descriptors[ids]).view(-1, self.stages, len(self.candidates))
        if self.node_logits is not None:
            logits = logits + self.node_logits[ids]
        return hard_gates(logits, training=self.training, temperature=self.temperature)

    @torch.no_grad()
    def export(self):
        was_training = self.training
        self.eval()
        gates = self(torch.arange(len(self.descriptors), device=self.descriptors.device))
        bits = torch.tensor(self.candidates, device=gates.device)[gates.argmax(-1)]
        self.train(was_training)
        return bits.cpu()

    def operation_count(self, count):
        """FP32 router cost, reported separately as offline deployment preparation."""
        first, last = self.network[0], self.network[-1]
        return {"macs": count * (first.in_features * first.out_features +
                                  last.in_features * last.out_features),
                "elementwise": count * (first.out_features * 5 + last.out_features)}
