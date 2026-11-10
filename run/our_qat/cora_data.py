"""Preserve Cora's splits and prompt graphs while carrying stable text IDs.

Only the original graph nodes receive precision policies. Auxiliary text IDs are
kept separate even if their text happens to equal an ordinary node's text.
"""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from run.qat.tasks import TaskData


class CoraData:
    def __init__(self, root, params, tokenizer):
        self.task = TaskData("cora_node", Path(root), params.seed)
        self.num_nodes = self.task.graph.num_nodes
        self.degree = torch.bincount(self.task.topology[1], minlength=self.num_nodes)
        groups, self.texts = [], []
        for texts in self.task.texts:
            offset = len(self.texts)
            groups.append(np.arange(offset, offset + len(texts), dtype=np.int64)[:, None])
            self.texts.extend(str(t) for t in texts)
        self.datasets = self.task.build(params, self.task.prepare(groups))
        self.tokens = tokenizer(self.texts, truncation=True, max_length=params.max_length,
                                padding=False, add_special_tokens=True)["input_ids"]
        self.tokenizer = tokenizer

    def loader(self, split, batch_size, limit=0, shuffle=False):
        dataset = self.datasets[split]
        selected = Subset(dataset, range(min(limit, len(dataset)))) if limit else dataset
        # Stable ID features are numeric, so the existing collater is sufficient.
        return DataLoader(selected, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                          collate_fn=dataset.get_collate_fn())

    def token_batch(self, ids, device):
        encoded = [{"input_ids": self.tokens[int(i)]} for i in ids.detach().cpu()]
        padded = self.tokenizer.pad(encoded, padding=True, return_tensors="pt")
        return {k: v.to(device) for k, v in padded.items() if k in ("input_ids", "attention_mask")}

    @torch.no_grad()
    def semantic_descriptors(self, embedding, device, batch_size=64):
        """One-time, label-free lexical descriptors from initial word embeddings.

        These detached routing inputs are NOT the trainable Transformer outputs
        fed to the GNN. Exported static-node policies need no online descriptor.
        """
        result = []
        for start in range(0, self.num_nodes, batch_size):
            tokens = self.token_batch(torch.arange(start, min(start + batch_size, self.num_nodes)), device)
            x = embedding(tokens["input_ids"])
            mask = tokens["attention_mask"].unsqueeze(-1)
            pooled = (x * mask).sum(1) / mask.sum(1).clamp_min(1)
            result.append(torch.nn.functional.normalize(pooled, dim=-1).cpu())
        return torch.cat(result)
