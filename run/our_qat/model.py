"""Joint model and exact first-order text-gradient recomputation.

Recomputation is within one optimizer step, with dropout RNG replay. It never
trains against stale offline Transformer features. The split at the embedding
boundary is simply the chain rule, and bounds Transformer activation memory by
one text microbatch.
"""
import torch
from torch import nn
from torch.nn import functional as F

from .core import CostLedger


def rng_state(device):
    return (torch.get_rng_state(), torch.cuda.get_rng_state(device) if device.type == "cuda" else None)


def restore_rng(state, device):
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], device)


class JointModel(nn.Module):
    def __init__(self, transformer, gnn, policy, data, text_batch_size=8, scope="joint", gnn_fixed_bits=None):
        super().__init__()
        self.transformer, self.gnn, self.policy = transformer, gnn, policy
        self.data = data
        self.text_batch_size = text_batch_size
        self.scope = scope
        self.gnn_fixed_bits = gnn_fixed_bits

    @property
    def device(self):
        return next(self.parameters()).device

    def text_chunks(self, ids):
        for auxiliary in (False, True):
            selected = ids[ids >= self.data.num_nodes] if auxiliary else ids[ids < self.data.num_nodes]
            for chunk in selected.split(self.text_batch_size):
                if chunk.numel():
                    yield chunk, auxiliary

    def encode_chunk(self, ids, auxiliary, ledger=None):
        gates = None
        if not auxiliary and self.scope in ("joint", "frontend"):
            gates = self.policy(ids)[:, 0]
        tokens = self.data.token_batch(ids, self.device)
        return self.transformer(tokens, gates, ledger, auxiliary=auxiliary)

    def encode_ids(self, ids, ledger=None, replay=False):
        chunks, outputs, records = [], [], []
        offset = 0
        for chunk, auxiliary in self.text_chunks(ids):
            state = rng_state(self.device) if replay else None
            output = self.encode_chunk(chunk, auxiliary, ledger)
            outputs.append(output)
            chunks.append(chunk)
            records.append((chunk, auxiliary, offset, offset + len(chunk), state))
            offset += len(chunk)
        return torch.cat(chunks), torch.cat(outputs), records

    def graph_forward(self, batch, ids, embeddings, ledger=None):
        # IDs need not be in input order: ordinary/auxiliary text is encoded separately.
        lookup = torch.empty(len(self.data.texts), dtype=torch.long, device=self.device)
        lookup[ids] = torch.arange(len(ids), device=self.device)
        node_ids = batch.x[:, 0].long()
        edge_ids = batch.edge_attr[:, 0].long()
        graph = batch.clone()
        graph.x = embeddings[lookup[node_ids]]
        graph.edge_attr = embeddings[lookup[edge_ids]]
        gates = None
        if self.scope in ("joint", "gnn"):
            ordinary = graph.feat_node_mask.bool()
            gates = embeddings.new_zeros((len(node_ids), self.policy.stages - 1,
                                          len(self.policy.candidates)))
            if self.gnn_fixed_bits is None:
                gates[ordinary] = self.policy(node_ids[ordinary])[:, 1:]
            else:
                gates[ordinary, :, self.policy.candidates.index(self.gnn_fixed_bits)] = 1
        return self.gnn(graph, gates, ledger).view(-1, 7)

    @staticmethod
    def text_ids(batch):
        return torch.unique(torch.cat((batch.x[:, 0], batch.edge_attr[:, 0])).long())

    def forward(self, batch, ledger=None):
        ids, embeddings, _ = self.encode_ids(self.text_ids(batch), ledger)
        return self.graph_forward(batch, ids, embeddings, ledger)

    def training_step(self, batch, budget_weight, target_ratio, recompute=True):
        ledger = CostLedger()
        if recompute:
            with torch.no_grad():
                ids, embeddings, records = self.encode_ids(self.text_ids(batch), ledger, replay=True)
            embeddings.requires_grad_(True)
            logits = self.graph_forward(batch, ids, embeddings, ledger)
        else:
            logits = self(batch, ledger)
        labels = batch.bin_labels[batch.true_nodes_mask].view_as(logits)
        task_loss = F.binary_cross_entropy_with_logits(logits, labels)
        ratio = ledger.normalized_cost().to(self.device)
        excess = torch.relu(ratio - target_ratio)
        penalty = budget_weight * excess.square()
        loss = task_loss + penalty
        loss.backward()
        if recompute:
            # Frontend costs in the first pass have no graph. Their chain-rule
            # coefficient is common to every recomputed text microbatch.
            cost_derivative = (2 * budget_weight * excess.detach() /
                               max(ledger.fp32_total, 1))
            boundary_gradient = embeddings.grad
            for chunk, auxiliary, start, end, state in records:
                current_rng = rng_state(self.device)
                restore_rng(state, self.device)
                local_cost = CostLedger()
                output = self.encode_chunk(chunk, auxiliary, local_cost)
                surrogate = (output * boundary_gradient[start:end]).sum()
                if torch.is_tensor(local_cost.total):
                    surrogate = surrogate + cost_derivative * local_cost.total
                surrogate.backward()
                restore_rng(current_rng, self.device)
        return dict(loss=float(loss.detach()), task_loss=float(task_loss.detach()),
                    budget_penalty=float(penalty.detach()), normalized_bitops=float(ratio.detach()))

    @torch.no_grad()
    def evaluate(self, loader, seed):
        # Freeze one sampled workload, then encode every referenced text once.
        from gp.utils.utils import set_random_seed
        self.eval()
        set_random_seed(seed)
        batches = list(loader)
        all_ids = torch.unique(torch.cat([self.text_ids(batch) for batch in batches])).to(self.device)
        frontend_cost = CostLedger()
        ids, embeddings, _ = self.encode_ids(all_ids, frontend_cost)
        backend_cost = CostLedger()
        correct, count, loss_sum = 0, 0, 0.0
        for batch in batches:
            batch = batch.to(self.device)
            logits = self.graph_forward(batch, ids, embeddings, backend_cost)
            correct += int((logits.argmax(-1) == batch.y.flatten()).sum())
            count += len(logits)
            labels = batch.bin_labels[batch.true_nodes_mask].view_as(logits)
            loss_sum += float(F.binary_cross_entropy_with_logits(logits, labels)) * len(logits)
        total_cost = CostLedger().merge(frontend_cost).merge(backend_cost)
        return dict(accuracy=correct / count, loss=loss_sum / count, samples=count,
                    unique_ordinary_texts=int((ids < self.data.num_nodes).sum()),
                    unique_auxiliary_texts=int((ids >= self.data.num_nodes).sum()),
                    cold_encode_once=total_cost.summary(), frontend=frontend_cost.summary(),
                    cached_gnn=backend_cost.summary(),
                    policy_preparation=self.policy.operation_count(self.data.num_nodes),
                    accounting="Each referenced text once; every sampled prompt graph executes separately. "
                               "Policy/lexical descriptors prepared offline for this static graph; "
                               "their preparation is separate from inference BitOps.")
