"""Gradient equivalence of embedding-boundary recomputation with dropout.

Uses tiny real DistilBERT/RGCN modules, multiple text microbatches, shared edge
texts, ordinary nodes and FP32 auxiliary nodes. No pretrained files are needed.
"""

import copy
import unittest

import torch
from torch import nn
from torch_geometric.data import Data
from transformers import DistilBertConfig, DistilBertModel

from models.model import BinGraphModel, PyGRGCNEdge
from run.our_qat.gnn import JointGNN
from run.our_qat.model import JointModel
from run.our_qat.policy import NodePolicy
from run.our_qat.transformer import QATTransformer


class TinyTextData:
    num_nodes = 4
    texts = [f"text {index}" for index in range(17)]

    def token_batch(self, ids, device):
        rows = [
            [1] + [3 + (int(index) * 7 + offset) % 48
                   for offset in range(2 + int(index) % 4)] + [2]
            for index in ids.detach().cpu()
        ]
        maximum = max(map(len, rows))
        tokens = torch.zeros(len(rows), maximum, dtype=torch.long, device=device)
        mask = torch.zeros_like(tokens)
        for index, row in enumerate(rows):
            tokens[index, :len(row)] = torch.tensor(row, device=device)
            mask[index, :len(row)] = 1
        return {"input_ids": tokens, "attention_mask": mask}


def tiny_joint_model():
    torch.manual_seed(38)
    config = DistilBertConfig(
        n_layers=2, dim=16, hidden_dim=32, n_heads=2, vocab_size=64,
        max_position_embeddings=16, dropout=0.2, attention_dropout=0.15,
    )
    transformer = QATTransformer(DistilBertModel(config))
    base = BinGraphModel(PyGRGCNEdge(2, 5, 8, 8, drop_ratio=0.25), "ST", 8, 1)
    base.llm_proj = nn.Linear(16, 8)
    gnn = JointGNN(base)
    policy = NodePolicy(torch.randn(4, 6), torch.tensor([1, 3, 4, 2]), stages=4)
    with torch.no_grad():
        # Exercise different activation widths across frontend and GNN stages.
        policy.network[-1].bias.zero_()
        for stage, candidate in enumerate((0, 1, 2, 1)):
            policy.network[-1].bias.view(4, 3)[stage, candidate] = 0.5
    return JointModel(transformer, gnn, policy, TinyTextData(), text_batch_size=3)


def tiny_prompt_graph():
    # Four ordinary nodes, one NOI, seven class nodes; shared edge text IDs
    # occupy slots 12..16 and must be encoded once per minibatch.
    source = [0, 1, 1, 2, 2, 3, 0, 4] + [4] * 7 + list(range(5, 12))
    target = [1, 0, 2, 1, 3, 2, 4, 0] + list(range(5, 12)) + [4] * 7
    relations = [0] * 6 + [1, 2] + [3] * 7 + [4] * 7
    graph = Data(
        x=torch.arange(12, dtype=torch.long).unsqueeze(-1),
        edge_index=torch.tensor([source, target]),
        edge_type=torch.tensor(relations),
        edge_attr=(12 + torch.tensor(relations)).unsqueeze(-1),
        feat_node_mask=torch.tensor([True] * 4 + [False] * 8),
        true_nodes_mask=torch.tensor([False] * 5 + [True] * 7),
        bin_labels=torch.zeros(12),
        y=torch.tensor([3]),
    )
    graph.bin_labels[8] = 1
    return graph


class RecomputeTests(unittest.TestCase):
    def compare_gradients_and_step(self, budget_weight):
        direct = tiny_joint_model().train()
        replay = copy.deepcopy(direct).train()
        graph = tiny_prompt_graph()
        target_ratio = 0.05
        optimizers = [torch.optim.SGD(model.parameters(), lr=0.03, momentum=0.9)
                      for model in (direct, replay)]

        torch.manual_seed(906)
        direct_metrics = direct.training_step(graph, budget_weight, target_ratio, recompute=False)
        direct_rng = torch.get_rng_state().clone()
        torch.manual_seed(906)
        replay_metrics = replay.training_step(graph, budget_weight, target_ratio, recompute=True)
        replay_rng = torch.get_rng_state().clone()
        torch.testing.assert_close(direct_rng, replay_rng, atol=0, rtol=0)
        for key in direct_metrics:
            self.assertAlmostEqual(direct_metrics[key], replay_metrics[key], places=6, msg=key)
        if budget_weight:
            self.assertGreater(direct_metrics["budget_penalty"], 0)

        checked, nonzero_groups = 0, set()
        direct_parameters = dict(direct.named_parameters())
        for name, replay_parameter in replay.named_parameters():
            direct_parameter = direct_parameters[name]
            self.assertEqual(direct_parameter.grad is None, replay_parameter.grad is None, name)
            if direct_parameter.grad is None:
                continue
            self.assertTrue(torch.isfinite(replay_parameter.grad).all(), name)
            torch.testing.assert_close(
                replay_parameter.grad, direct_parameter.grad, atol=2e-6, rtol=2e-4,
                msg=lambda message, parameter_name=name: f"{parameter_name}: {message}",
            )
            checked += 1
            if direct_parameter.grad.abs().sum() > 0:
                for group in ("transformer.model", "gnn.base", "policy.network",
                              "transformer.weight_logits", "gnn.weight_logits"):
                    if name.startswith(group):
                        nonzero_groups.add(group)
                if "clip_logits" in name:
                    nonzero_groups.add("clip_logits")
        self.assertGreater(checked, 50)
        self.assertEqual(nonzero_groups, {
            "transformer.model", "gnn.base", "policy.network",
            "transformer.weight_logits", "gnn.weight_logits", "clip_logits",
        })

        # Compare a real optimizer update as well as every gradient. BatchNorm
        # running statistics must match because only text encoding is replayed.
        for optimizer in optimizers:
            optimizer.step()
        direct_state = direct.state_dict()
        for name, replay_value in replay.state_dict().items():
            torch.testing.assert_close(replay_value, direct_state[name], atol=2e-7, rtol=2e-5,
                                       msg=lambda message, key=name: f"{key}: {message}")

    def test_recompute_matches_all_gradients_with_active_joint_budget_and_dropout(self):
        self.compare_gradients_and_step(budget_weight=0.2)

    def test_recompute_matches_task_gradients_without_budget(self):
        self.compare_gradients_and_step(budget_weight=0.0)

    def test_fixed_gnn8_bypasses_gnn_policy_without_blocking_frontend_task_gradients(self):
        model = tiny_joint_model().train()
        model.gnn_fixed_bits = 8
        model.gnn.set_fixed_weight_bits(8)
        changed = copy.deepcopy(model)
        with torch.no_grad():
            # These output rows belong exclusively to GNN activation stages.
            changed.policy.network[-1].weight[3:].normal_(mean=5, std=3)
            changed.policy.network[-1].bias[3:].normal_(mean=-10, std=4)
            for logits in changed.gnn.weight_logits.values():
                logits.copy_(torch.tensor([10.0, 0.0, -10.0]))

        graph = tiny_prompt_graph()
        captured = []
        hook = model.gnn.register_forward_pre_hook(
            lambda module, arguments: captured.append(arguments[1].detach().clone())
        )
        torch.manual_seed(120)
        output = model(graph)
        hook.remove()
        torch.manual_seed(120)
        changed_output = changed(graph)
        torch.testing.assert_close(output, changed_output, atol=0, rtol=0)

        expected_gates = torch.zeros(12, 3, 3)
        expected_gates[graph.feat_node_mask, :, 2] = 1
        torch.testing.assert_close(captured[0], expected_gates, atol=0, rtol=0)
        self.assertEqual(set(model.gnn.export_policy()["weight_bits"].values()), {8})
        labels = graph.bin_labels[graph.true_nodes_mask].view_as(output)
        torch.nn.functional.binary_cross_entropy_with_logits(output, labels).backward()
        for parameter in (model.policy.network[-1].weight, model.policy.network[-1].bias):
            self.assertGreater(float(parameter.grad[:3].abs().sum()), 0)
            self.assertEqual(int(torch.count_nonzero(parameter.grad[3:])), 0)
        self.assertTrue(all(parameter.grad is None for parameter in model.gnn.weight_logits.values()))


if __name__ == "__main__":
    unittest.main()
