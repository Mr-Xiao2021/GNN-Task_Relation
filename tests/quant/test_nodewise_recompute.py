"""Joint chain-rule replay with independent node/operator activation and weight bits."""
import copy
import unittest

import torch

from run.our_qat.model import JointModel
from run.our_qat.policy import NodePolicy
from test_joint_recompute import tiny_joint_model, tiny_prompt_graph


def nodewise_model():
    legacy = tiny_joint_model()
    names = (["transformer." + site for site in legacy.transformer.policy_sites] +
             ["gnn." + site for site in legacy.gnn.policy_sites])
    semantics = legacy.policy.descriptors[:, :6].detach().clone()
    policy = NodePolicy(semantics, torch.tensor([1, 3, 4, 2]), len(names),
                        stage_names=names, node_residual=True)
    with torch.no_grad():
        policy.node_logits.zero_()
        for node in range(4):
            for stage in range(len(names)):
                policy.node_logits[node, stage, (node + stage) % 3] = 4
    return JointModel(legacy.transformer, legacy.gnn, policy, legacy.data,
                      text_batch_size=3, precision_layout="nodewise")


class NodewiseRecomputeTests(unittest.TestCase):
    def test_heterogeneous_node_aw_replay_matches_all_gradients_update_and_rng(self):
        direct = nodewise_model().train()
        replay = copy.deepcopy(direct).train()
        graph = tiny_prompt_graph()
        indices = direct.policy(torch.arange(4)).argmax(-1)
        self.assertGreater(int(indices[0].unique().numel()), 1)
        self.assertTrue(torch.all(indices[0] != indices[1]))
        torch.manual_seed(461)
        first = direct.training_step(graph, budget_weight=0.2, target_ratio=0.05, recompute=False)
        first_rng = torch.get_rng_state().clone()
        torch.manual_seed(461)
        second = replay.training_step(graph, budget_weight=0.2, target_ratio=0.05, recompute=True)
        second_rng = torch.get_rng_state().clone()
        self.assertGreater(first["budget_penalty"], 0)
        torch.testing.assert_close(first_rng, second_rng, atol=0, rtol=0)
        for key in first:
            self.assertAlmostEqual(first[key], second[key], places=6, msg=key)

        checked = 0
        direct_parameters = dict(direct.named_parameters())
        for name, parameter in replay.named_parameters():
            reference = direct_parameters[name]
            self.assertEqual(parameter.grad is None, reference.grad is None, name)
            if parameter.grad is None:
                continue
            checked += 1
            self.assertTrue(torch.isfinite(parameter.grad).all(), name)
            torch.testing.assert_close(
                parameter.grad, reference.grad, atol=3e-6, rtol=5e-4,
                msg=lambda message, key=name: f"{key}: {message}",
            )
        self.assertGreater(checked, 50)

        gradients = replay.policy.node_logits.grad
        for prefix in ("transformer.", "gnn."):
            for suffix in (".a", ".w"):
                sites = [i for i, name in enumerate(replay.policy_site_names)
                         if name.startswith(prefix) and name.endswith(suffix)]
                self.assertGreater(float(gradients[:, sites].abs().sum()), 0, (prefix, suffix))
        self.assertGreater(float(replay.transformer.model.embeddings.word_embeddings.weight.grad.abs().sum()), 0)
        self.assertGreater(float(replay.gnn.base.model.conv[0].root.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in replay.transformer.weight_logits.values()))
        self.assertTrue(all(p.grad is None for p in replay.gnn.weight_logits.values()))

        for model in (direct, replay):
            torch.optim.SGD(model.parameters(), lr=0.02, momentum=0.9).step()
        reference_state = direct.state_dict()
        for name, value in replay.state_dict().items():
            torch.testing.assert_close(
                value, reference_state[name], atol=3e-7, rtol=3e-5,
                msg=lambda message, key=name: f"{key}: {message}",
            )

    def test_warmup_forces8_without_stopping_encoder_and_gnn_learning(self):
        model = nodewise_model().train()
        model.policy.force_bits = 8
        selected = model.policy(torch.arange(4))
        expected = torch.zeros_like(selected)
        expected[..., 2] = 1
        torch.testing.assert_close(selected, expected, atol=0, rtol=0)
        self.assertFalse(selected.requires_grad)
        model.training_step(tiny_prompt_graph(), budget_weight=0, target_ratio=0.25, recompute=True)
        self.assertIsNone(model.policy.node_logits.grad)
        self.assertTrue(all(p.grad is None for p in model.policy.network.parameters()))
        self.assertGreater(float(model.transformer.model.embeddings.word_embeddings.weight.grad.abs().sum()), 0)
        self.assertGreater(float(model.gnn.base.model.conv[0].root.grad.abs().sum()), 0)
        self.assertTrue(all(p.grad is None for p in model.transformer.weight_logits.values()))
        self.assertTrue(all(p.grad is None for p in model.gnn.weight_logits.values()))


if __name__ == "__main__":
    unittest.main()
