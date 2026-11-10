"""Joint training preserves exact replay with degree-shared backend precision."""
import copy
import unittest

import torch

from run.our_qat.mega_gnn import MegaDegreeGNN
from run.our_qat.model import JointModel
from run.our_qat.policy import NodePolicy
from test_joint_recompute import tiny_joint_model, tiny_prompt_graph


def mega_joint_model():
    original = tiny_joint_model()
    degree = torch.tensor([1, 3, 3, 1])
    gnn = MegaDegreeGNN(original.gnn.base, degree)
    names = ["transformer." + site for site in original.transformer.policy_sites]
    policy = NodePolicy(torch.randn(4, 6), degree, len(names),
                        stage_names=names, node_residual=True)
    model = JointModel(original.transformer, gnn, policy, original.data,
                       text_batch_size=3, precision_layout="nodewise")
    model.eval()
    model.scope = "fp32"
    model.gnn.begin_calibration()
    with torch.no_grad():
        model(tiny_prompt_graph())
    model.gnn.end_calibration()
    model.scope = "joint"
    return model


class MegaRecomputeTests(unittest.TestCase):
    def test_original_node_groups_and_no_unused_gnn_router_parameters(self):
        model = mega_joint_model()
        self.assertEqual(model.policy.stages, len(model.transformer.policy_sites))
        self.assertTrue(all(name.startswith("transformer.") for name in model.policy_site_names))
        captured = []
        hook = model.gnn.register_forward_pre_hook(
            lambda module, inputs: captured.append(inputs[1].detach().clone()))
        with torch.no_grad():
            model(tiny_prompt_graph())
        hook.remove()
        torch.testing.assert_close(captured[0], torch.tensor([0, 1, 1, 0] + [-1] * 8))
        self.assertFalse(model.gnn.calibrating)

    def test_degree_qat_direct_and_replay_match_all_gradients_and_optimizer_update(self):
        direct = mega_joint_model().train()
        # Exercise saturation and nonzero task gradients for learned backend bits.
        with torch.no_grad():
            for quantizer in direct.gnn.activation_quantizers.values():
                quantizer.bit.fill_(5.2)
        replay = copy.deepcopy(direct).train()
        graph = tiny_prompt_graph()
        torch.manual_seed(291)
        first = direct.training_step(graph, 0.2, 0.05, recompute=False)
        first_rng = torch.get_rng_state().clone()
        torch.manual_seed(291)
        second = replay.training_step(graph, 0.2, 0.05, recompute=True)
        torch.testing.assert_close(first_rng, torch.get_rng_state(), atol=0, rtol=0)
        for key in first:
            self.assertAlmostEqual(first[key], second[key], places=6, msg=key)
        reference = dict(direct.named_parameters())
        checked = 0
        for name, value in replay.named_parameters():
            expected = reference[name]
            self.assertEqual(value.grad is None, expected.grad is None, name)
            if value.grad is None:
                continue
            checked += 1
            self.assertTrue(torch.isfinite(value.grad).all(), name)
            torch.testing.assert_close(value.grad, expected.grad, atol=3e-6, rtol=5e-4,
                                       msg=lambda message, key=name: f"{key}: {message}")
        self.assertGreater(checked, 50)
        for quantizer in replay.gnn.activation_quantizers.values():
            self.assertGreater(float(quantizer.bit.grad.abs().sum()), 0)
            self.assertGreater(float(quantizer.scale.grad.abs().sum()), 0)
        self.assertGreater(float(replay.policy.node_logits.grad.abs().sum()), 0)
        self.assertGreater(float(replay.gnn.base.model.conv[0].root.grad.abs().sum()), 0)
        embeddings = replay.transformer.model.embeddings.word_embeddings.weight
        self.assertGreater(float(embeddings.grad.abs().sum()), 0)
        for model in (direct, replay):
            torch.optim.SGD(model.parameters(), lr=0.01).step()
            model.gnn.project_parameters()
        reference_state = direct.state_dict()
        for name, value in replay.state_dict().items():
            torch.testing.assert_close(value, reference_state[name], atol=3e-7, rtol=3e-5,
                                       msg=lambda message, key=name: f"{key}: {message}")


if __name__ == "__main__":
    unittest.main()
