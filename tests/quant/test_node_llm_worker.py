"""Checks for cache conversion failures that would corrupt published inputs."""
import copy
from importlib import import_module
import unittest

import torch


worker = import_module('run.mix_precision_exp.node-llm-quant.run.worker')


class PublicationCacheTests(unittest.TestCase):
    def setUp(self):
        self.identity = {"task": "cora_node", "method": worker.MODE, "auxiliary_precision": "fp32"}
        self.fingerprint = worker.json_hash(self.identity)
        self.fp32 = {"fields": ["node", "edge", "prompt"], "node_ids": torch.arange(3),
                     "features": [torch.randn(3, 2), torch.randn(1, 2), torch.randn(2, 2)]}
        state = {"abits": 4, "wbits": 4,
                 "activations": {"attention" + n: {"bits": 4} for n in (".q", ".k", ".v", ".probability")},
                 "weights": {"linear": {"bits": 4}}}
        self.frozen = {"task": "cora_node", "precision": "a4w4", "variant": worker.MODE,
                       "metadata": {"identity_sha256": self.fingerprint},
                       "state": state, "effective_state": copy.deepcopy(state),
                       "channel_absmax": {"linear": torch.ones(2)}}
        self.cache = {"schema_version": 1, "task": "cora_node", "fields": self.fp32["fields"],
                      "node_ids": self.fp32["node_ids"].clone(),
                      "features": [torch.randn(3, 2), *(v.clone() for v in self.fp32["features"][1:])],
                      "metadata": {"identity": self.identity, "identity_sha256": self.fingerprint,
                                   "precision": "a4w4", "abits": 4, "wbits": 4, "variant": worker.MODE,
                                   "auxiliary_precision": "fp32", "quant_state_sha256": "state-hash"}}
        self.cache["metadata"]["node_precision_scope"] = "all_original_nodes"

    def validate(self):
        worker.validate_cache(self.cache, self.frozen, self.fp32, "a4w4", "cora_node",
                              self.fingerprint, "state-hash")

    def test_node_features_can_change_while_all_auxiliaries_match_fp32(self):
        self.validate()

    def test_quantized_edge_features_are_rejected(self):
        self.cache["features"][1][0, 0] += 0.1
        with self.assertRaisesRegex(ValueError, "auxiliary/edge"):
            self.validate()

    def test_recognizes_published_and_current_calibration_sources(self):
        self.assertTrue(worker.matches_calibration_source(worker.PUBLISHED_CALIBRATION_SOURCE_SHA256))
        self.assertTrue(worker.matches_calibration_source(worker.sha256(worker.HERE / "quantization.py")))
        self.assertFalse(worker.matches_calibration_source("0" * 64))

    def test_wrong_original_id_order_is_rejected(self):
        self.cache["node_ids"] = torch.tensor([1, 0, 2])
        with self.assertRaisesRegex(ValueError, "node-ID order"):
            self.validate()

    def test_wrong_attention_operand_bitwidth_is_rejected(self):
        self.frozen["effective_state"]["activations"]["attention.probability"]["bits"] = 8
        with self.assertRaisesRegex(ValueError, "activation quantization site"):
            self.validate()

    def test_stale_quantizer_pair_is_rejected(self):
        self.cache["metadata"]["quant_state_sha256"] = "old-state"
        with self.assertRaisesRegex(ValueError, "header"):
            self.validate()

    def test_a8w4_uses_8_bit_activations_and_4_bit_weights(self):
        for state in (self.frozen['state'], self.frozen['effective_state']):
            state['abits'] = 8
            for site in state['activations'].values():
                site['bits'] = 8
        self.frozen['precision'] = 'a8w4'
        self.cache['metadata'].update(precision='a8w4', abits=8)
        worker.validate_cache(self.cache, self.frozen, self.fp32, 'a8w4', 'cora_node',
                              self.fingerprint, 'state-hash')
        self.frozen['effective_state']['weights']['linear']['bits'] = 8
        with self.assertRaisesRegex(ValueError, 'weight quantization site'):
            worker.validate_cache(self.cache, self.frozen, self.fp32, 'a8w4', 'cora_node',
                                  self.fingerprint, 'state-hash')


if __name__ == "__main__":
    unittest.main()
