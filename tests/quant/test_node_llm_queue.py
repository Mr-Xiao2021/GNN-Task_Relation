"""Check the integrity gate used before replacing the user's cache files."""
from importlib import import_module
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

queue = import_module('run.mix_precision_exp.node-llm-quant.run.run_queue')


class PublicationGateTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        root = Path(self.directory.name)
        self.cache, self.state, self.fp32 = (root / name for name in ('cache.pt', 'state.pt', 'fp32.pt'))
        groups = [torch.ones(3, 2), torch.zeros(1, 2)]
        self.reference = {'fields': ['node_text_feat', 'edge_text_feat'],
                          'node_ids': torch.arange(3), 'features': groups}
        torch.save(self.reference, self.fp32)
        self.quantizer = {'effective_state': {
            'variant': 'balanced_token_dynamic', 'abits': 8, 'wbits': 8,
            'dynamic_linear': True, 'dynamic_probability': False,
            'input_scales': {'linear': torch.ones(2)},
            'activations': {'linear.input': {'bits': 8}},
            'weights': {'linear': {'bits': 8}}}}
        torch.save(self.quantizer, self.state)
        self.payload = {**self.reference, 'task': 'cora_node',
                        'features': [groups[0] * 0.9, groups[1].clone()],
                        'metadata': {'precision': 'a8w8', 'abits': 8, 'wbits': 8,
                                     'auxiliary_precision': 'fp32',
                                     'node_precision_scope': 'all_original_nodes',
                                     'quant_state_sha256': queue.sha256(self.state)}}
        self.save()

    def save(self):
        torch.save(self.payload, self.cache)

    def validate(self):
        return queue.validate_cache(self.cache, self.state, self.fp32, 'cora_node', 'a8w8')

    def test_valid_new_vertex_cache(self):
        self.assertTrue(self.validate()['auxiliaries_match_fp32'])

    def test_rejects_changed_auxiliary_values(self):
        self.payload['features'][1] += 1
        self.save()
        with self.assertRaisesRegex(ValueError, 'Auxiliary feature'):
            self.validate()

    def test_rejects_state_from_another_precision(self):
        self.quantizer['effective_state']['abits'] = 4
        torch.save(self.quantizer, self.state)
        with self.assertRaisesRegex(ValueError, 'do not match'):
            self.validate()

    def test_rejects_incomplete_balanced_state(self):
        self.quantizer['effective_state']['input_scales'] = {}
        torch.save(self.quantizer, self.state)
        self.payload['metadata']['quant_state_sha256'] = queue.sha256(self.state)
        self.save()
        with self.assertRaisesRegex(ValueError, 'Missing balanced'):
            self.validate()

    def test_rejects_cache_without_uniform_node_precision(self):
        self.payload['metadata']['node_precision_scope'] = 'mixed_nodes'
        self.save()
        with self.assertRaisesRegex(ValueError, 'Every original node'):
            self.validate()

    def test_failed_publication_blocks_readers_until_retry(self):
        root = self.fp32.parent
        here = root / 'node-llm-quant'
        (here / 'run').mkdir(parents=True)
        run_dir = here / 'log' / 'refresh'
        latest = here / 'latest.json'
        queue.save_json(latest, {'run_dir': 'previous'})
        mock_task = 'cora_node'
        destination = root / 'a8w8/cora/cora_node.pt'
        destination.parent.mkdir(parents=True)
        backup = destination.with_name('cora_node_quant_state.pt')
        shutil.copy(self.state, backup)
        baseline = root / 'fp32/cora/cora_node.pt'
        baseline.parent.mkdir(parents=True)
        shutil.copy(self.fp32, baseline)
        staged = run_dir / 'staging/a8w8/cora/cora_node.pt'
        staged.parent.mkdir(parents=True)
        shutil.copy(self.cache, staged)
        real_replace = os.replace

        def interrupt_first_publish(src, dst):
            if dst == destination:
                current = json.loads(latest.read_text())
                self.assertEqual(current['run_dir'], str(run_dir))
                self.assertEqual(json.loads(Path(current['status']).read_text())['stage'], 'publishing')
                raise OSError('publication interrupted')
            return real_replace(src, dst)

        with patch.multiple(queue, HERE=here, MIX=root, TASKS=(mock_task,), PRECISIONS={'a8w8': (8, 8)}), \
                patch.object(queue.subprocess, 'Popen') as process:
            process.return_value.pid = 1
            process.return_value.wait.return_value = 1
            with self.assertRaisesRegex(RuntimeError, 'worker exited'):
                queue.run(run_dir, 'cpu')
            self.assertIn(str(here / 'run/worker.py'), process.call_args.args[0])
            self.assertEqual(json.loads(latest.read_text()), {'run_dir': 'previous'})
            process.return_value.wait.return_value = 0
            with patch.object(os, 'replace', side_effect=interrupt_first_publish):
                with self.assertRaisesRegex(OSError, 'publication interrupted'):
                    queue.run(run_dir, 'cpu')
            status = Path(json.loads(latest.read_text())['status'])
            self.assertEqual(json.loads(status.read_text())['stage'], 'failed')
            queue.run(run_dir, 'cpu')
            self.assertEqual(json.loads(status.read_text())['stage'], 'completed')
            self.assertEqual(queue.sha256(destination), queue.sha256(self.cache))

    def test_launch_and_lock_contender_do_not_claim_publication(self):
        here = self.fp32.parent
        run_dir = here / 'log' / 'second'
        latest = here / 'latest.json'
        queue.save_json(latest, {'run_dir': 'active'})
        (here / 'run').mkdir()
        (here / 'run/worker.py').touch()
        args = ['run_queue.py', '--launch', '--run-dir', str(run_dir)]
        with patch.object(queue, 'HERE', here), patch.object(sys, 'argv', args), \
                patch.object(queue.subprocess, 'run'), (here / 'run/queue.lock').open('a+') as lock:
            queue.fcntl.flock(lock, queue.fcntl.LOCK_EX)
            queue.main()
            with self.assertRaises(BlockingIOError):
                queue.run(run_dir, 'cpu')
        self.assertEqual(json.loads(latest.read_text()), {'run_dir': 'active'})


if __name__ == '__main__':
    unittest.main()
