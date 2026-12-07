"""Scheduling and publication-aware reporting checks; no GPU or live tmux operations."""
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
# Load unique module names: another suite can also have a run_queue/summarize.
spec = importlib.util.spec_from_file_location('mixed_queue_tested', HERE/'run_queue.py')
queue = importlib.util.module_from_spec(spec)
spec.loader.exec_module(queue)
summary = sys.modules[queue.summarize.__module__]


class SummaryTests(unittest.TestCase):
    def test_partial_cells_and_auc_conversion(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            task = root/'results/cora_link'
            task.mkdir(parents=True)
            summary.atomic_csv(task/'baselines.csv', [
                dict(task='cora_link', backend='rgcn', condition='fp32', accuracy_pct=90, auc=.95),
                dict(task='cora_link', backend='rgcn', condition='all_a8w8', accuracy_pct=89, auc=.94)])
            summary.atomic_csv(task/'results.csv', [dict(task='cora_link', backend='rgcn',
                alpha_percent=10, accuracy_pct=88, auc=.93, high_node_occurrences=27)])
            # Only measurements stamped with this publication enter the aggregate.
            self.assertEqual(summary.summarize(root)['mixed_rows'], 0)
            records = {precision: dict(cache_sha256=precision, state_sha256=precision+'_state')
                       for precision in summary.PRECISIONS.values()}
            manifest = dict(schema=2, task='cora_link', features={
                tier:dict(precision=precision, sha256=precision, state_sha256=precision+'_state')
                for tier, precision in summary.PRECISIONS.items()})
            manifest['fingerprint'] = summary.digest(manifest)
            (task/'manifest.json').write_text(json.dumps(manifest))
            for name in ('baselines.csv', 'results.csv'):
                rows = summary.read_rows(task/name)
                for row in rows:
                    row['fingerprint'] = manifest['fingerprint']
                summary.atomic_csv(task/name, rows)
            with patch.object(summary, 'publication_records', return_value=records):
                result = summary.summarize(root)

            self.assertEqual(result['mixed_rows'], 1)
            rows = summary.read_rows(root/'results/comparison_rgcn.csv')
            row = next(r for r in rows if r['task'] == 'cora_link')
            self.assertEqual(row['alpha10_pct'], '88')
            self.assertEqual(row['alpha20_pct'], '')
            auc = next(r for r in summary.read_rows(root/'results/comparison_rgcn_auc.csv')
                       if r['task'] == 'cora_link')
            self.assertEqual(float(auc['alpha10_pct']), 93)
            long = summary.read_rows(root/'results/summary.csv')
            self.assertEqual(long[0]['high_node_occurrences'], '27')

    def test_published_rows_require_matching_cache_and_csv(self):
        with tempfile.TemporaryDirectory() as folder:
            task = Path(folder)/'cora_node'
            task.mkdir()
            records = {p:dict(cache_sha256=p, state_sha256=p+'_state') for p in summary.PRECISIONS.values()}
            features = {tier:dict(precision=p, sha256=p, state_sha256=p+'_state')
                        for tier,p in summary.PRECISIONS.items()}
            manifest = dict(schema=3, task=task.name, features=features, evaluation_fingerprint='evaluation')
            fingerprint = summary.digest(manifest)
            (task/'manifest.json').write_text(json.dumps(dict(fingerprint=fingerprint, **manifest)))
            for name in ('results.csv', 'baselines.csv'):
                (task/name).write_text(name)
            receipt = dict(task=task.name, manifest_fingerprint=fingerprint, evaluation_fingerprint='evaluation',
                           results_sha256=summary.file_hash(task/'results.csv'),
                           baselines_sha256=summary.file_hash(task/'baselines.csv'))
            receipt['receipt_sha256'] = summary.digest(receipt)
            (task/'publication_receipt.json').write_text(json.dumps(receipt))
            with patch.object(summary, 'publication_records', return_value=records):
                self.assertEqual(summary.current_fingerprint(task), fingerprint)
                records['a8w8']['cache_sha256'] = 'different-published-table'
                self.assertIsNone(summary.current_fingerprint(task))
                (task/'results.csv').write_text('changed')
                with self.assertRaisesRegex(ValueError, 'evaluation rows changed'):
                    summary.current_fingerprint(task)

    def test_duplicate_condition_rejected(self):
        row = dict(task='cora_node', backend='rgat', alpha_percent=10)
        with self.assertRaises(ValueError):
            summary.check_rows([row, row], 'cora_node', 'mixed')


class QueueStopTests(unittest.TestCase):
    def test_stop_active_worker_does_not_start_next(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            output = root/'mixed'
            output.mkdir()
            (output/'worker.py').write_text(
                'import os,time\nfrom pathlib import Path\n'
                'Path(__file__).with_name("worker_started").write_text(str(os.getpid()))\n'
                'time.sleep(60)\n')
            code = '''
import importlib.util,sys
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0, str(Path(sys.argv[1]).parent))
spec=importlib.util.spec_from_file_location('tested_scheduler', sys.argv[1])
q=importlib.util.module_from_spec(spec);spec.loader.exec_module(q)
q.HERE=Path(sys.argv[2])
aggregate=q.summarize
q.summarize=lambda:aggregate(q.HERE)
raise SystemExit(q.run_queue(SimpleNamespace(gpu=0,python=sys.executable,tasks=list(q.TASKS))))
'''
            process = subprocess.Popen([sys.executable, '-B', '-c', code,
                str(HERE/'run_queue.py'), str(output)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                deadline = time.monotonic()+5
                while time.monotonic() < deadline:
                    state_path = output/'queue_status.json'
                    if state_path.exists():
                        state = json.loads(state_path.read_text())
                        if (output/'worker_started').exists():
                            break
                    if process.poll() is not None:
                        self.fail(process.communicate())
                    time.sleep(.02)
                else:
                    self.fail('Scheduler did not reach expected state')
                process.send_signal(signal.SIGTERM)
                stdout, stderr = process.communicate(timeout=5)
                self.assertEqual(process.returncode, 130, stderr)
                state = json.loads((output/'queue_status.json').read_text())
                self.assertEqual(state['state'], 'stopped_by_user')
                self.assertEqual(state['completed_tasks'], [])
                worker_pid = int((output/'worker_started').read_text())
                with self.assertRaises(ProcessLookupError):
                    os.kill(worker_pid, 0)
                self.assertFalse((output/'logs/cora_link.log').exists())
            finally:
                if process.poll() is None:
                    process.kill()
                    process.communicate(timeout=5)
                marker = output/'worker_started'
                if marker.exists():
                    try:
                        os.killpg(int(marker.read_text()), signal.SIGTERM)
                    except ProcessLookupError:
                        pass


if __name__ == '__main__':
    unittest.main()
