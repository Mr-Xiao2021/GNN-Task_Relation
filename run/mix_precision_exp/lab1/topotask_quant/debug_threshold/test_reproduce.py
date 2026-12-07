"""Cheap checks for the cached replay CLI and exact result comparison."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('cached_ptq_reproduce',HERE/'reproduce.py')
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)


class ReplayTests(unittest.TestCase):
    def test_dry_run_is_stdlib_only_and_creates_nothing(self):
        # Running with -S ensures no third-party imports can accidentally turn
        # this metadata preview into model loading, sampling, or inference.
        with tempfile.TemporaryDirectory() as temp:
            result = subprocess.run([sys.executable,'-S','-B',str(HERE/'reproduce.py'),
                                     '--task','cora_node','--dry-run'],cwd=temp,
                                    text=True,capture_output=True,check=True)
            planned = json.loads(result.stdout)
            self.assertEqual(planned['expected_rows'],14)
            self.assertEqual(planned['conditions'],
                             ['fp32','all_a8w8','alpha10','alpha20','alpha30','alpha40','alpha50'])
            self.assertFalse(planned['transformer_loaded'])
            self.assertFalse(Path(planned['output']).exists())
            self.assertEqual(list(Path(temp).iterdir()),[])

    def test_reject_reusing_output_or_writing_outside_reproductions(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(reproduce,'HERE',Path(temp)):
            target = Path(temp)/'reproductions'/'new'
            self.assertEqual(reproduce.checked_output(target),target)
            target.mkdir(parents=True)
            with self.assertRaises(FileExistsError):
                reproduce.checked_output(target)
            with self.assertRaises(ValueError):
                reproduce.checked_output(Path(temp)/'results')

    def test_compare_counts_and_auc(self):
        reference = dict(query_count='10000',correct='9100',accuracy_pct='91',auc='0.951')
        result = dict(total=10000,correct=9100,accuracy=.91,auc=.951)
        self.assertTrue(reproduce.comparison(result,reference)['matches_reference'])
        # One wrong prediction must be detected even if a displayed percentage
        # could be rounded to the same value in a presentation table.
        changed = dict(result,correct=9101,accuracy=.9101)
        self.assertFalse(reproduce.comparison(changed,reference)['matches_reference'])
        changed = dict(result,auc=.952)
        self.assertFalse(reproduce.comparison(changed,reference)['matches_reference'])
        with self.assertRaises(ValueError):
            reproduce.comparison(dict(result,accuracy=.9),reference)

    def test_classification_without_auc(self):
        actual = dict(total=3,correct=2,accuracy=2/3)
        expected = dict(query_count=3,correct=2,accuracy_pct=100*2/3,auc='')
        result = reproduce.comparison(actual,expected)
        self.assertTrue(result['matches_reference'])
        self.assertIsNone(result['auc_delta'])


if __name__ == '__main__':
    unittest.main()
