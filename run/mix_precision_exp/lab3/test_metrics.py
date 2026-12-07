"""Scientific metric and result-integrity checks without model/data downloads."""
from pathlib import Path
import json
import math
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))

import torch

from run.mix_precision_exp.lab3 import run


class MetricTests(unittest.TestCase):
    def test_accuracy_counts_samples_across_unequal_batches(self):
        first = torch.tensor([[2., 0.], [2., 0.]])
        last = torch.tensor([[2., 0.]])
        result = run.metrics(torch.cat([first, last]), torch.tensor([0, 1, 0]), False)
        self.assertEqual(result["correct"], 2)
        self.assertEqual(result["total"], 3)
        self.assertEqual(result["accuracy"], 2 / 3)
        self.assertNotEqual(result["accuracy"], (.5 + 1.) / 2)

    def test_agreement_and_both_directions_of_prediction_flips(self):
        truth = torch.tensor([0, 1, 0, 1])
        fp32 = torch.tensor([[2., 0.], [0., 2.], [0., 2.], [2., 0.]])
        quantized = torch.tensor([[0., 2.], [0., 2.], [2., 0.], [2., 0.]])
        result = run.compare(fp32, quantized, truth)
        self.assertEqual(result["agreement"], .5)
        self.assertEqual(result["fp32_correct_to_wrong"], 1)
        self.assertEqual(result["fp32_wrong_to_correct"], 1)
        self.assertAlmostEqual(result["logit_rmse"], math.sqrt(2))
        self.assertEqual(result["logit_max_abs_error"], 2.)

    def test_auc_is_undefined_for_single_class_and_defined_for_both(self):
        logits = torch.tensor([[0., 2.], [0., 3.]])
        for label in (0, 1):
            with self.subTest(label=label):
                result = run.metrics(logits, torch.full((2,), label), True)
                self.assertIsNone(result["auc"])
        result = run.metrics(torch.tensor([[2., 0.], [0., 2.]]), torch.tensor([0, 1]), True)
        self.assertEqual(result["auc"], 1.)

    def test_bad_counts_empty_and_nonfinite_logits_fail(self):
        with self.assertRaises(ValueError):
            run.metrics(torch.zeros(2, 2), torch.zeros(1, dtype=torch.long), False)
        with self.assertRaises(ValueError):
            run.metrics(torch.zeros(0, 2), torch.zeros(0, dtype=torch.long), False)
        with self.assertRaises(ValueError):
            run.metrics(torch.tensor([[float("inf"), 0.]]), torch.tensor([0]), False)


class _Graph:
    def __init__(self, labels, logits):
        self.y, self.logits = labels, logits

    def to(self, device):
        return self


class _Model:
    def __call__(self, graph):
        return graph.logits.reshape(-1, 1)


class ResultIntegrityTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix=".test-metrics-", dir=HERE)
        self.addCleanup(self.directory.cleanup)
        self.output = Path(self.directory.name)

    def _run(self, labels, logits, reference, *, query_count, max_batches):
        args = SimpleNamespace(output=self.output, modes=["a8w8_row"], threads=1,
                               max_drop_pp=.5, max_batches=max_batches)
        graph = _Graph(labels, logits)

        def bundle(*_):
            return dict(params=SimpleNamespace(num_classes=2), state={}, config={"query_count": query_count},
                        reference=reference, provenance={"fixture": "in-memory"}, graph_repeats=[None])

        with patch.object(run, "load_task", side_effect=bundle), \
                patch.object(run, "build_model", side_effect=lambda *_: _Model()), \
                patch.object(run, "iter_batches", side_effect=lambda *_args, **_kwargs: iter([(0, 0, graph)])):
            run.run_task("cora_link", args, torch.device("cpu"))
        return args

    def test_positive_only_prefix_smoke_writes_null_auc_and_is_not_accepted_as_full(self):
        self._run(torch.tensor([1, 1]), torch.tensor([[0., 2.], [0., 3.]]),
                  {"correct": 3, "total": 4, "auc": .75}, query_count=4, max_batches=1)
        result = json.loads((self.output / "tasks/cora_link/results.json").read_text())
        self.assertFalse(result["full_test"])
        for row in result["rows"]:
            self.assertIsNone(row["auc"])
            self.assertIsNone(row["auc_drop_pp"])
            self.assertFalse(row["historical_fp32_matches"])
            self.assertFalse(row["within_threshold"])

    def test_full_evaluation_rejects_wrong_historical_baseline_before_saving_predictions(self):
        with self.assertRaisesRegex(ValueError, "historical baseline mismatch"):
            self._run(torch.tensor([0, 1]), torch.tensor([[2., 0.], [0., 2.]]),
                      {"correct": 1, "total": 2, "auc": 1.}, query_count=2, max_batches=0)
        self.assertFalse((self.output / "tasks/cora_link/results.json").exists())
        self.assertFalse((self.output / "tasks/cora_link/predictions.pt").exists())

    def test_resume_rejects_modified_predictions(self):
        kwargs = dict(labels=torch.tensor([0, 1]), logits=torch.tensor([[2., 0.], [0., 2.]]),
                      reference={"correct": 2, "total": 2, "auc": 1.}, query_count=2, max_batches=0)
        self._run(**kwargs)
        self._run(**kwargs)  # An identical completed result resumes successfully.
        prediction_path = self.output / "tasks/cora_link/predictions.pt"
        prediction_path.write_bytes(prediction_path.read_bytes() + b"modified")
        with self.assertRaisesRegex(ValueError, "Saved predictions changed"):
            self._run(**kwargs)

    def test_resume_rejects_a_changed_run_fingerprint(self):
        kwargs = dict(labels=torch.tensor([0, 1]), logits=torch.tensor([[2., 0.], [0., 2.]]),
                      reference={"correct": 2, "total": 2, "auc": 1.}, query_count=2, max_batches=0)
        self._run(**kwargs)
        kwargs["max_batches"] = 1
        with self.assertRaisesRegex(ValueError, "Run inputs/configuration changed"):
            self._run(**kwargs)


if __name__ == "__main__":
    unittest.main(verbosity=2)
