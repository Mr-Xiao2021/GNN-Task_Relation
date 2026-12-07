import unittest

import numpy as np

from fusion import coordinate_search, fusion_scores


def make_metrics(correct, count=100, loss=0.5, policy="policy"):
    return {"correct": correct, "query_count": count, "accuracy": correct/count,
            "accuracy_pct": 100*correct/count, "loss": loss, "policy_sha256": policy}


class FusionTests(unittest.TestCase):
    def test_structure_monotonicity_and_distance_decay(self):
        desc = {"global_degree": [0, 10, 0, 0, 0], "local_degree": [0, 0, 10, 0, 0],
                "step": [1, 1, 1, 2, 3]}
        scores = fusion_scores(desc, 10, 10, 0.3, 0.5)
        np.testing.assert_allclose(scores[:3], [1, 1.3, 1.7])
        self.assertGreater(scores[0], scores[3])
        self.assertGreater(scores[3], scores[4])
        self.assertLess(fusion_scores(desc, 10, 10, 0.3, 1)[4], scores[4])

    def test_zero_degree_unreachable_fixed_scales_and_immutability(self):
        desc = {"global_degree": np.array([0., 2., 8.]),
                "local_degree": np.array([0., 4., 2.]), "step": np.array([1, 0, 2])}
        before = {key: value.copy() for key,value in desc.items()}
        result = fusion_scores(desc, 0, 2, 0.5, 1)
        self.assertEqual(result.dtype, np.float64)
        np.testing.assert_allclose(result, [1., 0., 2.75])
        for key in desc:
            np.testing.assert_array_equal(desc[key], before[key])

    def test_parameter_and_data_bounds(self):
        desc = {"global_degree": [1], "local_degree": [1], "step": [1]}
        for wg, ws in [(0., .5), (1., .5), (.5, 0.), (.5, 1.1), (np.nan,.5)]:
            with self.assertRaises(ValueError):
                fusion_scores(desc, 1, 1, wg, ws)
        for bad in [{**desc, "step": [1.5]}, {**desc, "global_degree": [-1]},
                    {**desc, "local_degree": [1,2]}, {**desc, "step": [np.inf]}]:
            with self.assertRaises(ValueError):
                fusion_scores(bad, 1, 1, .5, .5)

    def test_plateau_retains_initial_even_with_lower_losses(self):
        calls = []
        def evaluate(wg, ws):
            calls.append((wg,ws))
            return make_metrics(60, loss=wg+ws, policy=f"{wg}/{ws}")
        fitted, trace = coordinate_search(evaluate)
        self.assertEqual(fitted["weights"], [.5,.5,.5])
        self.assertEqual(fitted["accepted_moves"], 0)
        self.assertEqual(len(calls), 13)
        self.assertEqual(len(trace), 13)
        self.assertTrue(all(not row["accepted"] for row in trace))
        self.assertEqual(fitted["search_steps"], [.1,.05,.025])

    def test_fixed_order_for_equal_improving_candidates_and_memo(self):
        calls = []
        def evaluate(wg, ws):
            calls.append((wg,ws))
            correct = 61 if (wg,ws) in [(0.4,0.5),(0.6,0.5)] else 60
            # Prefer neither smaller loss nor the positive-direction candidate.
            return make_metrics(correct, loss=0.1 if wg>.5 else 0.9, policy=f"{wg}/{ws}")
        fitted, trace = coordinate_search(evaluate)
        self.assertEqual(fitted["weights"], [.4,.6,.5])
        self.assertEqual(fitted["accepted_moves"], 1)
        self.assertEqual(len(calls), len(set(calls)))
        self.assertEqual(len(calls), fitted["evaluations"])
        self.assertTrue(any(row["cached"] for row in trace))
        self.assertEqual([r["direction"] for r in trace if r["accepted"]], ["global_minus"])

    def test_boundary_search_and_clipped_self_neighbors(self):
        calls = []
        def evaluate(wg,ws):
            calls.append((wg,ws))
            correct = int(round(40*wg + 40*ws))
            return make_metrics(correct, policy=f"{wg}/{ws}")
        fitted, trace = coordinate_search(evaluate)
        np.testing.assert_allclose(fitted["weights"], [.9,.1,1.])
        self.assertTrue(fitted["terminated"])
        self.assertTrue(all(.1<=wg<=.9 and .1<=ws<=1 for wg,ws in calls))
        self.assertEqual(len(calls), len(set(calls)))
        self.assertTrue(all(row["correct_gain"]>0 for row in trace if row["accepted"]))
        self.assertLessEqual(fitted["accepted_moves"],100)

    def test_finer_step_can_improve_after_coarse_plateau(self):
        def evaluate(wg,ws):
            return make_metrics(61 if (wg,ws)==(.55,.5) else 60, policy=f"{wg}/{ws}")
        fitted, trace = coordinate_search(evaluate)
        np.testing.assert_allclose(fitted["weights"], [.55,.45,.5])
        accepted = [row for row in trace if row["accepted"]]
        self.assertEqual(len(accepted),1)
        self.assertEqual(accepted[0]["step_size"],.05)

    def test_mismatched_or_inconsistent_validation_results_fail(self):
        calls = [0]
        def mismatch(wg,ws):
            calls[0]+=1
            return make_metrics(60, count=100 if calls[0]==1 else 101)
        with self.assertRaises(ValueError):
            coordinate_search(mismatch)
        def inconsistent(wg,ws):
            return {**make_metrics(60), "accuracy": .7}
        with self.assertRaises(ValueError):
            coordinate_search(inconsistent)


if __name__ == '__main__':
    unittest.main()
