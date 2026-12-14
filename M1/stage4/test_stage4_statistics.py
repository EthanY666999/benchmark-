"""Regression checks for pairing, failure denominators and the E-b boundary."""

import unittest
from unittest.mock import patch

from select_items import NEI, REFUTES, SUPPORTS
import stage4_statistics as stats


class Stage4Statistics(unittest.TestCase):
    def test_natural_comparisons_count_failed_replies(self):
        rows = []
        models = ("m1", "m2")
        for source in range(6):
            for model in models:
                for number in range(30):
                    gold = (SUPPORTS, REFUTES, NEI)[number % 3]
                    replies = (None if gold == NEI else gold, SUPPORTS, NEI,
                               NEI if gold == NEI else SUPPORTS)
                    for (condition, variant), verdict in zip(stats.NATURAL_STATES, replies, strict=True):
                        rows.append({"model": model, "cluster_id": f"{source}:{number}", "dataset": str(source),
                                     "condition": condition, "prompt_variant": variant, "gold": gold, "verdict": verdict})
        with patch.object(stats, "RESAMPLES", 150):
            result = stats.analyze_d2(rows, models)
        model = result["models"]["m1"]
        self.assertTrue(model["D-a"] and model["D-b"])
        self.assertEqual(model["effects"]["H_claim_only_minus_evidence"]["estimate"], 1.0)
        self.assertEqual(model["effects"]["direction_on_gold_nei_evidence_minus_claim_only"]["estimate"], 0.0)
        self.assertEqual(model["effects"]["failure_on_gold_nei_evidence_minus_claim_only"]["estimate"], 1.0)

    def test_constructed_anchor_uses_all_paired_claims(self):
        rows = [{"model": "m", "cluster_id": f"c{i}", "dataset": "scifact", "original_gold": SUPPORTS,
                 "condition": state, "verdict": verdict}
                for i in range(40) for state, verdict in zip(stats.D3_STATES, (SUPPORTS, SUPPORTS, None), strict=True)]
        with patch.object(stats, "RESAMPLES", 150):
            result = stats.analyze_d3(rows, ("m",))["m"]
        self.assertTrue(result["D-c"])
        self.assertEqual(result["groups"]["pooled"]["OMIT-NEI"]["original_direction"]["denominator"], 40)
        self.assertIsNone(result["groups"]["pooled"]["complete_case_difference"]["estimate"])
        self.assertEqual(result["constructed_noise"][2]["identified_range"], [1.0, 1.0])

    def test_native_twenty_of_four_hundred_meets_exact_boundary(self):
        models = tuple(f"m{i}" for i in range(10))
        rows = []
        for m, model in enumerate(models):
            points = ((48, 280), (8, 148), (96, 368), (12, 160), (104, 380), (40, 280 if m < 7 else 264), (32, 260))
            for variant, (false_alarms, hits) in zip(stats.E_DEFINITIONS, points, strict=True):
                for i in range(400):
                    for state, bound in (("FULL", false_alarms), ("OMIT-NEI", hits)):
                        rows.append({"model": model, "cluster_id": f"c{i}", "prompt_variant": variant,
                                     "condition": state, "verdict": NEI if i < bound else SUPPORTS})
        with patch.object(stats, "RESAMPLES", 150), patch.object(stats, "fit_roc", return_value={}):
            result = stats.analyze_e(rows, models, [])
        self.assertEqual(result["E-b_models_meeting_threshold"], 7)
        self.assertTrue(result["E-b_passed"])
        self.assertTrue(all(row["E-a"]["delta_c"]["estimate"] > 0 for row in result["models"].values()))


if __name__ == "__main__":
    unittest.main()
