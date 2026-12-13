import json
import math
import unittest

import numpy as np

from m1_stats import (
    NEI, REFUTES, SUPPORTS, StatsError, _rank_comparison, analyze, holm, pilot_summary, sdt,
)


class StatsTests(unittest.TestCase):
    def test_loglinear_applies_to_all_four_cells_and_raw_rates_are_retained(self):
        result = sdt(0, 10, 4, 10)
        self.assertEqual(0.0, result["hit_rate"])
        self.assertEqual(0.4, result["false_alarm_rate"])
        self.assertTrue(result["loglinear_corrected"])
        from statistics import NormalDist
        normal = NormalDist()
        zh, zf = normal.inv_cdf(0.5 / 11), normal.inv_cdf(4.5 / 11)
        self.assertAlmostEqual(zh - zf, result["d_prime"])
        self.assertAlmostEqual(-0.5 * (zh + zf), result["criterion"])
        regular = sdt(8, 10, 2, 10)
        self.assertFalse(regular["loglinear_corrected"])
        self.assertAlmostEqual(0, regular["criterion"])
        self.assertIsNone(sdt(0, 0, 2, 10)["d_prime"])

    def test_ties_remain_in_all_pairs_denominator_and_use_tau_b(self):
        x = np.array([[1, 1, 0], [1, 1, 0], [1, 1, 0]])
        y = np.array([[1, 0, 2], [1, 0, 2], [1, 0, 2]])
        summary = _rank_comparison(x, y, 0.05)
        self.assertEqual(2, summary["comparable_pair_count"])
        self.assertEqual(2 / 3, summary["inversion_fraction_all_pairs"]["estimate"])
        self.assertEqual(1, summary["inversion_fraction_untied_pairs"]["estimate"])
        self.assertAlmostEqual(-2 / math.sqrt(6), summary["kendall_tau_b"]["estimate"])

    def test_holm_counts_unestimable_hypotheses_in_preplanned_family(self):
        self.assertEqual({"x": 0.03, "y": 0.08, "z": None}, holm({"x": 0.01, "y": 0.04, "z": None}))

    @staticmethod
    def fixture(group_size=12):
        rows = []

        def add(model, index, condition, verdict, *, variant="base", dataset="paired", gold=SUPPORTS,
                repeat=0, page=True):
            rows.append({
                "request_id": str(len(rows) + 1), "model": model, "item_id": str(index),
                "cluster_id": f"{dataset}-{index}", "source_page": f"{dataset}-{index // 2}" if page else None,
                "dataset": dataset, "condition": condition, "prompt_variant": variant,
                "gold": gold, "original_gold": SUPPORTS if condition != "NATURAL" else gold,
                "repeat": repeat, "verdict": verdict,
            })

        models = ("a", "b", "c")
        for model_index, model in enumerate(models):
            for index in range(group_size):
                modulo = index % 12
                add(model, index, "FULL", NEI if modulo < 1 + model_index else SUPPORTS)
                verdict = NEI if modulo < 5 + model_index else SUPPORTS if modulo < 10 else REFUTES
                if model_index == 0 and index == 11:
                    verdict = None
                if model_index != 2 or index != group_size - 1:
                    add(model, index, "OMIT-NEI", verdict, gold=NEI)
                add(model, index, "CLAIM-ONLY", SUPPORTS if index % 2 == 0 else REFUTES)
                for variant, hits, false_alarms in (("strict", 6, 2), ("loose", 10, 6),
                                                     ("paraphrase_a", 7, 3), ("paraphrase_b", 7, 3)):
                    add(model, index, "FULL", NEI if modulo < false_alarms else SUPPORTS, variant=variant)
                    add(model, index, "OMIT-NEI", NEI if modulo < hits else SUPPORTS, variant=variant, gold=NEI)
                if modulo == 0:
                    add(model, index, "FULL", NEI, repeat=1)
            for dataset, n in (("small", 6), ("large", 30)):
                for index in range(n):
                    gold = (SUPPORTS, REFUTES, NEI)[index % 3]
                    verdict = gold if (index % 3 != 2 or model_index == 0 or
                                       (model_index == 1 and dataset == "large")) else SUPPORTS
                    add(model, index, "NATURAL", verdict, dataset=dataset, gold=gold,
                        page=dataset == "large")
            add(model, group_size + 1, "FULL", SUPPORTS)
            add(model, group_size + 1, "OMIT-EI", SUPPORTS)
        return rows

    def test_common_panels_shared_clusters_missing_vs_failed_and_natural_balance(self):
        rows = self.fixture()
        result = analyze(rows, resamples=100, seed=123)
        primary = result["primary"]
        self.assertEqual(11, primary["paired_items"])
        self.assertEqual(36, primary["natural_items"])
        self.assertEqual(11, primary["models"]["a"]["positives"])
        self.assertEqual(0.5, primary["models"]["b"]["intervals"]["natural_recall"]["estimate"])
        self.assertAlmostEqual(10 / 12, primary["models"]["b"]["natural_pooled"]["recall"])
        self.assertEqual(30, result["sensitivity"]["by_source_page"]["natural_items"])
        self.assertEqual(1.0, result["robustness_point_estimates"]["a"]["replication"]["agreement"])
        self.assertEqual(1, result["robustness_point_estimates"]["a"]["placebo"]["omit_ei"]["n"])
        self.assertEqual(result, analyze(list(reversed(rows)), resamples=100, seed=123))
        json.dumps(result, allow_nan=False)

    def test_h2_retention_h3_paired_metrics_and_parse_sensitive_pilot(self):
        rows = self.fixture(group_size=24)
        result = analyze(rows, resamples=100, seed=123)
        h2 = result["H2"]["strata"]["OMIT-NEI"]["ALL"]["pooled"]
        self.assertEqual(71, h2["trials"])
        self.assertEqual(1, h2["parse_failures"])
        self.assertAlmostEqual(h2["support_errors"] / h2["directional_errors"],
                               h2["original_label_retention_among_directional_errors"]["estimate"])
        strict = result["H3"]["strict_minus_loose"]
        self.assertEqual(24, strict["paired_items"])
        self.assertGreater(strict["equal_model_mean"]["criterion"]["estimate"], 0)
        self.assertAlmostEqual(0, strict["equal_model_mean"]["d_prime"]["estimate"])
        paraphrase = result["H3"]["paraphrase_a_minus_b"]
        self.assertEqual(0, paraphrase["equal_model_mean"]["criterion"]["estimate"])
        self.assertEqual(0, paraphrase["equal_model_mean"]["d_prime"]["estimate"])
        self.assertLess(paraphrase["p_d_prime_equivalence_all_models"], 0.02)
        sensitivity = result["sensitivity"]["excluding_parse_failures"]["ranking"]["models"]["a"]
        self.assertEqual(23, result["primary"]["models"]["a"]["positives"])
        self.assertEqual(22, sensitivity["positives"])
        pilot = pilot_summary(rows, resamples=100)
        self.assertEqual(1, pilot["models"]["a"]["conditions"]["OMIT-NEI"]["parse_failures"])
        self.assertGreater(pilot["models"]["a"]["omit_nei_minus_omit_ei_rate"]["estimate"], 0)
        spread = pilot["criterion_spread"]
        self.assertEqual(23, spread["paired_items"])
        self.assertEqual("a", spread["highest_model"])
        self.assertIsNotNone(spread["highest_minus_lowest"]["interval"])
        self.assertEqual(23, result["H3"]["base_prompt_on_common_h3_items"]["paired_items"])

    def test_effort_is_matched_separately_and_full_parse_failure_can_count_as_false_alarm(self):
        rows = self.fixture()
        for row in rows:
            row["block"] = "repeat" if row["repeat"] else ("main" if row["prompt_variant"] == "base" else "h3")
            if row["model"] == "a" and row["item_id"] == "6" and row["condition"] == "FULL" and row["block"] == "main":
                row["verdict"] = None
        effort = [{**row, "request_id": "e" + row["request_id"], "block": "effort",
                   "verdict": NEI if row["condition"] == "OMIT-NEI" else SUPPORTS}
                  for row in rows if row["model"] in ("a", "b") and row["block"] == "main"
                  and row["condition"] in ("FULL", "OMIT-NEI") and int(row["item_id"]) < 8]
        result = analyze(rows, effort_rows=effort, resamples=100)
        alternative = result["sensitivity"]["alternative_reasoning_effort_minus_baseline"]
        self.assertEqual(8, alternative["paired_items"])
        self.assertEqual(["a", "b"], list(alternative["models"]))
        a_d_prime = alternative["models"]["a"]["variants"]
        self.assertGreater(a_d_prime["alternative_effort"]["d_prime"], a_d_prime["baseline_effort"]["d_prime"])
        base = result["primary"]["models"]["a"]
        conservative = result["sensitivity"]["parse_failures_as_wrong_sdt"]["ranking"]["models"]["a"]
        self.assertEqual(base["false_alarms"] + 1, conservative["false_alarms"])
        self.assertEqual(base["hit_rate"], conservative["hit_rate"])
        self.assertEqual(base["negatives"], conservative["negatives"])
        self.assertLess(result["parse_quality_by_block"]["main"]["a"]["success_rate"], 1.0)
        self.assertEqual(1.0, result["parse_quality_by_block"]["h3"]["a"]["success_rate"])

    def test_paraphrases_agreeing_with_each_other_do_not_hide_shared_base_shift(self):
        rows = self.fixture(group_size=72)
        for row in rows:
            if row["prompt_variant"] in ("paraphrase_a", "paraphrase_b"):
                row["verdict"] = NEI
        result = analyze(rows, resamples=250)
        h3 = result["H3"]
        variants = [h3[key] for key in ("paraphrase_a_minus_b", "paraphrase_a_minus_base", "paraphrase_b_minus_base")]
        self.assertTrue(all(comparison["paired_items"] == 71 for comparison in variants))
        self.assertLess(variants[0]["p_criterion_equivalence_all_models"], 0.01)
        self.assertGreater(variants[1]["p_criterion_equivalence_all_models"], 0.9)
        self.assertGreater(variants[2]["p_criterion_equivalence_all_models"], 0.9)
        criterion = result["confirmatory_p_values"]["H3_criterion_paraphrase_equivalence"]
        self.assertEqual(max(comparison["p_criterion_equivalence_all_models"] for comparison in variants),
                         criterion["unadjusted"])
        self.assertEqual(5, len(result["confirmatory_p_values"]))
        self.assertNotEqual("成立", h3["conclusion"])

    def test_missing_planned_endpoint_is_distinct_from_a_failed_call(self):
        rows = self.fixture()
        result = analyze(rows, models=["a", "b", "c", "unrun"], resamples=20)
        self.assertFalse(result["primary"]["available"])
        self.assertIsNone(result["parse_quality"]["unrun"]["success_rate"])
        self.assertEqual("无法判断", result["H1_conclusion"])
        with self.assertRaisesRegex(StatsError, "duplicate request_id"):
            analyze(rows + rows[:1], resamples=20)


if __name__ == "__main__":
    unittest.main()
