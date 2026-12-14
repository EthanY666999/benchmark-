"""Synthetic tests only. No GPT journals, network requests or result files."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from gpt_analysis import (
    AuditedAttempt, AuditedRun, AnalysisError, CLAIM, FULL, NEI, OMIT,
    dosage_statistics, natural_statistics, panel_statistics, render_markdown, replay_formal,
    rule_digest, score_attempt, score_audited_runs,
)
from m1_stats import REFUTES, SUPPORTS, holm, sdt


def row(number, condition, variant="base", response=None):
    return {
        "request_id": f"{number}-{condition}-{variant}",
        "repeat": 0,
        "dataset": "synthetic",
        "item_id": f"item-{number}",
        "cluster_id": f"claim-{number // 2}",
        "source_page": None,
        "prompt_variant": variant,
        "condition": condition,
        "gold": SUPPORTS if condition == FULL else NEI,
        "original_gold": SUPPORTS,
        "block": "synthetic",
        "source_record": number + 1,
        "verdict": response,
    }


class AuditTest(unittest.TestCase):
    def setUp(self):
        self.plan = [row(0, OMIT)]
        self.candidate = "a" * 64
        self.deployment = "b" * 64
        self.replies = [
            AuditedAttempt(self.plan[0]["request_id"], model, returned, "success", '{"verdict":"SUPPORTS"}')
            for model, returned in (("model-a", "returned-a"), ("model-b", "returned-b"))
        ]
        self.runs = tuple(
            AuditedRun("minimum", self.candidate, self.deployment, "synthetic", attempt.requested_model,
                       attempt.returned_model, str(index) * 64, (attempt,))
            for index, attempt in enumerate(self.replies)
        )

    def test_reuses_first_round_strict_parser(self):
        attempt = self.replies[0]
        for text, expected in [
            ('{"verdict":"NOT_ENOUGH_INFO"}', (NEI, None)),
            ('{"verdict":"SUPPORTS","verdict":"REFUTES"}', (None, "invalid_json_output")),
            ('{"verdict":"SUPPORTS","extra":null}', (None, "invalid_verdict_schema")),
            ('```json\n{"verdict":"REFUTES"}\n```', (None, "invalid_json_output")),
        ]:
            self.assertEqual(score_attempt(replace(attempt, model_reply=text), "model-a", "returned-a"), expected)

    def test_failure_is_distinct_from_missing_verification(self):
        attempt = self.replies[0]
        self.assertEqual(
            score_attempt(replace(attempt, returned_model=None, model_reply=None, outcome="transport_failure"),
                          "model-a", "returned-a"),
            (None, "transport_failure"),
        )
        for changed in (
            dict(returned_model=None), dict(returned_model="model-a"),
            dict(model_reply=None, outcome="tool_detected"), dict(model_reply=None, outcome="model_unverified"),
        ):
            with self.subTest(changed=changed), self.assertRaises(AnalysisError):
                score_attempt(replace(attempt, **changed), "model-a", "returned-a")

    def test_two_complete_bound_runs(self):
        scores = score_audited_runs(self.plan, "minimum", self.candidate, self.runs)
        self.assertEqual(scores["model-b"][0]["verdict"], SUPPORTS)
        self.assertEqual(scores["model-b"][0]["returned_model"], "returned-b")
        for bad_run in (
            replace(self.runs[1], candidate_sha256="e" * 64),
            replace(self.runs[1], deployment_sha256="e" * 64),
            replace(self.runs[1], attempts=()),
            replace(self.runs[1], expected_returned_model="returned-a"),
            replace(self.runs[1], attempts=(replace(self.replies[1], request_id="unknown"),)),
        ):
            with self.subTest(bad_run=bad_run), self.assertRaises(AnalysisError):
                score_audited_runs(self.plan, "minimum", self.candidate, (self.runs[0], bad_run))

    def test_pilot_cannot_enter_formal_workflow(self):
        with self.assertRaisesRegex(AnalysisError, "Pilot data"):
            replay_formal("pilot", ())

    def test_snapshot_verification_rejects_changes(self):
        checked = rule_digest()
        self.assertEqual(len(checked), 64)
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "GPT_ANALYSIS_RULES.md").write_text("changed")
            (root / "GPT_ANALYSIS_RULES.sha256").write_text(f"{checked}  GPT_ANALYSIS_RULES.md\n")
            with self.assertRaisesRegex(AnalysisError, "snapshot hash"):
                rule_digest(root)


class AnalysisTest(unittest.TestCase):
    def test_matched_g1_g2_g3_with_failures_and_endpoint_correction(self):
        rows = []
        for number in range(40):
            rows.extend((
                row(number, CLAIM, response=None if number < 2 else NEI),
                row(number, OMIT, response=SUPPORTS if number % 2 == 0 else REFUTES if number == 1 else NEI),
                row(number, FULL, response=SUPPORTS),
                row(number, OMIT, "strict", SUPPORTS),
                row(number, FULL, "strict", SUPPORTS),
                row(number, OMIT, "loose", NEI),
                row(number, FULL, "loose", NEI if number % 2 == 0 else SUPPORTS),
            ))
        result = panel_statistics(rows, {item["cluster_id"] for item in rows}, with_interventions=True, resamples=300)
        self.assertTrue(result["g1"]["pass"])
        self.assertEqual(result["g1"]["omit_minus_claim_anchoring"]["estimate"], 0.5)
        self.assertEqual(result["g1"]["both_parsed_items"], 38)
        self.assertEqual(result["g1"]["both_parsed_omit_minus_claim"]["estimate"], 19 / 38)
        self.assertEqual(result["g1"]["conditions"][CLAIM]["failure"]["numerator"], 2)
        self.assertTrue(result["g2"]["pass"])
        self.assertEqual(result["g2"]["retention_given_directional"]["estimate"], 20 / 21)
        self.assertTrue(result["sdt"]["strict"]["loglinear_corrected"])
        self.assertEqual(result["sdt"]["strict"]["criterion"], sdt(0, 40, 0, 40)["criterion"])
        self.assertGreater(result["g3"]["criterion_strict_minus_loose"]["interval"][0], 0)
        p = result["g3"]["p_one_sided"]
        self.assertAlmostEqual(holm({"a": p, "b": p})["a"], 2 / 301)

    def test_undefined_directional_denominator_is_not_passed(self):
        panel = [
            row(number, condition, response=NEI)
            for number in range(6) for condition in (OMIT, CLAIM, FULL)
        ]
        result = panel_statistics(panel, {item["cluster_id"] for item in panel}, with_interventions=False,
                                  resamples=20)
        self.assertIsNone(result["g2"]["pass"])
        self.assertEqual(result["g2"]["retention_given_directional"]["denominator"], 0)
        self.assertFalse(result["g1"]["pass"])

    def test_dose_uses_joint_regressors_and_keeps_failure_as_zero(self):
        records, items = [], []
        for i in range(36):
            y = i % 2
            record = row(i, OMIT, response=SUPPORTS if y else None)
            records.append(record)
            items.append({**record, "omission_type": "synthetic", "deleted_words": (i // 2) % 3,
                          "retained_fraction": 0.2 + 0.2 * y})
        result = dosage_statistics(items, records, {item["cluster_id"] for item in items}, resamples=40)
        slopes = result["overall"]["joint_slopes"]
        self.assertTrue(result["overall"]["retained_fraction_positive"])
        self.assertAlmostEqual(slopes["retained_fraction_per_10pp"]["estimate"], 0.5)
        self.assertAlmostEqual(slopes["log2_one_plus_deleted_words"]["estimate"], 0)

    def test_natural_descriptions_use_all_requests(self):
        rows = [row(i, "NATURAL", response=NEI if i < 4 else None) for i in range(6)]
        natural = natural_statistics(rows, {item["cluster_id"] for item in rows}, resamples=20)
        self.assertEqual(natural["accuracy"]["estimate"], 4 / 6)
        self.assertEqual(natural["recall_by_gold"][NEI]["denominator"], 6)
        self.assertIsNone(natural["recall_by_gold"][REFUTES]["estimate"])

    def test_markdown_renders_distinct_formal_and_comparator_tables(self):
        panel = []
        for i in range(8):
            panel.extend((
                row(i, OMIT, response=SUPPORTS), row(i, CLAIM, response=NEI), row(i, FULL, response=SUPPORTS),
                row(i, OMIT, "strict", SUPPORTS), row(i, FULL, "strict", SUPPORTS),
                row(i, OMIT, "loose", NEI), row(i, FULL, "loose", NEI),
            ))
        clusters = {item["cluster_id"] for item in panel}
        model = panel_statistics(panel, clusters, with_interventions=True, resamples=30)
        doses = [{**item, "retained_fraction": i / 10, "deleted_words": i % 3, "omission_type": "synthetic"}
                 for i, item in enumerate(panel[::7])]
        model["g4_exploratory"] = dosage_statistics(doses, panel, clusters, resamples=30)
        model["g3"].update({"pass": False, "p_holm": 0.08})
        model["natural_descriptive"], model["terminal_failures"] = None, {}
        comparator = {"anchoring": model["g1"]["conditions"][OMIT]["anchoring"], **model["sdt"]["cohort_base"]}
        report = render_markdown({
            "gpt": {"synthetic_model": model}, "g1_g3_confirmed_both": False, "tier": "minimum",
            "channel": "synthetic_channel", "bootstrap_clusters": 4, "bootstrap_resamples": 30,
            "model_return_id": {"synthetic_model": "synthetic_returned"},
            "matched_comparison_items_per_model": 8, "first_round_channel": "synthetic_comparator",
            "first_round_comparator": {"synthetic_reference": comparator},
        })
        self.assertIn("**未建立**", report)
        self.assertIn("| synthetic_model | synthetic_returned |", report)
        self.assertIn("| synthetic_reference | synthetic_comparator |", report)


if __name__ == "__main__":
    unittest.main()
