"""Offline fixtures for the Stage 3 Pro pilot. The HTTP performer is mocked."""

from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from m1_run import RunError, json_bytes, sha256
from m1_secondary import raw_stream
from stage3_2026_12 import gpt_siwc_run as runner
from stage3_2026_12.gpt_cli import objects


def recent(seconds=2):
    return (datetime.now(timezone.utc) - timedelta(seconds=seconds)).isoformat()


def model_result(*, effort="medium", model=runner.LIGHT, number=1, status=200, **changes):
    identity = f"resp_fixture_{number}"
    outcome = {"id": identity, "model": model, "status": "completed", "tools": [],
               "reasoning": {"effort": effort}, "usage": {"input_tokens": 20, "output_tokens": 8},
               "output": [{"type": "message", "role": "assistant", "status": "completed",
                           "content": [{"type": "output_text", "text": '{"verdict":"SUPPORTS"}'}]}], **changes}
    frames = [{"type": "response.created", "response": {"id": identity}},
              {"type": "response.completed", "response": outcome}]
    raw = b"".join(b"data: " + json_bytes(event) + b"\n\n" for event in frames)
    headers = {"Content-Type": "text/event-stream"}
    if status == 429:
        raw = b'{"error":{"code":"subscription_sharing_usage_limit_exceeded"}}'
        headers = {"Content-Type": "application/json"}
    return {"http_status": status, "http_headers": headers, "response_stream": raw_stream(raw),
            "latency_ms": 12.5, "outcome": "success", "returned_model": "untrusted-fixture-cache"}


class PilotTest(unittest.TestCase):
    def setUp(self):
        self.session = SimpleNamespace(identity="a" * 64, access="fixture-access-token",
                                       refresh="fixture-refresh-token", id_token="fixture-id-token",
                                       expires=time.time() + 360)
        self.catalog = {"app_name": "fixture app", "account_binding": self.session.identity,
                        "channel": runner.CHANNEL, "models": {model: {} for model in runner.EFFORTS},
                        "observed_at": recent()}
        self.evidence = {"account_binding": self.session.identity, "app_name": self.catalog["app_name"],
                         "plan": "Pro", "observed_in": "chatgpt_settings_usage", "observed_at": recent(3),
                         "verified_by": "fixture", "paid_credits_allowed": False, "app_usage_cap_percent": None}
        self.hash, self.code = "b" * 64, {"fixture-code": "d" * 64}
        self.record = runner.deployment_record(self.session, self.catalog, json_bytes(self.evidence),
                                               self.hash, self.code)
        self.plan = [{"request_id": f"gpt3-pilot-{i:05d}", "dispatch_index": i, "original_gold": "SUPPORTS",
                      "messages": [{"role": "system", "content": "System line.\n"},
                                   {"role": "user", "content": f"Claim {i}.\n"}]} for i in range(1, 16)]

    def test_billing_requires_pro_observation_and_nonpaid_control(self):
        for updates in ({"plan": "Plus"}, {"account_binding": "z" * 64}, {"app_name": "other"},
                        {"paid_credits_allowed": True}, {"paid_credits_allowed": None, "app_usage_cap_percent": 100},
                        {"paid_credits_allowed": False, "app_usage_cap_percent": 0}):
            with self.subTest(updates=updates), self.assertRaises(RunError):
                runner.verified_billing(json_bytes({**self.evidence, **updates}), self.session, self.catalog)
        cap = runner.verified_billing(json_bytes({**self.evidence, "paid_credits_allowed": None,
                                                  "app_usage_cap_percent": 30}), self.session, self.catalog)
        self.assertEqual(cap["app_usage_cap_percent"], 30)

    def test_exact_model_choices_and_efforts(self):
        models = runner.selected_models(self.session, self.catalog)
        self.assertEqual({key: row["reasoning_effort"] for key, row in models.items()},
                         {runner.LIGHT: "medium", runner.FLAGSHIP: "low"})
        guard = {**self.catalog, "models": {runner.LIGHT: {}, runner.REPLACEMENT: {}}}
        self.assertEqual(runner.selected_models(self.session, guard)[runner.REPLACEMENT]["reasoning_effort"], "low")
        with self.assertRaises(RunError):
            runner.selected_models(self.session, {**guard, "models": {runner.LIGHT: {}}})

    def test_code_manifest_includes_verified_protocol_and_sidecar(self):
        manifest = runner.code_hashes()
        self.assertIn(f"stage3_2026_12/{runner.PROTOCOL}", manifest)
        self.assertIn(f"stage3_2026_12/{runner.PROTOCOL_SUM}", manifest)

    def test_usage_snapshot_can_record_real_panel_unavailability(self):
        baseline = {"account_binding": self.session.identity, "app_name": self.catalog["app_name"],
                    "model": runner.LIGHT, "timing": "before", "observed_in": "chatgpt_settings_usage",
                    "observed_at": datetime.now(timezone.utc).isoformat(), "reading_status": "unavailable",
                    "reason": "No share-specific readout is visible"}
        runner.checked_usage_snapshot(baseline, self.record, runner.LIGHT)
        with self.assertRaises(RunError):
            runner.checked_usage_snapshot({**baseline, "reason": ""}, self.record, runner.LIGHT)

    def test_freeze_checksum_revalidation_and_nonreplacement(self):
        with TemporaryDirectory() as temporary:
            path = Path(temporary)
            sha = runner.freeze_deployment(self.record, path)
            with self.assertRaises(FileExistsError):
                runner.freeze_deployment(self.record, path)
            record, reload_sha = runner.load_deployment(path)
            self.assertEqual(sha, reload_sha)
            current = {**self.catalog, "observed_at": datetime.now(timezone.utc).isoformat()}
            runner.validate_deployment(record, self.session, current, json_bytes(self.evidence), self.hash, self.code)
            for candidate, code, billing, catalog in (
                ("f" * 64, self.code, self.evidence, current),
                (self.hash, {"different": "d" * 64}, self.evidence, current),
                (self.hash, self.code, {**self.evidence, "app_usage_cap_percent": 1}, current),
                (self.hash, self.code, self.evidence, {**current, "models": {runner.LIGHT: {}, runner.REPLACEMENT: {}}}),
            ):
                with self.subTest(candidate=candidate, catalog=catalog), self.assertRaises(RunError):
                    runner.validate_deployment(record, self.session, catalog, json_bytes(billing), candidate, code)
            (path / runner.DEPLOYMENT).write_bytes(b"{}")
            with self.assertRaises(RunError):
                runner.load_deployment(path)

    def test_one_model_dispatch_uses_exact_prompts_and_replays_without_resending(self):
        attempts = iter(range(1, 16))
        with TemporaryDirectory() as temporary, patch.object(
            runner, "perform", side_effect=lambda *_: model_result(number=next(attempts))
        ) as mock:
            stage = Path(temporary)
            args = (self.session, self.record, "c" * 64, runner.LIGHT, self.plan, None, 15)
            self.assertEqual(runner._dispatch_pilot(*args, stage=stage), 15)
            self.assertEqual(runner._dispatch_pilot(*args, stage=stage), 0)
            self.assertEqual(mock.call_count, 15)
            payload = mock.call_args_list[0].args[0]
            self.assertEqual(payload, {"model": runner.LIGHT, "instructions": "System line.\n",
                                       "input": [{"role": "user", "content": "Claim 1.\n"}],
                                       "store": False, "stream": True, "reasoning": {"effort": "medium"}})
            journal, = (stage / "gpt_siwc_pilot").glob("*.journal.jsonl")
            data = list(objects(journal.read_bytes()))
            self.assertEqual(len(data), 31)
            self.assertEqual(data[-1]["returned_model"], runner.LIGHT)
            self.assertEqual(data[-1]["response_id"], "resp_fixture_15")

    def test_receipt_stop_is_preserved_and_prevents_more_posts(self):
        for failure, expected in (
            (model_result(status=429), "quota_stop"),
            (model_result(usage=None), "invalid_sse"),
            (model_result(model=None), "model_unverified"),
            (model_result(tools=[{"type": "web_search"}]), "tool_output"),
        ):
            with self.subTest(expected=expected), TemporaryDirectory() as temporary, patch.object(
                runner, "perform", return_value=failure
            ) as mock:
                stage = Path(temporary)
                args = (self.session, self.record, "c" * 64, runner.LIGHT, self.plan, None, 15)
                with self.assertRaisesRegex(RunError, expected):
                    runner._dispatch_pilot(*args, stage=stage)
                with self.assertRaisesRegex(RunError, "prior pilot stop"):
                    runner._dispatch_pilot(*args, stage=stage)
                self.assertEqual(mock.call_count, 1)
                journal, = (stage / "gpt_siwc_pilot").glob("*.journal.jsonl")
                records = list(objects(journal.read_bytes()))
                self.assertEqual(records[-1]["outcome"], expected)
                self.assertEqual(records[-1]["terminal"], expected != "quota_stop")

    def test_frozen_labels_and_hash_cannot_override_unverified_paid_fallback(self):
        denied = json_bytes({**self.evidence, "paid_credits_allowed": True})
        supposed_freeze = {**self.record, "billing_evidence_sha256": sha256(denied)}
        live = {**self.catalog, "observed_at": datetime.now(timezone.utc).isoformat()}
        with TemporaryDirectory() as temporary, patch.object(runner, "perform") as performer, \
                patch.object(runner, "load_deployment", return_value=(supposed_freeze, "c" * 64)), \
                patch.object(runner, "frozen_plan", return_value=(self.plan, self.hash)), \
                patch.object(runner, "code_hashes", return_value=self.code), \
                patch("stage3_2026_12.gpt_siwc_login.authorized_session",
                      return_value=nullcontext((self.session, live))):
            path = Path(temporary) / "billing.json"
            path.write_bytes(denied)
            with self.assertRaisesRegex(RunError, "prevents paid credits"):
                runner.run_authorized("run-pilot", path, model=runner.LIGHT)
            performer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
