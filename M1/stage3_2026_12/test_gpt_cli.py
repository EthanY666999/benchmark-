import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import gpt_cli as runner


MATCH_LOG = (b"2026-12-13T18:41:17.869592Z  INFO codex_core::session: "
             b"server reported model gpt-6.1-sol (matches requested model)\n")
MISMATCH_LOG = (b"2026-12-13T18:41:17.909728Z  WARN codex_core::session: "
                b"server reported model gpt-6.2-sol while requested model was gpt-6.1-sol\n")


def events(*rows):
    return b"".join(runner.json_bytes(row) + b"\n" for row in rows)


def clean_answer(reply='{"verdict":"SUPPORTS"}'):
    return events(
        {"type": "thread.started", "thread_id": "mock-thread"},
        {"type": "turn.started"},
        {"type": "item.completed", "item": {"id": "item-1", "type": "agent_message", "text": reply}},
        {"type": "turn.completed", "usage": {"input_tokens": 10, "output_tokens": 5}},
    )


def journal_records():
    plan = [
        {"request_id": f"row-{index}", "messages": [{"role": "user", "content": f"example-{index}"}]}
        for index in (1, 2)
    ]
    model = "gpt-6-luna"
    digest = runner.sha256(events(*plan))
    header = {"event": "run_header", "schema_version": 1, "channel": "codex-cli", "phase": "pilot",
              "model": model, "input_sha256": digest}
    submitted = {"model": model, "messages": plan[0]["messages"]}
    started = {"event": "attempt_started", "request_id": "row-1", "requested_model": model, "attempt": 1,
               "started_at": "2026-12-14T00:00:00+08:00", "request_payload": submitted,
               "request_sha256": runner.sha256(runner.json_bytes(submitted))}
    result = runner.inspect_streams(b"", b"usage limit reached", 1)
    finished = {**started, **result, "event": "attempt_finished", "terminal": True,
                "ended_at": "2026-12-14T00:00:01+08:00", "latency_ms": 800}
    return plan, digest, header, started, finished


class GPTGuardTests(unittest.TestCase):
    def test_command_holds_isolation_flags_and_forces_chatgpt(self):
        cmd = runner.command("codex", "gpt-6-luna", Path("/tmp/m1-empty"), "Exact instruction\nSecond line")
        for flag in ("--no-daemon", "--ephemeral", "--ignore-user-config", "--ignore-rules", "--json",
                     'forced_login_method="chatgpt"', 'web_search="disabled"', "features.apps=false"):
            self.assertIn(flag, cmd)
        self.assertEqual(cmd[cmd.index("--sandbox") + 1], "read-only")
        self.assertEqual(cmd[cmd.index("--ask-for-approval") + 1], "never")
        self.assertIn('developer_instructions="Exact instruction\\nSecond line"', cmd)
        self.assertEqual(cmd[-1], "-")

    def test_environment_excludes_credentials_and_provider_overrides(self):
        with patch.dict(os.environ, {"OPENAI_API_KEY": "mock", "CODEX_API_KEY": "mock",
                                     "OPENAI_BASE_URL": "mock", "CODEX_HOME": "mock"}):
            env = runner.clean_env()
        for name in ("OPENAI_API_KEY", "CODEX_API_KEY", "OPENAI_BASE_URL", "CODEX_HOME"):
            self.assertNotIn(name, env)

    def test_live_attempt_fails_before_starting_process(self):
        with patch.object(runner.subprocess, "Popen") as process:
            with self.assertRaisesRegex(runner.GateError, "no per-response returned model field"):
                runner.run_attempt("codex", {}, "gpt-6-luna", 1)
        process.assert_not_called()

    def test_unverified_response_retains_metadata_but_has_no_returned_model(self):
        receipt = runner.inspect_streams(clean_answer(), b"", 0)
        self.assertEqual(receipt["outcome"], "model_unverified")
        self.assertEqual(receipt["unverified_verdict"], "SUPPORTS")
        self.assertIsNone(receipt["returned_model"])
        self.assertFalse(receipt["tools_verified"])
        self.assertEqual(receipt["usage"]["output_tokens"], 5)

    def test_events_cannot_claim_a_returned_model(self):
        stdout = clean_answer().replace(b'"input_tokens":10', b'"input_tokens":10,"model":"gpt-6-luna"')
        receipt = runner.inspect_streams(stdout, b"", 0)
        self.assertEqual(receipt["outcome"], "model_unverified")
        self.assertIsNone(receipt["returned_model"])

    def test_matching_stderr_is_diagnostic_and_cannot_verify_returned_model(self):
        unrelated = b"2026-12-13T18:41:17.900000Z  INFO codex_core::session: shut down\n"
        receipt = runner.inspect_streams(clean_answer(), MATCH_LOG + unrelated, 0, requested_model="gpt-6.1-sol")
        self.assertEqual(receipt["stderr_model_diagnostic"], {
            "status": "match", "server_reported_model": "gpt-6.1-sol", "candidate_lines": 1,
        })
        self.assertIsNone(receipt["returned_model"])
        self.assertEqual(receipt["outcome"], "model_unverified")

    def test_missing_stderr_remains_absent_even_if_agent_repeats_the_log_line(self):
        receipt = runner.inspect_streams(clean_answer(MATCH_LOG.decode("ascii")), b"", 0,
                                        requested_model="gpt-6.1-sol")
        self.assertEqual(receipt["stderr_model_diagnostic"], {
            "status": "absent", "server_reported_model": None, "candidate_lines": 0,
        })
        self.assertIsNone(receipt["returned_model"])

    def test_rerouted_stderr_exposes_diagnostic_even_when_cli_emits_an_error_item(self):
        event = {"type": "item.completed", "item": {"id": "item-2", "type": "error",
                 "message": "model rerouted: gpt-6.1-sol -> gpt-6.2-sol"}}
        receipt = runner.inspect_streams(clean_answer() + events(event), MISMATCH_LOG, 0,
                                        requested_model="gpt-6.1-sol")
        self.assertEqual(receipt["stderr_model_diagnostic"], {
            "status": "mismatch", "server_reported_model": "gpt-6.2-sol", "candidate_lines": 1,
        })
        self.assertIsNone(receipt["returned_model"])
        self.assertEqual(receipt["outcome"], "tools_unverified")

    def test_stderr_diagnostic_rejects_repeated_malformed_and_inconsistent_lines(self):
        cases = (
            (MATCH_LOG + MATCH_LOG, "gpt-6.1-sol", "repeated"),
            (MATCH_LOG + MISMATCH_LOG, "gpt-6.1-sol", "repeated"),
            (b"arbitrary prefix " + MATCH_LOG, "gpt-6.1-sol", "malformed"),
            (MATCH_LOG[:-1], "gpt-6.1-sol", "malformed"),
            (MATCH_LOG.replace(b"18:41:17", b"29:00:00"), "gpt-6.1-sol", "malformed"),
            (MATCH_LOG, "gpt-6.2-sol", "inconsistent"),
            (MISMATCH_LOG, "gpt-6.2-sol", "inconsistent"),
        )
        for stderr, model, expected in cases:
            with self.subTest(stderr=stderr, model=model):
                diagnostic = runner.stderr_model_diagnostic(stderr, model)
                self.assertEqual(diagnostic["status"], expected)
                self.assertIsNone(diagnostic["server_reported_model"])

    def test_strict_verdict_rejects_wrappers_duplicates_unknown_values_and_extra_keys(self):
        self.assertEqual(runner.strict_verdict(' {"verdict":"NOT_ENOUGH_INFO"}\n'), ("NOT_ENOUGH_INFO", None))
        for reply in ('```json\n{"verdict":"SUPPORTS"}\n```', '{"verdict":"REFUTES","verdict":"SUPPORTS"}',
                      '{"verdict":["SUPPORTS"]}', '{"verdict":"supports"}', '{"verdict":"SUPPORTS","x":1}'):
            with self.subTest(reply=reply):
                self.assertIsNone(runner.strict_verdict(reply)[0])

    def test_audit_rejects_tools_unknown_events_and_malformed_streams(self):
        cases = (
            ({"type": "item.started", "item": {"type": "command_execution"}}, "tools_used"),
            ({"type": "item.updated", "item": {"type": "web_search"}}, "tools_used"),
            ({"type": "item.completed", "item": {"type": "mcp_tool_call"}}, "tools_used"),
            ({"type": "item.completed", "item": {"type": "unknown"}}, "tools_unverified"),
            ({"type": "unexpected.entry"}, "invalid_cli_events"),
            ({"type": []}, "invalid_cli_events"),
        )
        for event, expected in cases:
            with self.subTest(event=event):
                self.assertEqual(runner.inspect_streams(events(event), b"", 0)["outcome"], expected)
        self.assertEqual(runner.inspect_streams(clean_answer()[:-1], b"", 0)["outcome"], "invalid_cli_events")

    def test_audit_rejects_events_outside_the_turn_and_unfinished_items(self):
        thread, turn, reply, complete = clean_answer().splitlines(keepends=True)
        reasoning = events({"type": "item.started", "item": {"id": "unfinished", "type": "reasoning"}})
        for stdout in (reply + thread + turn + complete, thread + turn + reasoning + reply + complete,
                       thread + turn + reply + reply + complete):
            with self.subTest(stdout=stdout):
                self.assertEqual(runner.inspect_streams(stdout, b"", 0)["outcome"], "invalid_cli_events")

    def test_recorded_tool_activity_is_preserved_even_with_other_event_errors(self):
        stdout = b"bad JSON\n" + events({"type": "item.started", "item": {"type": "dynamic_tool_call"}})
        receipt = runner.inspect_streams(stdout, b"usage limit reached", 1)
        self.assertEqual(receipt["outcome"], "tools_used")
        self.assertTrue(receipt["tool_event_observed"])

    def test_quota_and_credential_receipts_preserve_expected_evidence(self):
        quota = b"usage limit reached"
        receipt = runner.inspect_streams(b"", quota, 1)
        self.assertEqual(receipt["outcome"], "quota_stop")
        self.assertEqual(runner.decode_stream(receipt["stderr"]), quota)
        credential = b"Bearer " + b"a" * 30
        receipt = runner.inspect_streams(b"", credential, 1)
        self.assertEqual(receipt["outcome"], "credential_echo")
        self.assertEqual(receipt["stderr"], {"sha256": runner.sha256(credential)})

    def test_credentials_escaped_in_json_are_redacted(self):
        stdout = clean_answer().replace(b'"input_tokens":10', b'"input_tokens":10,"access_tok\\u0065n":"abc"')
        receipt = runner.inspect_streams(stdout, b"", 0)
        self.assertEqual(receipt["outcome"], "credential_echo")
        self.assertEqual(receipt["stdout"], {"sha256": runner.sha256(stdout)})
        self.assertIsNone(receipt["model_reply"])

    def test_live_monitor_kills_a_mock_process_on_tool_event(self):
        line = events({"type": "item.started", "item": {"type": "command_execution"}})
        program = f"import sys,time; sys.stdout.buffer.write({line!r}); sys.stdout.flush(); time.sleep(30)"
        with subprocess.Popen([sys.executable, "-c", program], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, start_new_session=True) as child:
            result = runner.collect(child, timeout=2)
        self.assertEqual(result["outcome"], "tools_used")
        self.assertLess(child.returncode, 0)
        self.assertEqual(runner.decode_stream(result["stdout"]), line)

    def test_journal_resume_boundary_preserves_quota_and_pending_records(self):
        plan, digest, header, started, finished = journal_records()
        audit = runner.audit_journal(events(header, started, finished), plan, digest, "pilot")
        self.assertEqual(audit["next_unattempted_request_id"], "row-2")
        self.assertEqual(audit["last_outcome"], "quota_stop")
        self.assertEqual(audit["rows"][0]["failure_reason"], "quota_stop")
        self.assertIsNone(audit["rows"][0]["verdict"])
        self.assertFalse(audit["dispatch_allowed"])
        started_second = {**started, "request_id": "row-2"}
        with self.assertRaisesRegex(runner.GateError, "continued after"):
            runner.audit_journal(events(header, started, finished, started_second), plan, digest, "pilot")
        audit = runner.audit_journal(events(header, started), plan, digest, "pilot")
        self.assertEqual(audit["pending_request_id"], "row-1")
        self.assertIsNone(audit["next_unattempted_request_id"])

    def test_journal_rejects_mismatched_payload_and_forged_returned_model(self):
        plan, digest, header, started, finished = journal_records()
        tampered_start = {**started, "request_payload": {"model": "any", "messages": []}}
        with self.assertRaisesRegex(runner.GateError, "does not match the frozen prompt"):
            runner.audit_journal(events(header, tampered_start), plan, digest, "pilot")
        tampered_finish = {**finished, "returned_model": header["model"]}
        with self.assertRaisesRegex(runner.GateError, "claims unverified"):
            runner.audit_journal(events(header, started, tampered_finish), plan, digest, "pilot")
        with self.assertRaisesRegex(runner.GateError, "incomplete final line"):
            runner.audit_journal(events(header, started, finished)[:-1], plan, digest, "pilot")

    def test_journal_does_not_accept_tampered_raw_stream(self):
        with self.assertRaisesRegex(runner.GateError, "digest mismatch"):
            runner.decode_stream({"text": "changed", "sha256": runner.sha256(b"original")})

    def test_journal_rederives_stderr_diagnostic_from_the_hashed_stream(self):
        plan, digest, header, started, finished = journal_records()
        stdout = clean_answer()
        stderr = MATCH_LOG.replace(b"gpt-6.1-sol", b"gpt-6-luna")
        receipt = runner.inspect_streams(stdout, stderr, 0)
        finished.update(receipt, stderr_model_diagnostic={"status": "match", "server_reported_model": "invented"})
        audit = runner.audit_journal(events(header, started, finished), plan, digest, "pilot")
        row = audit["rows"][0]
        self.assertEqual(row["stderr_model_diagnostic"]["server_reported_model"], "gpt-6-luna")
        self.assertIsNone(row["returned_model"])
        self.assertIsNone(row["verdict"])
        self.assertFalse(audit["dispatch_allowed"])


if __name__ == "__main__":
    unittest.main()
