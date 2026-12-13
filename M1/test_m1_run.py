from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import m1_run


SECRET = "dummy-fixture-api-key"


def make_row(request_id="m1-001", **overrides):
    return {
        "request_id": request_id,
        "model": "fictional-small",
        "messages": [{"role": "system", "content": "Respond in JSON."},
                     {"role": "user", "content": "Check this claim."}],
        "params": {"temperature": 0},
        "condition": "FULL",
        **overrides,
    }


class RunnerTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.input = self.root / "plan.jsonl"
        self.output = self.root / "attempts.jsonl"
        self.set_plan(make_row())
        self.arguments = [
            "--input", str(self.input), "--output", str(self.output),
            "--endpoint", "https://example.invalid/v1/chat/completions",
            "--workers", "1", "--rps", "1000", "--max-backoff", "0.0001",
            "--project-root", str(self.root),
        ]

    def set_plan(self, *rows):
        self.input.write_bytes(b"".join(m1_run.json_bytes(row) + b"\n" for row in rows))

    def invoke(self, phase="dev", extra=()):
        stdout, stderr = StringIO(), StringIO()
        with patch.dict(m1_run.os.environ, {m1_run.SECRET_ENV: SECRET}), redirect_stdout(stdout), redirect_stderr(stderr):
            status = m1_run.main([*self.arguments, "--phase", phase, *extra])
        return status, stdout.getvalue(), stderr.getvalue()

    def journal(self, event=None):
        rows = [json.loads(line) for line in self.output.read_bytes().splitlines()]
        return [row for row in rows if event is None or row["event"] == event]

    def test_429_retry_then_raw_body_retained_and_not_replayed(self):
        response = b'{\n  "model": "provider-release", "usage": {"total_tokens": 23}, "choices": []\n}\r\n'
        with patch.object(m1_run, "post", side_effect=[
            m1_run.Reply(429, b'{"error":{"code":"rate_limit"}}', {"retry-after": "0"}, complete=True),
            m1_run.Reply(200, response, {}, complete=True),
        ]) as dispatch:
            status, _, error = self.invoke()
            self.assertEqual((status, error), (0, ""))
            self.assertEqual(dispatch.call_count, 2)
            _, sent, sent_secret, _ = dispatch.call_args.args
            self.assertEqual(sent_secret, SECRET)
            self.assertEqual(json.loads(sent), {
                "model": "fictional-small", "messages": make_row()["messages"], "temperature": 0,
            })
        finishes = self.journal("attempt_finished")
        self.assertEqual([row["outcome"] for row in finishes], ["retryable_status", "success"])
        self.assertEqual([row["terminal"] for row in finishes], [False, True])
        self.assertEqual(finishes[-1]["response_text"].encode(), response)
        self.assertEqual(finishes[-1]["returned_model"], "provider-release")
        self.assertEqual(finishes[-1]["usage"], {"total_tokens": 23})
        self.assertEqual(self.journal("attempt_started")[-1]["metadata"], {"condition": "FULL"})
        self.assertNotIn(SECRET.encode(), self.output.read_bytes())
        with patch.object(m1_run, "post") as dispatch:
            self.assertEqual(self.invoke()[0], 0)
            dispatch.assert_not_called()

    def test_quota_stops_new_dispatch_and_can_resume_after_reconciliation(self):
        self.set_plan(make_row("request-a"), make_row("request-b"))
        with patch.object(m1_run, "post", return_value=m1_run.Reply(
            429, b'{"error":{"code":"insufficient_quota"}}', {}, complete=True,
        )) as dispatch:
            self.assertEqual(self.invoke()[0], 1)
            self.assertEqual(dispatch.call_count, 1)
            self.assertEqual(self.invoke()[0], 1)
            self.assertEqual(dispatch.call_count, 1)
        with patch.object(m1_run, "post", return_value=m1_run.Reply(200, b"{}", {}, complete=True)) as dispatch:
            self.assertEqual(self.invoke(extra=("--resume-stopped",))[0], 0)
            self.assertEqual(dispatch.call_count, 2)
        self.assertEqual([row["attempt"] for row in self.journal("attempt_finished")], [1, 2, 1])

    def test_never_retries_a_2xx_response_with_incomplete_body(self):
        response = m1_run.Reply(200, b'{"partial', {}, "IncompleteRead")
        with patch.object(m1_run, "post", return_value=response) as dispatch:
            self.assertEqual(self.invoke()[0], 0)
            dispatch.assert_called_once()
        final = self.journal("attempt_finished")[0]
        self.assertEqual(final["outcome"], "incomplete_success")
        self.assertEqual(final["response_text"], '{"partial')
        self.assertTrue(final["terminal"])

    def test_confirmation_requires_matching_manifest_and_frozen_content(self):
        prereg = self.root / "PREREG.md"
        prereg.write_text("Protocol\n", encoding="utf-8")
        freeze = self.root / "freeze.json"
        freeze.write_bytes(m1_run.json_bytes({"files": {
            "PREREG.md": m1_run.sha256(prereg.read_bytes()),
            "plan.jsonl": m1_run.sha256(self.input.read_bytes()),
        }}))
        arguments = ("--freeze-manifest", str(freeze), "--freeze-sha256", m1_run.sha256(freeze.read_bytes()))
        with patch.object(m1_run, "post", return_value=m1_run.Reply(200, b"{}", {}, complete=True)) as dispatch:
            self.assertEqual(self.invoke("confirm")[0], 1)
            wrong_hash = (*arguments[:-1], "0" * 64)
            self.assertEqual(self.invoke("confirm", wrong_hash)[0], 1)
            dispatch.assert_not_called()
            self.assertEqual(self.invoke("confirm", arguments)[0], 0)
            dispatch.assert_called_once()
            prereg.write_text("Modified\n", encoding="utf-8")
            self.assertEqual(self.invoke("confirm", arguments)[0], 1)
            dispatch.assert_called_once()

    def test_interrupted_request_is_preserved_and_never_automatically_replayed(self):
        self.set_plan(make_row("request-a"), make_row("request-b"))
        with patch.object(m1_run, "post", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.invoke()
        self.assertEqual(len(self.journal("attempt_started")), 1)
        self.assertEqual(self.journal("attempt_finished"), [])
        with patch.object(m1_run, "post", return_value=m1_run.Reply(200, b"{}", {}, complete=True)) as dispatch:
            self.assertEqual(self.invoke()[0], 1)
            dispatch.assert_not_called()
            self.assertEqual(self.invoke(extra=("--reconcile-unknown",))[0], 0)
            dispatch.assert_called_once()
        finals = self.journal("attempt_finished")
        self.assertEqual([row["outcome"] for row in finals], ["interrupted_unknown", "success"])
        self.assertTrue(all(row["terminal"] for row in finals))

    def test_invalid_roles_tools_and_multiple_choices_fail_before_dispatch(self):
        for row in [
            make_row(tools=[]),
            make_row(params={"functions": []}),
            make_row(params={"n": 2}),
            make_row(messages=[*make_row()["messages"], {"role": "user", "content": "Another query"}]),
        ]:
            with self.subTest(row=row), patch.object(m1_run, "post") as dispatch:
                self.set_plan(row)
                self.assertEqual(self.invoke()[0], 1)
                dispatch.assert_not_called()
                self.assertFalse(self.output.exists())

    def test_provider_credential_echo_is_not_persisted(self):
        escaped = b'{"error":"dummy-fixture-api-\\u006bey"}'
        with patch.object(m1_run, "post", return_value=m1_run.Reply(400, escaped, {}, complete=True)) as dispatch:
            self.assertEqual(self.invoke()[0], 1)
            dispatch.assert_called_once()
        final = self.journal("attempt_finished")[0]
        self.assertIsNone(final["response_text"])
        self.assertIsNone(final["response_base64"])
        self.assertEqual(final["response_sha256"], m1_run.sha256(escaped))
        self.assertNotIn(SECRET.encode(), self.output.read_bytes())

    def test_redirect_is_saved_without_following(self):
        reply = m1_run.Reply(302, b"redirect", {}, complete=True)
        with patch.object(m1_run, "post", return_value=reply) as dispatch:
            self.assertEqual(self.invoke()[0], 0)
            dispatch.assert_called_once()
        finish = self.journal("attempt_finished")[0]
        self.assertEqual(finish["http_status"], 302)
        self.assertEqual(finish["outcome"], "nonretryable_status")


if __name__ == "__main__":
    unittest.main()
