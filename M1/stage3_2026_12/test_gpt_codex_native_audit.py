"""Synthetic checks for the narrowly projected native Codex event envelopes."""

import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import gpt_codex_native_audit as native
import gpt_codex_session as session
import test_gpt_codex_session as fixture


class NativeEventAuditTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixture.IsolatedSessionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.events = self.fixture.events
        self.warning = self.server("warning", {"threadId": "thread", "message": native.CODE_MODE_WARNING})
        self.wrapper = self.server("rawResponseItem/completed", {
            "threadId": "thread", "turnId": "turn", "item": {
                "type": "message", "id": "wrapper", "role": "user",
                "content": [{"type": "input_text", "text": "<environment_context>\n"
                             "  <current_date>2026-12-14</current_date>\n"
                             "  <timezone>Asia/Shanghai</timezone>\n</environment_context>"}],
                "internal_chat_message_metadata_passthrough": {
                    "turn_id": "turn", "create_time": 1797196895.638229,
                    "content_item_kinds": ["environments.environment_context"],
                    "content_item_metadata": [{"provenance": {"type": "harness", "hook": False}}],
                },
            },
        })
        self.retries = [self.reconnect(n) for n in range(2, 6)]
        self.fallback = self.server("warning", {"threadId": "thread", "message": native.HTTPS_FALLBACK_WARNING})
        self.config = self.server("rawResponseItem/completed", {"threadId": "thread", "turnId": "turn", "item": {
            "type": "configuration_update", "reasoning": {"effort": self.fixture.request.effort},
        }})
        self.events.insert(6, self.warning)
        self.events.insert(9, self.wrapper)
        self.events[13:13] = [self.config, *self.retries, self.fallback]

    @staticmethod
    def server(method, params):
        return {"method": method, "params": params, "emittedAtMs": 1797196895638}

    def reconnect(self, seq):
        return self.server("error", {"threadId": "thread", "turnId": "turn", "willRetry": True, "error": {
            "message": f"Reconnecting... {seq}/5", "codexErrorInfo": {
                "responseStreamDisconnected": {"httpStatusCode": None}},
            "additionalDetails": "request timed out", "misalignment": None,
        }})

    def audit(self, stderr=b""):
        return native.audit_native_events(self.fixture.request, self.fixture.cwd, self.fixture.wire(), stderr)

    def test_projects_only_known_event_bytes_out_of_audited_view(self):
        raw = self.fixture.wire()
        result = self.audit()
        self.assertTrue(result["eligible"], result["reason"])
        self.assertEqual(result["stdout_sha256"], session.digest(raw))
        self.assertNotEqual(result["stdout_sha256"], result["projected_stdout_sha256"])
        self.assertEqual(result["observed_user_sha256"], self.fixture.request.user_sha256)
        self.assertEqual(result["native_metadata"], {"code_mode_disabled": 1, "harness_environment": 1,
                         "transport_retries": 4, "websocket_fallback": 1, "checked_effort_updates": 1})
        projected, _ = native.project_native_events(raw, self.fixture.request)
        self.assertIn(session.wire_bytes(self.config), projected)
        self.assertNotIn(session.wire_bytes(self.wrapper), projected)

    def test_environment_requires_one_exact_harness_wrapper_before_question(self):
        item = self.wrapper["params"]["item"]
        original = item["content"][0]["text"]
        item["content"][0]["text"] = original.replace("</environment_context>", "  <cwd>/unexpected</cwd>\n</environment_context>")
        self.assertFalse(self.audit()["eligible"])
        item["content"][0]["text"] = original
        metadata = item["internal_chat_message_metadata_passthrough"]
        metadata["content_item_metadata"][0]["provenance"]["hook"] = 0
        self.assertFalse(self.audit()["eligible"])
        metadata["content_item_metadata"][0]["provenance"]["hook"] = False
        self.events.insert(10, copy.deepcopy(self.wrapper))
        self.assertFalse(self.audit()["eligible"])
        self.events.pop(10)
        self.events.remove(self.wrapper)
        self.events.insert(-2, self.wrapper)
        self.assertFalse(self.audit()["eligible"])

    def test_unverified_warnings_and_retry_shapes_are_not_ignored(self):
        self.warning["params"]["threadId"] = "another-thread"
        self.assertFalse(self.audit()["eligible"])
        self.warning["params"]["threadId"] = "thread"
        self.events.remove(self.retries[1])
        self.assertFalse(self.audit()["eligible"])
        self.events.insert(self.events.index(self.retries[0]) + 1, self.retries[1])
        self.retries[-1]["params"]["willRetry"] = False
        self.assertFalse(self.audit()["eligible"])
        self.retries[-1]["params"]["willRetry"] = True
        self.events.insert(self.events.index(self.fallback), self.server("thread/status/changed", {"threadId": "thread"}))
        self.assertFalse(self.audit()["eligible"])
        self.events.pop(self.events.index(self.fallback) - 1)
        self.fallback["params"]["message"] += "."
        self.assertFalse(self.audit()["eligible"])

    def test_rejects_multiple_response_or_tool_activity_and_effort_change(self):
        completed = next(item for item in self.events if item.get("method") == "rawResponse/completed")
        self.events.insert(-2, copy.deepcopy(completed))
        self.assertFalse(self.audit()["eligible"])
        self.events.pop(-3)
        tool = self.fixture.raw({"type": "function_call", "name": "functions.exec"})
        self.events.insert(-2, tool)
        self.assertFalse(self.audit()["eligible"])
        self.events.pop(-3)
        self.config["params"]["item"]["reasoning"]["effort"] = "high"
        self.assertIn("reasoning configuration", self.audit()["reason"])

    def test_reaudit_requires_hashed_retained_receipt_and_original_audit_failure(self):
        raw = self.fixture.wire()
        stderr = b""
        request = self.fixture.request
        baseline = session.audit_events(request, self.fixture.cwd, raw, stderr)
        input_bytes = b"literal input record\n"
        original = {**baseline, "turn_requested": True, "cwd": str(self.fixture.cwd),
                    "input_sha256": session.digest(input_bytes)}
        with TemporaryDirectory() as parent:
            target = Path(parent) / "immutable"
            session.preserve_raw(target, raw, stderr)
            (target / "input.jsonl").write_bytes(input_bytes)
            self.assertTrue(native.reaudit_pilot(request, target, original)["eligible"])
            with self.assertRaisesRegex(session.GateError, "classification"):
                native.reaudit_pilot(request, target, {**original, "reason": "transport timeout"})
            (target / "input.jsonl").write_bytes(b"changed input\n")
            with self.assertRaisesRegex(session.GateError, "artifact hashes"):
                native.reaudit_pilot(request, target, original)


if __name__ == "__main__":
    unittest.main()
