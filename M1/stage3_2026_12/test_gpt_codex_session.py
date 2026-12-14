"""Synthetic App Server events. These tests start no process or model turn."""

from contextlib import redirect_stderr
import io
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import gpt_codex_session as runner


class IsolatedSessionTests(unittest.TestCase):
    def setUp(self):
        self.cwd_context = runner.isolated_cwd()
        self.cwd = self.cwd_context.__enter__()
        self.addCleanup(self.cwd_context.__exit__, None, None, None)
        self.request = runner.SessionRequest("sample", "0" * 64, "gpt-6-luna", "System 文本\n", " \t题面\r\nx\n")
        self.thread = {"id": "thread", "ephemeral": True, "turns": [], "path": None,
                       "cwd": str(self.cwd), "environments": []}
        self.turn = {"id": "turn", "rootTurnId": "turn", "status": "inProgress", "items": [], "error": None}
        self.turn_args = {"threadId": "thread", "turnId": "turn"}
        self.user_item = {"id": "user", "type": "userMessage", "content": [
            {"type": "text", "text": self.request.user_text, "text_elements": []}]}
        self.answer_item = {"id": "answer", "type": "agentMessage", "phase": "final_answer",
                            "text": '{"verdict":"NOT_ENOUGH_INFO"}'}
        settings = {"cwd": str(self.cwd), "model": self.request.model, "modelProvider": "openai",
                    "approvalPolicy": "never", "environments": []}
        self.events = [
            {"id": 1, "result": {}},
            runner.rpc("account/updated", {"authMode": "chatgpt", "planType": "pro"}),
            runner.rpc("thread/started", {"thread": self.thread}),
            {"id": 2, "result": {**settings, "thread": self.thread, "instructionSources": [],
                                  "reasoningEffort": self.request.effort, "sandbox": dict(runner.READ_ONLY)}},
            {"id": 4, "result": {"data": [], "nextCursor": None}},
            runner.rpc("thread/settings/updated", {"threadId": "thread", "threadSettings": {
                **settings, "effort": self.request.effort, "sandboxPolicy": dict(runner.READ_ONLY)}}),
            runner.rpc("turn/started", {"threadId": "thread", "turn": self.turn}),
            {"id": 3, "result": {"turn": self.turn}},
            runner.rpc("item/completed", {**self.turn_args, "item": self.user_item}),
            self.raw({"type": "additional_tools", "role": "developer", "tools": []}),
            self.raw({"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": self.request.user_text}]}),
            runner.rpc("turn/moderationMetadata", {**self.turn_args, "metadata": {"tool_call": [], "tool_response": []}}),
            runner.rpc("rawResponse/completed", {**self.turn_args, "responseId": "response", "usage": {"totalTokens": 100}}),
            runner.rpc("item/completed", {**self.turn_args, "item": self.answer_item}),
            runner.rpc("turn/completed", {"threadId": "thread", "turn": {
                **self.turn, "status": "completed", "items": [self.user_item, self.answer_item]}}),
            runner.rpc("thread/tokenUsage/updated", {**self.turn_args, "tokenUsage": {"total": {"totalTokens": 100}}}),
        ]

    def raw(self, item):
        return runner.rpc("rawResponseItem/completed", {**self.turn_args, "item": item})

    def wire(self):
        return b"".join(map(runner.wire_bytes, self.events))

    def audit(self, stderr=b""):
        return runner.audit_events(self.request, self.cwd, self.wire(), stderr)

    def assert_ineligible(self, reason):
        result = self.audit()
        self.assertFalse(result["eligible"], result)
        self.assertIsNone(result["verdict"])
        self.assertIsNone(result["returned_model"])
        self.assertIn(reason, result["reason"])

    def test_frozen_request_wire_and_environment(self):
        request = runner.frozen_request("pilot", 1, "gpt-6.1-terra")
        self.assertEqual(request.model, "gpt-6.1-terra")
        luna = runner.frozen_request("pilot", 1, "gpt-6-luna")
        self.assertEqual(luna.thread_start(self.cwd)["params"]["config"]["model_reasoning_effort"], "medium")
        self.assertEqual(luna.turn_start("fresh-thread", self.cwd)["params"]["effort"], "medium")
        with self.assertRaises(runner.GateError):
            runner.frozen_request("pilot", 1, "gpt-6.1-sol")
        start = request.thread_start(self.cwd)
        params = start["params"]
        self.assertTrue(params["ephemeral"])
        self.assertFalse(params["allowProviderModelFallback"])
        self.assertEqual(params["environments"], [])
        self.assertEqual(params["baseInstructions"], request.system_text)
        self.assertEqual(params["config"]["model_reasoning_effort"], "low")
        self.assertEqual(params["config"]["web_search"], "disabled")
        self.assertEqual(params["config"]["forced_login_method"], "chatgpt")
        self.assertEqual(params["config"]["history"], {"persistence": "none"})
        self.assertTrue(all(value is False for value in params["config"]["features"].values()))
        turn = request.turn_start("fresh-thread", self.cwd)
        message = json.loads(runner.wire_bytes(turn))
        self.assertEqual(message["params"]["input"][0]["text"].encode(), request.user_text.encode())
        self.assertEqual(message["params"]["sandboxPolicy"], {"type": "readOnly", "networkAccess": False})
        self.assertEqual(message["params"]["effort"], "low")
        self.assertEqual(message["params"]["serviceTierForTurn"], "default")
        self.assertEqual(list(self.cwd.iterdir()), [])
        with runner.isolated_cwd() as another:
            self.assertNotEqual(self.cwd, another)
            self.assertFalse(another.is_relative_to(runner.PROJECT_ROOT))
        self.assertFalse(another.exists())
        (self.cwd / "unexpected").touch()
        with self.assertRaises(runner.GateError):
            request.thread_start(self.cwd)

    def test_good_stream_and_no_inferred_returned_model(self):
        result = self.audit()
        self.assertTrue(result["eligible"], result)
        self.assertEqual(result["verdict"], "NOT_ENOUGH_INFO")
        self.assertIsNone(result["returned_model"])
        self.assertTrue(result["raw_user_item_seen"])
        self.assertEqual(result["observed_user_sha256"], self.request.user_sha256)
        self.assertEqual(result["token_usage"]["total"]["totalTokens"], 100)
        self.events.pop(10)
        self.assertTrue(self.audit()["eligible"])
        self.assertFalse(self.audit()["raw_user_item_seen"])

    def test_no_normalized_user_item_or_altered_raw_text(self):
        user_event = self.events.pop(8)
        self.assert_ineligible("unaudited normalized item")
        self.events.insert(8, user_event)
        self.events[10]["params"]["item"]["content"][0]["text"] = self.request.user_text.strip()
        self.assert_ineligible("SHA-256 differs")
        self.events[10]["params"]["item"]["content"][0]["text"] = self.request.user_text
        self.user_item["content"][0]["text_elements"] = [{"byte_range": {"start": 0, "end": 1}}]
        self.assert_ineligible("unannotated plain-text")

    def test_tool_read_and_unknown_activity_invalidates_even_correct_verdict(self):
        bad_events = [
            self.raw({"type": "custom_tool_call", "name": "code_mode"}),
            runner.rpc("item/started", {**self.turn_args, "item": {"id": "exec", "type": "commandExecution"}}),
            runner.rpc("fs/readFile", self.turn_args, 17),
            runner.rpc("model/rerouted", self.turn_args),
            runner.rpc("future/unknown", self.turn_args),
            runner.rpc("turn/moderationMetadata", {**self.turn_args, "metadata": {"tool_call": ["search"]}}),
        ]
        for event in bad_events:
            with self.subTest(event=event):
                self.events.insert(9, event)
                self.assert_ineligible("")
                self.events.pop(9)
        self.assertFalse(self.audit(b"unverified server diagnostic\n")["eligible"])

    def test_pre_turn_mcp_settings_and_history_gates(self):
        self.events[4]["result"]["nextCursor"] = "incomplete"
        self.assert_ineligible("MCP inventory")
        self.events[4]["result"]["nextCursor"] = None
        self.events[4]["result"]["data"] = [{"name": "configured"}]
        self.assert_ineligible("MCP inventory")
        self.events[4]["result"]["data"] = []
        self.events[5]["params"]["threadSettings"]["sandboxPolicy"]["networkAccess"] = True
        self.assert_ineligible("settings changed")
        self.events[5]["params"]["threadSettings"]["sandboxPolicy"]["networkAccess"] = False
        self.events[3]["result"]["instructionSources"] = ["/inherited/AGENTS.md"]
        self.assert_ineligible("does not attest")
        self.events[3]["result"]["instructionSources"] = []
        self.thread["forkedFromId"] = "parent"
        self.assert_ineligible("independent empty ephemeral")

    def test_second_turn_fails_and_raw_streams_cannot_be_overwritten(self):
        self.events.insert(8, self.events[6])
        self.assert_ineligible("more than one turn")
        with TemporaryDirectory() as parent:
            target = Path(parent) / "original"
            raw = self.wire()
            runner.preserve_raw(target, raw, b"stderr bytes\n")
            self.assertEqual((target / "stdout.jsonl").read_bytes(), raw)
            self.assertEqual((target / "stderr.log").read_bytes(), b"stderr bytes\n")
            self.assertEqual((target / "stdout.jsonl").stat().st_mode & 0o777, 0o600)
            with self.assertRaises(FileExistsError):
                runner.preserve_raw(target, b"overwrite", b"")
            self.assertEqual((target / "stdout.jsonl").read_bytes(), raw)

    def test_dispatch_has_no_live_entry(self):
        with redirect_stderr(io.StringIO()) as error, self.assertRaises(SystemExit) as stopped:
            runner.main(["dispatch"])
        self.assertEqual(stopped.exception.code, 2)
        self.assertIn("等待 Ethan 指示恢复", error.getvalue())


if __name__ == "__main__":
    unittest.main()
