from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from subprocess import CompletedProcess
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from m1_run import json_bytes
import m1_secondary as runner


def messages(model=runner.CLAUDE_MODEL, tools=None, answer='{"verdict":"SUPPORTS"}'):
    return [
        {"type": "system", "subtype": "init", "model": model, "tools": tools if tools is not None else [], "mcp_servers": []},
        {"type": "assistant", "message": {"model": model, "content": [{"type": "text", "text": answer}]}},
        {"type": "result", "subtype": "success", "is_error": False, "result": answer, "num_turns": 1, "usage": {"output_tokens": 7}},
    ]


def encode(*events):
    return b"\r\n".join(json_bytes(event) for event in events) + b"\r\n"


class SecondaryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.plan = self.root / "plan.jsonl"
        self.journal = self.root / "raw.jsonl"
        self.normalized = self.root / "scored.jsonl"
        self.set_plan(runner.CLAUDE_MODEL)

    def set_plan(self, model, count=1):
        self.plan.write_bytes(encode(*(
            {"request_id": f"opaque-{number}", "model": model, "condition": "OMIT-NEI",
             "messages": [{"role": "system", "content": "--This exact system text."},
                          {"role": "user", "content": "Compare once.\n"}],
             "params": {"temperature": 0}}
            for number in range(count)
        )))

    def invoke(self, *args):
        stderr, stdout = StringIO(), StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            result = runner.main(args)
        return result, stdout.getvalue(), stderr.getvalue()

    def run_plan(self, channel="claude-code", credits_off=True):
        arguments = ["run", "--channel", channel, "--input", str(self.plan), "--output", str(self.journal)]
        if credits_off:
            arguments.append("--usage-credits-off-verified")
        return self.invoke(*arguments)

    def test_codex_fails_without_a_verified_tool_free_route(self):
        with patch.object(runner.subprocess, "run") as subprocess:
            for model in ("gpt-6-luna", "gpt-6.1-sol", "gpt-6.2-sol"):
                with self.subTest(model=model):
                    self.set_plan(model)
                    status, _, err = self.run_plan("codex")
                    self.assertEqual(status, 1)
                    self.assertIn("empty tool set", err)
                    self.assertFalse(self.journal.exists())
            subprocess.assert_not_called()

    def test_paid_model_or_unverified_usage_settings_fail_preflight(self):
        with patch.object(runner.subprocess, "run") as subprocess:
            self.assertIn("usage credits", self.run_plan(credits_off=False)[2])
            self.set_plan("claude-opus-5-5")
            self.assertIn("allowlist", self.run_plan()[2])
            self.set_plan("claude-fable-5-2")
            self.assertIn("allowlist", self.run_plan()[2])
            subprocess.assert_not_called()

    def test_auth_rejects_keys_and_reports_no_private_status_details(self):
        documented = b'--tools none, "default" --safe-mode --restricted --strict-mcp-config --no-session-persistence --permission-prompts'
        private = b'{"loggedIn":true,"authMethod":"claude.ai","apiProvider":"firstParty","subscriptionType":"max","apiKeySource":"fixture-private"}'
        with patch.object(runner, "assert_unmanaged"), patch.object(runner.subprocess, "run", side_effect=[
            CompletedProcess([], 0, documented, b""), CompletedProcess([], 0, private, b""),
        ]) as subprocess:
            with self.assertRaises(runner.RunError) as failure:
                runner.preflight(Path("/fake/claude"), str(self.root), {})
            self.assertNotIn("fixture-private", str(failure.exception))
            self.assertEqual(subprocess.call_count, 2)

    def test_clean_process_uses_exact_text_and_persists_exact_raw_streams(self):
        stdout = encode(*messages())
        stderr = b"\nwarning fixture\r\n"
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "credential-do-not-pass", "ZHIXINGYUN_API_KEY": "other-secret"}), (
            patch.object(runner, "executable", return_value=Path("/fake/claude"))
        ), patch.object(runner, "preflight", return_value="2.1.345"), patch.object(
            runner.subprocess, "run", return_value=CompletedProcess([], 0, stdout, stderr)
        ) as subprocess:
            self.assertEqual(self.run_plan()[0], 0)
            argv = subprocess.call_args.args[0]
            self.assertEqual(argv[argv.index("--tools") + 1], "")
            self.assertEqual(argv[argv.index("--mcp-config") + 1], '{"mcpServers":{}}')
            self.assertIn("--safe-mode", argv)
            self.assertNotIn("--bare", argv)
            self.assertIn("--append-system-prompt=--This exact system text.", argv)
            self.assertEqual(subprocess.call_args.kwargs["input"], b"Compare once.\n")
            self.assertNotIn("ANTHROPIC_API_KEY", subprocess.call_args.kwargs["env"])
            self.assertNotIn("ZHIXINGYUN_API_KEY", subprocess.call_args.kwargs["env"])
            self.assertEqual(self.run_plan()[0], 0)
            subprocess.assert_called_once()
        header, start, terminal = [json.loads(line) for line in self.journal.read_bytes().splitlines()]
        self.assertEqual(header["channel"], "claude-code")
        self.assertEqual(start["params_not_applied"], {"temperature": 0})
        self.assertEqual(terminal["stdout"]["text"].encode(), stdout)
        self.assertEqual(terminal["stderr"]["text"].encode(), stderr)
        self.assertEqual(terminal["model_reply"], '{"verdict":"SUPPORTS"}')
        status, _, _ = self.invoke(
            "score", "--input", str(self.plan), "--journal", str(self.journal), "--output", str(self.normalized),
        )
        self.assertEqual(status, 0)
        scored = json.loads(self.normalized.read_bytes())
        self.assertEqual(scored["verdict"], "SUPPORTS")
        self.assertEqual(scored["matrix"], "exploratory_secondary")
        self.assertEqual(scored["condition"], "OMIT-NEI")

    def test_visible_tools_halt_before_next_request(self):
        self.set_plan(runner.CLAUDE_MODEL, count=2)
        with patch.object(runner, "executable", return_value=Path("/fake/claude")), (
            patch.object(runner, "preflight", return_value="2.1.345")
        ), patch.object(runner.subprocess, "run", return_value=CompletedProcess([], 0, encode(*messages(tools=["WebSearch"])), b"")) as proc:
            status, _, err = self.run_plan()
            self.assertEqual(status, 1)
            self.assertIn("tools_unverified", err)
            proc.assert_called_once()
        terminal = json.loads(self.journal.read_bytes().splitlines()[-1])
        self.assertEqual(terminal["outcome"], "tools_unverified")
        self.assertIsNone(terminal.get("model_reply"))

    def test_tool_invocation_and_model_substitution_fail(self):
        tool_event = messages()
        tool_event[1]["message"]["content"].append({"type": "server_tool_use", "name": "web_search"})
        self.assertEqual(runner.parse_claude(encode(*tool_event), b"", 0, runner.CLAUDE_MODEL)[0], "tools_used")
        wrong_model = encode(*messages(model="claude-haiku-5-5"))
        self.assertEqual(runner.parse_claude(wrong_model, b"", 0, runner.CLAUDE_MODEL)[0], "model_mismatch")
        self.assertEqual(runner.parse_claude(b"", b"now using credits", 1, runner.CLAUDE_MODEL)[0], "quota_stop")


if __name__ == "__main__":
    unittest.main()
