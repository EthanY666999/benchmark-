"""Run or score the separate, exploratory Claude Code subscription matrix."""

import argparse
import base64
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from m1_run import Journal, RunError, json_bytes, parse_plan, positive, sha256, strict_loads, utc_now


CLAUDE_MODEL = "claude-sonnet-5-5"
CODEX_MODELS = frozenset({"gpt-6-luna", "gpt-6.1-sol", "gpt-6.1-terra", "gpt-6.2-sol"})
CLAUDE = Path("/Users/ethan/Library/Application Support/Claude/claude-code/2.1.345/"
              "e2e7c90ab5e3/claude.app/Contents/MacOS/claude")
CLEAN_ENV_KEYS = {"HOME", "PATH", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "LC_ALL", "XDG_RUNTIME_DIR"}
CLAUDE_SETTINGS = {
    "disableClaudeAiConnectors": True, "disableArtifact": True,
    "disableRemoteControl": True, "syncClaudeAiSkills": False, "syncClaudeAiPlugins": False,
}
CLAUDE_FLAGS = (
    "--print", "--output-format", "stream-json", "--verbose", "--no-session-persistence",
    "--safe-mode", "--restricted", "--tools", "", "--strict-mcp-config", "--mcp-config",
    '{"mcpServers":{}}', "--disable-slash-commands", "--no-chrome", "--permission-mode", "dontAsk",
    "--permission-prompts", "none", "--include-hook-events",
)
AUTH_PLANS = {"pro", "max", "ultra"}
VERDICTS = {"SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"}
QUOTA_CHANGE = re.compile(rb"now using credits|continu(?:ing|e) with usage credits|hit your limit|"
                          rb"rate.?limit(?:ed| reached| exceeded)|usage limit reached", re.I)
CREDENTIAL = re.compile(rb"\b(?:sk-[a-z0-9_-]{20,}|gh[pousr]_[a-z0-9]{20,}|bearer\s+[a-z0-9._-]{24,})", re.I)
HARD_STOPS = {
    "credential_echo", "tools_unverified", "tools_used", "model_mismatch", "quota_stop",
    "process_failed", "invalid_cli_events",
}


def clean_env():
    return {key: value for key, value in os.environ.items() if key in CLEAN_ENV_KEYS}


def executable(path):
    candidate = shutil.which(str(path))
    if candidate is None:
        raise RunError("Claude Code CLI executable was not found")
    return Path(candidate).resolve()


def assert_unmanaged():
    system = Path("/Library/Application Support/ClaudeCode")
    preferences = Path("/Library/Managed Preferences")
    account_preferences = preferences / Path.home().name
    candidates = (
        system / "managed-settings.json", system / "managed-mcp.json", system / "CLAUDE.md",
        preferences / "com.anthropic.claudecode.plist", account_preferences / "com.anthropic.claudecode.plist",
    )
    if any(candidate.exists() for candidate in candidates) or any((system / "managed-settings.d").glob("*.json")):
        raise RunError("locally managed Claude Code configuration can bypass safe mode")


def preflight(path, cwd, env):
    assert_unmanaged()

    def local_command(*args):
        return subprocess.run([str(path), *args], capture_output=True, timeout=12, cwd=cwd, env=env,
                              stdin=subprocess.DEVNULL, check=False)

    help_result = local_command("--help")
    required = (b'--tools', b'none, "default"', b'--safe-mode', b'--restricted',
                b'--strict-mcp-config', b'--no-session-persistence', b'--permission-prompts')
    if help_result.returncode or not all(item in help_result.stdout for item in required):
        raise RunError("installed Claude Code does not document the required tool-disable options")

    # Standard account authentication is preserved while API keys, alternative
    # providers, and external configuration overrides are absent from env.
    auth_result = local_command("--safe-mode", "--restricted", "auth", "status", "--json")
    try:
        auth = strict_loads(auth_result.stdout)
        subscription = auth.get("subscriptionType")
        plan_ok = isinstance(subscription, str) and subscription.casefold() in AUTH_PLANS
        eligible = auth.get("loggedIn") is True and auth.get("authMethod") == "claude.ai" and (
            auth.get("apiProvider") == "firstParty"
        ) and plan_ok and not auth.get("apiKeySource")
    except (ValueError, UnicodeError, AttributeError):
        eligible = False
    if auth_result.returncode or not eligible:
        raise RunError("Claude Code does not report eligible first-party Claude subscription authentication")
    version = local_command("--version")
    version_match = re.fullmatch(rb"(\d+\.\d+\.\d+(?:[-\w.]*)?)(?: \(Claude Code\))?\s*", version.stdout)
    if version.returncode or not version_match:
        raise RunError("Claude Code version could not be verified")
    return version_match[1].decode("ascii")


def run_command(path, payload, cwd, env, timeout):
    messages = payload["messages"]
    command = [
        str(path), *CLAUDE_FLAGS, "--model", payload["model"], "--settings",
        json_bytes(CLAUDE_SETTINGS).decode("utf-8"),
    ]
    if messages[0]["role"] == "system":
        command.append("--append-system-prompt=" + messages[0]["content"])
    return subprocess.run(command, input=messages[-1]["content"].encode("utf-8"), capture_output=True,
                          cwd=cwd, env={**env, "CLAUDE_CODE_MAX_TURNS": "1"}, timeout=timeout, check=False)


def raw_stream(content):
    if content is None:
        return None
    try:
        text = content.decode("utf-8")
    except UnicodeError:
        return {"base64": base64.b64encode(content).decode("ascii"), "sha256": sha256(content)}
    return {"text": text, "sha256": sha256(content)}


def parse_claude(stdout, stderr, exit_code, expected_model):
    details = {"model_reply": None, "returned_model": None, "usage": None, "tools_verified": False}
    if QUOTA_CHANGE.search(stdout) or QUOTA_CHANGE.search(stderr):
        return "quota_stop", details
    if exit_code:
        return "process_failed", details
    try:
        events = [strict_loads(line) for line in stdout.splitlines() if line.strip()]
        if not all(isinstance(event, dict) for event in events):
            return "invalid_cli_events", details
    except (ValueError, UnicodeError, RecursionError):
        return "invalid_cli_events", details
    init = [e for e in events if e.get("type") == "system" and e.get("subtype") == "init"]
    if len(init) != 1 or init[0].get("tools") != [] or init[0].get("mcp_servers") != []:
        return "tools_unverified", details
    details["tools_verified"] = True
    if init[0].get("model") != expected_model:
        return "model_mismatch", details
    assistant_text = []
    for event in events:
        event_type = event.get("type")
        event_subtype = event.get("subtype")
        if event_type == "tool_progress" or event.get("parent_tool_use_id") is not None or (
            event_type == "system" and isinstance(event_subtype, str) and event_subtype.startswith("hook_")
        ):
            return "tools_used", details
        message = event.get("message", {})
        if not isinstance(message, dict):
            return "invalid_cli_events", details
        if event_type == "assistant" and message.get("model") != expected_model:
            return "model_mismatch", details
        content = message.get("content", [])
        if not isinstance(content, list):
            continue
        for block in content:
            if not isinstance(block, dict) or not isinstance(block.get("type"), str):
                return "invalid_cli_events", details
            kind = block["type"]
            if kind in {"tool_use", "tool_result"} or kind.endswith(("_tool_use", "_tool_result")):
                return "tools_used", details
            if event_type == "assistant" and kind == "text":
                if not isinstance(block.get("text"), str):
                    return "invalid_cli_events", details
                assistant_text.append(block["text"])
    details["returned_model"] = expected_model
    results = [event for event in events if event.get("type") == "result"]
    if len(results) != 1:
        return "invalid_cli_events", details
    result = results[0]
    if result.get("permission_denials"):
        return "tools_used", details
    if result.get("subtype") != "success" or result.get("is_error") is not False or result.get("num_turns") != 1:
        return "unsuccessful_cli_result", details
    if not assistant_text or result.get("result") != "".join(assistant_text):
        return "invalid_cli_events", details
    details.update(model_reply=result["result"], usage=result.get("usage"))
    return "success", details


def process_attempt(path, payload, cwd, env, timeout):
    started = time.monotonic()
    try:
        response = run_command(path, payload, cwd, env, timeout)
        stdout, stderr, exit_code = response.stdout, response.stderr, response.returncode
    except subprocess.TimeoutExpired as error:
        stdout, stderr, exit_code = error.stdout or b"", error.stderr or b"", None
    elapsed = round((time.monotonic() - started) * 1000, 3)
    details = {}
    if CREDENTIAL.search(stdout) or CREDENTIAL.search(stderr):
        outcome = "credential_echo"
        streams = {"stdout": {"sha256": sha256(stdout)}, "stderr": {"sha256": sha256(stderr)}}
    else:
        streams = {"stdout": raw_stream(stdout), "stderr": raw_stream(stderr)}
        if exit_code is None:
            outcome = "process_timeout"
        else:
            outcome, details = parse_claude(stdout, stderr, exit_code, payload["model"])
    return {"returned_model": None, "usage": None, "model_reply": None, "tools_verified": False, **details, **streams,
            "exit_code": exit_code, "latency_ms": elapsed, "outcome": outcome}


def run(args):
    plan_bytes = args.input.read_bytes()
    plan = parse_plan(plan_bytes, require_params=False)
    allowed = {CLAUDE_MODEL} if args.channel == "claude-code" else CODEX_MODELS
    if any(payload["model"] not in allowed for payload, _, _ in plan.values()):
        raise RunError("request plan includes a model outside this exploratory channel allowlist")
    if args.channel == "codex":
        raise RunError("installed Codex does not expose a verified empty tool set for this route")
    if not args.usage_credits_off_verified:
        raise RunError("verify usage credits are disabled on the subscription before dispatch")
    if args.output.resolve() == args.input.resolve() or (
        args.output.exists() and args.output.samefile(args.input)
    ):
        raise RunError("raw journal must differ from the request plan")
    cli, env = executable(args.claude_cli), clean_env()
    with TemporaryDirectory(prefix="m1-claude-") as cwd:
        version = preflight(cli, cwd, env)
        header = {
            "event": "run_header", "schema_version": 1, "phase": "exploratory_secondary",
            "channel": args.channel, "input_sha256": sha256(plan_bytes), "cli_version": version,
            "usage_credits_off_verified": True,
        }
        with Journal(args.output, header, plan) as journal:
            if journal.pending:
                raise RunError("an interrupted request has an unknown outcome and requires reconciliation")
            if not args.resume_stopped and any(row["outcome"] in HARD_STOPS for row in journal.last.values()):
                raise RunError("previous safety or quota stop requires reconciliation")
            for request_id, (payload, _, metadata) in plan.items():
                if request_id in journal.last:
                    continue
                base = {
                    "request_id": request_id, "requested_model": payload["model"],
                    "attempt": 1, "started_at": utc_now(),
                }
                submitted = {key: payload[key] for key in ("model", "messages")}
                ignored_params = {key: value for key, value in payload.items() if key not in submitted}
                journal.write({**base, "event": "attempt_started", "request_payload": submitted,
                               "request_sha256": sha256(json_bytes(submitted)), "metadata": metadata,
                               "params_not_applied": ignored_params})
                attempt = process_attempt(cli, payload, cwd, env, args.timeout)
                journal.write({**base, **attempt, "event": "attempt_finished", "terminal": True, "ended_at": utc_now()})
                if attempt["outcome"] in HARD_STOPS:
                    raise RunError(f"stopped exploratory channel after {attempt['outcome']}")
    return len(plan)


def score_rows(plan_bytes, raw):
    events = [strict_loads(line) for line in raw.splitlines() if line.strip()]
    if not events or not all(isinstance(event, dict) for event in events) or (
        events[0].get("event") != "run_header" or events[0].get("phase") != "exploratory_secondary"
    ) or (
        events[0].get("input_sha256") != sha256(plan_bytes)
    ):
        raise RunError("exploratory journal and plan do not match")
    plan = parse_plan(plan_bytes, require_params=False)
    complete = {}
    for row in events[1:]:
        if row.get("event") != "attempt_finished" or not row.get("terminal"):
            continue
        key = row.get("request_id")
        if key not in plan or key in complete:
            raise RunError("journal contains an unknown or duplicate terminal result")
        complete[key] = row
    for key, (payload, _, metadata) in plan.items():
        attempt = complete.get(key)
        if attempt is None:
            continue
        if attempt.get("requested_model") != payload["model"]:
            raise RunError("model inconsistent with exploratory plan")
        verdict, reason = None, attempt.get("outcome")
        if reason == "success":
            try:
                parsed = strict_loads(attempt.get("model_reply"))
                if isinstance(parsed, dict) and parsed.keys() == {"verdict"} and parsed["verdict"] in VERDICTS:
                    verdict, reason = parsed["verdict"], None
                else:
                    reason = "invalid_verdict_schema"
            except (ValueError, UnicodeError, TypeError, RecursionError):
                reason = "invalid_json_output"
        yield {**metadata, "request_id": key, "model": payload["model"], "verdict": verdict,
               "failure_reason": reason, "returned_model": attempt.get("returned_model"),
               "latency_ms": attempt.get("latency_ms"), "usage": attempt.get("usage"),
               "matrix": "exploratory_secondary", "channel": events[0]["channel"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    runner = commands.add_parser("run")
    runner.add_argument("--channel", choices=("claude-code", "codex"), required=True)
    runner.add_argument("--input", type=Path, required=True)
    runner.add_argument("--output", type=Path, required=True, help="dedicated exploratory raw journal")
    runner.add_argument("--timeout", type=positive, default=240)
    runner.add_argument("--claude-cli", default=CLAUDE)
    runner.add_argument("--usage-credits-off-verified", action="store_true", help="account settings were checked for plan-only usage")
    runner.add_argument("--resume-stopped", action="store_true")
    scorer = commands.add_parser("score")
    scorer.add_argument("--input", type=Path, required=True)
    scorer.add_argument("--journal", type=Path, required=True)
    scorer.add_argument("--output", type=Path, required=True, help="separate scored exploratory rows")
    args = parser.parse_args(argv)
    try:
        if args.action == "run":
            print(f"Processed exploratory plan with {run(args)} requests")
        else:
            rows = list(score_rows(args.input.read_bytes(), args.journal.read_bytes()))
            # An offline score never overwrites source plans, journals or a prior result.
            with args.output.open("xb") as file:
                file.write(b"".join(json_bytes(row) + b"\n" for row in rows))
            print(f"Scored {len(rows)} exploratory results")
        return 0
    except (RunError, OSError, ValueError, subprocess.TimeoutExpired) as error:
        message = str(error) if isinstance(error, RunError) else type(error).__name__
        print(f"m1_secondary: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
