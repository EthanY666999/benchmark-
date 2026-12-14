"""Prepare and audit the GPT subscription experiment using Codex CLI JSONL."""

import argparse
import base64
import math
import os
import re
import selectors
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from m1_data import LABELS
from m1_run import json_bytes, sha256, strict_loads
from m1_secondary import raw_stream


ROOT = Path(__file__).resolve().parent
TIERS = {"pilot": 15, "minimum": 3400, "standard": 4150, "full": 6650}
LOGIN_GATES = (
    "Browser authorization and account-visible model IDs with default efforts are unverified.",
    "Plan-only use and inability to fall back to paid credits require account confirmation.",
    "Documented `codex exec --json` has no per-response returned model field.",
    "The optional session model log is not bound to a unique backend response.",
)
QUOTA = re.compile(
    rb"rate[ _-]?limit(?:ed|.*reached|.*exceeded)|usage limit|hit your .*limit|"
    rb"quota (?:exceeded|exhausted)|insufficient[_ ]quota|usage credits|out of credits|"
    rb"switch(?:ing|ed)? to credits|(?:http|status(?: code)?)\s*429", re.I,
)
CREDENTIAL = re.compile(
    rb"\b(?:sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{20,}|"
    rb"bearer\s+[A-Za-z0-9._-]{24,}|eyJ[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}|"
    rb"(?:access_token|refresh_token|id_token|api_key|authorization)\"?\s*[:=]\s*\"?[A-Za-z0-9._-]{16,})",
    re.I,
)
CREDENTIAL_FIELDS = {"access_token", "refresh_token", "id_token", "api_key", "authorization"}
COMMAND_DENIAL = re.compile(rb"tool call|command_execution|mcp_tool_call|web_search|file_change", re.I)
MODEL_ID = re.compile(r"gpt-[a-z0-9][a-z0-9.-]*\Z")
MODEL_LOG_MARKER = b"codex_core::session: server reported model "
MODEL_LOG_TIME = rb"(?P<timestamp>[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z)"
MODEL_LOG_ID = rb"[A-Za-z0-9][A-Za-z0-9._-]{0,127}"
MODEL_LOG_MATCH = re.compile(MODEL_LOG_TIME + rb"  INFO " + MODEL_LOG_MARKER
                             + rb"(?P<reported>" + MODEL_LOG_ID + rb") \(matches requested model\)")
MODEL_LOG_MISMATCH = re.compile(MODEL_LOG_TIME + rb"  WARN " + MODEL_LOG_MARKER
                                + rb"(?P<reported>" + MODEL_LOG_ID + rb") while requested model was "
                                + rb"(?P<requested>" + MODEL_LOG_ID + rb")")
MANIFEST_HASH = re.compile(r"[a-f0-9]{64}\Z")
EVENT_TYPES = {"thread.started", "turn.started", "turn.completed", "turn.failed", "error",
               "item.started", "item.updated", "item.completed"}
TOOL_TYPES = {"command_execution", "file_change", "mcp_tool_call", "dynamic_tool_call", "web_search",
              "collab_tool_call", "image_view", "tool_call", "function_call"}
ITEM_TYPES = {"agent_message", "reasoning"}
CLEAN_ENV_KEYS = {"HOME", "PATH", "USER", "LOGNAME", "LANG", "LC_ALL", "TMPDIR", "TERM"}


class GateError(ValueError):
    """The current evidence is insufficient for safe dispatch or audit."""


def objects(data):
    if data and not data.endswith(b"\n"):
        raise GateError("JSONL contains an incomplete final line")
    for line in data.splitlines():
        row = strict_loads(line)
        if not isinstance(row, dict):
            raise GateError("JSONL entries must be objects")
        yield row


def frozen_plan(tier, directory=ROOT):
    if tier not in TIERS:
        raise GateError("unknown candidate plan tier")
    manifest_path = directory / "GPT_CANDIDATE_FREEZE.json"
    manifest_bytes = manifest_path.read_bytes()
    pinned = (directory / "GPT_CANDIDATE_FREEZE.sha256").read_text(encoding="ascii").split()
    if not pinned or pinned[0] != sha256(manifest_bytes):
        raise GateError("candidate manifest hash mismatch")
    manifest = strict_loads(manifest_bytes)
    if manifest.get("schema_version") != 1 or manifest.get("status") != "offline_candidate_freeze_no_deployment":
        raise GateError("candidate manifest has an unsupported schema or freeze status")
    files = manifest["files"]
    for relative, expected in files.items():
        candidate = directory / relative
        if not candidate.resolve().is_relative_to(directory.resolve()) or not MANIFEST_HASH.fullmatch(expected):
            raise GateError("candidate manifest has an invalid path or digest")
        if sha256(candidate.read_bytes()) != expected:
            raise GateError(f"candidate file hash mismatch: {relative}")
    relative = f"GPT_PLAN_CANDIDATES/{tier}.jsonl"
    if relative not in files:
        raise GateError("requested plan is absent from the frozen manifest")
    data = (directory / relative).read_bytes()
    if sha256(data) != files[relative]:
        raise GateError("plan changed while verifying the freeze")
    rows = list(objects(data))
    if len(rows) != TIERS[tier]:
        raise GateError("incorrect request count or duplicate request ID")
    for index, row in enumerate(rows, 1):
        messages = row.get("messages")
        if (row.get("request_id") != f"gpt3-{tier}-{index:05d}" or type(row.get("dispatch_index")) is not int
                or row["dispatch_index"] != index):
            raise GateError("request IDs and indices must match the frozen dispatch order")
        if ("model" in row or row.get("params") != {} or not isinstance(messages, list) or len(messages) != 2
                or any(not isinstance(message, dict) or message.keys() != {"role", "content"}
                       for message in messages)
                or [message["role"] for message in messages] != ["system", "user"]
                or any(not isinstance(message["content"], str) or not message["content"].strip()
                       for message in messages)):
            raise GateError("candidate rows must contain one system instruction and one user item, with no model")
    return rows, sha256(data)


def clean_env():
    return {name: value for name, value in os.environ.items() if name in CLEAN_ENV_KEYS}


def cli_help(cli):
    version = subprocess.run([cli, "--version"], check=True, capture_output=True, text=True,
                             stdin=subprocess.DEVNULL, env=clean_env(), timeout=10).stdout.strip()
    help_text = subprocess.run([cli, "--help"], check=True, capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, env=clean_env(), timeout=10).stdout
    exec_help = subprocess.run([cli, "exec", "--help"], check=True, capture_output=True, text=True,
                               stdin=subprocess.DEVNULL, env=clean_env(), timeout=10).stdout
    if "--no-daemon" not in help_text or any(flag not in exec_help for flag in (
        "--ephemeral", "--ignore-user-config", "--ignore-rules", "--json", "--sandbox",
        "read-only", "--skip-git-repo-check", "--strict-config", "--cd",
    )):
        raise GateError("installed CLI help is missing required isolation flags")
    return version


def command(cli, model, cwd, system_instruction):
    if not MODEL_ID.fullmatch(model):
        raise GateError("invalid GPT model identifier")
    return [cli, "--no-daemon", "--ask-for-approval", "never", "exec", "--ephemeral", "--json",
            "--color", "never", "--ignore-user-config", "--ignore-rules", "--skip-git-repo-check",
            "--strict-config", "--sandbox", "read-only", "--cd", str(cwd), "--model", model,
            "-c", 'forced_login_method="chatgpt"', "-c", 'model_provider="openai"',
            "-c", 'web_search="disabled"', "-c", "mcp_servers={}", "-c", "features.apps=false",
            "-c", "developer_instructions=" + json_bytes(system_instruction).decode("utf-8"), "-"]


def event_stop(event):
    kind = event.get("type")
    if not isinstance(kind, str):
        return "invalid_cli_events"
    if kind in TOOL_TYPES:
        return "tools_used"
    item = event.get("item")
    if kind in {"error", "turn.failed"} and QUOTA.search(json_bytes(event)):
        return "quota_stop"
    if kind not in EVENT_TYPES:
        return "invalid_cli_events"
    if kind.startswith("item."):
        if not isinstance(item, dict):
            return "invalid_cli_events"
        item_kind = item.get("type")
        if not isinstance(item_kind, str):
            return "invalid_cli_events"
        if item_kind in TOOL_TYPES:
            return "tools_used"
        if item_kind not in ITEM_TYPES:
            return "tools_unverified"
        if not isinstance(item.get("id"), str) or not item["id"]:
            return "invalid_cli_events"
    return None


def contains_credential(value):
    if isinstance(value, dict):
        return any(
            (key.lower() in CREDENTIAL_FIELDS and bool(item)) or contains_credential(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(contains_credential(item) for item in value)
    return isinstance(value, str) and bool(CREDENTIAL.search(value.encode("utf-8", errors="surrogatepass")))


def strict_verdict(reply):
    try:
        parsed = strict_loads(reply)
    except (TypeError, ValueError, UnicodeError, RecursionError):
        return None, "invalid_json_output"
    if not isinstance(parsed, dict) or parsed.keys() != {"verdict"} or not isinstance(parsed["verdict"], str):
        return None, "invalid_verdict_schema"
    if parsed["verdict"] not in LABELS:
        return None, "invalid_verdict_schema"
    return parsed["verdict"], None


def stderr_model_diagnostic(stderr, requested_model):
    """Read the pinned CLI's optional session log without establishing response identity."""
    if not isinstance(requested_model, str) or not MODEL_ID.fullmatch(requested_model):
        raise GateError("invalid requested model for the stderr diagnostic")

    lines = stderr.split(b"\n")
    candidates = [(i, line) for i, line in enumerate(lines) if MODEL_LOG_MARKER in line]
    diagnostic = {"server_reported_model": None, "candidate_lines": len(candidates)}
    if not candidates:
        return {**diagnostic, "status": "absent"}
    if len(candidates) != 1:
        return {**diagnostic, "status": "repeated"}
    index, line = candidates[0]
    if index == len(lines) - 1:
        return {**diagnostic, "status": "malformed"}
    match = MODEL_LOG_MATCH.fullmatch(line) or MODEL_LOG_MISMATCH.fullmatch(line)
    if match is None:
        return {**diagnostic, "status": "malformed"}
    try:
        datetime.fromisoformat(match["timestamp"].decode("ascii"))
    except ValueError:
        return {**diagnostic, "status": "malformed"}
    reported = match["reported"].decode("ascii")
    logged_request = match.groupdict().get("requested")
    if logged_request is None:
        if requested_model != reported:
            return {**diagnostic, "status": "inconsistent"}
        return {**diagnostic, "status": "match", "server_reported_model": reported}
    if logged_request.decode("ascii") != requested_model or requested_model == reported:
        return {**diagnostic, "status": "inconsistent"}
    return {**diagnostic, "status": "mismatch", "server_reported_model": reported}


def inspect_streams(stdout, stderr, exit_code, stopped=None, *, requested_model=None):
    details = {"model_reply": None, "returned_model": None, "usage": None, "tools_verified": False,
               "tool_event_observed": None, "exit_code": exit_code}
    observed_stops, parsed_events = [], []
    credential = bool(CREDENTIAL.search(stdout) or CREDENTIAL.search(stderr) or stopped == "credential_echo")
    if stdout and not stdout.endswith(b"\n"):
        observed_stops.append("invalid_cli_events")
    # Scan all available lines for contamination even after a detected anomaly.
    for line in stdout.splitlines():
        try:
            event = strict_loads(line)
            credential = credential or contains_credential(event)
            if not isinstance(event, dict):
                observed_stops.append("invalid_cli_events")
                continue
            parsed_events.append(event)
            if reason := event_stop(event):
                observed_stops.append(reason)
        except (ValueError, OverflowError, UnicodeError, RecursionError):
            observed_stops.append("invalid_cli_events")
    details["tool_event_observed"] = "tools_used" in observed_stops or stopped == "tools_used"
    if not details["tool_event_observed"]:
        details["tool_event_observed"] = None
    if credential:
        return {**details, "outcome": "credential_echo", "stdout": {"sha256": sha256(stdout)},
                "stderr": {"sha256": sha256(stderr)}}
    details.update(stdout=raw_stream(stdout), stderr=raw_stream(stderr))
    if requested_model is not None:
        details["stderr_model_diagnostic"] = stderr_model_diagnostic(stderr, requested_model)
    if "tools_used" in observed_stops:
        stopped = "tools_used"
    if stopped is None:
        stopped = next(iter(observed_stops), None)
    if "quota_stop" in observed_stops or QUOTA.search(stderr):
        if stopped != "tools_used":
            stopped = "quota_stop"
    if stopped is None and COMMAND_DENIAL.search(stderr):
        stopped = "tools_unverified"
    if stopped is not None or exit_code != 0:
        return {**details, "outcome": stopped or "process_failed"}
    events = parsed_events
    usage = events[-1].get("usage") if events else None
    if (len(events) < 4 or [event["type"] for event in events[:2]] != ["thread.started", "turn.started"]
            or events[-1]["type"] != "turn.completed" or not isinstance(events[0].get("thread_id"), str)
            or not events[0]["thread_id"] or not isinstance(usage, dict)
            or any(type(usage.get(key)) is not int or usage[key] < 0
                   for key in ("input_tokens", "output_tokens"))):
        return {**details, "outcome": "invalid_cli_events"}
    states, replies = {}, []
    for event in events[2:-1]:
        if not event["type"].startswith("item."):
            return {**details, "outcome": "invalid_cli_events"}
        item = event["item"]
        key, kind = item["id"], item["type"]
        previous_kind, previous_event = states.get(key, (kind, None))
        if (previous_kind != kind or previous_event == "item.completed"
                or (event["type"] == "item.started" and previous_event is not None)):
            return {**details, "outcome": "invalid_cli_events"}
        states[key] = kind, event["type"]
        if event["type"] == "item.completed" and kind == "agent_message":
            replies.append(item.get("text"))
    if (any(event != "item.completed" for _, event in states.values())
            or len(replies) != 1 or not isinstance(replies[0], str)):
        return {**details, "outcome": "invalid_cli_events"}
    try:
        replies[0].encode("utf-8")
    except UnicodeError:
        return {**details, "outcome": "invalid_cli_events"}
    verdict, reason = strict_verdict(replies[0])
    return {**details, "model_reply": replies[0], "usage": usage, "outcome": "model_unverified",
            "tool_event_observed": False, "unverified_verdict": verdict, "verdict_parse_error": reason}


def collect(process, timeout):
    """Read both pipes and interrupt the process group on the first stop event."""
    streams = {"stdout": bytearray(), "stderr": bytearray()}
    line_buffer = b""
    stop, deadline = None, time.monotonic() + timeout
    with selectors.DefaultSelector() as selector:
        for channel in streams:
            selector.register(getattr(process, channel), selectors.EVENT_READ, channel)
        while selector.get_map() and stop is None:
            remaining = deadline - time.monotonic()
            ready = selector.select(max(0, remaining)) if remaining > 0 else []
            if not ready:
                stop = "process_timeout"
            for key, _ in ready:
                chunk = os.read(key.fd, 65536)
                if not chunk:
                    selector.unregister(key.fileobj)
                    continue
                channel = key.data
                previous_tail = bytes(streams[channel][-256:])
                streams[channel].extend(chunk)
                if CREDENTIAL.search(previous_tail + chunk):
                    stop = "credential_echo"
                elif channel == "stderr" and QUOTA.search(previous_tail + chunk):
                    stop = "quota_stop"
                elif channel == "stdout":
                    lines = (line_buffer + chunk).split(b"\n")
                    line_buffer = lines.pop()
                    try:
                        for line in lines:
                            event = strict_loads(line)
                            if contains_credential(event):
                                stop = "credential_echo"
                            else:
                                stop = event_stop(event) if isinstance(event, dict) else "invalid_cli_events"
                            if stop:
                                break
                    except (ValueError, OverflowError, UnicodeError, RecursionError):
                        stop = "invalid_cli_events"
                if stop:
                    break
    if stop is None:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            stop = "process_timeout"
    if stop is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            stdout_tail, stderr_tail = process.communicate(timeout=2)
        except subprocess.TimeoutExpired as error:
            # A descendant may still hold an inherited pipe open.
            stdout_tail, stderr_tail = error.output or b"", error.stderr or b""
            process.stdout.close()
            process.stderr.close()
        streams["stdout"].extend(stdout_tail)
        streams["stderr"].extend(stderr_tail)
    return inspect_streams(bytes(streams["stdout"]), bytes(streams["stderr"]), process.returncode, stop)


def require_live_transport():
    # The public exec protocol exposes requested CLI configuration, not which
    # backend model returned a specific response. Never dispatch on that route
    # until the run can independently meet the preregistered audit requirements.
    raise GateError(" ".join(LOGIN_GATES))


def decode_stream(stream):
    if not isinstance(stream, dict):
        raise GateError("missing saved stream")
    if stream.keys() == {"text", "sha256"} and isinstance(stream["text"], str):
        raw = stream["text"].encode("utf-8")
    elif stream.keys() == {"base64", "sha256"} and isinstance(stream["base64"], str):
        raw = base64.b64decode(stream["base64"], validate=True)
    else:
        raise GateError("missing or ambiguous saved stream representation")
    if sha256(raw) != stream.get("sha256"):
        raise GateError("saved stream digest mismatch")
    return raw


def timestamp(value):
    if not isinstance(value, str):
        raise GateError("journal lacks an explicit event timestamp")
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        raise GateError("journal event timestamp is invalid") from None
    if result.tzinfo is None:
        raise GateError("journal event timestamp must include a time zone")
    return result


def audit_journal(data, plan, plan_hash, tier):
    """Recheck raw receipts and recover the boundary without resending anything."""
    events = iter(objects(data))
    header = next(events, {})
    model = header.get("model")
    if (header.get("event") != "run_header" or header.get("schema_version") != 1
            or header.get("channel") != "codex-cli"
            or header.get("phase") != tier or header.get("input_sha256") != plan_hash
            or not MANIFEST_HASH.fullmatch(plan_hash)
            or not isinstance(model, str) or not MODEL_ID.fullmatch(model)):
        raise GateError("journal header does not match the selected frozen plan")

    results, pending = [], None
    for event in events:
        if results:
            raise GateError("journal continued after a blocked, unverified or contaminated receipt")
        index = len(results)
        if (index >= len(plan) or event.get("request_id") != plan[index]["request_id"]
                or event.get("requested_model") != model or type(event.get("attempt")) is not int
                or event["attempt"] != 1):
            raise GateError("journal order, request ID, model or attempt does not match the frozen plan")
        if event.get("event") == "attempt_started" and pending is None:
            submitted = {"model": model, "messages": plan[index]["messages"]}
            if (event.get("request_payload") != submitted
                    or event.get("request_sha256") != sha256(json_bytes(submitted))):
                raise GateError("attempt payload does not match the frozen prompt and requested model")
            timestamp(event.get("started_at"))
            pending = event
            continue
        if event.get("event") != "attempt_finished" or not pending or event.get("terminal") is not True:
            raise GateError("journal contains an unmatched or nonterminal attempt")
        started_at = event.get("started_at")
        finished_at = timestamp(event.get("ended_at"))
        latency = event.get("latency_ms")
        exit_code = event.get("exit_code")
        if (started_at != pending["started_at"] or finished_at < timestamp(started_at)
                or type(latency) not in (int, float) or not math.isfinite(latency) or latency < 0
                or (exit_code is not None and type(exit_code) is not int)):
            raise GateError("journal receipt has invalid timing or exit status")
        if (event.get("returned_model") is not None or event.get("verdict") is not None
                or event.get("tools_verified") is not False):
            raise GateError("Codex CLI journal claims unverified model, verdict or tool evidence")
        outcome = event.get("outcome")
        if outcome == "credential_echo":
            for channel in ("stdout", "stderr"):
                stream = event.get(channel)
                if (not isinstance(stream, dict) or stream.keys() != {"sha256"}
                        or not isinstance(stream["sha256"], str) or not MANIFEST_HASH.fullmatch(stream["sha256"])):
                    raise GateError("credential incident stream must contain only a digest")
            receipt = {"outcome": outcome, "usage": None}
        else:
            forced_stop = outcome if outcome == "process_timeout" else None
            receipt = inspect_streams(decode_stream(event.get("stdout")), decode_stream(event.get("stderr")),
                                      exit_code, forced_stop, requested_model=model)
            if receipt["outcome"] != outcome:
                raise GateError("journal status disagrees with the raw event audit")
        request = {key: value for key, value in plan[index].items() if key not in {"messages", "params"}}
        results.append({**request, "model": model, "returned_model": None, "verdict": None,
                        "failure_reason": receipt["outcome"], "usage": receipt["usage"],
                        "stderr_model_diagnostic": receipt.get("stderr_model_diagnostic"),
                        "latency_ms": latency})
        pending = None
    pending_id = pending["request_id"] if pending else None
    next_id = plan[len(results)]["request_id"] if not pending and len(results) < len(plan) else None
    return {"completed": len(results), "planned": len(plan), "pending_request_id": pending_id,
            "next_unattempted_request_id": next_id, "last_outcome": results[-1]["failure_reason"] if results else None,
            "dispatch_allowed": False, "rows": results}


def run_attempt(cli, row, model, timeout):
    """Refuse this transport without starting a process or creating attempt artifacts."""
    require_live_transport()


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for name in ("check", "run"):
        sub = commands.add_parser(name)
        sub.add_argument("--tier", choices=TIERS, required=True)
        sub.add_argument("--codex-cli", default="codex")
    audit = commands.add_parser("audit", help="inspect saved stdout/stderr without assigning a scorable model")
    audit.add_argument("--stdout", type=Path, required=True)
    audit.add_argument("--stderr", type=Path, required=True)
    audit.add_argument("--exit-code", type=int, required=True)
    audit.add_argument("--requested-model", help="optionally diagnose matching or rerouted session log lines")
    journal = commands.add_parser("audit-journal", help="replay receipts and report the offline checkpoint")
    journal.add_argument("--tier", choices=TIERS, required=True)
    journal.add_argument("--journal", type=Path, required=True)
    journal.add_argument("--output", type=Path, help="optional unscored audit JSONL, created once with mode 0600")
    args = cli.parse_args(argv)
    try:
        if args.action == "audit":
            result = inspect_streams(args.stdout.read_bytes(), args.stderr.read_bytes(), args.exit_code,
                                     requested_model=args.requested_model)
            for channel in ("stdout", "stderr"):
                result[f"{channel}_sha256"] = result.pop(channel)["sha256"]
            result.pop("model_reply", None)
        elif args.action == "audit-journal":
            plan, digest = frozen_plan(args.tier)
            result = audit_journal(args.journal.read_bytes(), plan, digest, args.tier)
            rows = result.pop("rows")
            if args.output:
                payload = b"".join(json_bytes(row) + b"\n" for row in rows)
                fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as file:
                    file.write(payload)
                    file.flush()
                    os.fsync(file.fileno())
        else:
            rows, digest = frozen_plan(args.tier)
            if args.action == "run":
                require_live_transport()
            executable = shutil.which(args.codex_cli)
            if not executable:
                raise GateError("Codex CLI executable not found")
            version = cli_help(executable)
            result = {"tier": args.tier, "rows_per_model": len(rows), "candidate_sha256": digest,
                      "cli_version": version, "cli_sha256": sha256(Path(executable).read_bytes()),
                      "dispatch_allowed": False, "blockers": LOGIN_GATES}
        print(json_bytes(result).decode("utf-8"))
        return 0
    except (KeyError, TypeError, OSError, ValueError, AttributeError, OverflowError, RecursionError,
            subprocess.SubprocessError) as error:
        message = str(error) if isinstance(error, GateError) else type(error).__name__
        print(f"m1 GPT: {message}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
