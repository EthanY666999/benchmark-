"""Verify known native transport metadata before applying the frozen event audit."""

from datetime import datetime
from pathlib import Path
import re
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from gpt_cli import GateError, strict_loads
from gpt_codex_session import audit_events, digest


CODE_MODE_WARNING = (
    "Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; "
    "enable `features.code_mode_host` and install `codex-code-mode-host`."
)
HTTPS_FALLBACK_WARNING = "Falling back from WebSockets to HTTPS transport. request timed out"
CONTEXT_TEXT = re.compile(
    r"<environment_context>\n  <current_date>([0-9]{4}-[0-9]{2}-[0-9]{2})</current_date>\n"
    r"  <timezone>([A-Za-z0-9_./+-]+)</timezone>\n</environment_context>"
)


def notification_envelope(event):
    return (set(event) == {"method", "params"} or set(event) == {"method", "params", "emittedAtMs"}
            and type(event["emittedAtMs"]) is int and event["emittedAtMs"] > 0)


def code_mode_warning(event, thread_id):
    return (notification_envelope(event) and event["method"] == "warning"
            and isinstance(thread_id, str) and bool(thread_id)
            and event["params"] == {"threadId": thread_id, "message": CODE_MODE_WARNING})


def env_wrapper(item, turn_id):
    metadata = item.get("internal_chat_message_metadata_passthrough")
    if (item.get("type") != "message" or item.get("role") != "user" or not isinstance(metadata, dict)
            or metadata.get("content_item_kinds") != ["environments.environment_context"]):
        return False
    if (set(item) != {"type", "id", "role", "content", "internal_chat_message_metadata_passthrough"}
            or set(metadata) != {"turn_id", "create_time", "content_item_kinds", "content_item_metadata"}
            or not isinstance(item.get("id"), str) or not item["id"] or metadata["turn_id"] != turn_id
            or not isinstance(turn_id, str) or not turn_id):
        raise GateError("native environment wrapper is not bound to the current turn")
    provenance = metadata["content_item_metadata"]
    if (provenance != [{"provenance": {"type": "harness", "hook": False}}]
            or provenance[0]["provenance"]["hook"] is not False):
        raise GateError("native environment wrapper lacks verified harness provenance")
    contents = item["content"]
    if (not isinstance(contents, list) or len(contents) != 1 or not isinstance(contents[0], dict)
            or set(contents[0]) != {"type", "text"} or contents[0]["type"] != "input_text"
            or not isinstance(contents[0]["text"], str)):
        raise GateError("native environment wrapper contains unexpected content")
    match = CONTEXT_TEXT.fullmatch(contents[0]["text"])
    if not match or type(metadata["create_time"]) not in (int, float):
        raise GateError("native environment wrapper contains more than date and timezone")
    try:
        actual_date = datetime.fromtimestamp(metadata["create_time"], ZoneInfo(match[2])).date().isoformat()
    except (ValueError, OverflowError, OSError, ZoneInfoNotFoundError) as error:
        raise GateError("native environment wrapper has invalid date or timezone evidence") from error
    if actual_date != match[1]:
        raise GateError("native environment date disagrees with its harness timestamp")
    return True


def reconnect_notice(event, thread_id, turn_id, expected_retry):
    return (2 <= expected_retry <= 5 and notification_envelope(event)
            and isinstance(turn_id, str) and bool(turn_id)
            and event["params"] == {
                "error": {"message": f"Reconnecting... {expected_retry}/5",
                          "codexErrorInfo": {"responseStreamDisconnected": {"httpStatusCode": None}},
                          "additionalDetails": "request timed out", "misalignment": None},
                "willRetry": True, "threadId": thread_id, "turnId": turn_id,
            } and event["params"]["willRetry"] is True)


def project_native_events(stdout, request):
    if stdout and not stdout.endswith(b"\n"):
        raise GateError("incomplete original native event stream")
    keep = []
    meta = {"code_mode_disabled": 0, "harness_environment": 0,
            "transport_retries": 0, "websocket_fallback": 0, "checked_effort_updates": 0}
    thread_id = turn_id = None
    seen_question = seen_assistant = turn_finished = False
    last_reconnect = False
    response_completions = 0
    for line in stdout.splitlines(keepends=True):
        event = strict_loads(line)
        method = event.get("method")
        params = event.get("params", {})
        immediately_after_retry = last_reconnect
        last_reconnect = False
        if method is None and event.get("id") == 2:
            thread_id = event.get("result", {}).get("thread", {}).get("id")
        if method == "turn/started":
            turn_id = params.get("turn", {}).get("id")
        if method == "turn/completed":
            turn_finished = True
        if code_mode_warning(event, thread_id) and turn_id is None and not meta["code_mode_disabled"]:
            meta["code_mode_disabled"] = 1
            continue
        if method == "error" and not seen_assistant and not turn_finished:
            if reconnect_notice(event, thread_id, turn_id, meta["transport_retries"] + 2):
                meta["transport_retries"] += 1
                last_reconnect = True
                continue
        if (method == "warning" and notification_envelope(event) and not seen_assistant
                and not turn_finished and immediately_after_retry
                and meta["transport_retries"] == 4 and not meta["websocket_fallback"]
                and params == {"threadId": thread_id, "message": HTTPS_FALLBACK_WARNING}):
            meta["websocket_fallback"] = 1
            continue
        if method == "rawResponseItem/completed":
            item = params.get("item", {})
            if item.get("type") == "configuration_update":
                if item != {"type": "configuration_update", "reasoning": {"effort": request.effort}}:
                    raise GateError("observed native reasoning configuration differs from requested effort")
                meta["checked_effort_updates"] += 1
            if item.get("role") == "user":
                if env_wrapper(item, turn_id):
                    if (not notification_envelope(event) or set(params) != {"threadId", "turnId", "item"}
                            or params["threadId"] != thread_id or params["turnId"] != turn_id or seen_question
                            or seen_assistant or turn_finished or meta["harness_environment"]):
                        raise GateError("duplicate, misplaced, or unbound native environment wrapper")
                    meta["harness_environment"] = 1
                    continue
                seen_question = True
            if item.get("role") == "assistant" or item.get("type") == "reasoning":
                seen_assistant = True
        if method in ("item/completed", "item/started"):
            item_kind = params.get("item", {}).get("type")
            seen_question |= item_kind == "userMessage"
            seen_assistant |= item_kind in ("agentMessage", "reasoning")
        if method == "rawResponse/completed":
            response_completions += 1
            seen_assistant = True
        keep.append(line)
    if meta["transport_retries"] and response_completions != 1:
        raise GateError("native reconnect did not end in exactly one auditable response completion")
    return b"".join(keep), meta


def audit_native_events(request, cwd, stdout, stderr=b""):
    raw_hash = digest(stdout)
    try:
        projected, meta = project_native_events(stdout, request)
    except (KeyError, AttributeError, TypeError, ValueError, UnicodeError, RecursionError) as error:
        result = audit_events(request, cwd, stdout, stderr)
        result.update(eligible=False, verdict=None, reason=str(error), projected_stdout_sha256=None,
                      native_metadata=None)
    else:
        result = audit_events(request, cwd, projected, stderr)
        result.update(projected_stdout_sha256=result["stdout_sha256"], native_metadata=meta)
    result["stdout_sha256"] = raw_hash
    return result


def reaudit_pilot(request, directory, original_result):
    directory = Path(directory)
    stdout = (directory / "stdout.jsonl").read_bytes()
    stderr = (directory / "stderr.log").read_bytes()
    input_log = (directory / "input.jsonl").read_bytes()
    if (digest(stdout) != original_result.get("stdout_sha256") or digest(stderr) != original_result.get("stderr_sha256")
            or digest(input_log) != original_result.get("input_sha256")):
        raise GateError("original pilot artifact hashes do not match the retained bytes")
    cwd = original_result.get("cwd")
    baseline = audit_events(request, cwd, stdout, stderr)
    if (original_result.get("turn_requested") is not True or original_result.get("eligible") is not False
            or original_result.get("reason") != baseline["reason"] or baseline["eligible"]
            or any(original_result.get(k) != baseline[k] for k in (
                "request_id", "plan_sha256", "requested_model", "requested_effort", "expected_user_sha256",
                "frozen_system_sha256",
            ))):
        raise GateError("original pilot failure is not attributable to the frozen event classification")
    reviewed = audit_native_events(request, cwd, stdout, stderr)
    if not reviewed["eligible"]:
        raise GateError(f"reviewed pilot event stream still fails audit: {reviewed['reason']}")
    return {**original_result, **reviewed}
