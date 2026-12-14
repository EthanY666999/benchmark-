"""Offline replay of Stage 3 Sign in with ChatGPT Responses receipts."""

from dataclasses import dataclass, replace
import math
import re

from stage3_2026_12 import gpt_cli
from m1_gpt_siwc import QUOTA_CODES, inspect_response, provider_code, response_request
from m1_run import RunError, json_bytes, sha256, strict_loads


CHANNEL = "openai-siwc-responses"
EFFORTS = {"low", "medium"}
MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,159}\Z")
RESPONSE_ID = re.compile(r"resp_[A-Za-z0-9_-]{1,200}\Z")
TERMINAL_EVENTS = {"response.completed", "response.failed", "response.incomplete"}
SNAPSHOTS = TERMINAL_EVENTS | {"response.created", "response.in_progress"}
NO_TOOL_EVENTS = SNAPSHOTS | {"error"} | {
    "response." + event + "." + suffix
    for event, suffixes in (
        ("output_item", ("added", "done")), ("content_part", ("added", "done")),
        ("output_text", ("delta", "done")), ("refusal", ("delta", "done")),
        ("reasoning_summary_part", ("added", "done")), ("reasoning_summary_text", ("delta", "done")),
        ("reasoning_text", ("delta", "done")),
    )
    for suffix in suffixes
}
HARD_STOPS = frozenset({
    "auth_rejected", "quota_stop", "transport_failure", "invalid_sse", "tool_output", "credential_echo",
    "model_mismatch", "model_unverified", "reasoning_mismatch", "provider_unavailable", "provider_rejected",
    "incomplete_response", "non_text_response", "interrupted_unknown",
})


@dataclass(frozen=True)
class Receipt:
    outcome: str
    returned_model: str | None = None
    response_id: str | None = None
    model_reply: str | None = None
    usage: dict | None = None
    reasoning_status: str | None = None


def stage3_request(row, model, effort):
    """Build the exact comparison payload from one candidate, with no history or tools."""
    if not isinstance(model, str) or not gpt_cli.MODEL_ID.fullmatch(model) or effort not in EFFORTS:
        raise gpt_cli.GateError("invalid Stage 3 model or reasoning effort")
    messages = row.get("messages")
    if (not isinstance(messages, list) or len(messages) != 2
            or any(not isinstance(message, dict) or message.keys() != {"role", "content"}
                   or not isinstance(message["content"], str) or not message["content"].strip()
                   for message in messages)
            or [message["role"] for message in messages] != ["system", "user"]):
        raise gpt_cli.GateError("invalid Stage 3 candidate prompt")
    return {**response_request({"model": model, "messages": messages}), "reasoning": {"effort": effort}}


def stream_events(raw):
    """Decode raw SSE frames without synthesizing a terminal frame at EOF."""
    if not raw.endswith(b"\n"):
        raise ValueError("unfinished SSE line")
    data, event_type, done = [], None, False
    for line in raw.split(b"\n")[:-1]:
        line = line.removesuffix(b"\r")
        if line.startswith(b":"):
            continue
        if not line:
            if not data:
                if event_type is not None:
                    raise ValueError("missing data in typed SSE frame")
                continue
            if done:
                raise ValueError("data after SSE terminator")
            payload = b"\n".join(data)
            if payload == b"[DONE]" and event_type is None:
                done = True
            else:
                event = strict_loads(payload.decode("utf-8"))
                if (not isinstance(event, dict) or not isinstance(event.get("type"), str)
                        or (event_type is not None and event_type != event["type"])):
                    raise ValueError("invalid named SSE event")
                yield event
            data, event_type = [], None
            continue
        name, separator, value = line.partition(b":")
        if not separator:
            raise ValueError("unrecognized SSE field format")
        value = value.removeprefix(b" ")
        if name == b"data":
            data.append(value)
        elif name == b"event" and event_type is None:
            event_type = value.decode("ascii")
        else:
            raise ValueError("unrecognized or repeated SSE field")
    if data or event_type is not None:
        raise ValueError("unfinished SSE frame")


def _valid(pattern, value):
    return isinstance(value, str) and pattern.fullmatch(value) is not None


def _tool_event(event):
    kind = event["type"]
    if "call" in kind or "tool" in kind or kind == "response.output_text.annotation.added":
        return True
    response = event.get("response")
    if isinstance(response, dict) and response.get("tools") not in (None, []):
        return True
    output = response.get("output") if isinstance(response, dict) else None
    items = output if isinstance(output, list) else []
    if kind.startswith("response.output_item."):
        items = [*items, event.get("item")]
    for item in items:
        if not isinstance(item, dict) or item.get("type") not in {"message", "reasoning"}:
            return True
        if any(isinstance(part, dict) and part.get("annotations") for part in (item.get("content") or [])):
            return True
    part = event.get("part")
    return isinstance(part, dict) and bool(part.get("annotations"))


def _reasoning(snapshots, expected_effort):
    reported = []
    for snapshot in snapshots:
        reasoning = snapshot.get("reasoning")
        effort = snapshot.get("reasoning_effort")
        if effort is not None:
            reported.append(effort)
        if reasoning is not None:
            if not isinstance(reasoning, dict):
                return "mismatch"
            if reasoning.get("effort") is not None:
                reported.append(reasoning["effort"])
    if any(effort != expected_effort for effort in reported):
        return "mismatch"
    terminal = snapshots[-1]
    if terminal.get("reasoning_effort") == expected_effort or (terminal.get("reasoning") or {}).get(
        "effort"
    ) == expected_effort:
        return "reported_match"
    return "not_reported"


def _usage(response):
    usage = response.get("usage")
    if usage is None:
        return None
    if (not isinstance(usage, dict) or any(type(usage.get(name)) is not int or usage[name] < 0
                                           for name in ("input_tokens", "output_tokens"))):
        raise ValueError("invalid terminal usage")
    return usage


def _terminal_receipt(events, model, effort):
    kind = events[-1]["type"]
    response = events[-1].get("response")
    if kind == "error":
        if any(_tool_event(event) for event in events):
            return Receipt("tool_output")
        if any(event["type"] in TERMINAL_EVENTS for event in events[:-1]):
            return Receipt("invalid_sse")
        code = provider_code(events[-1])
        return Receipt("quota_stop" if isinstance(code, str) and code in QUOTA_CODES else "provider_rejected")
    if kind not in TERMINAL_EVENTS or not isinstance(response, dict):
        return Receipt("invalid_sse")
    identity = response.get("id")
    if not _valid(RESPONSE_ID, identity):
        return Receipt("invalid_sse")
    lifecycle = [event["type"] for event in events if event["type"] in SNAPSHOTS]
    if lifecycle not in (["response.created", kind], ["response.created", "response.in_progress", kind]):
        return Receipt("invalid_sse")
    snapshots = [event.get("response") for event in events if event["type"] in SNAPSHOTS]
    if (events[0]["type"] != "response.created"
            or any(not isinstance(snapshot, dict) or snapshot.get("id") != identity for snapshot in snapshots)
            or any(event.get("response_id") not in (None, identity) for event in events)
            or response.get("status") != kind.removeprefix("response.")):
        return Receipt("invalid_sse")
    reported = response.get("model")
    actual = reported if _valid(MODEL, reported) else None
    reasoning = _reasoning(snapshots, effort)
    try:
        usage = _usage(response)
    except ValueError:
        return Receipt("invalid_sse", actual, identity, reasoning_status=reasoning)
    receipt = Receipt("invalid_sse", actual, identity, usage=usage, reasoning_status=reasoning)
    if any(_tool_event(event) for event in events):
        return replace(receipt, outcome="tool_output")
    if any(event["type"] not in NO_TOOL_EVENTS or event["type"] == "error" for event in events):
        return receipt
    if any(snapshot.get("previous_response_id") is not None or snapshot.get("conversation") is not None
           or snapshot.get("store") not in (False, None) for snapshot in snapshots):
        return receipt
    if actual is not None and actual != model:
        return replace(receipt, outcome="model_mismatch")
    if any(snapshot.get("model") not in (actual, None) for snapshot in snapshots[:-1]) and actual is not None:
        return receipt
    if reasoning == "mismatch":
        return replace(receipt, outcome="reasoning_mismatch")
    if kind == "response.failed":
        code = provider_code(response)
        outcome = "quota_stop" if isinstance(code, str) and code in QUOTA_CODES else "provider_rejected"
        return replace(receipt, outcome=outcome)
    if actual is None:
        return replace(receipt, outcome="model_unverified")
    if kind == "response.incomplete":
        details = response.get("incomplete_details")
        reason = details.get("reason") if isinstance(details, dict) else None
        outcomes = {"max_output_tokens": "finish_length", "content_filter": "finish_content_filter"}
        return replace(receipt, outcome=outcomes.get(reason, "incomplete_response"))
    if usage is None or not isinstance(response.get("output"), list):
        return receipt
    messages = [item for item in response["output"] if item["type"] == "message"]
    if (len(messages) != 1 or messages[0].get("role") != "assistant"
            or messages[0].get("status") not in ("completed", None)):
        return receipt
    blocks = messages[0].get("content")
    if not isinstance(blocks, list) or not blocks or any(
        not isinstance(block, dict) or block.get("type") != "output_text" or not isinstance(block.get("text"), str)
        for block in blocks
    ):
        return replace(receipt, outcome="non_text_response")
    reply = "".join(block["text"] for block in blocks)
    reply.encode("utf-8")
    return replace(receipt, outcome="success", model_reply=reply)


def inspect_receipt(status, raw, expected_returned_model, *, expected_effort="medium"):
    """Derive the terminal result from the direct HTTPS body's exact SSE bytes."""
    if not _valid(MODEL, expected_returned_model) or expected_effort not in EFFORTS:
        raise gpt_cli.GateError("invalid frozen Stage 3 response binding")
    if status is None:
        return Receipt("transport_failure")
    if type(status) is not int or not 100 <= status <= 599:
        return Receipt("invalid_sse")
    try:
        if status != 200:
            outcome, _ = inspect_response(status, raw, expected_returned_model)
            return Receipt(outcome)
        events = list(stream_events(raw))
        if not events:
            return Receipt("invalid_sse")
        if any(gpt_cli.contains_credential(event) for event in events):
            return Receipt("credential_echo")
        sequence = [event.get("sequence_number") for event in events]
        if any(number is not None for number in sequence) and (
            any(type(number) is not int or number < 0 for number in sequence)
            or any(left >= right for left, right in zip(sequence, sequence[1:]))
        ):
            return Receipt("invalid_sse")
        return _terminal_receipt(events, expected_returned_model, expected_effort)
    except (RunError, AttributeError, KeyError, TypeError, ValueError, UnicodeError, RecursionError):
        return Receipt("invalid_sse")


def replay_receipt(record, expected_returned_model, *, expected_effort="medium"):
    """Audit saved status and raw SSE, independently of cached model/text fields."""
    stream = record.get("response_stream")
    headers = record.get("http_headers")
    claimed = record.get("outcome")
    if not isinstance(headers, dict) or any(
        name not in {"Content-Type", "X-Request-Id", "Retry-After"} or not isinstance(value, str)
        for name, value in headers.items()
    ):
        raise gpt_cli.GateError("invalid Stage 3 HTTP header receipt")
    if claimed == "credential_echo":
        if (not isinstance(stream, dict) or stream.keys() != {"sha256"}
                or not _valid(gpt_cli.MANIFEST_HASH, stream["sha256"]) or headers):
            raise gpt_cli.GateError("a credential incident receipt may retain only the raw body digest")
        return Receipt("credential_echo")
    raw = gpt_cli.decode_stream(stream)
    if (gpt_cli.CREDENTIAL.search(raw) or gpt_cli.contains_credential(headers)):
        raise gpt_cli.GateError("saved HTTP receipt contains a suspected credential")
    status = record.get("http_status")
    if status == 200 and headers.get("Content-Type", "").partition(";")[0].strip().casefold() != "text/event-stream":
        receipt = Receipt("invalid_sse")
    else:
        receipt = inspect_receipt(status, raw, expected_returned_model, expected_effort=expected_effort)
    if receipt.outcome == "credential_echo":
        raise gpt_cli.GateError("saved HTTP receipt contains a suspected escaped credential")
    if claimed == "transport_failure" and receipt.outcome in {"invalid_sse", "success", "finish_length",
                                                              "finish_content_filter"}:
        return replace(receipt, outcome="transport_failure", model_reply=None)
    return receipt


def journal_header(*, tier, candidate_sha256, deployment_sha256, account_binding, requested_model,
                   expected_returned_model, expected_effort):
    if (tier not in gpt_cli.TIERS or not all(_valid(gpt_cli.MANIFEST_HASH, field) for field in (
        candidate_sha256, deployment_sha256, account_binding,
    )) or not _valid(gpt_cli.MODEL_ID, requested_model) or not _valid(MODEL, expected_returned_model)
            or expected_effort not in EFFORTS):
        raise gpt_cli.GateError("invalid Stage 3 journal deployment binding")
    return {"event": "run_header", "schema_version": 1, "phase": f"gpt_stage3_{tier}", "channel": CHANNEL,
            "candidate_sha256": candidate_sha256, "deployment_sha256": deployment_sha256,
            "account_binding": account_binding, "model": requested_model,
            "expected_returned_model": expected_returned_model, "reasoning_effort": expected_effort}


def audit_journal(data, plan, *, tier, candidate_sha256, deployment_sha256, account_binding, requested_model,
                  expected_returned_model, expected_effort="medium"):
    """Replay a plan prefix or completed Stage 3 journal without performing any online action."""
    from stage3_2026_12.gpt_analysis import AuditedAttempt, AuditedRun

    expected = journal_header(tier=tier, candidate_sha256=candidate_sha256, deployment_sha256=deployment_sha256,
                              account_binding=account_binding, requested_model=requested_model,
                              expected_returned_model=expected_returned_model, expected_effort=expected_effort)
    events = iter(gpt_cli.objects(data))
    header = next(events, {})
    if any(header.get(key) != value for key, value in expected.items()) or type(header["schema_version"]) is not int:
        raise gpt_cli.GateError("Stage 3 journal does not match the selected deployment")
    attempts, pending, retry, stopped = [], None, 1, False
    response_ids = set()
    for event in events:
        index = len(attempts)
        if stopped:
            raise gpt_cli.GateError("Stage 3 journal continued after a non-quota hard stop")
        if (index >= len(plan) or event.get("request_id") != plan[index]["request_id"]
                or event.get("requested_model") != requested_model or type(event.get("attempt")) is not int
                or event["attempt"] != retry):
            raise gpt_cli.GateError("Stage 3 order, request or attempt number differs from the plan")
        kind = event.get("event")
        if kind == "attempt_started" and pending is None:
            payload = stage3_request(plan[index], requested_model, expected_effort)
            if event.get("request_payload") != payload or event.get("request_sha256") != sha256(json_bytes(payload)):
                raise gpt_cli.GateError("Stage 3 attempt payload differs from the frozen question")
            gpt_cli.timestamp(event.get("started_at"))
            pending = event
            continue
        if kind != "attempt_finished" or pending is None or type(event.get("terminal")) is not bool:
            raise gpt_cli.GateError("unmatched Stage 3 attempt finish")
        finished_at = gpt_cli.timestamp(event.get("ended_at"))
        latency = event.get("latency_ms")
        if (event.get("started_at") != pending["started_at"] or finished_at < gpt_cli.timestamp(pending["started_at"])
                or type(latency) not in (float, int) or not math.isfinite(latency) or latency < 0):
            raise gpt_cli.GateError("invalid Stage 3 attempt timing")
        receipt = replay_receipt(event, expected_returned_model, expected_effort=expected_effort)
        if any(event.get(field) != getattr(receipt, field) for field in (
            "outcome", "returned_model", "response_id", "model_reply", "usage", "reasoning_status",
        )):
            raise gpt_cli.GateError("cached Stage 3 fields disagree with the independently replayed HTTP receipt")
        if receipt.response_id is not None:
            if receipt.response_id in response_ids:
                raise gpt_cli.GateError("Stage 3 journal reused a service response ID")
            response_ids.add(receipt.response_id)
        pending = None
        if receipt.outcome == "quota_stop" and event.get("http_status") != 200:
            if event["terminal"] or receipt.returned_model is not None:
                raise gpt_cli.GateError("non-admitted quota stop must preserve the request for a later window")
            retry += 1
            continue
        if not event["terminal"]:
            raise gpt_cli.GateError("non-quota attempt must have a terminal outcome")
        attempts.append(AuditedAttempt(event["request_id"], requested_model, receipt.returned_model, receipt.outcome,
                                       receipt.model_reply, latency, receipt.usage))
        stopped = receipt.outcome in HARD_STOPS
        retry = 1
    if pending is not None:
        raise gpt_cli.GateError("Stage 3 journal contains an unresolved in-flight attempt")
    return AuditedRun(tier, candidate_sha256, deployment_sha256, CHANNEL, requested_model, expected_returned_model,
                      sha256(data), tuple(attempts))


def audit_frozen_journal(data, *, tier, candidate_sha256, deployment_sha256, account_binding, requested_model,
                         expected_returned_model, expected_effort, directory=gpt_cli.ROOT):
    """Independently reload the candidate when replaying actual experiment data."""
    plan, confirmed_sha256 = gpt_cli.frozen_plan(tier, directory)
    if confirmed_sha256 != candidate_sha256:
        raise gpt_cli.GateError("Stage 3 deployment candidate hash differs from the original freeze")
    return audit_journal(data, plan, tier=tier, candidate_sha256=confirmed_sha256,
                         deployment_sha256=deployment_sha256, account_binding=account_binding,
                         requested_model=requested_model, expected_returned_model=expected_returned_model,
                         expected_effort=expected_effort)
