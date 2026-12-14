from dataclasses import asdict
import unittest

from stage3_2026_12 import gpt_siwc_receipts as audit
from m1_run import json_bytes, sha256
from m1_secondary import raw_stream


MODEL = "gpt-6.1-sol"
EXPECTED_EFFORT = "low"
IDENTITY = "resp_fixture_1"
ANSWER = '{"verdict":"SUPPORTS"}'
USAGE = {"input_tokens": 30, "output_tokens": 5}
CREATED = {"type": "response.created", "sequence_number": 0, "response": {"id": IDENTITY, "output": []}}
DEPLOYMENT = {
    "tier": "pilot", "candidate_sha256": "c" * 64, "deployment_sha256": "d" * 64, "account_binding": "a" * 64,
    "requested_model": MODEL, "expected_returned_model": MODEL, "expected_effort": EXPECTED_EFFORT,
}
PLAN = [{
    "request_id": "gpt3-pilot-00001", "messages": [
        {"role": "system", "content": "Fixture instructions.\n"},
        {"role": "user", "content": "Fixture case.\n"},
    ], "original_gold": "REFUTES",
}]


def sse(*events):
    return b"".join(b"event: " + event["type"].encode("ascii") + b"\r\ndata: " + json_bytes(event) + b"\r\n\r\n"
                    for event in events)


def terminal(kind="completed", **overrides):
    response = {
        "id": IDENTITY, "model": MODEL, "status": kind, "tools": [], "usage": USAGE,
        "reasoning": {"effort": EXPECTED_EFFORT},
        "output": [{"id": "rs_1", "type": "reasoning", "summary": []},
                   {"id": "msg_1", "type": "message", "role": "assistant", "status": "completed",
                    "content": [{"type": "output_text", "text": ANSWER, "annotations": []}]}],
        **overrides,
    }
    return {"type": f"response.{kind}", "sequence_number": 2, "response": response}


def inspect(raw, status=200):
    return audit.inspect_receipt(status, raw, MODEL, expected_effort=EXPECTED_EFFORT)


def jsonl(*events):
    return b"".join(json_bytes(event) + b"\n" for event in events)


def attempt_records(raw, status=200, attempt=1, *, terminal=True):
    payload = audit.stage3_request(PLAN[0], MODEL, EXPECTED_EFFORT)
    base = {"request_id": PLAN[0]["request_id"], "requested_model": MODEL,
            "started_at": "2026-12-14T00:00:00+08:00", "attempt": attempt}
    start = {**base, "event": "attempt_started", "request_payload": payload,
             "request_sha256": sha256(json_bytes(payload))}
    finish = {**base, "event": "attempt_finished", **asdict(inspect(raw, status)), "terminal": terminal,
              "latency_ms": 200, "ended_at": "2026-12-14T00:00:01+08:00",
              "http_headers": {"Content-Type": "text/event-stream; charset=utf-8"},
              "http_status": status, "response_stream": raw_stream(raw)}
    return start, finish


class ReceiptTests(unittest.TestCase):
    def test_success_comes_from_one_completed_response_after_created(self):
        result = inspect(b": keepalive\r\n\r\n" + sse(CREATED, terminal()) + b"data: [DONE]\n\n")
        self.assertEqual((result.outcome, result.returned_model, result.response_id),
                         ("success", MODEL, IDENTITY))
        self.assertEqual((result.model_reply, result.usage, result.reasoning_status),
                         (ANSWER, USAGE, "reported_match"))

    def test_mismatch_retains_actual_withheld_reply_and_usage(self):
        result = inspect(sse(CREATED, terminal(model="gpt-6.2-sol")))
        self.assertEqual((result.outcome, result.returned_model, result.usage),
                         ("model_mismatch", "gpt-6.2-sol", USAGE))
        self.assertIsNone(result.model_reply)

    def test_model_never_inferred_from_creation_or_model_fabricated_text(self):
        initial = {**CREATED, "response": {**CREATED["response"], "model": MODEL}}
        result = inspect(sse(initial, terminal(model=None)))
        self.assertEqual(result.outcome, "model_unverified")
        self.assertIsNone(result.returned_model)
        self.assertIsNone(result.model_reply)

    def test_effort_can_be_nested_direct_absent_or_mismatched(self):
        cases = (
            ({"reasoning": None, "reasoning_effort": EXPECTED_EFFORT}, ("success", "reported_match")),
            ({"reasoning": None}, ("success", "not_reported")),
            ({"reasoning": {"effort": "high"}}, ("reasoning_mismatch", "mismatch")),
            ({"reasoning_effort": "high"}, ("reasoning_mismatch", "mismatch")),
        )
        for fields, expected in cases:
            with self.subTest(fields=fields):
                result = inspect(sse(CREATED, terminal(**fields)))
                self.assertEqual((result.outcome, result.reasoning_status), expected)

    def test_unknown_and_recognizable_tool_events_stop(self):
        cases = (
            ({"type": "response.web_search_call.searching"}, "tool_output"),
            ({"type": "response.output_item.added", "item": {"type": "function_call"}}, "tool_output"),
            ({"type": "response.output_text.annotation.added"}, "tool_output"),
            ({"type": "response.future_event"}, "invalid_sse"),
        )
        for middle, expected in cases:
            with self.subTest(event=middle["type"]):
                result = inspect(sse(CREATED, {**middle, "sequence_number": 1}, terminal()))
                self.assertEqual(result.outcome, expected)
                self.assertIsNone(result.model_reply)
        self.assertEqual(inspect(sse(CREATED, terminal(tools=[{"type": "web_search"}]))).outcome, "tool_output")

    def test_broken_lifecycle_sse_and_multiple_responses_fail_closed(self):
        stream = sse(CREATED, terminal())
        for broken in (stream[:-2], stream + sse(terminal()), sse(terminal()),
                       sse(CREATED, terminal(id="resp_other")), sse(CREATED, CREATED, terminal()),
                       stream.replace(b"event: response.created", b"event: response.unrelated", 1),
                       stream.replace(b'"sequence_number":2', b'"sequence_number":0')):
            with self.subTest(broken=broken):
                self.assertEqual(inspect(broken).outcome, "invalid_sse")

    def test_failure_incomplete_and_quota_outcomes(self):
        for reason, expected in (
            ("max_output_tokens", "finish_length"), ("content_filter", "finish_content_filter"),
            ("steered", "incomplete_response"),
        ):
            with self.subTest(reason=reason):
                result = inspect(sse(CREATED, terminal("incomplete", incomplete_details={"reason": reason},
                                                       output=[], usage=None)))
                self.assertEqual((result.outcome, result.returned_model), (expected, MODEL))
                self.assertIsNone(result.model_reply)
        failed = terminal("failed", error={"code": "server_error"}, usage=None)
        self.assertEqual(inspect(sse(CREATED, failed)).outcome, "provider_rejected")
        self.assertEqual(inspect(b"", 429).outcome, "quota_stop")
        self.assertEqual(inspect(b"", 403).outcome, "auth_rejected")
        error = {"type": "error", "code": "subscription_sharing_usage_limit_exceeded"}
        self.assertEqual(inspect(sse(error)).outcome, "quota_stop")

    def test_secret_in_escaped_fields_is_not_a_receipt(self):
        raw = sse(CREATED, terminal()).replace(b'"tools":[]', b'"tools":[],"access_tok\\u0065n":"synthetic"')
        self.assertEqual(inspect(raw).outcome, "credential_echo")


class JournalTests(unittest.TestCase):
    def test_payload_contains_only_frozen_prompt_and_explicit_effort(self):
        request = audit.stage3_request(PLAN[0], MODEL, EXPECTED_EFFORT)
        self.assertEqual(request, {
            "model": MODEL, "input": [{"role": "user", "content": "Fixture case.\n"}],
            "instructions": "Fixture instructions.\n", "store": False, "stream": True,
            "reasoning": {"effort": EXPECTED_EFFORT},
        })

    def test_replay_binds_payload_explicit_model_and_quota_retry_to_candidate(self):
        header = audit.journal_header(**DEPLOYMENT)
        records = [
            *attempt_records(b"", 429, terminal=False),
            *attempt_records(sse(CREATED, terminal()), attempt=2),
        ]
        run = audit.audit_journal(jsonl(header, *records), PLAN, **DEPLOYMENT)
        self.assertEqual(len(run.attempts), 1)
        self.assertEqual(run.attempts[0].requested_model, MODEL)
        self.assertEqual(run.attempts[0].returned_model, MODEL)
        self.assertEqual(run.attempts[0].model_reply, ANSWER)

    def test_replay_rejects_forged_caches_and_tampered_payload(self):
        header = audit.journal_header(**DEPLOYMENT)
        start, finish = attempt_records(sse(CREATED, terminal()))
        with self.assertRaisesRegex(audit.gpt_cli.GateError, "payload"):
            audit.audit_journal(jsonl(header, {**start, "request_payload": {}}, finish), PLAN, **DEPLOYMENT)
        with self.assertRaisesRegex(audit.gpt_cli.GateError, "cached"):
            audit.audit_journal(jsonl(header, start, {**finish, "returned_model": "invented"}), PLAN, **DEPLOYMENT)
        with self.assertRaisesRegex(audit.gpt_cli.GateError, "digest"):
            forged = {**finish, "response_stream": {**finish["response_stream"], "sha256": "0" * 64}}
            audit.audit_journal(jsonl(header, start, forged), PLAN, **DEPLOYMENT)
        with self.assertRaisesRegex(audit.gpt_cli.GateError, "in-flight"):
            audit.audit_journal(jsonl(header, start), PLAN, **DEPLOYMENT)

    def test_replay_rejects_follow_on_attempt_after_mismatch(self):
        header = audit.journal_header(**DEPLOYMENT)
        records = attempt_records(sse(CREATED, terminal(model="gpt-6.2-sol")))
        partial = audit.audit_journal(jsonl(header, *records), PLAN, **DEPLOYMENT)
        self.assertEqual(partial.attempts[0].returned_model, "gpt-6.2-sol")
        with self.assertRaisesRegex(audit.gpt_cli.GateError, "continued after"):
            audit.audit_journal(jsonl(header, *records, records[0]), PLAN, **DEPLOYMENT)

    def test_production_replay_reopens_candidate_freeze(self):
        header = audit.journal_header(**DEPLOYMENT)
        with self.assertRaisesRegex(audit.gpt_cli.GateError, "candidate hash"):
            audit.audit_frozen_journal(jsonl(header), **DEPLOYMENT)
        _, valid_hash = audit.gpt_cli.frozen_plan("pilot")
        config = {**DEPLOYMENT, "candidate_sha256": valid_hash}
        run = audit.audit_frozen_journal(jsonl(audit.journal_header(**config)), **config)
        self.assertEqual(run.attempts, ())


if __name__ == "__main__":
    unittest.main()
