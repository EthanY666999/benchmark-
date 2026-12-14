"""Resume a frozen native GPT run after one of two proved unsent setup errors."""

import fcntl
import json
from pathlib import Path
import re
import time

from gpt_cli import GateError, frozen_plan, objects, sha256, strict_loads
from gpt_codex_catalog_supervisor import (
    CATALOG_TIMEOUT, JOURNAL, PRETURN_REASON, RETRY_SECONDS, TIER, current_pro_snapshot,
    verify_policy_and_deployment, verify_setup_only,
)
from gpt_codex_standard import STAGE, request_for, verify_raw_files
from gpt_codex_terra_pipeline import run_with_meter_retry


POLICY = "GPT_CODEX_TERRA_SETUP_RECOVERY.md"
WEBSOCKET_SETUP = re.compile(
    rb"\x1b\[2m[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z\x1b\[0m "
    rb"\x1b\[31mERROR\x1b\[0m \x1b\[2mcodex_api::endpoint::responses_websocket\x1b\[0m\x1b\[2m:\x1b\[0m "
    rb"failed to connect to Responses WebSocket \x1b\[3mstage\x1b\[0m\x1b\[2m=\x1b\[0mUnknown\n"
)


def setup_diagnostic(data):
    if CATALOG_TIMEOUT.fullmatch(data):
        return "catalogue_timeout"
    if WEBSOCKET_SETUP.fullmatch(data):
        return "websocket_setup_unknown"
    return None


def latest_retriable_stop(stage, plan, plan_hash, *, target=None):
    rows = list(objects((stage / JOURNAL).read_bytes()))
    stop = rows[-1]
    result = stop.get("result", {})
    if (stop.get("event") != "outcome" or (target is not None and result != target)
            or result.get("turn_requested") is not False or result.get("eligible") is not False
            or result.get("reason") != PRETURN_REASON or result.get("stop_after") is not True
            or result.get("quota_after") is not None or not current_pro_snapshot(result.get("quota_before"), time.time())):
        return None
    directory = verify_raw_files(stop, stage, TIER)
    classification = setup_diagnostic((directory / "stderr.log").read_bytes())
    if classification is None:
        return None
    receipt = directory / "receipt.json"
    if receipt.is_symlink() or strict_loads(receipt.read_bytes()) != result:
        raise GateError("setup stop receipt does not match the archived journal outcome")
    outgoing = list(objects((directory / "input.jsonl").read_bytes()))
    if [(row.get("method"), row.get("id")) for row in outgoing] != [
        ("initialize", 1), ("initialized", None), ("thread/start", 2), ("mcpServerStatus/list", 4),
    ]:
        raise GateError("setup stop stdin contains a non-setup RPC")
    request = request_for(plan[stop["index"] - 1], plan_hash, stop["model"])
    cwd = Path(result["cwd"])
    if (request.request_id != stop["request_id"] or outgoing[2]["params"].get("cwd") != str(cwd)
            or outgoing[2]["params"].get("baseInstructions") != request.system_text
            or result.get("expected_user_sha256") != request.user_sha256):
        raise GateError("setup stop does not bind to the current frozen request")
    verify_setup_only(objects((directory / "stdout.jsonl").read_bytes()), request, cwd, outgoing)
    return stop, classification


def verify_revision(stage, plan_hash):
    policy = stage / POLICY
    runner = Path(__file__).resolve()
    expected = sorted([[sha256(policy.read_bytes()), policy.name], [sha256(runner.read_bytes()), runner.name]])
    hashes = policy.with_suffix(".sha256").read_text(encoding="ascii").splitlines()
    if sorted(line.split() for line in hashes) != expected:
        raise GateError("setup recovery revision does not match its seal")
    verify_policy_and_deployment(stage, plan_hash)


def main():
    rows, plan_hash = frozen_plan(TIER, STAGE)
    with (STAGE / ".gpt_codex_terra_pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GateError("the standard pipeline is already running") from None
        recovery = latest_retriable_stop(STAGE, rows, plan_hash)
        if recovery is None:
            raise GateError("latest standard stop is not a verified unsent setup failure")
        previous_attempt = None
        while recovery is not None:
            stop, classification = recovery
            if stop["attempt"] == previous_attempt:
                raise GateError("standard runner returned the same stop without a new attempt")
            verify_revision(STAGE, plan_hash)
            previous_attempt = stop["attempt"]
            print(json.dumps({"action": "retry_unsent_setup", "diagnostic": classification,
                              "attempt": previous_attempt, "request_id": stop["request_id"],
                              "model": stop["model"], "weekly_used": stop["result"]["quota_before"]["used"],
                              "delay_seconds": RETRY_SECONDS}), flush=True)
            time.sleep(RETRY_SECONDS)
            state = run_with_meter_retry(TIER)
            if state["eligible"] == state["planned"]:
                return 0
            recovery = None if state["blocked"] or state["incomplete_attempt"] else latest_retriable_stop(
                STAGE, rows, plan_hash, target=state["last_outcome"],
            )
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GateError, OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(str(error)) from None
