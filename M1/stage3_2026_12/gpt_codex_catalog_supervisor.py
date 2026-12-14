"""Retry only a proved unsent App Server model-catalogue timeout."""

import fcntl
import hashlib
import json
from pathlib import Path
import re
import time

from gpt_cli import GateError, frozen_plan, objects, sha256, strict_loads
from gpt_codex_live import CODEX_BINARY, verify_before_turn
from gpt_codex_quota import WEEK_MINUTES, WEEK_STOP_PERCENT
from gpt_codex_session import mcp_inventory_request, thread_result, verify_mcp_inventory
from gpt_codex_standard import STAGE, activation, artifact, frozen_sha, request_for, verify_raw_files
from gpt_codex_terra_pipeline import run_with_meter_retry


TIER = "standard"
POLICY = "GPT_CODEX_TERRA_CATALOG_RECOVERY.md"
JOURNAL = artifact(TIER, "JOURNAL.jsonl")
RETRY_SECONDS = 15
PRETURN_REASON = "App Server emitted diagnostics before the turn; review stderr.log"
CATALOG_TIMEOUT = re.compile(
    rb"\x1b\[2m[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}\.[0-9]{6}Z\x1b\[0m "
    rb"\x1b\[31mERROR\x1b\[0m \x1b\[2mcodex_models_manager::manager\x1b\[0m\x1b\[2m:\x1b\[0m "
    rb"failed to refresh available models: request timed out\n"
)


def current_pro_snapshot(snapshot, now):
    return (isinstance(snapshot, dict) and snapshot.get("ordinary") is True and snapshot.get("plan") == "pro"
            and snapshot.get("mins") == WEEK_MINUTES and type(snapshot.get("reset")) is int
            and snapshot["reset"] > now and type(snapshot.get("used")) in (int, float)
            and 0 <= snapshot["used"] < WEEK_STOP_PERCENT == 90)


def verify_setup_only(records, request, cwd, sent):
    replies = {}
    notices = []
    for event in records:
        if "method" in event:
            if "id" in event:
                raise GateError("catalogue stop includes an unsolicited server request")
            notices.append(event)
            continue
        number = event.get("id")
        if (type(number) is not int or number not in (1, 2, 4) or number in replies
                or "error" in event or not isinstance(event.get("result"), dict)):
            raise GateError("catalogue stop includes an unrecognized setup reply")
        replies[number] = event["result"]
    if list(replies) != [1, 2, 4]:
        raise GateError("catalogue stop lacks the three ordered setup replies")
    thread_id = thread_result(replies[2], request, cwd)
    verify_mcp_inventory(replies[4])
    verify_before_turn(notices, request, cwd, thread_id)
    if sent[3] != mcp_inventory_request(thread_id):
        raise GateError("MCP setup request was addressed to a different thread")


def latest_retriable_stop(stage, plan, plan_hash, *, target=None):
    records = list(objects((stage / JOURNAL).read_bytes()))
    stop = records[-1]
    result = stop.get("result", {})
    if (stop.get("event") != "outcome" or (target is not None and result != target)
            or result.get("turn_requested") is not False or result.get("eligible") is not False
            or result.get("reason") != PRETURN_REASON or result.get("stop_after") is not True
            or result.get("quota_after") is not None or not current_pro_snapshot(result.get("quota_before"), time.time())):
        return None
    directory = verify_raw_files(stop, stage, TIER)
    if not CATALOG_TIMEOUT.fullmatch((directory / "stderr.log").read_bytes()):
        return None
    receipt = directory / "receipt.json"
    if receipt.is_symlink() or strict_loads(receipt.read_bytes()) != result:
        raise GateError("catalogue stop receipt does not match the archived journal outcome")
    sent = list(objects((directory / "input.jsonl").read_bytes()))
    if [(row.get("method"), row.get("id")) for row in sent] != [
        ("initialize", 1), ("initialized", None), ("thread/start", 2), ("mcpServerStatus/list", 4),
    ]:
        raise GateError("catalogue stop stdin contains a non-setup RPC")
    request = request_for(plan[stop["index"] - 1], plan_hash, stop["model"])
    cwd = Path(result["cwd"])
    if (request.request_id != stop["request_id"] or sent[2]["params"].get("cwd") != str(cwd)
            or sent[2]["params"].get("baseInstructions") != request.system_text
            or result.get("expected_user_sha256") != request.user_sha256):
        raise GateError("catalogue stop does not bind to the current frozen request")
    verify_setup_only(objects((directory / "stdout.jsonl").read_bytes()), request, cwd, sent)
    return stop


def verify_policy_and_deployment(stage, plan_hash):
    policy = stage / POLICY
    runner = Path(__file__).resolve()
    expected = sorted([[sha256(policy.read_bytes()), policy.name], [sha256(runner.read_bytes()), runner.name]])
    hashes = policy.with_suffix(".sha256").read_text(encoding="ascii").splitlines()
    if sorted(line.split() for line in hashes) != expected:
        raise GateError("catalogue recovery policy or supervisor SHA-256 differs from its seal")
    activation(stage, TIER, plan_hash)
    deployment_name = artifact(TIER, "DEPLOYMENT.json")
    frozen_sha(stage, deployment_name)
    deployment = strict_loads((stage / deployment_name).read_bytes())
    for name, digest in deployment["code_sha256"].items():
        if Path(name).name != name or sha256((stage / name).read_bytes()) != digest:
            raise GateError(f"deployment source does not match its seal: {name}")
    with CODEX_BINARY.open("rb") as binary:
        if hashlib.file_digest(binary, "sha256").hexdigest() != deployment["codex_binary_sha256"]:
            raise GateError("desktop Codex executable does not match the frozen deployment")


def main():
    plan, plan_hash = frozen_plan(TIER, STAGE)
    lock_path = STAGE / ".gpt_codex_terra_pipeline.lock"
    with lock_path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GateError("the standard pipeline is already running") from None
        stop = latest_retriable_stop(STAGE, plan, plan_hash)
        if stop is None:
            raise GateError("latest standard stop is not a verified unsent catalogue timeout")
        previous_attempt = None
        while stop is not None:
            if stop["attempt"] == previous_attempt:
                raise GateError("standard runner returned the same stop without a new attempt")
            verify_policy_and_deployment(STAGE, plan_hash)
            previous_attempt = stop["attempt"]
            print(json.dumps({"action": "retry_unsent_catalogue_timeout", "attempt": previous_attempt,
                              "request_id": stop["request_id"], "model": stop["model"],
                              "weekly_used": stop["result"]["quota_before"]["used"],
                              "delay_seconds": RETRY_SECONDS}), flush=True)
            time.sleep(RETRY_SECONDS)
            state = run_with_meter_retry(TIER)
            if state["eligible"] == state["planned"]:
                return 0
            stop = None if state["blocked"] or state["incomplete_attempt"] else latest_retriable_stop(
                STAGE, plan, plan_hash, target=state["last_outcome"],
            )
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GateError, OSError, KeyError, TypeError, ValueError) as error:
        raise SystemExit(str(error)) from None
