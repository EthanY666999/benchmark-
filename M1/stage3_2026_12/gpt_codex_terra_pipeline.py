"""Finish the authorized pilot, freeze deployment from verified receipts, then run the standard tier."""

from datetime import datetime, timedelta, timezone
import fcntl
import json
import time

from gpt_cli import GateError, frozen_plan, sha256, strict_loads
from gpt_codex_legacy import write_once
from gpt_codex_quota import WEEK_STOP_PERCENT
from gpt_codex_standard import (
    AMENDMENT, MODELS, PILOT_QUALIFICATION_ROWS, QUOTA_AMENDMENT, STAGE,
    activation, artifact, frozen_sha, review_policy, run, verify_pilot,
)
from gpt_codex_terra_pilot_report import REPORT, render


def freeze_standard(stage):
    path = stage / artifact("standard", "DEPLOYMENT.json")
    _, plan_hash = frozen_plan("standard", stage)
    if path.exists():
        activation(stage, "standard", plan_hash)
        return
    pilot_file = stage / artifact("pilot", "JOURNAL.jsonl")
    pilot_hash = sha256(pilot_file.read_bytes())
    verify_pilot(stage, pilot_hash)
    write_once(stage / REPORT, render(stage).encode("utf-8"))
    preflight = (stage / "GPT_CODEX_TERRA_PREFLIGHT.json").read_bytes()
    policy_hash = review_policy(stage, required=True)
    configuration = {
        "schema_version": 1, "tier": "standard", "plan_sha256": plan_hash,
        "amendment_sha256": sha256((stage / AMENDMENT).read_bytes()),
        "models": MODELS, "max_weekly_usage_percent": WEEK_STOP_PERCENT,
        "purpose": "configured_native_codex_single_session",
        "frozen_at_beijing": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
        "preflight_sha256": sha256(preflight), "pilot_journal_sha256": pilot_hash,
        "audit_policy_sha256": policy_hash, "pilot_report_sha256": sha256((stage / REPORT).read_bytes()),
        "quota_policy_sha256": frozen_sha(stage, QUOTA_AMENDMENT),
        "pilot_qualification_rows_per_model": PILOT_QUALIFICATION_ROWS,
        "codex_binary_sha256": strict_loads(preflight)["codex_binary_sha256"],
        "code_sha256": {name: sha256((stage / name).read_bytes()) for name in (
            "gpt_codex_session.py", "gpt_codex_native_audit.py", "gpt_codex_live.py",
            "gpt_codex_quota.py", "gpt_codex_standard.py", "gpt_codex_terra_pipeline.py",
        )},
    }
    payload = (json.dumps(configuration, indent=2, sort_keys=True) + "\n").encode("utf-8")
    write_once(path, payload)
    write_once(path.with_suffix(".sha256"), f"{sha256(payload)}  {path.name}\n".encode("ascii"))
    activation(stage, "standard", plan_hash)


def report_state(tier, result):
    last = result.get("last_outcome") or {}
    print(json.dumps({"tier": tier, "eligible": result["eligible"], "planned": result["planned"],
                      "blocked": result["blocked"], "stop_after": last.get("stop_after"),
                      "reason": last.get("reason") or last.get("stop_reason"),
                      "last_quota": last.get("quota_after") or last.get("quota_before")}), flush=True)


def run_with_meter_retry(tier, *, qualification_only=False):
    while True:
        result = run(STAGE, tier, qualification_only=qualification_only)
        report_state(tier, result)
        last = result.get("last_outcome") or {}
        if not last.get("meter_retry") or last.get("turn_requested"):
            return result
        time.sleep(15)


def main():
    with (STAGE / ".gpt_codex_terra_pipeline.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise GateError("the pilot-to-standard pipeline is already running") from None
        review_policy(STAGE, required=True)
        frozen_sha(STAGE, QUOTA_AMENDMENT)
        pilot = run_with_meter_retry("pilot", qualification_only=True)
        if (pilot["incomplete_attempt"] or pilot["blocked"]
                or any(count < PILOT_QUALIFICATION_ROWS for count in pilot["per_model"].values())):
            return 2
        last_quota = (pilot.get("last_outcome") or {}).get("quota_after") or {}
        if last_quota.get("used", 0) >= WEEK_STOP_PERCENT:
            return 2
        freeze_standard(STAGE)
        print("First development pair audited; standard tier deployment frozen and starting", flush=True)
        standard = run_with_meter_retry("standard")
        return 0 if standard["eligible"] == standard["planned"] else 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (GateError, OSError, KeyError, TypeError) as error:
        raise SystemExit(str(error)) from None
