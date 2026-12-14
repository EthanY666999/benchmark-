"""Resume the frozen Gemini v2 requests using posted cost and per-wave reservations."""

import argparse
from datetime import datetime
import fcntl
import json
import time

from gemini_batch import (LIMIT, MODELS, STAGE, UNITS_PER_DOLLAR, BatchError, OfficialAPI, encoded,
                          preserve, reserve, sha256, stamp, submit)
from gemini_continue import PollLater, resolve_jobs
from gemini_v2_batch import (RUNS, SETTLEMENT, checked_artifact, checked_deployment, checked_plan,
                            load_jobs, opening_keys, prepare_job, seal)


POLICY = "GEMINI_V2_BUDGET_RESUME.json"
RULES = "GEMINI_V2_BUDGET_RESUME.md"
RECHECK = "GEMINI_V1_CANCELLATION_RECHECK.json"
BILLING = RUNS / "billing_snapshots"
PROJECT = "Default Gemini Project"
SOURCES = {"https://aistudio.google.com/spend", "https://aistudio.google.com/billing", "https://aistudio.google.com/usage"}
WAVE_LIMIT = 16


def checked_billing(path):
    data, digest = checked_artifact(path)
    posted = data.get("official_posted_units")
    if (data.get("schema") != 1 or data.get("project_label") != PROJECT or data.get("source_url") not in SOURCES
            or type(posted) is not int or posted < 0 or data.get("units_per_usd") != UNITS_PER_DOLLAR):
        raise BatchError("Billing evidence does not match the authorized Gemini project, scope, or units")
    timestamp = datetime.fromisoformat(data["reported_beijing"])
    if timestamp.utcoffset() is None:
        raise BatchError("Billing evidence requires a timezone-aware report timestamp")
    return data, digest, timestamp


def latest_billing(policy):
    initial = STAGE / policy["initial_billing_file"]
    start, digest, observed = checked_billing(initial)
    if digest != policy["initial_billing_sha256"]:
        raise BatchError("Initial sealed billing snapshot has changed")
    posted = start["official_posted_units"]
    for path in sorted(BILLING.glob("*.json")):
        data, candidate_digest, timestamp = checked_billing(path)
        if timestamp >= observed and data["official_posted_units"] >= posted:
            posted, digest = data["official_posted_units"], candidate_digest
    return posted, digest


def retired_usage():
    old, old_hash = checked_artifact(STAGE / SETTLEMENT)
    report, report_hash = checked_artifact(STAGE / RECHECK)
    expected = {job["operation"]: job["requests"] for job in old["old_batches"]
                if job["terminal_state"] == "CANCELLED"}
    found = {}
    for job in report["rechecked"]:
        raw = STAGE / job["raw_path"]
        count = job["request_count"]
        stats = job["batch_stats"]
        if (not raw.resolve().is_relative_to(STAGE) or sha256(raw.read_bytes()) != job["raw_sha256"]
                or job["operation"] in found or job["http"] != 200 or job["done"] is not True
                or job["terminal_status"] != "BATCH_STATE_CANCELLED" or job["has_response"] or job["has_usage"]
                or int(stats.get("requestCount", -1)) != count or int(stats.get("failedRequestCount", -1)) != count
                or int(stats.get("successfulRequestCount", 0)) != 0):
            raise BatchError("One retired v1 batch still requires settlement reconciliation")
        found[job["operation"]] = count
    if old.get("v1_stopped") is not True or expected != found or sum(found.values()) != 43:
        raise BatchError("The v1 cancellation record does not cover every stopped legacy operation")
    return old["known_upper_units"], old_hash, report_hash


def policy_fields(billing_file, plan_hash, deployment_hash):
    _, billing_hash, _ = checked_billing(billing_file)
    if billing_file.parent.resolve() != BILLING.resolve():
        raise BatchError("Billing evidence must be archived within the v2 run directory")
    known, settlement_hash, cancellation_hash = retired_usage()
    return {"schema": 1, "kind": "official_billing_and_wave_reserve", "cap_units": LIMIT,
            "wave_limit_per_model": WAVE_LIMIT, "plan_sha256": plan_hash, "deployment_sha256": deployment_hash,
            "initial_billing_file": str(billing_file.relative_to(STAGE)), "initial_billing_sha256": billing_hash,
            "v1_settlement_sha256": settlement_hash, "v1_cancel_recheck_sha256": cancellation_hash,
            "v1_known_upper_units": known, "v1_active_reservation_units": 0,
            "resume_runner_sha256": sha256((STAGE / "gemini_v2_resume.py").read_bytes()),
            "budget_rules_sha256": sha256((STAGE / RULES).read_bytes())}


def activate(billing_filename):
    manifest, plan_hash, plans = checked_plan()
    _, deployment_hash = checked_deployment(plan_hash)
    billing_file = BILLING / billing_filename
    fields = policy_fields(billing_file, plan_hash, deployment_hash)
    jobs = load_jobs(manifest, plans, deployment_hash)
    history, waiting, known, held, priced, _, stopped = resolve_jobs(jobs)
    if len(history) != 328 or waiting or held or stopped:
        raise BatchError("The expected settled v2 recovery point is 328 requests with no outstanding jobs")
    seal(STAGE / POLICY, {**fields, "activated_beijing": stamp(), "checkpoint_terminal": len(history),
                          "checkpoint_v2_upper_units": known, "checkpoint_v2_metered_units": priced})


def checked_run():
    manifest, plan_hash, plans = checked_plan()
    _, deployment_hash = checked_deployment(plan_hash)
    policy, digest = checked_artifact(STAGE / POLICY)
    expected = policy_fields(STAGE / policy["initial_billing_file"], plan_hash, deployment_hash)
    if any(policy.get(field) != value for field, value in expected.items()):
        raise BatchError("Budget-only resume seal does not match the historical deployment and evidence")
    return manifest, plans, deployment_hash, policy, digest


def plan_wave(manifest, plans, history, remaining):
    remaining_rows = {}
    for model, rows in plans.items():
        remaining_rows[model] = [row for key, row in rows.items() if key not in history or
                                 len(history[key]) == 1 and history[key][0]["retryable"]]
    selected = {model: [] for model in MODELS}
    for position in range(WAVE_LIMIT):
        for model, rows in remaining_rows.items():
            if position >= len(rows):
                continue
            row = rows[position]
            ceiling = reserve(model, [row], manifest["models"][model], first=True)
            if ceiling <= remaining:
                selected[model].append(row)
                remaining -= ceiling
    return remaining_rows, selected


def pulse(api, manifest, plans, deployment_hash, policy, policy_hash):
    jobs = load_jobs(manifest, plans, deployment_hash)
    history, waiting, known, held, priced, notices, stopped = resolve_jobs(jobs, api)
    posted, snapshot = latest_billing(policy)
    bridge = policy["v1_known_upper_units"] + known
    liability = posted + bridge + held
    summary = {"complete_keys": len(history), "strict_valid": sum(rs[-1]["verdict"] is not None for rs in history.values()),
               "official_posted_usd": posted / UNITS_PER_DOLLAR, "receipt_lag_bridge_usd": bridge / UNITS_PER_DOLLAR,
               "v2_token_rate_estimate_usd": priced / UNITS_PER_DOLLAR, "unsettled_or_active_usd": held / UNITS_PER_DOLLAR,
               "shared_dispatch_bound_usd": liability / UNITS_PER_DOLLAR, "pending": waiting,
               "accounting_notes": sorted(notices), "models_with_audit_stop": sorted(stopped)}
    if api is None:
        return summary, "status"
    if not opening_keys(plans).issubset(history) or stopped:
        raise BatchError("Gemini model, tool audit or the required opening history did not verify")
    if waiting:
        return summary, "wait"
    remaining, wave = plan_wave(manifest, plans, history, LIMIT - liability)
    if not any(remaining.values()):
        return summary, "complete"
    if not any(wave.values()):
        raise BatchError("Settled cost and real reserved liabilities leave insufficient room for a new request under $80")
    base = liability
    for model, rows in wave.items():
        if not rows:
            continue
        seq = 1 + max(job.intent["round"] for job in jobs if job.model == model)
        directory, body, intent = prepare_job(model, rows, manifest, deployment_hash, opening=False, sequence=seq)
        base += intent["reserved_units"]
        if base > LIMIT:
            raise BatchError("Proposed batch reservation would exceed $80")
        intent.update(budget_policy_sha256=policy_hash, billing_snapshot_sha256=snapshot,
                      upper_units_after_reservation=base)
        submit(api, directory, body, intent)
    summary["dispatch_bound_after_wave_usd"] = base / UNITS_PER_DOLLAR
    return summary, "submitted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("activate", "status", "run"))
    parser.add_argument("--billing", help="Filename of the initial sealed snapshot in the v2 billing directory")
    args = parser.parse_args()
    if args.mode == "activate":
        if args.billing is None:
            parser.error("--billing is required for activation")
        activate(args.billing)
        return
    runtime = checked_run()
    if args.mode == "status":
        print(json.dumps(pulse(None, *runtime)[0], ensure_ascii=False, indent=2))
        return
    with (RUNS / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = OfficialAPI()
        previous = None
        while True:
            try:
                summary, action = pulse(api, *runtime)
            except PollLater as error:
                summary, action = {"read_only_reconciliation": str(error)}, "wait"
            except BatchError as error:
                if not str(error).startswith("Official Gemini request transport failure"):
                    raise
                summary, action = {"read_only_reconciliation": str(error)}, "wait"
            if (summary, action) != previous:
                print(json.dumps({"beijing": stamp(), "action": action, **summary}, ensure_ascii=False), flush=True)
                previous = (summary, action)
            if action == "complete":
                preserve(RUNS / "budget_resume_final.json", encoded(summary))
                return
            time.sleep(45)


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
