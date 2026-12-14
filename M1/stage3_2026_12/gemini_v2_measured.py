"""Continue the frozen Gemini v2 queues using measured per-model batch reservations."""

import argparse
from datetime import datetime, timezone
import fcntl
import json
from pathlib import Path
import time

from gemini_batch import BATCH_ID, LIMIT, MODELS, PRICE_DEC, PRICE_UPPER, STAGE, UNITS_PER_DOLLAR
from gemini_batch import BatchError, encoded, preserve, sha256, stamp, strict_loads, submit
from gemini_continue import Job, PollLater, TERMINAL, audit_job, resolve_jobs, status_of
from gemini_v2_batch import RUNS, SETTLEMENT, checked_artifact, load_jobs, opening_keys, prepare_job, seal
from gemini_v2_flash_replacement import read_policy_seal, use_formal_attempts
from gemini_v2_ordered_read_recovery import OfficialReads
from gemini_v2_ordered_recovery import ConnectedPost, PreSendConnectionFailure, reconcile
from gemini_v2_resume import checked_run, latest_billing


POLICY = STAGE / "GEMINI_V2_MEASURED_BATCHES.json"
MEASURED = RUNS / "measured_batches"
TARGET = 200
MULTIPLIER = 3
INLINE_BYTES = 20_000_000


def rate(model, when):
    return (PRICE_DEC if datetime.fromisoformat(when).astimezone(timezone.utc).year < 2027 else PRICE_UPPER)[model]


def reservation(count, sample, rates):
    observations, inputs, outputs = sample
    if observations <= 0:
        raise BatchError("A measured reservation requires prior metered v2 responses for the model")
    numerator = MULTIPLIER * count * (inputs * rates[0] + outputs * rates[1])
    return (numerator + observations - 1) // observations


def checked_policy(runtime, replacement_hash):
    return {"schema": 1, "kind": "v2_measured_batch_reservations", "shared_cap_units": LIMIT,
            "dispatch_target_per_model": TARGET, "reservation_multiplier": MULTIPLIER,
            "v2_deployment_sha256": runtime[2], "previous_budget_sha256": runtime[4],
            "flash_reconciliation_sha256": replacement_hash,
            "batch_rate_units_per_token_2026": {model: list(PRICE_DEC[model]) for model in MODELS},
            "batch_rate_units_per_token_starting_2027": {model: list(PRICE_UPPER[model]) for model in MODELS},
            "rules_sha256": sha256(POLICY.with_suffix(".md").read_bytes()),
            "runner_sha256": sha256(Path(__file__).read_bytes())}


def all_jobs(runtime, policy_hash):
    manifest, plans, deployment = runtime[:3]
    jobs = load_jobs(manifest, plans, deployment)
    for model in MODELS:
        for path in sorted((MEASURED / model).glob("*/intent.json")):
            intent = strict_loads(path.read_bytes())
            rows = [plans[model][key] for key in intent["keys"]]
            directory, body, expected = prepare_job(model, rows, manifest, deployment, opening=False, sequence=intent["round"])
            if (path.parent != MEASURED / model / directory.name or not 1 <= len(rows) <= TARGET or len(body) >= INLINE_BYTES
                    or len(set(intent["keys"])) != len(rows) or (path.parent / "request.json").read_bytes() != body
                    or any(intent.get(key) != value for key, value in expected.items() if key not in ("created_beijing", "reserved_units"))
                    or intent["measured_policy_sha256"] != policy_hash
                    or intent["reserved_units"] != reservation(len(rows), intent["metered_basis"], rate(model, intent["created_beijing"]))):
                raise BatchError(f"Measured batch does not match its frozen requests and reservation ({path.parent.name})")
            accepted = path.parent / "accepted.json"
            operation = strict_loads(accepted.read_bytes())["name"] if accepted.is_file() else None
            if operation is not None and not BATCH_ID.fullmatch(str(operation)):
                raise BatchError("Unexpected measured Gemini operation name")
            jobs.append(Job(path.parent, intent, rows, operation))
    names = [job.operation for job in jobs if job.operation]
    displays = [job.intent["display_name"] for job in jobs]
    if len(set(names)) != len(names) or len(set(displays)) != len(displays):
        raise BatchError("A Gemini operation or display name occurs twice in the combined ledger")
    return sorted(jobs, key=lambda job: (job.model, job.intent["round"]))


def measure(runtime, jobs, replacement, api=None):
    if api is not None:
        reconcile(api, jobs)
    confirmed = [job for job in jobs if job.operation]
    raw_history, _, _, _, metered_v2, _, stopped = resolve_jobs(confirmed, api)
    if stopped:
        raise BatchError(f"Frozen Gemini model or tool audit failed for {sorted(stopped)}")
    samples = {model: [0, 0, 0] for model in MODELS}
    for key, attempts in raw_history.items():
        sample = samples[key.split(":", 1)[0]]
        for attempt in attempts:
            if (usage := attempt["usage"]) is not None:
                sample[0] += 1
                sample[1] += usage["input"]
                sample[2] += usage["answer"] + usage["thinking"]

    settled, pending = [], []
    for job in jobs:
        terminal = job.directory / "terminal.raw.json"
        record = strict_loads(terminal.read_bytes()) if terminal.is_file() else None
        if record is None or status_of(record) not in TERMINAL:
            pending.append((job, len(job.entries), True))
            continue
        settled.append(job)
        unmetered = sum(row["usage"] is None for row in audit_job(job, record))
        if unmetered:
            pending.append((job, unmetered, False))

    canonical, duplicates = use_formal_attempts(settled, replacement)
    if not opening_keys(runtime[1]).issubset(canonical):
        raise BatchError("All frozen v2 opening rows must verify before continuation")

    now = stamp()
    holds = []
    blocked = set()
    for job, count, active in pending:
        name = job.intent["display_name"]
        covered_lost_flash = (job.operation is None and name == replacement["original_display_name"]
                              and all(key in canonical for key in job.intent["keys"]))
        if active and not covered_lost_flash:
            blocked.add(job.model)
        holds.append({"model": job.model, "display_name": name, "operation": job.operation,
                      "requests": count, "active": active,
                      "held_units": reservation(count, samples[job.model], rate(job.model, now))})

    posted, billing_hash = latest_billing(runtime[3])
    v1, _ = checked_artifact(STAGE / SETTLEMENT)
    metered = v1["published_rate_usage_units"] + metered_v2
    lag = max(0, metered - posted)
    total = posted + lag + sum(hold["held_units"] for hold in holds)
    summary = {"billing_snapshot_sha256": billing_hash, "official_posted_units": posted, "metered_units": metered,
               "metered_lag_units": lag, "held_units": total - posted - lag, "booked_units": total, "pending": holds,
               "metered_basis": samples, "complete_keys": len(canonical),
               "strict_valid": sum(attempts[-1]["verdict"] is not None for attempts in canonical.values()),
               "dual_receipt_keys": len(duplicates)}
    return summary, canonical, blocked


def next_batches(runtime, jobs, summary, history, blocked, policy_hash):
    manifest, plans, deployment = runtime[:3]
    booked = summary["booked_units"]
    unfinished = False
    batches = []
    for model in MODELS:
        rows = [row for key, row in plans[model].items()
                if key not in history or len(history[key]) == 1 and history[key][0]["retryable"]]
        if not rows:
            continue
        unfinished = True
        if model in blocked:
            continue
        sequence = 1 + max(job.intent["round"] for job in jobs if job.model == model)
        for count in range(min(TARGET, len(rows)), 0, -1):
            directory, body, intent = prepare_job(model, rows[:count], manifest, deployment, opening=False, sequence=sequence)
            if len(body) >= INLINE_BYTES:
                continue
            sample = summary["metered_basis"][model]
            held = reservation(count, sample, rate(model, intent["created_beijing"]))
            if booked + held > LIMIT:
                continue
            sent = strict_loads(body)["batch"]["input_config"]["requests"]["requests"]
            expected = [{"metadata": {"key": row["key"]}, "request": row["request"]} for row in rows[:count]]
            if sent != expected or len(intent["keys"]) != count:
                raise BatchError("Request keys, size or contents changed before Gemini dispatch")
            booked += held
            intent.update(measured_policy_sha256=policy_hash, billing_snapshot_sha256=summary["billing_snapshot_sha256"],
                          metered_basis=sample, reserved_units=held, booked_units_after_reservation=booked)
            batches.append((MEASURED / model / directory.name, body, intent))
            break
    return batches, unfinished


def pulse(runtime, replacement, policy_hash, api=None):
    jobs = all_jobs(runtime, policy_hash)
    summary, history, blocked = measure(runtime, jobs, replacement, api)
    batches, unfinished = next_batches(runtime, jobs, summary, history, blocked, policy_hash)
    if api is None:
        summary["ready"] = [{"model": intent["model"], "count": len(intent["keys"]), "first": intent["keys"][0],
                             "last": intent["keys"][-1], "bytes": len(body), "reserved_units": intent["reserved_units"],
                             "booked_units_after_reservation": intent["booked_units_after_reservation"]}
                            for _, body, intent in batches]
        return summary, "status"
    for directory, body, intent in batches:
        with ConnectedPost(api) as post:
            submit(post, directory, body, intent)
    if batches:
        return summary, "submitted"
    if not unfinished and not blocked:
        return summary, "complete"
    return summary, "wait"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("activate", "status", "run"))
    mode = parser.parse_args().mode
    runtime = checked_run()
    replacement, replacement_hash = read_policy_seal(runtime)
    fields = checked_policy(runtime, replacement_hash)
    if mode == "activate":
        seal(POLICY, {**fields, "activated_beijing": stamp()})
        return
    policy, policy_hash = checked_artifact(POLICY)
    if any(policy.get(key) != value for key, value in fields.items()):
        raise BatchError("Measured wave rules do not match the frozen v2 deployment")
    if mode == "status":
        print(json.dumps(pulse(runtime, replacement, policy_hash)[0], indent=2))
        return
    with (RUNS / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for model in MODELS:
            (MEASURED / model).mkdir(parents=True, exist_ok=True, mode=0o700)
        api = OfficialReads()
        previous = None
        while True:
            try:
                summary, action = pulse(runtime, replacement, policy_hash, api)
            except (PollLater, PreSendConnectionFailure) as error:
                summary, action = {"retrying": str(error)}, "wait"
            except BatchError as error:
                if not str(error).startswith("Official Gemini request transport failure"):
                    raise
                summary, action = {"retrying_read_only": str(error)}, "wait"
            if (summary, action) != previous:
                print(json.dumps({"beijing": stamp(), "action": action, **summary}, ensure_ascii=False), flush=True)
                previous = (summary, action)
            if action == "complete":
                preserve(MEASURED / "final_checkpoint.json", encoded(summary))
                return
            time.sleep(30)


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
