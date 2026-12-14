"""Continue frozen Flash order while the original receipt is unresolved."""

import argparse
import fcntl
import json
from pathlib import Path
import time

from gemini_batch import LIMIT, STAGE, BatchError, OfficialAPI, reserve, sha256, stamp
from gemini_continue import PollLater
from gemini_v2_batch import RUNS, checked_artifact, prepare_job, seal
from gemini_v2_flash_replacement import (FLASH, FLASH_DIR, NEON, exposure, frozen_groups, group_pulse,
                                         ledger, read_policy_seal, use_formal_attempts)
from gemini_v2_ordered_recovery import PreSendConnectionFailure
from gemini_v2_resume import checked_run


POLICY = STAGE / "GEMINI_V2_FLASH_FORWARD.json"
RULES = POLICY.with_suffix(".md")
GROUP_LIMIT = 8


def policy_fields(replacement_sha):
    return {"schema": 1, "kind": "flash_only_ordered_continuation", "cap_units": LIMIT,
            "initial_replacement_sha256": replacement_sha, "max_requests_per_group": GROUP_LIMIT,
            "first_new_dispatch_index": 213,
            "rules_sha256": sha256(RULES.read_bytes()), "runner_sha256": sha256(Path(__file__).read_bytes())}


def next_wave(runtime, canonical, local_flash):
    manifest, plans, deployment, _, _ = runtime
    rows = [row for key, row in plans[FLASH].items() if key not in canonical
            or len(canonical[key]) == 1 and canonical[key][0]["retryable"]]
    if not rows:
        return None
    if any(row["dispatch_index"] < 213 and row["key"] not in canonical for row in rows):
        raise BatchError("The Flash lane cannot advance across an unscored coverage gap")
    upper, _, _, _, _, waiting = exposure(runtime)
    one_flash = reserve(FLASH, [rows[0]], manifest["models"][FLASH], first=True)
    # Leave one Neon slot when that lane has no active job; the controller will choose its actual wave.
    one_neon = reserve(NEON, [None], manifest["models"][NEON], first=True)
    room = LIMIT - upper - (0 if any(job["model"] == NEON for job in waiting) else one_neon)
    count = min(len(rows), GROUP_LIMIT, room // one_flash)
    if count < 1:
        raise PollLater("No currently affordable Flash slot after real unsettled work and one Neon slot")
    # Distinct sequence space avoids colliding if the original controller takes ownership concurrently.
    sequence = max(job.intent["round"] for job in local_flash) + 100
    return prepare_job(FLASH, rows[:count], manifest, deployment, opening=False, sequence=sequence)


def pulse(api, runtime, replacement, forward_sha):
    flash_jobs = [job for job in ledger(runtime) if job.model == FLASH]
    by_path = {job.directory: job for job in flash_jobs}
    original = by_path[FLASH_DIR]
    if original.operation:
        return {"action": "yield_to_original_controller", "official_original": original.operation}
    recovery_groups = [by_path.get(directory) for directory, _, _ in frozen_groups(runtime)]
    if not all(job and job.operation and (job.directory / "terminal.raw.json").is_file()
               and (job.directory / "audit.json").is_file() for job in recovery_groups):
        raise PollLater("Waiting for auditable terminal evidence for both authorized replacement groups")
    unsettled = [job for job in flash_jobs if job.directory != FLASH_DIR and
                 (not job.operation or not (job.directory / "terminal.raw.json").is_file())]
    if len(unsettled) > 1:
        raise BatchError("The Flash continuation found multiple locally active jobs")
    if unsettled:
        current = unsettled[0]
        if current.intent.get("replacement_policy_sha256") != forward_sha:
            raise PollLater("An independently booked Flash batch must settle before selecting the next group")
        prepared = current.directory, (current.directory / "request.json").read_bytes(), current.intent
    else:
        canonical, _ = use_formal_attempts(flash_jobs, replacement)
        prepared = next_wave(runtime, canonical, flash_jobs)
        if prepared is None:
            return {"action": "flash_plan_complete", "covered_flash_keys": len(canonical)}
    outcome = group_pulse(api, prepared, runtime, forward_sha)
    return {"group": prepared[0].name, **outcome}


def run(api, runtime, replacement, forward_sha):
    previous = None
    while True:
        try:
            result = pulse(api, runtime, replacement, forward_sha)
        except (PollLater, PreSendConnectionFailure) as error:
            result = {"action": "wait", "reason": str(error)}
        except BatchError as error:
            if not str(error).startswith("Official Gemini request transport failure"):
                raise
            result = {"action": "wait", "reason": str(error)}
        if result != previous:
            print(json.dumps({"beijing": stamp(), **result}, ensure_ascii=False), flush=True)
            previous = result
        if result["action"] in {"adopt_original", "yield_to_original_controller", "flash_plan_complete"}:
            return
        time.sleep(8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("activate", "run"))
    args = parser.parse_args()
    runtime = checked_run()
    replacement, replacement_sha = read_policy_seal(runtime)
    fields = policy_fields(replacement_sha)
    if args.mode == "activate":
        seal(POLICY, {**fields, "activated_beijing": stamp()})
        return
    policy, digest = checked_artifact(POLICY)
    if any(policy.get(key) != value for key, value in fields.items()):
        raise BatchError("The Flash forward protocol did not match its historical seal")
    with (RUNS / ".flash_replacement.lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run(OfficialAPI(), runtime, replacement, digest)


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
