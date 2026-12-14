"""Recover the two missing Flash groups without interrupting the Neon controller."""

import argparse
from collections import defaultdict
from datetime import datetime
import fcntl
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time

from gemini_batch import (BATCH_ID, LIMIT, MODELS, STAGE, UNITS_PER_DOLLAR, BatchError,
                          OfficialAPI, encoded, preserve, reserve, sha256, stamp, strict_loads)
from gemini_continue import PollLater, TERMINAL, audit_job, operation_matches, resolve_jobs, status_of
from gemini_v2_batch import RUNS, checked_artifact, load_jobs, prepare_job, seal
from gemini_v2_ordered_recovery import (FLASH_DIR, ConnectedPost, PreSendConnectionFailure,
                                        matches_all, read_policy, validate_operation)
from gemini_v2_resume import checked_run, latest_billing


FLASH, NEON = MODELS
POLICY = STAGE / "GEMINI_V2_FLASH_REPLACEMENT.json"
RULES = POLICY.with_suffix(".md")
ORDERED_LOG = RUNS / "ordered_recovery.log"
POSITIONS = ((197, 204, 14), (205, 212, 15))


def frozen_groups(runtime):
    manifest, plans, deployment, _, _ = runtime
    rows = list(plans[FLASH].values())
    groups = []
    for first, last, sequence in POSITIONS:
        part = rows[first - 1:last]
        if [row["dispatch_index"] for row in part] != list(range(first, last + 1)):
            raise BatchError("Replacement does not preserve the frozen Flash positions")
        groups.append(prepare_job(FLASH, part, manifest, deployment, opening=False, sequence=sequence))
    original = strict_loads((FLASH_DIR / "intent.json").read_bytes())
    if [key for _, _, group in groups for key in group["keys"]] != original["keys"]:
        raise BatchError("Replacement would change the original batch keys")
    return groups


def bind_policy(runtime, scan_filename):
    scan = RUNS / "post_reconciliation" / Path(scan_filename).name
    evidence, digest = checked_artifact(scan)
    intent_sha = sha256((FLASH_DIR / "intent.json").read_bytes())
    request_sha = sha256((FLASH_DIR / "request.json").read_bytes())
    if (evidence.get("target_display_name") != FLASH_DIR.name or evidence.get("intent_sha256") != intent_sha
            or evidence.get("request_sha256") != request_sha or evidence["same_display_name"]
            or evidence["plausible_orphan_operations"] or not evidence["pages"]
            or sum(page["size"] for page in evidence["pages"]) != evidence["listed_count"]
            or len(evidence["individual_checks"]) < 2
            or any(check["http_status"] != 200 or check["name"] != check["requested_name"]
                   for check in evidence["individual_checks"])):
        raise BatchError("The recent full official list and individual checks did not qualify the replacement")
    delta = datetime.fromisoformat(stamp()) - datetime.fromisoformat(evidence["checked_at_end_beijing"])
    if not 0 <= delta.total_seconds() < 1800:
        raise BatchError("Use a recent complete official operation scan for activation")
    return {"schema": 1, "kind": "position_preserving_flash_replacement", "cap_units": LIMIT,
            "budget_sha256": runtime[-1], "deployment_sha256": runtime[2],
            "ordered_recovery_sha256": read_policy(runtime), "original_display_name": FLASH_DIR.name,
            "original_intent_sha256": intent_sha, "original_request_sha256": request_sha,
            "official_scan": str(scan.relative_to(RUNS)), "official_scan_sha256": digest,
            "rules_sha256": sha256(RULES.read_bytes()), "runner_sha256": sha256(Path(__file__).read_bytes()),
            "planned_groups": [{key: value for key, value in group.items() if key != "created_beijing"}
                               for _, _, group in frozen_groups(runtime)],
            "formal_precedence": "original generated response by provenance; replacement if missing or provider error"}


def read_policy_seal(runtime):
    policy, digest = checked_artifact(POLICY)
    # The age check applies when activating; historical replay must verify the same archive afterward.
    evidence, evidence_hash = checked_artifact(RUNS / policy["official_scan"])
    groups = [{key: value for key, value in group.items() if key != "created_beijing"}
              for _, _, group in frozen_groups(runtime)]
    if (evidence_hash != policy["official_scan_sha256"] or policy["planned_groups"] != groups
            or evidence["same_display_name"] or evidence["plausible_orphan_operations"]
            or policy["runner_sha256"] != sha256(Path(__file__).read_bytes())
            or policy["rules_sha256"] != sha256(RULES.read_bytes()) or policy["deployment_sha256"] != runtime[2]
            or policy["original_intent_sha256"] != sha256((FLASH_DIR / "intent.json").read_bytes())
            or policy["original_request_sha256"] != sha256((FLASH_DIR / "request.json").read_bytes())
            or policy["ordered_recovery_sha256"] != read_policy(runtime) or policy["budget_sha256"] != runtime[-1]):
        raise BatchError("The Flash replacement journal does not match the frozen artifacts")
    return policy, digest


def ledger(runtime):
    return load_jobs(runtime[0], runtime[1], runtime[2])


def read_only_check(api, original, group=None):
    candidates = [original] + ([group] if group else [])
    matches = matches_all(api, candidates)
    found = {}
    checked = []
    for job in candidates:
        name = job.intent["display_name"]
        options = matches[name]
        if len(options) > 1:
            raise BatchError("Duplicate display name was returned by the official provider list")
        if options:
            operation = options[0]["name"]
            code, raw = api.call(operation)
            if code != 200:
                raise PollLater(f"Official individual operation returned HTTP {code}")
            record = strict_loads(raw)
            if record.get("name") != operation or not validate_operation(job, record):
                raise BatchError("The official individual operation did not match the intent")
            found[name] = record
            checked.append({"display_name": name, "operation": operation, "official_get_sha256": sha256(raw)})
    return found, checked


def exposure(runtime):
    jobs = ledger(runtime)
    pending = {job.intent["display_name"]: job.intent["reserved_units"] for job in jobs if not job.operation}
    history, waiting, known, held, _, _, stopped = resolve_jobs([job for job in jobs if job.operation])
    if stopped:
        raise BatchError("The active controller did not pass the frozen model/tool audit")
    posted, billing_sha = latest_billing(runtime[3])
    upper = posted + runtime[3]["v1_known_upper_units"] + known + held + sum(pending.values())
    return upper, posted, billing_sha, pending, history, waiting


def acknowledge(name, created):
    with (RUNS / ".lock").open("rb") as active_lock:
        try:
            fcntl.flock(active_lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            pass
        else:
            raise PollLater("The original controller must hold its writer lock before the supplement can send")
    for line in reversed(ORDERED_LOG.read_text(encoding="utf-8").splitlines()):
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (event.get("beijing", "") >= created and name in event.get("unconfirmed_display_names", [])
                and max(event["shared_dispatch_bound_usd"], event.get("dispatch_bound_after_wave_usd", 0)) <= 80):
            return event, sha256(line.encode("utf-8"))
    raise PollLater("Waiting for the running controller to acknowledge this exact reservation")


def publish(directory, body, intent, runtime, policy_hash):
    upper, _, billing_sha, _, _, _ = exposure(runtime)
    if upper + intent["reserved_units"] > LIMIT:
        raise PollLater("The documented current budget cannot yet absorb this reservation")
    intent.update(replacement_policy_sha256=policy_hash, billing_snapshot_sha256=billing_sha,
                  upper_units_after_reservation=upper + intent["reserved_units"],
                  original_intent_sha256=sha256((FLASH_DIR / "intent.json").read_bytes()))
    with TemporaryDirectory(prefix=".flash-stage-", dir=RUNS) as scratch:
        staging = Path(scratch) / directory.name
        staging.mkdir(mode=0o700)
        preserve(staging / "request.json", body)
        preserve(staging / "intent.json", encoded(intent))
        os.rename(staging, directory)
    print(json.dumps({"beijing": stamp(), "staged": directory.name, "count": len(intent["keys"]),
                      "reserve_usd": intent["reserved_units"] / UNITS_PER_DOLLAR}), flush=True)


def send_once(api, job, original, runtime, policy_hash):
    directory = job.directory
    marker = directory / "replacement_send.once.json"
    if marker.is_file():
        raise PollLater("A replacement write was already attempted; only official reconciliation is allowed")
    event, event_hash = acknowledge(job.intent["display_name"], job.intent["created_beijing"])
    found, _ = read_only_check(api, original, job)
    if original.intent["display_name"] in found or (FLASH_DIR / "accepted.json").exists():
        raise BatchError("The original operation was found; adopt it and preserve the unsent overlapping intent")
    if found or (directory / "accepted.json").exists():
        raise PollLater("An official replacement operation is already visible; awaiting its audited receipt")
    with ConnectedPost(api) as conn:
        upper, posted, billing_sha, liabilities, _, _ = exposure(runtime)
        if (upper > LIMIT or liabilities.get(job.intent["display_name"]) != job.intent["reserved_units"]
                or original.intent["display_name"] not in liabilities):
            raise PollLater("Shared booked exposure or an unsettled-operation transition blocks this write")
        if (FLASH_DIR / "accepted.json").exists() or (directory / "accepted.json").exists():
            raise PollLater("An official receipt arrived at the pre-send check")
        evidence = {"beijing": stamp(), "policy_sha256": policy_hash, "request_sha256": job.intent["request_sha256"],
                    "controller_acknowledged_beijing": event["beijing"], "controller_ack_sha256": event_hash,
                    "official_posted_units": posted, "official_billing_sha256": billing_sha,
                    "shared_booked_units_including_both_intents": upper, "limit_units": LIMIT,
                    "single_write_authorized": True, "official_recheck": "original and replacement absent"}
        preserve(marker, encoded(evidence))
        code, raw = conn.call(f"models/{FLASH}:batchGenerateContent", (directory / "request.json").read_bytes())
    preserve(directory / "create.raw.json", raw)
    reply = strict_loads(raw)
    operation = reply.get("name")
    preserve(directory / "replacement_create_status.json", encoded({"http": code, "official_operation": operation,
              "response_sha256": sha256(raw), "beijing": stamp()}))
    if code not in (200, 201) or not BATCH_ID.fullmatch(str(operation)) or not validate_operation(job, reply):
        raise BatchError(f"Replacement create did not return a verifiable official receipt (HTTP {code})")
    # The running controller alone attaches accepted.json after its independent list and single-operation GET.
    print(json.dumps({"beijing": stamp(), "official_create_http": code, "operation": operation,
                      "name": directory.name, "shared_booked_usd": upper / UNITS_PER_DOLLAR}), flush=True)


def terminal_check(api, job):
    if not job.operation:
        return None
    terminal = job.directory / "terminal.raw.json"
    if terminal.is_file():
        raw = terminal.read_bytes()
    else:
        code, raw = api.call(job.operation)
        if code != 200:
            raise PollLater(f"Official replacement status returned HTTP {code}")
    record = strict_loads(raw)
    if record.get("name") != job.operation or not operation_matches(job, record):
        raise BatchError("The official replacement status did not match the requested model and display name")
    if status_of(record) not in TERMINAL:
        return None
    audited = audit_job(job, record)
    if any(row["outcome"] in {"model_unverified", "model_mismatch", "tools_used"} for row in audited):
        raise BatchError("The replacement did not pass the frozen model and tools audit")
    return {"operation": job.operation, "state": status_of(record), "terminal_sha256": sha256(raw),
            "rows": len(audited), "strict_valid": sum(row["verdict"] is not None for row in audited),
            "metered_rows": sum(row["usage"] is not None for row in audited)}


def group_pulse(api, prepared, runtime, policy_hash):
    directory, body, intent = prepared
    all_jobs = {job.directory: job for job in ledger(runtime)}
    original = all_jobs[FLASH_DIR]
    if original.operation:
        return {"original_found": original.operation, "action": "adopt_original"}
    job = all_jobs.get(directory)
    if job is None:
        found, _ = read_only_check(api, original)
        if found:
            return {"original_found": found[FLASH_DIR.name]["name"], "action": "adopt_original"}
        publish(directory, body, intent, runtime, policy_hash)
        raise PollLater("Published the reservation and awaiting the already-running controller")
    if job.intent.get("replacement_policy_sha256") != policy_hash:
        raise BatchError("Unexpected intent occupies the replacement position")
    if job.operation:
        terminal = terminal_check(api, job)
        if terminal and (directory / "terminal.raw.json").is_file():
            return {**terminal, "action": "replacement_terminal"}
        raise PollLater(f"Official replacement {job.operation} is accepted; awaiting audited settlement")
    send_once(api, job, original, runtime, policy_hash)
    raise PollLater("Create was acknowledged by Google; waiting for the active controller's independent verification")


def use_formal_attempts(jobs, policy):
    """Return the ordinary scorer's history plus provenance for any superseded responses."""
    original = policy["original_display_name"]
    replacements = {group["display_name"] for group in policy["planned_groups"]}
    attempts = defaultdict(list)
    for job in jobs:
        terminal = job.directory / "terminal.raw.json"
        if job.operation and not terminal.is_file():
            raise BatchError(f"Wait for official settlement before selecting a score ({job.operation})")
        if terminal.is_file():
            for row in audit_job(job, strict_loads(terminal.read_bytes())):
                attempts[row["key"]].append((job.intent["display_name"], job.operation, row))
    history = {}
    adjudicated = {}
    for key, entries in attempts.items():
        original_attempt = next((entry for entry in entries if entry[0] == original), None)
        replacement = [entry for entry in entries if entry[0] in replacements]
        if len(replacement) > 1:
            raise BatchError(f"More than one authorized replacement contains {key}")
        if original_attempt and replacement:
            outcome = original_attempt[2]["outcome"]
            shadow = replacement[0] if outcome != "provider_error" and not outcome.startswith("batch_") else original_attempt
            selected = original_attempt if shadow == replacement[0] else replacement[0]
            adjudicated[key] = {"selected_operation": selected[1], "preserved_unscored_operation": shadow[1]}
            entries = [entry for entry in entries if entry != shadow]
        history[key] = [entry[2] for entry in entries]
    return history, adjudicated


def run(api, runtime, policy_hash):
    for directory, body, intent in frozen_groups(runtime):
        previous = None
        while True:
            try:
                outcome = group_pulse(api, (directory, body, intent), runtime, policy_hash)
            except (PollLater, PreSendConnectionFailure) as error:
                outcome = {"action": "wait", "reason": str(error)}
            except BatchError as error:
                if not str(error).startswith("Official Gemini request transport failure"):
                    raise
                outcome = {"action": "wait", "reason": str(error)}
            if outcome != previous:
                print(json.dumps({"beijing": stamp(), "group": directory.name, **outcome}, ensure_ascii=False), flush=True)
                previous = outcome
            if outcome["action"] == "adopt_original":
                return
            if outcome["action"] == "replacement_terminal":
                break
            time.sleep(7)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("activate", "run"))
    parser.add_argument("--scan")
    args = parser.parse_args()
    runtime = checked_run()
    if args.mode == "activate":
        if not args.scan:
            parser.error("--scan must name the complete official lookup artifact")
        seal(POLICY, {**bind_policy(runtime, args.scan), "activated_beijing": stamp()})
    else:
        _, digest = read_policy_seal(runtime)
        with (RUNS / ".flash_replacement.lock").open("ab") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(OfficialAPI(), runtime, digest)


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
