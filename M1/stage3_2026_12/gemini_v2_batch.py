"""Freeze and run the isolated MIME-only M1 Gemini v2 standard panel."""

import argparse
from copy import deepcopy
import fcntl
import json
from math import ceil
import time

from gemini_batch import (
    BATCH_ID, FIRST_BATCH, FREEZE as V1_FREEZE, INPUT_PADDING, LIMIT, MAX_OUTPUT_TOKENS, MODELS,
    PLAN_HASH, PRICE_UPPER, STAGE,
    UNITS_PER_DOLLAR, BatchError, OfficialAPI, encoded, load_plan as load_v1_plan, prepare_job as prepare_v1_job,
    preserve, reserve, sha256, stamp, strict_loads, submit, verify as verify_v1,
)
from gemini_continue import Job, PollLater, read, resolve_jobs


RUNS = STAGE / "gemini_standard_v2"
PREREG = "PREREG_GEMINI_V2.md"
PLAN = "GEMINI_V2_PLAN_FREEZE.json"
DEPLOYMENT = "GEMINI_V2_DEPLOYMENT.json"
SETTLEMENT = "GEMINI_V1_SETTLEMENT.json"
DIFF = {"generationConfig.responseMimeType": "application/json"}


def checked_artifact(path):
    data = path.read_bytes()
    digest = sha256(data)
    if path.is_symlink() or path.with_suffix(".sha256").read_text(encoding="ascii").split() != [digest, path.name]:
        raise BatchError(f"The sealed artifact failed its digest check ({path.name})")
    return strict_loads(data), digest


def seal(path, record):
    data = encoded(record)
    preserve(path, data)
    preserve(path.with_suffix(".sha256"), f"{sha256(data)}  {path.name}\n".encode("ascii"))


def with_mime(row):
    updated = deepcopy(row)
    configuration = updated["request"]["generationConfig"]
    if {"responseMimeType", "responseSchema", "responseJsonSchema"} & configuration.keys():
        raise BatchError("v1 unexpectedly carries MIME or schema settings")
    configuration["responseMimeType"] = DIFF["generationConfig.responseMimeType"]
    return updated


def prepare():
    """Write the independently pinned MIME-only plan without opening a credential or service."""
    previous = verify_v1()
    RUNS.mkdir(mode=0o700, exist_ok=True)
    if (STAGE / PLAN).exists():
        return checked_plan()
    files = {name: sha256((STAGE / name).read_bytes()) for name in (
        PREREG, "gemini_v2_batch.py", "gemini_batch.py", "gemini_continue.py", "gpt_analysis.py", "GPT_ANALYSIS_RULES.md",
    )}
    for model in MODELS:
        target = RUNS / f"{model}.requests.jsonl"
        data = b"".join(encoded(with_mime(row)) for row in load_v1_plan(model))
        preserve(target, data)
        files[str(target.relative_to(STAGE))] = sha256(data)
    seal(STAGE / PLAN, {"schema": 1, "campaign": "gemini-v2-mime-only", "frozen_beijing": stamp(),
                        "previous_deployment_sha256": sha256((STAGE / V1_FREEZE).read_bytes()),
                        "source_sha256": PLAN_HASH, "models": previous["models"], "tier": "standard",
                        "total_count": previous["total_count"], "per_model_count": previous["per_model_count"],
                        "opening_per_model": FIRST_BATCH, "request_difference": DIFF, "files": files})
    return checked_plan()


def checked_plan():
    record, digest = checked_artifact(STAGE / PLAN)
    previous = verify_v1()
    expected = {"schema": 1, "campaign": "gemini-v2-mime-only", "source_sha256": PLAN_HASH,
                "models": previous["models"], "request_difference": DIFF, "opening_per_model": FIRST_BATCH,
                "total_count": 8300, "per_model_count": 4150,
                "previous_deployment_sha256": sha256((STAGE / V1_FREEZE).read_bytes())}
    if any(record.get(key) != value for key, value in expected.items()):
        raise BatchError("The v2 plan is not the expected MIME-only continuation of the frozen v1 plan")
    for name, pinned in record["files"].items():
        path = STAGE / name
        if not path.resolve().is_relative_to(STAGE) or path.is_symlink() or sha256(path.read_bytes()) != pinned:
            raise BatchError(f"v2 plan component failed digest check ({name})")
    plans = {}
    for model in MODELS:
        v1_rows = load_v1_plan(model)
        file = RUNS / f"{model}.requests.jsonl"
        v2_rows = [strict_loads(line) for line in file.read_bytes().splitlines()]
        if len(v2_rows) != 4150 or any(updated != with_mime(original)
                                       for original, updated in zip(v1_rows, v2_rows, strict=True)):
            raise BatchError(f"A {model} v2 request differs from v1 beyond the MIME type")
        plans[model] = {row["key"]: row for row in v2_rows}
        if len(plans[model]) != 4150:
            raise BatchError("v2 request keys are not unique")
    return record, digest, plans


def checked_settlement():
    data, digest = checked_artifact(STAGE / SETTLEMENT)
    spent = data.get("known_upper_units")
    uncertain = data.get("unresolved_reserved_units")
    if (data.get("schema") != 1 or data.get("v1_stopped") is not True
            or type(spent) is not int or type(uncertain) is not int
            or min(spent, uncertain) < 0 or spent + uncertain >= LIMIT):
        raise BatchError("The sealed v1 settlement does not establish remaining room in the shared $80 cap")
    return spent + uncertain, digest


def activate():
    """Bind the closed v1 ledger before a v2 API client can be constructed."""
    manifest, plan_hash, plans = checked_plan()
    offset, settlement_hash = checked_settlement()
    target = STAGE / DEPLOYMENT
    if not target.exists():
        seal(target, {"schema": 1, "campaign": "gemini-v2-mime-only", "activated_beijing": stamp(),
                      "plan_sha256": plan_hash, "v1_settlement_sha256": settlement_hash,
                      "v1_offset_units": offset, "shared_budget_limit_units": LIMIT})
    deployment, deployment_hash = checked_deployment(plan_hash)
    return manifest, plans, deployment, deployment_hash


def checked_deployment(plan_hash):
    offset, settlement_hash = checked_settlement()
    deployment, digest = checked_artifact(STAGE / DEPLOYMENT)
    required = {"schema": 1, "campaign": "gemini-v2-mime-only", "plan_sha256": plan_hash,
                "v1_settlement_sha256": settlement_hash, "v1_offset_units": offset,
                "shared_budget_limit_units": LIMIT}
    if any(deployment.get(key) != value for key, value in required.items()):
        raise BatchError("The v2 activation does not match the sealed shared-budget ledger")
    return deployment, digest


def prepare_job(model, rows, manifest, deployment_sha, *, opening, sequence=0):
    old_path, body, intent = prepare_v1_job(model, rows, manifest, opening=opening, sequence=sequence)
    display = old_path.name.replace("m1c-", "m1c2-", 1)
    request = strict_loads(body)
    request["batch"]["display_name"] = display
    packed = encoded(request)
    intent.update(display_name=display, request_sha256=sha256(packed), deployment_sha256=deployment_sha,
                  reserved_units=reserve(model, rows, manifest["models"][model], first=True))
    return RUNS / model / display, packed, intent


def load_jobs(manifest, plans, deployment_sha):
    found = []
    for model in MODELS:
        for path in sorted((RUNS / model).glob("*/intent.json")):
            directory = path.parent
            intent = read(path)
            rows = [plans[model][key] for key in intent["keys"]]
            expected_directory, body, expected = prepare_job(model, rows, manifest, deployment_sha,
                                                              opening=intent["opening"], sequence=intent["round"])
            if (directory != expected_directory or (directory / "request.json").read_bytes() != body
                    or any(intent.get(k) != value for k, value in expected.items() if k != "created_beijing")
                    or len(set(intent["keys"])) != len(rows)):
                raise BatchError(f"The stored v2 intent is not tied to its signed request ({directory.name})")
            accepted = directory / "accepted.json"
            operation = read(accepted)["name"] if accepted.is_file() else None
            if operation is not None and not BATCH_ID.fullmatch(str(operation)):
                raise BatchError("Unexpected Gemini v2 operation name")
            found.append(Job(directory, intent, rows, operation))
    if len({job.operation for job in found if job.operation}) != sum(bool(job.operation) for job in found):
        raise BatchError("A Gemini v2 operation was attached to more than one local batch")
    return sorted(found, key=lambda job: (job.model, job.intent["round"]))


def opening_keys(plans):
    return {key for rows in plans.values() for key in list(rows)[:FIRST_BATCH]}


def select_next(manifest, plans, history, remaining):
    work = {model: [row for key, row in plan.items() if key not in history or
                    len(history[key]) == 1 and history[key][0]["retryable"]]
            for model, plan in plans.items()}
    projection = 0
    for model, rows in work.items():
        outputs = sorted(usage["answer"] + usage["thinking"] for key in plans[model]
                         for attempt in history.get(key, ()) if (usage := attempt["usage"]) is not None)
        output_bound = min(MAX_OUTPUT_TOKENS, max(512, ceil(2 * sum(outputs) / len(outputs)),
                                                   2 * outputs[ceil(0.95 * len(outputs)) - 1])) if outputs else MAX_OUTPUT_TOKENS
        price_in, price_out = PRICE_UPPER[model]
        projection += (sum(row["prompt_bytes"] + INPUT_PADDING for row in rows) * price_in
                       + output_bound * len(rows) * price_out)
    projection = (projection * 6 + 4) // 5
    if projection > remaining:
        raise BatchError(f"Gemini v2 work projection would cross the shared $80 cap (${projection / UNITS_PER_DOLLAR:.2f} remains)")

    selected = {model: [] for model in MODELS}
    for position in range(max(map(len, work.values()))):
        added = False
        for model, rows in work.items():
            if position >= len(rows):
                continue
            row = rows[position]
            bound = reserve(model, [row], manifest["models"][model], first=True)
            if bound <= remaining:
                selected[model].append(row)
                remaining -= bound
                added = True
        if not added:
            break
    return work, selected, projection


def pulse(api, manifest, plans, deployment, deployment_sha):
    jobs = load_jobs(manifest, plans, deployment_sha)
    history, waiting, known, reserved, priced, issues, stopped_models = resolve_jobs(jobs, api)
    old_offset = deployment["v1_offset_units"]
    remaining = LIMIT - old_offset - known - reserved
    opening = opening_keys(plans)
    summary = {"v2_complete_keys": len(history), "v2_strict_valid": sum(data[-1]["verdict"] is not None
                        for data in history.values()), "v2_paid_estimate_usd": priced / UNITS_PER_DOLLAR,
               "v2_reserved_usd": reserved / UNITS_PER_DOLLAR, "v1_debit_and_reserved_usd": old_offset / UNITS_PER_DOLLAR,
               "shared_upper_liability_usd": (old_offset + known + reserved) / UNITS_PER_DOLLAR,
               "pending": waiting, "v2_opening_strict_valid": sum(key in history and
                        history[key][-1]["verdict"] is not None for key in opening),
               "audit_or_budget_issues": sorted(issues), "models_with_audit_stop": sorted(stopped_models)}
    if api is None:
        return summary, "status"
    if remaining < 0:
        raise BatchError("v1 and v2 usage plus reservations exceed the authorized shared cap")
    if waiting:
        return summary, "wait"
    if issues or stopped_models:
        raise BatchError(f"Gemini v2 has an audit or budget stop ({sorted(issues)}, {sorted(stopped_models)})")

    missing = [model for model in MODELS if not any(job.model == model and job.intent["opening"] for job in jobs)]
    if missing:
        work = [prepare_job(model, list(plans[model].values())[:FIRST_BATCH], manifest, deployment_sha,
                            opening=True) for model in missing]
        if sum(intent["reserved_units"] for _, _, intent in work) > remaining:
            raise BatchError("The v2 opening pair cannot be reserved within the shared cap")
        for directory, body, intent in work:
            submit(api, directory, body, intent)
        return summary, "v2_opening_submitted"
    if any(key not in history or history[key][-1]["verdict"] is None for key in opening):
        raise BatchError(f"Gemini v2 opening strict JSON check passed {summary['v2_opening_strict_valid']}/{len(opening)}; further dispatch is paused")

    outstanding, selected, projection = select_next(manifest, plans, history, remaining)
    summary["v2_remaining_work_projection_usd"] = projection / UNITS_PER_DOLLAR
    if not any(outstanding.values()):
        return summary, "complete"
    if not any(selected.values()):
        raise BatchError("Remaining shared budget cannot accommodate a new Gemini v2 batch")
    for model, rows in selected.items():
        if not rows:
            continue
        sequence = 1 + max(job.intent["round"] for job in jobs if job.model == model)
        directory, body, intent = prepare_job(model, rows, manifest, deployment_sha, opening=False, sequence=sequence)
        submit(api, directory, body, intent)
    return summary, "v2_next_submitted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "activate", "status", "run"))
    args = parser.parse_args()
    if args.mode == "prepare":
        record, digest, _ = prepare()
        print(json.dumps({"v2_plan_sha256": digest, "request_count": record["total_count"], "difference": DIFF}))
        return
    if args.mode == "activate":
        _, _, record, digest = activate()
        print(json.dumps({"v2_deployment_sha256": digest, "v1_offset_usd": record["v1_offset_units"] / UNITS_PER_DOLLAR}))
        return
    manifest, plan_hash, plans = checked_plan()
    deployment, deployment_sha = checked_deployment(plan_hash)
    if args.mode == "status":
        print(json.dumps(pulse(None, manifest, plans, deployment, deployment_sha)[0], ensure_ascii=False, indent=2))
        return
    with (RUNS / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = OfficialAPI()
        previous = None
        while True:
            try:
                summary, action = pulse(api, manifest, plans, deployment, deployment_sha)
            except PollLater as error:
                summary, action = {"retrying_official_read": str(error)}, "wait"
            except BatchError as error:
                if not str(error).startswith("Official Gemini request transport failure"):
                    raise
                summary, action = {"retrying_official_read": str(error)}, "wait"
            if (summary, action) != previous:
                print(json.dumps({"beijing": stamp(), "action": action, **summary}, ensure_ascii=False), flush=True)
                previous = (summary, action)
            if action == "complete":
                return
            time.sleep(45)


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
