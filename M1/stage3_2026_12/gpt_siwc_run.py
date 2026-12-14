"""Prepare and execute the frozen Stage 3 GPT pilot on the official Pro route."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import stat
import sys
import time

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
sys.path.insert(0, str(ROOT))

from m1_gpt_siwc import RESPONSES, contains_token, perform
from m1_run import Journal, RunError, json_bytes, sha256, strict_loads, utc_now
from stage3_2026_12.gpt_cli import frozen_plan, objects
from stage3_2026_12.gpt_siwc_receipts import (
    CHANNEL, audit_journal, journal_header, replay_receipt, stage3_request,
)


PHASE = "gpt_stage3_pilot"
DEPLOYMENT = "GPT_SIWC_PILOT_FREEZE.json"
DEPLOYMENT_SUM = "GPT_SIWC_PILOT_FREEZE.sha256"
PROTOCOL = "GPT_SIWC_PROTOCOL.md"
PROTOCOL_SUM = "GPT_SIWC_PROTOCOL.sha256"
SOURCES = (
    "m1_gpt_siwc.py", "m1_run.py", "m1_secondary.py",
    "stage3_2026_12/gpt_cli.py", "stage3_2026_12/gpt_siwc_login.py",
    "stage3_2026_12/gpt_siwc_receipts.py", "stage3_2026_12/gpt_siwc_run.py",
    f"stage3_2026_12/{PROTOCOL}", f"stage3_2026_12/{PROTOCOL_SUM}",
)
LIGHT, FLAGSHIP, REPLACEMENT = "gpt-6-luna", "gpt-6.1-sol", "gpt-6.2-sol"
EFFORTS = {LIGHT: "medium", FLAGSHIP: "low", REPLACEMENT: "low"}
EFFORT_SOURCE = "Codex CLI 0.171.0-alpha.13 bundled default catalog, explicitly sent via direct Responses"
SHA = re.compile("[a-f0-9]{64}")
ACCEPTED = {"success", "finish_length", "finish_content_filter"}


def timestamp(value):
    try:
        stamp = datetime.fromisoformat(value)
        if stamp.tzinfo is not None and stamp <= datetime.now(timezone.utc):
            return stamp
    except (TypeError, ValueError):
        pass
    raise RunError("An observed Usage setting needs a valid timestamp with explicit timezone")


def read_object(raw, name):
    try:
        value = strict_loads(raw)
    except (TypeError, ValueError, UnicodeError, RecursionError):
        raise RunError(f"Invalid JSON for {name}") from None
    if not isinstance(value, dict):
        raise RunError(f"Expected a JSON object for {name}")
    return value


def selected_models(session, catalog):
    binding, app_name = catalog.get("account_binding"), catalog.get("app_name")
    if (
        catalog.get("channel") != CHANNEL or not isinstance(binding, str) or not SHA.fullmatch(binding)
        or binding != session.identity or not isinstance(app_name, str) or not app_name
        or not isinstance(catalog.get("models"), dict)
    ):
        raise RunError("The live catalog must bind to this signed direct-subscription session")
    timestamp(catalog.get("observed_at"))
    listed = catalog["models"]
    flagship = FLAGSHIP if FLAGSHIP in listed else REPLACEMENT
    if LIGHT not in listed or flagship not in listed:
        raise RunError("Live catalog must list GPT-6 Luna and an approved Sol flagship")
    return {model: {"expected_returned_model": model, "reasoning_effort": EFFORTS[model]}
            for model in (LIGHT, flagship)}


def verified_billing(raw, session, catalog):
    """Require an account-bound observation of ChatGPT Pro and a no-credit control."""
    value = read_object(raw, "billing evidence")
    if (
        value.get("account_binding") != session.identity or value.get("app_name") != catalog["app_name"]
        or value.get("plan") != "Pro" or value.get("observed_in") != "chatgpt_settings_usage"
        or not isinstance(value.get("verified_by"), str) or not value["verified_by"].strip()
    ):
        raise RunError("Billing observation must identify the signed-in ChatGPT Pro account and app")
    timestamp(value.get("observed_at"))
    allowed, cap = value.get("paid_credits_allowed"), value.get("app_usage_cap_percent")
    if (allowed is not None and type(allowed) is not bool) or (
        cap is not None and (type(cap) is not int or not 0 <= cap <= 100)
    ):
        raise RunError("Billing evidence contains an invalid credits control or application cap")
    if allowed is not False and (cap is None or cap >= 100):
        raise RunError("No observed ChatGPT Usage setting prevents paid credits for this app")
    if cap == 0:
        raise RunError("Observed application usage cap is zero")
    return {field: value.get(field) for field in ("observed_at", "plan", "observed_in", "verified_by",
                                                  "paid_credits_allowed", "app_usage_cap_percent")}


def code_hashes():
    source_bytes = {name: (ROOT / name).read_bytes() for name in SOURCES}
    digests = {name: sha256(data) for name, data in source_bytes.items()}
    expected = source_bytes[f"stage3_2026_12/{PROTOCOL_SUM}"].decode("ascii").split()
    if expected != [digests[f"stage3_2026_12/{PROTOCOL}"], PROTOCOL]:
        raise RunError("The sealed direct subscription protocol checksum does not match")
    return digests


def deployment_record(session, catalog, billing_raw, candidate_sha, code):
    models = selected_models(session, catalog)
    billing = verified_billing(billing_raw, session, catalog)
    return {
        "schema_version": 1, "phase": PHASE, "channel": CHANNEL, "response_endpoint": RESPONSES,
        "frozen_at": utc_now(), "candidate_sha256": candidate_sha, "rows_per_model": 15,
        "account_binding": session.identity, "app_name": catalog["app_name"],
        "catalog_observed_at": catalog["observed_at"], "models": models, "effort_source": EFFORT_SOURCE,
        "billing_evidence_sha256": sha256(billing_raw), "billing_control": billing, "code_sha256": code,
    }


def freeze_deployment(record, stage=STAGE):
    data = json_bytes(record) + b"\n"
    digest = sha256(data)
    created = []
    try:
        for name, payload in ((DEPLOYMENT, data), (DEPLOYMENT_SUM, f"{digest}  {DEPLOYMENT}\n".encode("ascii"))):
            path = stage / name
            with path.open("xb") as handle:
                created.append(path)
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
    except OSError:
        for path in created:
            path.unlink()
        raise
    return digest


def load_deployment(stage=STAGE):
    raw = (stage / DEPLOYMENT).read_bytes()
    digest = sha256(raw)
    if (stage / DEPLOYMENT_SUM).read_text("ascii").split() != [digest, DEPLOYMENT]:
        raise RunError("Pilot deployment freeze checksum does not match")
    return read_object(raw, "pilot deployment"), digest


def validate_deployment(frozen, session, catalog, billing, candidate_sha, code):
    current = deployment_record(session, catalog, billing, candidate_sha, code)
    for field in current.keys() - {"frozen_at", "catalog_observed_at"}:
        if frozen.get(field) != current[field]:
            raise RunError(f"Frozen pilot deployment differs from current {field}")
    frozen_at = timestamp(frozen.get("frozen_at"))
    if not timestamp(frozen.get("catalog_observed_at")) <= frozen_at <= timestamp(catalog.get("observed_at")):
        raise RunError("First freeze the model catalog observation, then recheck the live catalog to run")
    if timestamp(current["billing_control"]["observed_at"]) > frozen_at:
        raise RunError("Billing protection must be observed before freezing the pilot")


def checked_usage_snapshot(snapshot, record, model):
    """Optionally attach the pre-pilot Usage reading for this model."""
    if snapshot is None:
        return
    if any(snapshot.get(field) != value for field, value in {
        "account_binding": record["account_binding"], "app_name": record["app_name"],
        "model": model, "timing": "before", "observed_in": "chatgpt_settings_usage",
    }.items()) or timestamp(snapshot.get("observed_at")) < timestamp(record["frozen_at"]):
        raise RunError("Usage reading must bind to this account, app, model and pilot")
    if snapshot.get("reading_status") == "unavailable":
        if isinstance(snapshot.get("reason"), str) and snapshot["reason"].strip():
            return
    number = snapshot.get("used_percent")
    if snapshot.get("reading_status") != "reported" or type(number) not in (float, int) or not 0 <= number <= 100:
        raise RunError("Usage reading needs an observed percentage or the reason it was unavailable")


def private_directory(stage):
    folder = stage / "gpt_siwc_pilot"
    folder.mkdir(mode=0o700, exist_ok=True)
    info = folder.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise RunError("Pilot journals need a private owner-only directory")
    return folder


def journal_options(record, deployment_sha, model):
    settings = record["models"][model]
    return {"tier": "pilot", "candidate_sha256": record["candidate_sha256"], "deployment_sha256": deployment_sha,
            "account_binding": record["account_binding"], "requested_model": model,
            "expected_returned_model": settings["expected_returned_model"], "expected_effort": settings["reasoning_effort"]}


def retain_usage_before(folder, model, snapshot, journal):
    path = folder / f"{model}.usage-before.json"
    if path.exists():
        if snapshot is not None and read_object(path.read_bytes(), "existing Usage reading") != snapshot:
            raise RunError("Preserve the original pre-pilot Usage reading when resuming")
    elif snapshot is not None:
        if journal.last:
            raise RunError("This pilot already started. Keep the initial baseline unavailable")
        with path.open("xb") as handle:
            handle.write(json_bytes(snapshot) + b"\n")


def _dispatch_pilot(session, record, deployment_sha, model, plan, before, timeout, *, stage=STAGE):
    """Dispatch one measured model batch after run_authorized verifies the deployment."""
    planned = {row["request_id"]: row for row in plan}
    if model not in record["models"] or len(plan) != 15 or len(planned) != 15:
        raise RunError("Only one of the two selected models and its complete frozen 15-item pilot are supported")
    checked_usage_snapshot(before, record, model)
    folder = private_directory(stage)
    with ExitStack() as stack:
        journals, seen_ids = {}, set()
        for name in record["models"]:
            path = folder / f"{name}.journal.jsonl"
            if name != model and not path.exists():
                continue
            options = journal_options(record, deployment_sha, name)
            journal = journals[name] = stack.enter_context(Journal(path, journal_header(**options), planned))
            info = os.fstat(journal.file.fileno())
            if info.st_uid != os.getuid() or info.st_mode & 0o077:
                raise RunError("Pilot journals must be owner-only files")
            if journal.pending:
                raise RunError("An attempt lacks a recorded outcome. Reconcile it before any next POST")
            if journal.last:
                saved = path.read_bytes()
                audit_journal(saved, plan, **options)
                for event in objects(saved):
                    response_id = event.get("response_id")
                    if response_id in seen_ids:
                        raise RunError("A service response identifier was reused in the pilot")
                    if response_id is not None:
                        seen_ids.add(response_id)
            if any(event["outcome"] not in ACCEPTED for event in journal.last.values()):
                raise RunError("The prior pilot stop needs review before any next POST")
        journal = journals[model]
        retain_usage_before(folder, model, before, journal)
        sent = 0
        settings = record["models"][model]
        for row in plan:
            request_id = row["request_id"]
            if request_id in journal.last:
                continue
            if time.time() + timeout >= session.expires:
                raise RunError("Existing authorization will expire soon. Pause before the next request")
            payload = stage3_request(row, model, settings["reasoning_effort"])
            request_bytes = json_bytes(payload)
            if contains_token(request_bytes, session):
                raise RunError("An experimental request unexpectedly contains an OAuth credential")
            attempt = {"request_id": request_id, "requested_model": model, "attempt": 1, "started_at": utc_now()}
            journal.write({**attempt, "event": "attempt_started", "request_payload": payload,
                           "request_sha256": sha256(request_bytes)})
            processed = perform(payload, session, timeout)
            receipt = replay_receipt(processed, settings["expected_returned_model"],
                                     expected_effort=settings["reasoning_effort"])
            wire = {key: processed.get(key) for key in ("response_stream", "http_status", "http_headers", "latency_ms")}
            result = {key: getattr(receipt, key) for key in ("outcome", "returned_model", "response_id",
                                                             "model_reply", "usage", "reasoning_status")}
            journal.write({**attempt, **wire, **result, "event": "attempt_finished", "ended_at": utc_now(),
                           "terminal": not (receipt.outcome == "quota_stop" and wire["http_status"] != 200)})
            sent += 1
            if receipt.response_id in seen_ids:
                raise RunError("A service response identifier was reused. Pause before the next request")
            if receipt.response_id is not None:
                seen_ids.add(receipt.response_id)
            if receipt.outcome not in ACCEPTED:
                raise RunError(f"Paused the pilot before any next request after {receipt.outcome}")
    return sent


def run_authorized(command, billing_path, *, model=None, before_path=None, timeout=110):
    from stage3_2026_12.gpt_siwc_login import authorized_session

    if command not in {"freeze-pilot", "run-pilot"}:
        raise RunError("Only pilot preparation and dispatch are supported")
    plan, candidate_sha = frozen_plan("pilot")
    code = code_hashes()
    billing = billing_path.read_bytes()
    if command == "run-pilot":
        record, deployment_sha = load_deployment()
        if record.get("billing_evidence_sha256") != sha256(billing):
            raise RunError("Billing evidence no longer matches the pilot freeze")
    with authorized_session(timeout=timeout) as (session, catalog):
        if command == "freeze-pilot":
            record = deployment_record(session, catalog, billing, candidate_sha, code)
            return {"pilot_deployment_sha256": freeze_deployment(record), "models": record["models"], "dispatched": 0}
        validate_deployment(record, session, catalog, billing, candidate_sha, code)
        if before_path is None:
            raise RunError("Supply the model's pre-pilot Usage reading or record why it is unavailable")
        before = read_object(before_path.read_bytes(), "usage snapshot")
        count = _dispatch_pilot(session, record, deployment_sha, model, plan, before, timeout)
        return {"model": model, "dispatched_this_run": count, "pilot_deployment_sha256": deployment_sha}


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="command", required=True)
    for command in ("freeze-pilot", "run-pilot"):
        sub = commands.add_parser(command)
        sub.add_argument("--billing-evidence", required=True, type=Path)
        sub.add_argument("--timeout", type=float, default=110.0)
        if command == "run-pilot":
            sub.add_argument("--model", required=True, choices=tuple(EFFORTS))
            sub.add_argument("--usage-before", type=Path, required=True)
    args = cli.parse_args(argv)
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        cli.error("timeout must be finite and positive")
    try:
        result = run_authorized(args.command, args.billing_evidence, model=getattr(args, "model", None),
                                before_path=getattr(args, "usage_before", None), timeout=args.timeout)
        print(json.dumps(result, ensure_ascii=False))
        return 0
    except RunError as error:
        print(str(error), file=sys.stderr)
        return 2
    except (OSError, ValueError, KeyError, ImportError) as error:
        print(f"Pilot preflight or capture stopped ({type(error).__name__})", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
