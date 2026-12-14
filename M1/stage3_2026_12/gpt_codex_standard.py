"""Run the frozen development pilot or standard tier using one audited Codex turn at a time."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import uuid

from gpt_cli import GateError, frozen_plan, objects, sha256, strict_loads
from gpt_codex_quota import WEEK_STOP_PERCENT
from gpt_codex_session import MODELS, SessionRequest


STAGE = Path(__file__).resolve().parent
AMENDMENT = "GPT_CODEX_TERRA_AMENDMENT.md"
QUOTA_AMENDMENT = "GPT_CODEX_TERRA_QUOTA_AMENDMENT.md"
ORIGINAL_PILOT_DEPLOYMENT_SHA = "22ba22bd6dde7dbfda33a49b8ae3f49be3413989d338bfa53a2f119f5c7ac48d"
PILOT_QUALIFICATION_ROWS = 1
REVIEW_POLICY = "GPT_CODEX_TERRA_PILOT_REVIEW.md"
REVIEW_MODULE = "gpt_codex_native_audit.py"
TIERS = ("pilot", "standard")


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def artifact(tier, suffix):
    return f"GPT_CODEX_TERRA_{tier.upper()}_{suffix}"


def frozen_sha(stage, filename):
    path = stage / filename
    digest = sha256(path.read_bytes())
    if path.with_suffix(".sha256").read_text(encoding="ascii").split() != [digest, filename]:
        raise GateError(f"frozen SHA-256 mismatch: {filename}")
    return digest


def activation(stage, tier, plan_hash):
    filename = artifact(tier, "DEPLOYMENT.json")
    if not (stage / filename).is_file():
        raise GateError(f"frozen deployment is absent: {filename}")
    deployment_hash = frozen_sha(stage, filename)
    configuration = strict_loads((stage / filename).read_bytes())
    amendment_hash = sha256((stage / AMENDMENT).read_bytes())
    expected_amendment = {
        AMENDMENT: amendment_hash,
        "gpt_codex_session.py": sha256((stage / "gpt_codex_session.py").read_bytes()),
    }
    recorded_amendment = [line.split() for line in (stage / Path(AMENDMENT).with_suffix(".sha256")).read_text().splitlines()]
    if sorted(recorded_amendment) != sorted([digest, name] for name, digest in expected_amendment.items()):
        raise GateError("amendment or frozen request constructor failed its SHA-256 check")
    legacy_pilot = tier == "pilot" and deployment_hash == ORIGINAL_PILOT_DEPLOYMENT_SHA
    expected = {
        "schema_version": 1, "tier": tier, "plan_sha256": plan_hash,
        "amendment_sha256": amendment_hash, "models": MODELS,
        "max_weekly_usage_percent": 80 if legacy_pilot else WEEK_STOP_PERCENT,
        "purpose": "configured_native_codex_single_session",
    }
    if not isinstance(configuration, dict) or any(configuration.get(key) != value for key, value in expected.items()):
        raise GateError("deployment does not match the frozen tier, models, amendment, or cutoff")
    if tier == "standard":
        if (configuration.get("quota_policy_sha256") != frozen_sha(stage, QUOTA_AMENDMENT)
                or configuration.get("pilot_qualification_rows_per_model") != PILOT_QUALIFICATION_ROWS):
            raise GateError("standard deployment does not bind to the current cutoff and pilot qualification")
        verify_pilot(stage, configuration.get("pilot_journal_sha256"))
    return {"event": "start", "tier": tier, "plan_sha256": plan_hash, "deployment_sha256": deployment_hash}


def journal_bytes(row):
    return (json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")


def append(stream, row):
    stream.write(journal_bytes(row))
    stream.flush()
    os.fsync(stream.fileno())


def request_for(row, plan_hash, model):
    system, user = (message["content"] for message in row["messages"])
    return SessionRequest(row["request_id"], plan_hash, model, system, user)


def review_policy(stage, *, required=False):
    policy = stage / REVIEW_POLICY
    companion = policy.with_suffix(".sha256")
    if not required and not policy.exists() and not companion.exists():
        return None
    if policy.is_symlink() or companion.is_symlink():
        raise GateError("supplemental review policy must use original local artifacts")
    digest = sha256(policy.read_bytes())
    expected = sorted([[digest, policy.name], [sha256((stage / REVIEW_MODULE).read_bytes()), REVIEW_MODULE]])
    if sorted(line.split() for line in companion.read_text(encoding="ascii").splitlines()) != expected:
        raise GateError("supplemental review policy or native auditor failed its SHA-256 check")
    return digest


def verify_raw_files(row, stage, tier):
    result = row["result"]
    expected = stage / f"codex_terra_{tier}_sessions" / f"{row['index']:05d}-{row['model']}-{row['attempt']}"
    directory = stage / row["raw_directory"]
    if directory != expected or directory.is_symlink() or directory.parent.is_symlink():
        raise GateError("isolated receipt directory is outside the tier ledger")
    for name, field in (("stdout.jsonl", "stdout_sha256"), ("stderr.log", "stderr_sha256"), ("input.jsonl", "input_sha256")):
        path = directory / name
        if path.is_symlink() or sha256(path.read_bytes()) != result.get(field):
            raise GateError(f"isolated receipt hash mismatch: {path.relative_to(stage)}")
    return directory


def verify_receipt(row, request, stage, tier):
    result = row["result"]
    expected = {
        "request_id": request.request_id, "plan_sha256": request.plan_sha256,
        "requested_model": request.model, "requested_effort": request.effort,
        "returned_model": None, "expected_user_sha256": request.user_sha256,
        "observed_user_sha256": request.user_sha256,
    }
    if (result["turn_requested"] is not True or "returned_model" not in result
            or any(result.get(key) != value for key, value in expected.items())
            or result.get("frozen_system_sha256") != sha256(request.system_text.encode("utf-8"))
            or result.get("verdict") not in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO")):
        raise GateError("eligible outcome lacks the isolated receipt's audit evidence")
    verify_raw_files(row, stage, tier)


def reviewed_result(original, request, stage):
    directory = verify_raw_files(original, stage, "pilot")
    stored = directory / "receipt.json"
    if stored.is_symlink() or strict_loads(stored.read_bytes()) != original["result"]:
        raise GateError("retained original pilot receipt disagrees with the journal")
    from gpt_codex_native_audit import reaudit_pilot

    recovered = reaudit_pilot(request, directory, original["result"])
    if recovered.get("eligible") is not True:
        raise GateError(f"supplemental audit did not qualify the pilot turn: {recovered.get('reason')}")
    verify_receipt({**original, "result": recovered}, request, stage, "pilot")
    return recovered


def read_state(data, plan, binding, stage):
    records = iter(objects(data))
    header = next(records, None)
    if header is not None and any(header.get(key) != value for key, value in binding.items()):
        raise GateError("journal does not match the frozen deployment")
    eligible = {}
    started = None
    recent = None
    blocked = None
    seen_attempts = set()
    policy_hash = None
    quota_hash = None
    for row in records:
        index, model, attempt = row["index"], row["model"], row["attempt"]
        key = index, model
        if (type(index) is not int or not 1 <= index <= len(plan) or model not in MODELS
                or row["request_id"] != plan[index - 1]["request_id"] or key in eligible
                or not isinstance(attempt, str) or len(attempt) != 32):
            raise GateError("journal contains an unknown, qualified, or blocked request")
        if "review_policy_sha256" in row:
            policy_hash = policy_hash or review_policy(stage, required=True)
            if row["review_policy_sha256"] != policy_hash:
                raise GateError("journal does not match the SHA-256-pinned supplemental audit policy")
        if "quota_policy_sha256" in row:
            quota_hash = quota_hash or frozen_sha(stage, QUOTA_AMENDMENT)
            if row["quota_policy_sha256"] != quota_hash:
                raise GateError("journal does not match the current weekly cutoff amendment")
        if blocked is not None:
            if (binding["tier"] != "pilot" or row["event"] != "review"
                    or "review_policy_sha256" not in row or attempt != blocked["attempt"]
                    or any(row[column] != blocked[column] for column in ("index", "model", "request_id", "raw_directory"))
                    or row.get("original_outcome_sha256") != sha256(journal_bytes(blocked))):
                raise GateError("a failed model turn may only be followed by a review of its exact original outcome")
            request = request_for(plan[index - 1], binding["plan_sha256"], model)
            if row["result"] != reviewed_result(blocked, request, stage):
                raise GateError("stored supplemental review differs from replay of the original pilot evidence")
            eligible[key] = row
            recent = row
            blocked = None
            continue
        if row["event"] == "attempt" and started is None and attempt not in seen_attempts:
            started = row
            seen_attempts.add(attempt)
        elif row["event"] == "outcome" and started is not None and all(
            started.get(k) == row.get(k) for k in ("index", "model", "request_id", "attempt", "raw_directory",
                                                  "review_policy_sha256", "quota_policy_sha256")
        ):
            result = row["result"]
            if type(result.get("turn_requested")) is not bool or type(result.get("eligible")) is not bool:
                raise GateError("outcome does not identify whether the turn was sent and validated")
            if result["eligible"]:
                verify_receipt(row, request_for(plan[index - 1], binding["plan_sha256"], model), stage, binding["tier"])
                eligible[key] = row
            elif result["turn_requested"]:
                blocked = row
            recent = row
            started = None
        else:
            raise GateError("invalid attempt/outcome sequence")
    return header, eligible, started, recent, blocked


def verify_pilot(stage, claimed_hash):
    path = stage / artifact("pilot", "JOURNAL.jsonl")
    if not path.is_file() or path.is_symlink():
        raise GateError("standard deployment requires an audited pilot journal")
    data = path.read_bytes()
    if sha256(data) != claimed_hash:
        raise GateError("standard deployment is not bound to the audited pilot journal")
    pilot, plan_hash = frozen_plan("pilot", stage)
    binding = activation(stage, "pilot", plan_hash)
    _, eligible, started, _, blocked = read_state(data, pilot, binding, stage)
    if started or blocked or not pilot_qualification_complete(eligible):
        raise GateError("standard deployment requires the first pilot pair to pass audit")


def pilot_qualification_complete(eligible):
    required = {(index, model) for index in range(1, PILOT_QUALIFICATION_ROWS + 1) for model in MODELS}
    return required.issubset(eligible)


def blocked_reason(row):
    return f"attempt {row['attempt']} contains a sent turn that failed audit: {row['result'].get('reason')}"


def status(rows, eligible, *, started=None, recent=None, blocked=None):
    counts = Counter(model for _, model in eligible)
    return {
        "eligible": len(eligible), "planned": len(MODELS) * len(rows),
        "per_model": {model: counts[model] for model in MODELS},
        "incomplete_attempt": started,
        "blocked": blocked_reason(blocked) if blocked else None,
        "last_outcome": None if recent is None else recent["result"],
    }


def acquire_writer(stream):
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise GateError("another runner holds this tier's journal lock") from None


def review_pilot(stage):
    """Re-audit the exact most recent blocked pilot attempt using retained bytes only."""
    tier = "pilot"
    rows, plan_hash = frozen_plan(tier, stage)
    binding = activation(stage, tier, plan_hash)
    policy_hash = review_policy(stage, required=True)
    path = stage / artifact(tier, "JOURNAL.jsonl")
    with os.fdopen(os.open(path, os.O_RDWR | os.O_APPEND | os.O_NOFOLLOW), "a+b") as stream:
        acquire_writer(stream)
        stream.seek(0)
        _, eligible, started, _, blocked = read_state(stream.read(), rows, binding, stage)
        if started is not None:
            raise GateError(f"pilot attempt {started['attempt']} has no original outcome to review")
        if blocked is None:
            raise GateError("no completed and blocked pilot attempt is available for review")
        index, model = blocked["index"], blocked["model"]
        request = request_for(rows[index - 1], plan_hash, model)
        reviewed = reviewed_result(blocked, request, stage)
        entry = {key: blocked[key] for key in ("index", "model", "request_id", "attempt", "raw_directory")}
        recent = {**entry, "event": "review", "utc": now(), "result": reviewed,
                  "original_outcome_sha256": sha256(journal_bytes(blocked)), "review_policy_sha256": policy_hash}
        append(stream, recent)
        eligible[index, model] = recent
        return status(rows, eligible, recent=recent)


def run(stage, tier, *, status_only=False, maximum=None, qualification_only=False):
    rows, plan_hash = frozen_plan(tier, stage)
    path = stage / artifact(tier, "JOURNAL.jsonl")
    if status_only and not path.exists():
        return status(rows, {})
    binding = activation(stage, tier, plan_hash)
    flags = os.O_RDONLY if status_only else os.O_RDWR | os.O_CREAT | os.O_APPEND
    with os.fdopen(os.open(path, flags | os.O_NOFOLLOW, 0o600), "rb" if status_only else "a+b") as stream:
        if not status_only:
            acquire_writer(stream)
        stream.seek(0)
        header, eligible, started, recent, blocked = read_state(stream.read(), rows, binding, stage)
        if status_only:
            return status(rows, eligible, started=started, recent=recent, blocked=blocked)
        if blocked:
            raise GateError(blocked_reason(blocked))
        if started is not None:
            raise GateError(f"previous attempt {started['attempt']} has no outcome; inspect original event logs")
        from gpt_codex_live import execute

        quota_hash = frozen_sha(stage, QUOTA_AMENDMENT)
        policy_hash = review_policy(stage)
        options = {}
        if policy_hash is not None:
            from gpt_codex_native_audit import audit_native_events

            options["auditor"] = audit_native_events
        if header is None:
            append(stream, {**binding, "utc": now()})
        root = stage / f"codex_terra_{tier}_sessions"
        root.mkdir(mode=0o700, exist_ok=True)
        if root.is_symlink() or not root.is_dir():
            raise GateError("raw audit storage is not a regular directory")
        attempted = 0
        dispatch_rows = rows[:PILOT_QUALIFICATION_ROWS] if tier == "pilot" and qualification_only else rows
        for row in dispatch_rows:
            index = row["dispatch_index"]
            for model in MODELS:
                if (index, model) in eligible:
                    continue
                if maximum is not None and attempted >= maximum:
                    return status(rows, eligible, recent=recent)
                attempted += 1
                request = request_for(row, plan_hash, model)
                attempt = uuid.uuid4().hex
                directory = root / f"{index:05d}-{model}-{attempt}"
                entry = {"index": index, "request_id": request.request_id, "model": model,
                         "attempt": attempt, "raw_directory": str(directory.relative_to(stage)),
                         "quota_policy_sha256": quota_hash}
                if policy_hash is not None:
                    entry["review_policy_sha256"] = policy_hash
                append(stream, {**entry, "event": "attempt", "utc": now()})
                result = execute(request, directory, **options)
                if type(result.get("turn_requested")) is not bool or type(result.get("eligible")) is not bool:
                    raise GateError("live execution did not establish whether a turn was sent and accepted")
                recent = {**entry, "event": "outcome", "utc": now(), "result": result}
                if result["eligible"]:
                    try:
                        verify_receipt(recent, request, stage, tier)
                    except (GateError, OSError) as error:
                        result = {**result, "eligible": False, "turn_requested": True, "reason": str(error)}
                        recent["result"] = result
                append(stream, recent)
                if result["eligible"]:
                    eligible[index, model] = recent
                if not result["eligible"] or result.get("stop_after"):
                    blocked = recent if not result["eligible"] and result["turn_requested"] else None
                    return status(rows, eligible, recent=recent, blocked=blocked)
        return status(rows, eligible, recent=recent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("status", "run", "review-pilot"))
    parser.add_argument("--tier", choices=TIERS, required=True)
    parser.add_argument("--maximum", type=int)
    args = parser.parse_args()
    if args.maximum is not None and (args.command != "run" or args.maximum < 1):
        parser.error("--maximum requires run and a positive number of attempts")
    if args.command == "review-pilot" and args.tier != "pilot":
        parser.error("review-pilot requires --tier pilot")
    try:
        if args.command == "review-pilot":
            result = review_pilot(STAGE)
        else:
            result = run(STAGE, args.tier, status_only=args.command == "status", maximum=args.maximum)
    except (ValueError, OSError, KeyError, TypeError) as error:
        parser.exit(2, f"{error}\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 2 if result["blocked"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
