"""Poll and continue the separately frozen M1 Gemini standard batches."""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import fcntl
import json
from pathlib import Path
import re
import time
from urllib.parse import urlencode

from gemini_batch import (
    BATCH_ID, FIRST_BATCH, INPUT_PADDING, LIMIT, MAX_OUTPUT_TOKENS, MODELS, PRICE_DEC,
    PRICE_UPPER, RUNS, STAGE, UNITS_PER_DOLLAR, BatchError, OfficialAPI, encoded,
    load_plan, prepare_job, preserve, reserve, sha256, stamp, strict_loads, submit, verify,
)
from gpt_cli import strict_verdict


CONTINUATION = "GEMINI_STANDARD_CONTINUATION.sha256"
TERMINAL = {"SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED", "PARTIALLY_SUCCEEDED"}
TRANSIENT_ERROR_CODES = {4, 8, 10, 13, 14, 408, 429, 500, 502, 503, 504}
TOOL_FIELDS = {"functionCall", "functionResponse", "executableCode", "codeExecutionResult", "toolCall", "toolResponse"}
EXTERNAL_FIELDS = {"groundingMetadata", "urlContextMetadata", "toolUsePromptTokenCount"}


class PollLater(BatchError):
    pass


@dataclass
class Job:
    directory: Path
    intent: dict
    entries: list
    operation: str | None

    @property
    def model(self):
        return self.intent["model"]


def read(path):
    return strict_loads(path.read_bytes())


def checked_run():
    manifest = verify()
    wanted = {"gemini_continue.py", "GEMINI_CONTINUATION_RULES.md"}
    pins = (STAGE / CONTINUATION).read_text().splitlines()
    verified = set()
    for line in pins:
        digest, filename = line.split()
        if filename not in wanted or filename in verified or sha256((STAGE / filename).read_bytes()) != digest:
            raise BatchError("Gemini continuation digest does not match the sealed handoff")
        verified.add(filename)
    if verified != wanted:
        raise BatchError("Gemini continuation handoff is incomplete")
    plans = {model: {row["key"]: row for row in load_plan(model)} for model in MODELS}
    if any(len(plan) != manifest["per_model_count"] for plan in plans.values()):
        raise BatchError("Frozen Gemini request keys are incomplete or duplicated")
    return manifest, plans


def load_jobs(manifest, plans):
    jobs = []
    for model in MODELS:
        for path in sorted((RUNS / model).glob("*/intent.json")):
            intent = read(path)
            directory = path.parent
            entries = [plans[model][key] for key in intent["keys"]]
            expected_dir, body, expected = prepare_job(model, entries, manifest, opening=intent["opening"],
                                                       sequence=intent["round"])
            hard_reserve = reserve(model, entries, manifest["models"][model], first=True)
            if (directory != expected_dir or intent["model"] != model or intent["display_name"] != expected["display_name"]
                    or intent["request_sha256"] != sha256(body) or (directory / "request.json").read_bytes() != body
                    or intent["reserved_units"] != hard_reserve or len(set(intent["keys"])) != len(entries)):
                raise BatchError(f"Unverified batch intent or reservation ({directory.name})")
            accepted = directory / "accepted.json"
            name = read(accepted)["name"] if accepted.is_file() else None
            if name is not None and not BATCH_ID.fullmatch(str(name)):
                raise BatchError("Unexpected location for accepted Gemini batch")
            jobs.append(Job(directory, intent, entries, name))
    if len({job.operation for job in jobs if job.operation}) != sum(bool(job.operation) for job in jobs):
        raise BatchError("The same official operation appears in more than one local batch")
    return jobs


def operation_matches(job, record):
    meta = record.get("metadata")
    return (isinstance(meta, dict) and meta.get("displayName") == job.intent["display_name"]
            and meta.get("model") == f"models/{job.model}")


def recover_operation(api, job):
    rejected = job.directory / "create.status.json"
    if rejected.exists():
        error = read(rejected)
        raise BatchError(f"Batch create HTTP {error['http']} ({error['category']}) for {job.model}")
    raw = job.directory / "create.raw.json"
    if raw.is_file():
        record = read(raw)
        name = record.get("name")
        if BATCH_ID.fullmatch(str(name)):
            job.operation = name
            preserve(job.directory / "accepted.json", encoded({"name": name, "beijing": stamp(),
                                                               "recovered_from": "create.raw.json"}))
            return
    code, content = api.call("batches?" + urlencode({"pageSize": 100}))
    if code != 200:
        raise PollLater(f"Cannot reconcile unconfirmed POST, list returned HTTP {code}")
    data = strict_loads(content)
    records = data.get("operations", data.get("batches", []))
    if not isinstance(records, list):
        raise BatchError("Unexpected official operation list")
    matches = [r for r in records if operation_matches(job, r) and BATCH_ID.fullmatch(str(r.get("name")))]
    if len(matches) != 1:
        raise PollLater(f"Unconfirmed non-idempotent POST still needs reconciliation ({job.intent['display_name']})")
    job.operation = matches[0]["name"]
    preserve(job.directory / "reconciled.record.json", encoded(matches[0]))
    preserve(job.directory / "accepted.json", encoded({"name": job.operation, "beijing": stamp(),
                                                       "recovered_from": "batches.list"}))


def status_of(record):
    state = record.get("metadata", {}).get("state") or record.get("state") or "UNKNOWN"
    return str(state).removeprefix("BATCH_STATE_").removeprefix("JOB_STATE_")


def poll(api, job):
    terminal = job.directory / "terminal.raw.json"
    if terminal.is_file():
        return read(terminal)
    if job.operation is None:
        recover_operation(api, job)
    code, raw = api.call(job.operation)
    if code != 200:
        if code in (401, 402, 403):
            raise BatchError(f"Official Gemini status HTTP {code} for {job.model}")
        raise PollLater(f"Official Gemini status HTTP {code} for {job.model}")
    record = strict_loads(raw)
    if record.get("name") != job.operation or not operation_matches(job, record):
        raise BatchError("Official operation is not bound to the authorized job")
    if status_of(record) in TERMINAL or record.get("done") is True:
        preserve(terminal, raw)
    return record


def responses(record):
    outcome = record.get("response", {})
    entries = outcome.get("inlinedResponses")
    if isinstance(entries, dict):
        entries = entries.get("inlinedResponses")
    if not isinstance(entries, list):
        raise BatchError("Completed inline batch does not expose its response entries")
    return entries


def model_matches(model, reported):
    return isinstance(reported, str) and bool(re.fullmatch(
        rf"(?:models/)?{re.escape(model)}(?:-20[0-9]{{2}}-[0-9]{{2}}(?:-[0-9]{{2}})?)?", reported))


def token_usage(value):
    if not isinstance(value, dict):
        return None
    counts = (value.get("promptTokenCount"), value.get("candidatesTokenCount", 0),
              value.get("thoughtsTokenCount", 0))
    if any(type(n) is not int or n < 0 for n in counts) or value.get("totalTokenCount") != sum(counts):
        return None
    return counts


def has_tool_evidence(value):
    if isinstance(value, dict):
        return (any(k in TOOL_FIELDS or k in EXTERNAL_FIELDS and v for k, v in value.items())
                or any(has_tool_evidence(v) for v in value.values() if isinstance(v, (dict, list))))
    if isinstance(value, list):
        return any(has_tool_evidence(item) for item in value)
    return False


def audit_answer(model, row, entry, *, before_2027):
    result = {"key": row["key"], "reported_model": None, "verdict": None, "usage": None,
              "budget_upper_units": None, "published_rate_units": None, "projection_outlier": False,
              "retryable": False}
    payload = entry.get("response")
    if not isinstance(payload, dict):
        error = entry.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        return {**result, "outcome": "provider_error", "provider_code": code,
                "retryable": code in TRANSIENT_ERROR_CODES}
    version = payload.get("modelVersion")
    result["reported_model"] = version
    counts = token_usage(payload.get("usageMetadata"))
    if counts is not None:
        input_tokens, answer_tokens, thought_tokens = counts
        output_tokens = answer_tokens + thought_tokens
        price_in, price_out = PRICE_UPPER[model]
        rate_in, rate_out = (PRICE_DEC if before_2027 else PRICE_UPPER)[model]
        result.update(usage={"input": input_tokens, "answer": answer_tokens, "thinking": thought_tokens},
                      budget_upper_units=input_tokens * price_in + output_tokens * price_out,
                      published_rate_units=input_tokens * rate_in + output_tokens * rate_out,
                      projection_outlier=(input_tokens > row["prompt_bytes"] + INPUT_PADDING
                                          or output_tokens > MAX_OUTPUT_TOKENS))
    if has_tool_evidence(payload):
        return {**result, "outcome": "tools_used"}
    if not model_matches(model, version):
        return {**result, "outcome": "model_mismatch" if version else "model_unverified"}
    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 1:
        return {**result, "outcome": "filtered_or_missing_candidate"}
    answer = candidates[0]
    if answer.get("finishReason") != "STOP":
        return {**result, "outcome": str(answer.get("finishReason") or "finish_unverified")}
    parts = answer.get("content", {}).get("parts", [])
    if not isinstance(parts, list) or not parts or any(not isinstance(part, dict) for part in parts):
        return {**result, "outcome": "missing_answer"}
    if any(not isinstance(p.get("text"), str) for p in parts if p.get("thought") is not True):
        return {**result, "outcome": "nontext_answer"}
    reply = "".join(part["text"] for part in parts if part.get("thought") is not True)
    verdict, reason = strict_verdict(reply)
    return {**result, "outcome": "success" if verdict else reason, "verdict": verdict}


def audit_job(job, record):
    if (record.get("name") != job.operation or not operation_matches(job, record)
            or status_of(record) not in TERMINAL):
        raise BatchError("Terminal operation is out of scope or cannot be audited")
    state = status_of(record)
    if state not in ("SUCCEEDED", "PARTIALLY_SUCCEEDED"):
        return [{"key": row["key"], "verdict": None, "reported_model": None, "usage": None,
                 "budget_upper_units": None, "published_rate_units": None, "projection_outlier": False,
                 "outcome": f"batch_{state.lower()}", "retryable": False} for row in job.entries]
    entries = responses(record)
    lookup = {}
    for entry in entries:
        key = entry.get("metadata", {}).get("key", entry.get("key"))
        if not isinstance(key, str) or key in lookup:
            raise BatchError("Inline response keys are missing or duplicated")
        lookup[key] = entry
    if set(lookup) != set(job.intent["keys"]):
        raise BatchError("Inline response keys differ from frozen submitted keys")
    done_time = record["metadata"].get("updateTime", "")
    before_2027 = isinstance(done_time, str) and bool(re.match(r"^2026-[0-9]{2}-[0-9]{2}T", done_time))
    return [audit_answer(job.model, row, lookup[row["key"]], before_2027=before_2027) for row in job.entries]


def resolve_jobs(jobs, api=None):
    results = defaultdict(list)
    by_model = {model: set() for model in MODELS}
    waiting = []
    known = held = price_estimate = 0
    blocks = set()
    stopped_models = set()
    for job in jobs:
        terminal = job.directory / "terminal.raw.json"
        record = poll(api, job) if api is not None else read(terminal) if terminal.is_file() else None
        state = status_of(record) if record is not None else "ACCEPTED" if job.operation else "UNCONFIRMED"
        if state not in TERMINAL:
            waiting.append({"model": job.model, "operation": job.operation, "state": state,
                            "count": len(job.entries)})
            held += job.intent["reserved_units"]
            continue
        audited = audit_job(job, record)
        raw_hash = sha256(terminal.read_bytes())
        if api is not None:
            preserve(job.directory / "audit.json", encoded({"terminal_sha256": raw_hash, "rows": audited}))
        job_known = 0
        for row in audited:
            results[row["key"]].append(row)
            if model_matches(job.model, row["reported_model"]):
                by_model[job.model].add(row["reported_model"].removeprefix("models/"))
            if row["budget_upper_units"] is not None:
                job_known += row["budget_upper_units"]
                price_estimate += row["published_rate_units"]
            elif not (row["outcome"] == "provider_error" and row.get("provider_code") in TRANSIENT_ERROR_CODES):
                blocks.add(f"unverified spend for {job.operation}")
            if row["outcome"] in ("tools_used", "model_unverified", "model_mismatch"):
                stopped_models.add(job.model)
            if row["projection_outlier"]:
                blocks.add(f"observed token count above the planned projection for {job.operation}")
        if any(row["budget_upper_units"] is None for row in audited):
            held += max(0, job.intent["reserved_units"] - job_known)
        known += job_known
    stopped_models.update(model for model, versions in by_model.items() if len(versions) > 1)
    return results, waiting, known, held, price_estimate, blocks, stopped_models


def choose_next(manifest, plans, history, stopped_models, remaining_budget):
    work = {model: [row for key, row in plan.items() if key not in history or
                    len(history[key]) == 1 and history[key][0]["retryable"]]
            for model, plan in plans.items()}
    projected = sum(reserve(model, work[model], manifest["models"][model]) for model in MODELS)
    if projected > remaining_budget:
        raise BatchError(f"Frozen workload projection would cross $80; projected remainder ${projected / UNITS_PER_DOLLAR:.2f}")
    selected = {model: [] for model in MODELS}
    for position in range(max(map(len, work.values()))):
        added = False
        for model in MODELS:
            if model in stopped_models or position >= len(work[model]):
                continue
            row = work[model][position]
            amount = reserve(model, [row], manifest["models"][model], first=True)
            if amount <= remaining_budget:
                selected[model].append(row)
                remaining_budget -= amount
                added = True
        if not added:
            break
    return work, selected


def pulse(api, manifest, plans):
    jobs = load_jobs(manifest, plans)
    if any(not any(job.model == model and job.intent["opening"] and len(job.entries) == FIRST_BATCH
                   for job in jobs) for model in MODELS):
        raise BatchError("Both sealed opening batches must exist before continuation")
    history, waiting, known, held, estimated, blocks, stopped_models = resolve_jobs(jobs, api)
    summary = {"models_with_audit_stop": sorted(stopped_models), "pending": waiting,
               "completed_keys": len(history), "strict_valid": sum(rows[-1]["verdict"] is not None for rows in history.values()),
               "published_rate_usage_usd": estimated / UNITS_PER_DOLLAR, "reserved_usd": held / UNITS_PER_DOLLAR,
               "upper_priced_usage_usd": known / UNITS_PER_DOLLAR, "audit_or_budget_issues": sorted(blocks)}
    if api is None:
        return summary, "status"
    if waiting:
        return summary, "wait"
    if blocks:
        raise BatchError("; ".join(sorted(blocks)))
    work, selected = choose_next(manifest, plans, history, stopped_models, LIMIT - known - held)
    if not any(work.values()):
        return summary, "complete"
    if not any(selected.values()):
        raise BatchError("Remaining budget or model audit prevents new Gemini batches")
    for model, rows in selected.items():
        if not rows:
            continue
        sequence = 1 + max(job.intent["round"] for job in jobs if job.model == model)
        directory, body, intent = prepare_job(model, rows, manifest, opening=False, sequence=sequence)
        intent["reserved_units"] = reserve(model, rows, manifest["models"][model], first=True)
        submit(api, directory, body, intent)
    return summary, "submitted"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "status"))
    args = parser.parse_args()
    manifest, plans = checked_run()
    if args.mode == "status":
        print(json.dumps(pulse(None, manifest, plans)[0], ensure_ascii=False, indent=2))
        return
    with (RUNS / ".lock").open("ab") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        api = OfficialAPI()
        previous = None
        while True:
            try:
                summary, action = pulse(api, manifest, plans)
            except PollLater as error:
                summary, action = {"retrying_read_only_check": str(error)}, "wait"
            except BatchError as error:
                if not str(error).startswith("Official Gemini request transport failure"):
                    raise
                summary, action = {"retrying_read_only_check": str(error)}, "wait"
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
