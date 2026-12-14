"""Reconcile retired Gemini batches and reproduce the 06:08 format diagnosis offline."""

from collections import Counter, defaultdict
from datetime import datetime
import re

from gemini_batch import RUNS, UNITS_PER_DOLLAR, encoded, plan_source, preserve, sha256, stamp
from gemini_continue import audit_job, checked_run, load_jobs, operation_matches, read, responses, status_of
from gpt_cli import strict_verdict


ARCHIVE = RUNS.parent / "gemini_v1_retirement_20261214"
SNAPSHOT = datetime.fromisoformat("2026-12-14T06:08:04+08:00")
MARKDOWN = re.compile(r"\s*```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*\s*", re.S | re.I)


def breakdown(answers, plan):
    groups = defaultdict(Counter)
    for model, row, raw in answers:
        group = groups[model]
        group["terminal"] += 1
        group["strict_pass"] += row["verdict"] is not None
        if row["verdict"] is None:
            group[row["outcome"]] += 1
        original = plan[int(row["key"].rsplit(":", 1)[1]) - 1]
        claim_only = original["condition"] == "CLAIM-ONLY"
        if claim_only:
            group["claim_only"] += 1
            group["claim_only_nei_strict"] += row["verdict"] == "NOT_ENOUGH_INFO"
        version = row["verdict"]
        if version is None and row["outcome"] == "invalid_json_output":
            parts = raw["response"]["candidates"][0]["content"]["parts"]
            reply = "".join(part["text"] for part in parts if not part.get("thought"))
            match = MARKDOWN.fullmatch(reply)
            if match:
                version, _ = strict_verdict(match[1])
                group["single_markdown_json"] += version is not None
        if claim_only:
            group["claim_only_nei_diagnostic"] += version == "NOT_ENOUGH_INFO"
    return {model: dict(counts) for model, counts in groups.items()}


def settle():
    deployment, plans = checked_run()
    old_plan = plan_source()
    counted = read(ARCHIVE / "canceled_token_bound.json")
    held_per_job = defaultdict(int)
    for row in counted["requests"]:
        held_per_job[row["old_job"]] += row["upper_units"]
    if sum(held_per_job.values()) != counted["reserved_units"]:
        raise ValueError("cancellation reserve does not match its per-job evidence")
    jobs = []
    all_answers = []
    through_snapshot = []
    total_upper = total_estimate = 0
    for job in load_jobs(deployment, plans):
        if job.operation is None:
            raise ValueError("old batch creation outcome is unresolved")
        archived = job.directory / "terminal.raw.json"
        original_intent = job.directory.relative_to(RUNS.parent) / "intent.json"
        row = {"model": job.model, "operation": job.operation, "requests": len(job.entries),
               "intent": str(original_intent), "intent_sha256": sha256((RUNS.parent / original_intent).read_bytes())}
        if archived.is_file():
            terminal = read(archived)
            results = audit_job(job, terminal)
            lookup = {entry.get("metadata", {}).get("key", entry.get("key")): entry for entry in responses(terminal)}
            settled = [(job.model, scored, lookup[scored["key"]]) for scored in results]
            if any(scored["budget_upper_units"] is None for _, scored, _ in settled):
                raise ValueError("a completed old response has missing billable usage")
            all_answers.extend(settled)
            if datetime.fromisoformat(terminal["metadata"]["updateTime"]) <= SNAPSHOT:
                through_snapshot.extend(settled)
            known = sum(scored["budget_upper_units"] for _, scored, _ in settled)
            estimated = sum(scored["published_rate_units"] for _, scored, _ in settled)
            total_upper += known
            total_estimate += estimated
            row.update(terminal_state=status_of(terminal), observed_part_responses=len(settled),
                       known_upper_units=known, published_rate_usage_units=estimated)
        else:
            archive = ARCHIVE / job.directory.name
            archived = archive / "after-02.raw.json"
            terminal = read(archived)
            receipt = read(archive / "receipt.json")
            if (status_of(terminal) != "CANCELLED" or terminal.get("done") is not True
                    or not operation_matches(job, terminal) or terminal.get("name") != job.operation
                    or int(terminal["metadata"]["batchStats"]["failedRequestCount"]) != len(job.entries)
                    or receipt.get("cancel_http") != 200 or job.operation not in held_per_job):
                raise ValueError("old batch has not been fully reconciled as canceled")
            row.update(terminal_state="CANCELLED", observed_part_responses=0,
                       unresolved_reserved_units=held_per_job.pop(job.operation), cancel_http=200,
                       cancellation_receipt=str((archive / "receipt.json").relative_to(RUNS.parent)))
        row.update(raw_terminal=str(archived.relative_to(RUNS.parent)), raw_terminal_sha256=sha256(archived.read_bytes()))
        jobs.append(row)
    if held_per_job or len(through_snapshot) != 352 or len(all_answers) != 395:
        raise ValueError("reconciled old responses do not match the two observed cutoffs")
    return {
        "schema": 1, "v1_stopped": True, "reported_at_beijing": stamp(),
        "dispatcher_stopped_at_beijing": "2026-12-14T06:10:47+08:00",
        "classification": "development_only_excluded_from_formal_analysis",
        "known_upper_units": total_upper, "published_rate_usage_units": total_estimate,
        "unresolved_reserved_units": counted["reserved_units"], "units_per_usd": UNITS_PER_DOLLAR,
        "cancellation_cost_status": "provider_did_not_report_billed_tokens_or_posted_cost",
        "cancellation_reservation_evidence": str((ARCHIVE / "canceled_token_bound.json").relative_to(RUNS.parent)),
        "legacy_snapshot_beijing": SNAPSHOT.isoformat(), "legacy_snapshot": breakdown(through_snapshot, old_plan),
        "terminal_legacy_development": breakdown(all_answers, old_plan), "old_batches": jobs,
    }


if __name__ == "__main__":
    destination = RUNS.parent / "GEMINI_V1_SETTLEMENT.json"
    data = settle()
    if destination.is_file():
        data["reported_at_beijing"] = read(destination)["reported_at_beijing"]
    payload = encoded(data)
    preserve(destination, payload)
    preserve(destination.with_suffix(".sha256"), f"{sha256(payload)}  {destination.name}\n".encode("ascii"))
    print(data["legacy_snapshot"], data["terminal_legacy_development"])
    print("known published-rate USD", data["published_rate_usage_units"] / UNITS_PER_DOLLAR,
          "held USD", data["unresolved_reserved_units"] / UNITS_PER_DOLLAR)
