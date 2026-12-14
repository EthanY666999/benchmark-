"""Freeze the excluded native subagent records and their tier replay mapping."""

import json
from pathlib import Path

from gpt_cli import frozen_plan, objects, sha256, strict_loads
import gpt_native_standard


STAGE = Path(__file__).resolve().parent
LOGS = STAGE / "native_standard_batches"
PILOT = "GPT_NATIVE_PILOT_JOURNAL.jsonl"
OUTPUT = "GPT_CODEX_SESSION_LEGACY_EXCLUSIONS.json"
TIERS = ("minimum", "standard", "full")


def raw_activity(path):
    for line, row in enumerate(objects(path.read_bytes()), 1):
        item = row.get("params", {}).get("item", {})
        if row.get("method") == "item/completed" and item.get("type") == "subAgentActivity":
            yield line, item


def prompt_identity(row):
    return {
        "index": row["dispatch_index"], "request_id": row["request_id"],
        "system_sha256": sha256(row["messages"][0]["content"].encode("utf-8")),
        "user_sha256": sha256(row["messages"][1]["content"].encode("utf-8")),
    }


def manifest():
    standard, (_, dispatched, finished, _) = gpt_native_standard.load(STAGE)
    plans = {tier: frozen_plan(tier, STAGE) for tier in TIERS}
    by_source = {tier: {row["source_request_id"]: row for row in plan}
                 for tier, (plan, _) in plans.items()}
    if any(len(by_source[tier]) != len(plans[tier][0]) for tier in TIERS):
        raise ValueError("candidate source request IDs must be unique in each tier")
    if dispatched.keys() != finished.keys():
        raise ValueError("journal changed after the pause")

    logs = sorted(LOGS.glob("*.app-events.jsonl"))
    starts = {item["agentThreadId"]: {"path": str(path.relative_to(STAGE)), "line": line}
              for path in logs for line, item in raw_activity(path) if item["kind"] == "started"}
    pending_file = LOGS / "0007.pending.json"
    pending = strict_loads(pending_file.read_bytes())["requests"]
    pending_trace = LOGS / "0007.app-events.jsonl"
    pending_starts = sum(item["kind"] == "started" for _, item in raw_activity(pending_trace))
    if pending_starts:
        raise ValueError("pending batch has new child-start evidence; review before freezing")

    def replay(row):
        config, index = row["model"], row["index"]
        old = standard[index - 1]
        if row["request_id"] != old["request_id"]:
            raise ValueError("legacy request does not match its frozen standard row")
        source = old["source_request_id"]
        alternatives = {tier: matching[source] for tier, matching in by_source.items() if source in matching}
        if any(any(other[k] != old[k] for k in ("dataset", "item_id", "condition", "prompt_variant"))
               for other in alternatives.values()):
            raise ValueError("tier replay would change frozen question provenance")
        return {
            "requested_model": config, "requested_effort": gpt_native_standard.MODELS[config],
            "source_request_id": source, "standard_request": prompt_identity(old),
            "replay_if_tier_selected": {tier: prompt_identity(other) for tier, other in alternatives.items()},
        }

    historical = []
    for key, row in sorted(finished.items()):
        event = starts.get(row["agent"])
        if row["status"] == "input_unverified" and event is None:
            raise ValueError("missing original child start for an input-unverified receipt")
        historical.append({**replay(row), "old_status": row["status"], "agent": row["agent"],
                           "finished_utc": row["captured_utc"], "original_child_event": event})

    paths = {STAGE / name for name in (PILOT, gpt_native_standard.JOURNAL)}
    paths.update(path for path in LOGS.iterdir() if path.suffix in {".jsonl", ".json", ".stderr"})
    return {
        "schema_version": 1, "evidence_use": "old_route_pilot_only_exclude_all_from_confirmatory_analysis",
        "legacy_pilot_terminal_count": sum(row["event"] == "finished" for row in objects((STAGE / PILOT).read_bytes())),
        "old_standard_terminal": historical, "pending_reservations": [replay(row) for row in pending],
        "pending_child_starts_observed": pending_starts, "pending_trace": str(pending_trace.relative_to(STAGE)),
        "input_unverified_count": sum(row["old_status"] == "input_unverified" for row in historical),
        "frozen_tier_sha256": {tier: digest for tier, (_, digest) in plans.items()},
        "legacy_files_sha256": {str(path.relative_to(STAGE)): sha256(path.read_bytes()) for path in sorted(paths)},
    }


def write_once(path, data):
    try:
        with path.open("xb") as stream:
            stream.write(data)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f"existing frozen output differs from recomputation: {path.name}")


if __name__ == "__main__":
    payload = (json.dumps(manifest(), indent=2, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")
    write_once(STAGE / OUTPUT, payload)
    write_once(STAGE / Path(OUTPUT).with_suffix(".sha256"), f"{sha256(payload)}  {OUTPUT}\n".encode("ascii"))
