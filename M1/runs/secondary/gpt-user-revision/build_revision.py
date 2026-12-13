"""Derive the requested Luna/Sol plans without resampling any stimulus."""

import hashlib
import json
from pathlib import Path


MODELS = ("gpt-6-luna", "gpt-6.1-sol")
SOURCE_PLAN = "gpt-6-luna.plan.jsonl"
SOURCE_MANIFEST = "EXPLORATORY_PLAN_MANIFEST.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_rows(data):
    return [json.loads(line) for line in data.splitlines() if line.strip()]


def write(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing plan would change: {path.name}")
        return
    with path.open("xb") as output:
        output.write(data)


def build(source, output):
    raw_manifest = (source / SOURCE_MANIFEST).read_bytes()
    manifest = json.loads(raw_manifest)
    plans = {}
    old_ids = set()
    for filename, plan in manifest["files"].items():
        raw = (source / filename).read_bytes()
        rows = read_rows(raw)
        if digest(raw) != plan["sha256"] or len(rows) != plan["rows"]:
            raise ValueError(f"Prior plan verification failed: {filename}")
        unique = {row["request_id"] for row in rows}
        if old_ids & unique or len(unique) != len(rows):
            raise ValueError(f"Prior plan IDs are not unique: {filename}")
        old_ids |= unique
        plans[filename] = rows

    prior = plans[SOURCE_PLAN]
    reference = [(row["item_id"], row["condition"], row["position"], row["messages"]) for row in prior]
    if len(prior) != 600 or any(
        reference != [(row["item_id"], row["condition"], row["position"], row["messages"]) for row in rows]
        for rows in plans.values()
    ):
        raise ValueError("Old secondary plans do not share the same 600 ordered stimuli")

    results, new_ids = {}, set()
    for model_index, model in enumerate(MODELS):
        revised = []
        for position, old in enumerate(prior, 1):
            request_id = f"secondary-gpt-r2-{model_index * len(prior) + position:08d}"
            if request_id in old_ids or request_id in new_ids:
                raise ValueError("Revised request ID collides with an existing plan")
            new_ids.add(request_id)
            revised.append({**old, "model": model, "request_id": request_id})
        data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), sort_keys=True)
                       + "\n" for row in revised).encode("utf-8")
        target = f"{model}.plan.jsonl"
        write(output / target, data)
        results[target] = {"rows": len(revised), "sha256": digest(data), "channel": "codex"}

    updated_manifest = {
        "matrix": "exploratory_secondary", "status": "planned_only_no_calls",
        "planned_requests": len(new_ids), "rows_per_model": len(prior),
        "models": list(MODELS), "rows_by_condition": manifest["rows_by_condition"],
        "source_exploratory_manifest": f"../{SOURCE_MANIFEST}",
        "source_exploratory_manifest_sha256": digest(raw_manifest),
        "source_stimulus_plan": f"../{SOURCE_PLAN}",
        "source_stimulus_plan_sha256": manifest["files"][SOURCE_PLAN]["sha256"],
        "source_freeze_manifest_sha256": manifest["source_freeze_manifest_sha256"],
        "scope_change": "Use GPT-6 Luna and GPT-6.1 Sol; postpone Claude.",
        "files": results,
    }
    write(output / "PLAN_MANIFEST.json",
          json.dumps(updated_manifest, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    return len(new_ids)


if __name__ == "__main__":
    folder = Path(__file__).resolve().parent
    print(f"{build(folder.parent, folder)} unrun requests with the original stimulus order")
