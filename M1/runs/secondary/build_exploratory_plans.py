"""Create a reproducible, unrun secondary panel from frozen main conditions."""

from collections import Counter, defaultdict
from hashlib import sha256
import argparse
import json
from pathlib import Path
import re


SEED = 541882907
MODELS = ("gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol", "claude-sonnet-5-5")
NEI = "NOT_ENOUGH_INFO"
MAIN_FILE = "plans/main.jsonl"
POSITION_PREFIX = re.compile(r"^Item [0-9]{8}\n\n")
TARGET = {"OMIT-NEI": 100, "OMIT-EI": 50, "NATURAL": 150}
PAIR_CONDITIONS = {"FULL", "CLAIM-ONLY"}


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")


def seed_order(namespace, *values):
    return digest(encode([SEED, namespace, *values]))


def equivalent_cell(row):
    system, user = row["messages"]
    prefix = POSITION_PREFIX.match(user["content"])
    if system["role"] != "system" or user["role"] != "user" or prefix is None:
        raise ValueError("Unexpected frozen message structure")
    return (
        system["content"], user["content"][prefix.end():],
        row["dataset"], row["gold"], row["original_gold"], row["cluster_id"],
    )


def read_common(project):
    manifest = (project / "FREEZE_MANIFEST.json").read_bytes()
    manifest_sha = digest(manifest)
    if manifest_sha != (project / "FREEZE_MANIFEST.sha256").read_text().strip():
        raise ValueError("Freeze manifest SHA-256 does not match recorded checksum")
    frozen = json.loads(manifest)["files"]
    if digest((project / "PREREG.md").read_bytes()) != frozen["PREREG.md"]:
        raise ValueError("Frozen preregistration SHA-256 changed")
    cells, by_cell, all_models = {}, defaultdict(set), set()
    source_hash = sha256()
    with (project / MAIN_FILE).open("rb") as source:
        for line in source:
            source_hash.update(line)
            row = json.loads(line)
            key = row["item_id"], row["condition"]
            model = row["model"]
            all_models.add(model)
            if model in by_cell[key]:
                raise ValueError(f"Duplicate main-matrix cell for a model: {key}")
            by_cell[key].add(model)
            if key not in cells:
                cells[key] = row
            else:
                other = cells[key]
                if equivalent_cell(row) != equivalent_cell(other):
                    raise ValueError(f"Main models saw different text or labels: {key}")
                if row["position"] < other["position"]:
                    cells[key] = row
    if source_hash.hexdigest() != frozen[MAIN_FILE] or len(all_models) != 8:
        raise ValueError("Frozen main plan hash or model count does not match")
    common = {key: row for key, row in cells.items() if by_cell[key] == all_models}
    return common, manifest_sha, source_hash.hexdigest()


def select_stratified(rows, stratum, target, namespace, used_claims):
    strata = defaultdict(list)
    for row in rows:
        strata[stratum(row)].append(row)
    ordered_strata = sorted(strata, key=lambda key: seed_order(f"{namespace}-strata", *key))
    for key, pool in strata.items():
        pool.sort(key=lambda row: seed_order(namespace, *key, row["cluster_id"], row["item_id"]), reverse=True)
    chosen = []
    while len(chosen) < target:
        before = len(chosen)
        for key in ordered_strata:
            available = strata[key]
            while available and available[-1]["cluster_id"] in used_claims:
                available.pop()
            if available:
                row = available.pop()
                chosen.append(row)
                used_claims.add(row["cluster_id"])
                if len(chosen) == target:
                    break
        if len(chosen) == before:
            raise ValueError(f"Not enough distinct claims for {namespace}")
    return chosen


def select_cells(common):
    chosen, inputs, used_claims = {}, [], set()
    for condition, target in TARGET.items():
        available = [row for (item_id, tag), row in common.items()
                     if tag == condition and (condition == "NATURAL" or all(
                         (item_id, pair_condition) in common for pair_condition in PAIR_CONDITIONS
                     ))]
        strata = select_stratified(
            available, lambda row: (row["dataset"], row["gold"] if condition == "NATURAL" else row["original_gold"]),
            target, condition, used_claims,
        )
        chosen[condition] = strata
        for row in strata:
            inputs.append(row)
            if condition != "NATURAL":
                inputs.extend(common[(row["item_id"], tag)] for tag in sorted(PAIR_CONDITIONS))
    inputs.sort(key=lambda row: seed_order("presentation", row["item_id"], row["condition"]))
    if len(inputs) != 600 or len(used_claims) != 300:
        raise ValueError("Wrong number of unique instances or cells for exploratory design")
    return chosen, inputs


def make_plan(rows, model, model_index):
    for position, row in enumerate(rows, 1):
        system, user_body, *_ = equivalent_cell(row)
        yield {
            **{key: value for key, value in row.items() if key not in {"messages", "request_id", "model", "params"}},
            "request_id": f"secondary-{model_index * len(rows) + position:08d}",
            "position": position, "model": model, "params": {}, "block": "exploratory_secondary",
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": f"Item {position:08d}\n\n{user_body}"}],
            "source_main_request_id": row["request_id"], "source_main_position": row["position"],
        }


def write_identical_or_new(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing exploratory artifact would change: {path.name}")
        return
    with path.open("xb") as output:
        output.write(data)


def build(project, output):
    common, source_manifest_sha, source_main_sha = read_common(project)
    strata, rows = select_cells(common)
    files = {}
    for index, model in enumerate(MODELS):
        plan = b"".join(encode(row) + b"\n" for row in make_plan(rows, model, index))
        name = f"{model}.plan.jsonl"
        write_identical_or_new(output / name, plan)
        files[name] = {"sha256": digest(plan), "rows": len(rows),
                       "channel": "claude-code" if model.startswith("claude-") else "codex"}
    report = {
        "status": "planned_only_no_calls", "seed": SEED, "matrix": "exploratory_secondary",
        "source_main_plan": MAIN_FILE, "source_main_sha256": source_main_sha,
        "source_freeze_manifest_sha256": source_manifest_sha,
        "common_models": 8, "rows_per_model": len(rows), "planned_requests": len(rows) * len(MODELS),
        "unique_claim_clusters": 300, "rows_by_condition": dict(Counter(row["condition"] for row in rows)),
        "sampling_strata": {kind: dict(Counter(
            f'{row["dataset"]}/{row["gold"] if kind == "NATURAL" else row["original_gold"]}' for row in group
        )) for kind, group in strata.items()},
        "files": files,
    }
    write_identical_or_new(output / "EXPLORATORY_PLAN_MANIFEST.json",
                           json.dumps(report, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    return report


def main():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=script_dir.parents[1])
    parser.add_argument("--output", type=Path, default=script_dir)
    args = parser.parse_args()
    report = build(args.project, args.output)
    print(f'{report["rows_per_model"]} frozen common cells and {report["planned_requests"]} unrun requests')


if __name__ == "__main__":
    main()
