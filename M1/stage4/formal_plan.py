"""Recreate Stage 4 formal requests offline, without dispatch or credentials."""

import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json

from select_items import LABELS, NEI, ROOT, STAGE, claim_key, digest, jsonl, old_claims, rank, write_once
from pilot_plan import messages
from m1_design import PRIMARY
from m1_run import json_bytes


GEMINI = ("gemini-3.8-flash", "gemini-4-neon")
GEMINI_SETTINGS = {"thinkingConfig": {"thinkingLevel": "LOW", "includeThoughts": False},
                   "maxOutputTokens": 1024, "responseMimeType": "application/json"}
VARIANTS = ("base", "strict", "loose")
H3_STATES = ("FULL", "OMIT-NEI")
NATURAL = "NATURAL"
CLAIM_ONLY = "CLAIM-ONLY"
META = ("item_id", "cluster_id", "source_page", "source_record", "dataset")
C_DIR = "stage3_2026_12/"
CANDIDATE = C_DIR + "GPT_PLAN_CANDIDATES/standard.jsonl"
INPUTS = (
    "plans/models.json", "plans/main.jsonl", "plans/h3.jsonl", "m1_design.py", "m1_run.py", "m1_score.py",
    "data/materials/natural_confirm.jsonl", "data/materials/ablation_confirm.jsonl",
    "stage4/DEFINITIONS.json", "stage4/D2_NEW_ITEMS.jsonl", "stage4/D2_NEW_DEVELOPMENT.jsonl",
    "stage4/D3_SCIFACT_ITEMS.jsonl", "stage4/D3_FEVER_ITEMS.jsonl", "stage4/D3_FEVER_SOURCE.json",
    "stage4/formal_plan.py", "stage4/pilot_plan.py", "stage4/select_items.py", "stage4/fever_ablation.py",
    CANDIDATE, C_DIR + "GEMINI_V2_PLAN_FREEZE.json", C_DIR + "GEMINI_V2_DEPLOYMENT.json",
)


def index(rows, key):
    output = {}
    for row in rows:
        value = key(row)
        if value in output:
            raise ValueError(f"Duplicate frozen plan key {value}")
        output[value] = row
    return output


def position_in(row):
    header = row["messages"][1]["content"].split("\n", 1)[0]
    marker, number = header.split()
    if marker != "Item" or len(number) != 8 or not number.isdigit():
        raise ValueError("Old request no longer matches the frozen template")
    return int(number)


def materials():
    inputs = [list(jsonl(ROOT / p)) for p in (
        "data/materials/natural_confirm.jsonl", "stage4/D2_NEW_ITEMS.jsonl",
        "stage4/D3_SCIFACT_ITEMS.jsonl", "stage4/D3_FEVER_ITEMS.jsonl",
    )]
    old_natural, extra, scifact, fever = inputs
    natural = old_natural + extra
    for rows, size, sources, labels in ((natural, 1800, 6, LABELS), (scifact + fever, 600, 2, LABELS[:2])):
        groups = Counter((row["dataset"], row["gold"]) for row in rows)
        totals = Counter(row["dataset"] for row in rows)
        if (len(rows) != size or len(totals) != sources or set(totals.values()) != {size // sources}
                or set(groups) != {(dataset, label) for dataset in totals for label in labels}
                or len({row["cluster_id"] for row in rows}) != size):
            raise ValueError("Unbalanced or duplicate Stage 4 source material")
        if rows is natural and set(groups.values()) != {100}:
            raise ValueError("Natural cohorts must retain 100 items of each native label")
    new = extra + scifact + fever
    claim_keys = {claim_key(row["claim"]) for row in new}
    pilot = {claim_key(row["claim"]) for row in jsonl(STAGE / "D2_NEW_DEVELOPMENT.jsonl")}
    if len(claim_keys) != len(new) or claim_keys & (old_claims() | pilot):
        raise ValueError("A new formal item repeats a development or existing M1 claim")
    for row in scifact + fever:
        removed = set(row["removed_sentence_indices"])
        if (row["omit_gold_origin"] != "constructed" or row["omit_gold"] != NEI or not row["omit"].strip()
                or not row["rationale_groups"] or any(not removed.intersection(g) for g in row["rationale_groups"])):
            raise ValueError(f"Invalid constructed ablation {row['item_id']}")
    return old_natural, natural, scifact + fever


def old_schedule(domestic):
    nat, h3 = {}, defaultdict(dict)
    for row in jsonl(ROOT / "plans/main.jsonl"):
        if row["condition"] == NATURAL and row["prompt_variant"] == "base":
            key = row["model"], row["item_id"]
            if key in nat:
                raise ValueError(f"Duplicated original natural data {key}")
            nat[key] = row
    old_h3 = {row["item_id"] for row in jsonl(ROOT / "plans/h3.jsonl")}
    for row in jsonl(ROOT / "plans/main.jsonl"):
        if row["item_id"] in old_h3 and row["condition"] in H3_STATES and row["prompt_variant"] == "base":
            pair = row["item_id"], row["condition"]
            if pair in h3[row["model"]]:
                raise ValueError(f"Duplicated original H3 base {pair}")
            h3[row["model"]][pair] = row
    common_base = index((row for row in jsonl(ROOT / CANDIDATE) if row["item_id"] in old_h3
                         and row["condition"] in H3_STATES and row["prompt_variant"] == "base"),
                        lambda row: (row["item_id"], row["condition"]))
    h3.update({model: common_base for model in GEMINI})
    h3_state_pairs = {(identifier, state) for identifier in old_h3 for state in H3_STATES}
    if len(old_h3) != 400 or len(nat) != len(domestic) * 900 or any(set(h3[model]) != h3_state_pairs for model in (*domestic, *GEMINI)):
        raise ValueError("The frozen reused cohorts are incomplete")
    source = index((row for row in jsonl(ROOT / "data/materials/ablation_confirm.jsonl") if row["item_id"] in old_h3),
                   lambda row: row["item_id"])
    if set(source) != old_h3 or any(row["omit_gold"] != NEI for row in source.values()):
        raise ValueError("E relies on the original human-insufficient H3 cohort")
    return nat, h3, source


def request(model, settings, row, block, condition, variant, definition, evidence, gold, position):
    return {**{k: row[k] for k in META}, "request_id": f"s4:{model}:{block}:{row['item_id']}:{condition}:{variant}",
            "model": model, "position": position, "params": settings, "block": block, "repeat": 0,
            "condition": condition, "prompt_variant": variant, "gold": gold,
            "original_gold": row.get("original_gold"), "messages": messages(row, position, definition, evidence)}


def model_rows(model, settings, old_ids, natural, D3, nat, h3, E, new_defs):
    rows = []
    for i, row in enumerate(natural, 50_000_001):
        if model not in GEMINI and row["item_id"] in old_ids:
            old = nat[model, row["item_id"]]
            i = position_in(old)
            if old["messages"] != messages(row, i, PRIMARY["base"], row["evidence"]):
                raise ValueError("Existing domestic D2 natural body differs from frozen evidence")
            variants = ("strict", "loose")
        else:
            variants = VARIANTS
        rows.extend(request(model, settings, row, "D2", NATURAL, v, PRIMARY[v], row["evidence"], row["gold"], i) for v in variants)
        rows.append(request(model, settings, row, "D2", CLAIM_ONLY, "base", PRIMARY["base"], None, row["gold"], i))
    for i, row in enumerate(D3, 53_000_001):
        for condition, evidence, gold in (("FULL", row["full"], row["original_gold"]),
                                          ("OMIT-NEI", row["omit"], NEI), (CLAIM_ONLY, None, row["original_gold"])):
            rows.append(request(model, settings, row, "D3", condition, "base", PRIMARY["base"], evidence, gold, i))
    for item_id, row in E.items():
        for condition, evidence, gold in (("FULL", row["full"], row["original_gold"]), ("OMIT-NEI", row["omit"], NEI)):
            old = h3[model][item_id, condition]
            i = position_in(old)
            if old["messages"] != messages(row, i, PRIMARY["base"], evidence):
                raise ValueError("An E request does not match the frozen H3 base text")
            rows.extend(request(model, settings, row, "E", condition, v, d["text"], evidence, gold, i) for v, d in new_defs.items())
    ordered = sorted(index(rows, lambda row: row["request_id"]).values(), key=lambda row: rank(row["request_id"]))
    for i, row in enumerate(ordered, 1):
        row["dispatch_index"] = i
    return ordered


def build():
    domestic = json.loads((ROOT / "plans/models.json").read_bytes())
    old_natural, natural, D3 = materials()
    nat, h3, E = old_schedule(domestic)
    old_ids = {row["item_id"] for row in old_natural}
    definitions = json.loads((STAGE / "DEFINITIONS.json").read_bytes())["new"]
    for model, settings in (*domestic.items(), *((m, GEMINI_SETTINGS) for m in GEMINI)):
        rows = model_rows(model, settings, old_ids, natural, D3, nat, h3, E, definitions)
        expected = {"D2": 7200 if model in GEMINI else 6300, "D3": 1800, "E": 3200}
        if Counter(row["block"] for row in rows) != expected:
            raise ValueError(f"Unexpected formal call counts for {model}")
        yield model, rows


def summarize(rows):
    size_by_task = defaultdict(int)
    length_by_task = defaultdict(int)
    encoder = sha256()
    for row in rows:
        encoder.update(json_bytes(row) + b"\n")
        size_by_task[row["block"]] += 1
        length_by_task[row["block"]] += sum(len(msg["content"].encode()) for msg in row["messages"])
    return {"new_calls": len(rows), "plan_sha256": encoder.hexdigest(), "calls_by_task": dict(sorted(size_by_task.items())),
            "message_bytes_by_task": dict(sorted(length_by_task.items()))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--materialize", action="store_true", help="write locally reconstructable plans from the validated manifest")
    args = parser.parse_args()
    plan_path = STAGE / "FORMAL_PLAN.json"
    manifest = {"inputs": {name: digest((ROOT / name).read_bytes()) for name in INPUTS}, "models": {}}
    prior = json.loads(plan_path.read_bytes()) if args.materialize else None
    if prior is not None and prior["inputs"] != manifest["inputs"]:
        raise ValueError("Formal plan source changed before materialization")
    for model, rows in build():
        summary = summarize(rows)
        manifest["models"][model] = summary
        if prior is not None:
            if prior["models"][model] != summary:
                raise ValueError(f"Frozen formal request bytes differ for {model}")
            target = STAGE / "formal_plans"
            target.mkdir(exist_ok=True, mode=0o700)
            write_once(target / f"{model}.jsonl", b"".join(json_bytes(row) + b"\n" for row in rows))
    manifest["total_new_calls"] = sum(v["new_calls"] for v in manifest["models"].values())
    write_once(plan_path, (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    print("Formal plan requests", manifest["total_new_calls"])


if __name__ == "__main__":
    main()
