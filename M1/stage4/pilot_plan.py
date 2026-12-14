"""Build audited development-only request shards using the frozen M1 templates."""

from collections import Counter
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
import json

from select_items import NEI, ROOT, STAGE, claim_key, digest, jsonl, rank, write_once, write_rows
from m1_design import OUTPUT, PREFIX, PRIMARY
from m1_run import json_bytes


PILOT_MODELS = ("deepseek-v4.1-flash", "glm-5.3-flash", "qwen3.8-flash")
PLAN_DIR = STAGE / "pilot_plans"
CAP = Decimal(30)


def development_items():
    paths = ROOT / "data/materials"
    blocked = {claim_key(row["claim"]) for filename in ("ablation_confirm.jsonl", "natural_confirm.jsonl")
               for row in jsonl(paths / filename)}
    extra = list(jsonl(STAGE / "D2_NEW_DEVELOPMENT.jsonl"))
    blocked.update(claim_key(row["claim"]) for row in jsonl(STAGE / "D2_NEW_ITEMS.jsonl"))
    counts = Counter(row["dataset"] for row in extra)
    if set(counts.values()) != {20} or len(counts) != 3 or any(claim_key(row["claim"]) in blocked for row in extra):
        raise ValueError("D2 pilot must have three disjoint 20-claim development sources")
    dev = sorted((row for row in jsonl(paths / "ablation_dev.jsonl") if row["omit_gold"] == NEI),
                 key=lambda row: rank("pilot-E:" + row["item_id"]))
    seen = blocked | {claim_key(row["claim"]) for row in extra}
    chosen = []
    for row in dev:
        key = claim_key(row["claim"])
        if key not in seen:
            seen.add(key)
            chosen.append(row)
        if len(chosen) == 20:
            return extra, chosen
    raise ValueError("E pilot lacks 20 distinct human-insufficient development claims")


def messages(row, position, definition, evidence):
    user = f"Item {position:08d}\n\nClaim:\n{row['claim']}"
    if evidence is not None:
        user += f"\n\nEvidence:\n{evidence}"
    return [{"role": "system", "content": "\n".join((PREFIX, definition, OUTPUT))}, {"role": "user", "content": user}]


def request_rows(model, params, definitions, d2, e):
    planned = []
    for position, row in enumerate([*d2, *e], 1):
        natural = position <= len(d2)
        if natural:
            task = "D2-PILOT"
            variants = [("NATURAL", v, PRIMARY[v], row["evidence"], row["gold"]) for v in ("base", "strict", "loose")]
            variants.append(("CLAIM-ONLY", "base", PRIMARY["base"], None, row["gold"]))
        else:
            task = "E-PILOT"
            variants = [(condition, v, definition["text"], row[evidence], NEI if condition == "OMIT-NEI" else row["original_gold"])
                        for v, definition in definitions["new"].items()
                        for condition, evidence in (("FULL", "full"), ("OMIT-NEI", "omit"))]
        for condition, variant, definition, evidence, gold in variants:
            key = f"s4pilot:{model}:{position:04d}:{condition}:{variant}"
            planned.append({**{k: row[k] for k in ("item_id", "cluster_id", "source_page", "source_record", "dataset")},
                            "request_id": key, "model": model, "position": position, "params": params, "block": task,
                            "repeat": 0, "condition": condition, "prompt_variant": variant, "gold": gold,
                            "original_gold": row.get("original_gold"), "messages": messages(row, position, definition, evidence)})
    return sorted(planned, key=lambda row: rank(row["request_id"]))


def reserved(rows, catalog):
    total = Decimal(0)
    for row in rows:
        rates = [tier["rates_cny_per_million"] for tier in catalog["models"][row["model"]]["tiers"]]
        input_rate = max(Decimal(tier["input"]) for tier in rates)
        output_rate = max(Decimal(tier["output"]) for tier in rates)
        tokens = len(json_bytes(row["messages"])) + 512
        total += (tokens * input_rate + row["params"]["max_tokens"] * output_rate) / 1_000_000
    return total


def main():
    definitions = json.loads((STAGE / "DEFINITIONS.json").read_bytes())
    frozen = (STAGE / "DEFINITIONS.sha256").read_text().split()
    if frozen != [digest((STAGE / "DEFINITIONS.json").read_bytes()), "DEFINITIONS.json"]:
        raise ValueError("Frozen definitions changed")
    d2, e = development_items()
    params = json.loads((ROOT / "plans/models.json").read_bytes())
    prices = json.loads((ROOT / "MODEL_PRICES.json").read_bytes())
    PLAN_DIR.mkdir(exist_ok=True)
    batches = []
    for model in PILOT_MODELS:
        requests = request_rows(model, params[model], definitions, d2, e)
        if len(requests) != 400 or len({row["request_id"] for row in requests}) != len(requests):
            raise ValueError(f"Incorrect development workload for {model}")
        for start in range(0, len(requests), 50):
            path = PLAN_DIR / f"{model}-{start//50+1:02d}.jsonl"
            rows = requests[start:start+50]
            write_rows(path, rows)
            batches.append({"model": model, "path": str(path.relative_to(STAGE)), "rows": len(rows),
                            "sha256": digest(path.read_bytes()), "reserved_cny": str(reserved(rows, prices))})
    ceiling = sum(Decimal(batch["reserved_cny"]) for batch in batches)
    if ceiling > CAP:
        raise ValueError("The entire development pilot could exceed its 30 yuan limit")
    dependencies = ("plans/models.json", "MODEL_PRICES.json", "data/raw/zhixingyun/public_market_models.json", "m1_run.py", "m1_score.py", "stage4/pilot_plan.py", "stage4/pilot_dispatch.py", "stage4/pilot_analysis.py", "stage4/PILOT_RULES.md", "stage4/DEFINITIONS.json", "stage4/D2_NEW_DEVELOPMENT.jsonl")
    manifest = {"sealed_at_beijing": datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
                "cap_cny": str(CAP), "total_reserved_cny": str(ceiling), "planned": sum(row["rows"] for row in batches),
                "models": list(PILOT_MODELS), "files": {name: digest((ROOT / name).read_bytes()) for name in dependencies},
                "batches": batches}
    path = STAGE / "PILOT_PLAN_MANIFEST.json"
    write_once(path, (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode())
    write_once(path.with_suffix(".sha256"), f"{digest(path.read_bytes())}  {path.name}\n".encode())
    print(len(batches), manifest["planned"], ceiling)


if __name__ == "__main__":
    main()
