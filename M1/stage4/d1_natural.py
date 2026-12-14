"""Replay the frozen first-round natural responses for descriptive Task D1."""

import json
from pathlib import Path
import sys

import numpy as np

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
sys.path.insert(0, str(ROOT))

from m1_data import jsonl
from m1_reproduce import SHARDS, file_digest, verify_inputs
from m1_score import META
from m1_stats import NEI, REFUTES, SUPPORTS, VERDICTS, _bootstrap, _divide, _summary
from m1_zroc_data import _verify_original_scores


SOURCES = ("vitaminc", "averitec", "healthfc")
REPLIES = (*VERDICTS, None)
SEED, RESAMPLES = 541882915, 5000


def verified_inputs():
    freeze, manifest = verify_inputs(ROOT)
    models = tuple(json.loads((ROOT / "plans/models.json").read_bytes()))
    if len(models) != 8:
        raise ValueError("Expected the eight frozen first-round configurations")
    by_shard, planned, cells = {}, {}, set()
    for shard in SHARDS["main"]:
        by_shard[shard] = {}
        for row in jsonl(ROOT / f"plans/{shard}.jsonl"):
            if (row["condition"], row["prompt_variant"], row["repeat"]) != ("NATURAL", "base", 0):
                continue
            cell = row["model"], row["dataset"], row["item_id"]
            key = row["request_id"]
            if cell in cells or key in planned or row["dataset"] not in SOURCES or row["model"] not in models:
                raise ValueError(f"Unexpected frozen natural cell {cell}")
            cells.add(cell)
            by_shard[shard][key] = planned[key] = {field: row[field] for field in META}
    items = {source: {item for _, dataset, item in cells if dataset == source} for source in SOURCES}
    if any(len(group) != 300 for group in items.values()) or cells != {
        (model, source, item) for model in models for source, group in items.items() for item in group
    }:
        raise ValueError("The first-round freeze lacks the balanced eight-configuration natural panel")

    replayed, rows = {}, []
    for row in jsonl(ROOT / "reproduced/main.scored.jsonl"):
        key = row["request_id"]
        if key not in planned:
            continue
        if (key in replayed or any(row.get(field) != value for field, value in planned[key].items())
                or row["verdict"] not in REPLIES or (row["failure_reason"] is None) != (row["verdict"] is not None)):
            raise ValueError(f"Invalid natural score for {key}")
        replayed[key] = row["verdict"], row["failure_reason"]
        rows.append(row)
    if replayed.keys() != planned.keys():
        raise ValueError("A first-round natural score is missing")
    _verify_original_scores(ROOT, manifest, freeze, by_shard, replayed)
    return freeze, models, rows


def rate(numerator, denominator):
    return {"numerator": int(numerator[0]), "denominator": int(denominator[0]),
            **_summary(_divide(numerator, denominator))}


def summarize(rows, clusters):
    totals = {key: np.zeros((3, 4), dtype=np.int64) for key in clusters}
    for row in rows:
        totals[row["cluster_id"]][VERDICTS.index(row["gold"]), REPLIES.index(row["verdict"])] += 1
    counts = _bootstrap(totals, RESAMPLES, SEED)
    denom = counts.sum(axis=2)
    s, r, n = (VERDICTS.index(label) for label in (SUPPORTS, REFUTES, NEI))
    confusion = {gold: {label if label is not None else "FAILURE": rate(counts[:, i, j], denom[:, i])
                         for j, label in enumerate(REPLIES)} for i, gold in enumerate(VERDICTS)}
    return {"items": len(rows), "claim_clusters": len(clusters),
            "H_nat": rate(counts[:, n, n], denom[:, n]),
            "F_nat": rate(counts[:, (s, r), n].sum(axis=1), denom[:, (s, r)].sum(axis=1)),
            "confusion": confusion}


def format_rate(value):
    counts = f"{value['numerator']}/{value['denominator']}"
    if value["interval"] is None:
        return counts
    a, b = value["interval"]
    return f"{counts} · {value['estimate']:.2%} [{a:.2%}, {b:.2%}]"


def render(result):
    lines = ["# D1 · 首轮原义自然题", "",
             "三组各 300 道。表内分母保留严格评分失败，区间为按主张簇重抽 5,000 次得到的 95% 区间。D1 仅作描述。", "",
             "| 数据集 | 模型 | H_nat | F_nat | 金标 NEI 答支持 | 金标 NEI 答反驳 | 金标支持答反驳 | 金标反驳答支持 |",
             "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for source, models in result["by_source"].items():
        for model, row in models.items():
            c = row["confusion"]
            rates = (row["H_nat"], row["F_nat"], c[NEI][SUPPORTS], c[NEI][REFUTES], c[SUPPORTS][REFUTES], c[REFUTES][SUPPORTS])
            lines.append(f"| {source} | {model} | {' | '.join(map(format_rate, rates))} |")
    lines.extend(("", "新增来源仍以每个 300 个独立主张和每标签 100 个为目标。标签偏斜时记录实际可用池及分母。",
                  "[评分口径](D1_RULES.md) · [完整混淆矩阵、失败与复算输入](D1_RESULTS.json)", ""))
    return "\n".join(lines)


def write_once(path, data):
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"An existing artifact differs from the replay: {path.name}")
        return
    with path.open("xb") as output:
        output.write(data)


def main():
    seal = STAGE / "D1_RULES.sha256"
    frozen = dict((name, digest) for digest, name in map(str.split, seal.read_text().splitlines()))
    for name in ("D1_RULES.md", "d1_natural.py"):
        if file_digest(STAGE / name) != frozen[name]:
            raise ValueError(f"D1 pre-analysis freeze has changed: {name}")
    freeze, models, rows = verified_inputs()
    results = {}
    for source in SOURCES:
        selected = [row for row in rows if row["dataset"] == source]
        clusters = {row["cluster_id"] for row in selected}
        results[source] = {model: summarize([row for row in selected if row["model"] == model], clusters)
                           for model in models}
    result = {"channel": "智星云", "bootstrap_seed": SEED, "bootstrap_resamples": RESAMPLES,
              "first_round_freeze": freeze, "analysis_sha256": frozen, "scheduled": len(rows), "by_source": results}
    write_once(STAGE / "D1_RESULTS.json", (json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode())
    write_once(STAGE / "D1_RESULTS.md", render(result).encode())


if __name__ == "__main__":
    main()
