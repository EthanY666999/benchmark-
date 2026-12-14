"""Summarize the independent Stage 4 development diagnostics offline."""

from collections import Counter, defaultdict
from decimal import Decimal
import json

import numpy as np

from pilot_dispatch import OUT, verify_plan
from select_items import STAGE, write_once
from m1_score import replay
from m1_stats import DIRECTIONS, NEI, _bootstrap, _divide, _summary


def summary(rows):
    clusters = {row["cluster_id"]: np.zeros(4, dtype=np.int64) for row in rows}
    for row in rows:
        directional_gold = row["gold"] in DIRECTIONS
        clusters[row["cluster_id"]] += (1, row["verdict"] is not None, directional_gold,
                                        directional_gold and row["verdict"] == NEI)
    draws = _bootstrap(clusters, 5000, 541882915)
    formats = _summary(_divide(draws[:, 1], draws[:, 0]))
    false_alarms = _summary(_divide(draws[:, 3], draws[:, 2]))
    return {"count": int(draws[0,0]), "strict": int(draws[0,1]), "directional_gold": int(draws[0,2]),
            "false_alarms": int(draws[0,3]), "strict_rate": formats, "false_alarm_rate": false_alarms,
            "failures": dict(Counter(row["failure_reason"] for row in rows if row["failure_reason"]))}


def main():
    manifest = verify_plan()
    groups = defaultdict(list)
    events = [json.loads(line) for line in (OUT / "billing.jsonl").read_text().splitlines()]
    start = next(row["ledger"] for row in events if row["event"] == "pilot_start")
    terminal = {row["plan"]: row for row in events if row["event"] == "batch_terminal"}
    for batch in manifest["batches"]:
        plan = STAGE / batch["path"]
        raw = OUT / (plan.stem + ".journal.jsonl")
        if batch["path"] not in terminal:
            raise ValueError("The stage 4 development pilot has not reached all terminal batches")
        from select_items import digest
        if digest(raw.read_bytes()) != terminal[batch["path"]]["journal_sha256"]:
            raise ValueError(f"Pilot journal differs from its terminal hash: {raw.name}")
        for row in replay(plan, raw):
            source = row["dataset"] if row["block"] == "D2-PILOT" else "human_omission_development"
            groups[row["model"], row["block"], source, row["condition"], row["prompt_variant"]].append(row)
    if sum(map(len, groups.values())) != manifest["planned"]:
        raise ValueError("Incomplete development panel")
    end = events[-1]["ledger"]
    spent = Decimal(end["used_quota"] - start["used_quota"]) / start["quota_per_cny"]
    names = ("model", "task", "source", "condition", "definition")
    rows = [{**dict(zip(names, key)), **summary(values)} for key, values in sorted(groups.items())]
    result = {"key_scoped_delta_cny": str(spent), "start_ledger": start, "end_ledger": end, "groups": rows}
    write_once(STAGE / "PILOT_RESULTS.json", (json.dumps(result, ensure_ascii=False, indent=2) + "\n").encode())
    lines = ["# 第四阶段开发试跑", "",
             f"共 {manifest['planned']} 条。智星云 key 账面差额为 {spent:.6f} 元。每个开发组 20 题，使用主张聚类重抽 5,000 次。", "",
             "| 模型 | 子任务及来源 | 条件 | 定义 | 严格通过／全部 | 虚报／方向金标 |", "| --- | --- | --- | --- | ---: | ---: |"]
    for row in rows:
        sparse = "（稀疏）" if row["directional_gold"] and row["false_alarms"] < 10 else ""
        lines.append(f"| {row['model']} | {row['task']} · {row['source']} | {row['condition']} | {row['definition']} | "
                     f"{row['strict']}/{row['count']} | {row['false_alarms']}/{row['directional_gold']}{sparse} |")
    lines.extend(("", "[试跑规则](PILOT_RULES.md) · [逐条件区间与失败](PILOT_RESULTS.json)", ""))
    write_once(STAGE / "PILOT_RESULTS.md", "\n".join(lines).encode())


if __name__ == "__main__":
    main()
