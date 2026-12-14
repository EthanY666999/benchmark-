"""Replay the desktop subagent pilot against the frozen development plan."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

STAGE = Path(__file__).resolve().parent
sys.path.insert(0, str(STAGE.parent))
from m1_run import sha256
from m1_score import output_verdict
from stage3_2026_12.gpt_cli import frozen_plan, objects


MODELS = {"gpt-6-luna": ("luna", "medium"), "gpt-6.1-sol": ("sol", "low")}


def replay(stage=STAGE):
    plan, digest = frozen_plan("pilot", stage)
    rules_name = "GPT_NATIVE_PILOT_RULES.md"
    rules_sha = sha256((stage / rules_name).read_bytes())
    if (stage / "GPT_NATIVE_PILOT_RULES.sha256").read_text().split() != [rules_sha, rules_name]:
        raise ValueError("Native pilot rules digest does not match")
    rows = iter(objects((stage / "GPT_NATIVE_PILOT_JOURNAL.jsonl").read_bytes()))
    header = next(rows)
    if header["event"] != "start" or header["candidate_sha256"] != digest or header["rules_sha256"] != rules_sha:
        raise ValueError("The journal does not bind to the frozen pilot")
    dispatched, finished = {}, {}
    readings = [header]
    order = defaultdict(list)
    for event in rows:
        kind = event["event"]
        if kind == "usage":
            readings.append(event)
            continue
        model, index = event["model"], event["index"]
        prefix, effort = MODELS[model]
        key = model, index
        if type(index) is not int or not 1 <= index <= len(plan) or event["agent"] != f"/root/{prefix}{index:02d}":
            raise ValueError("Unexpected attempt identifier")
        if kind == "dispatched" and key not in dispatched and event["effort"] == effort:
            dispatched[key] = event
            order[model].append(index)
        elif kind == "finished" and key in dispatched and key not in finished:
            finished[key] = event
        else:
            raise ValueError("Duplicate or unmatched attempt event")
    if any(indices != list(range(1, len(indices) + 1)) for indices in order.values()):
        raise ValueError("Dispatch order differs from the candidate")
    if set(dispatched) != set(finished) or len(finished) != 2 * len(plan):
        raise ValueError(f"Need all {2 * len(plan)} terminal pilot records, have {len(finished)}")
    scores = []
    for (model, index), event in sorted(finished.items()):
        item = plan[index - 1]
        response = {"choices": [{"finish_reason": "stop", "message": {"content": event.get("text")}}]}
        verdict, failure = output_verdict({
            "outcome": "success" if event["status"] == "completed" else event["status"],
            "response_text": json.dumps(response),
        })
        scores.append({"request_id": item["request_id"], "configured_model": model,
                       "configured_effort": dispatched[(model, index)]["effort"], "agent": event["agent"],
                       "dataset": item["dataset"], "condition": item["condition"], "gold": item["gold"],
                       "original_gold": item["original_gold"],
                       "verdict": verdict, "failure": failure})
    return scores, readings


def report(scores, readings):
    lines = [
        "# M1 · GPT 原生子代理开发试点", "",
        "以下是开发集上的探索性结果。每款模型接收相同的 15 条候选请求，每条使用全新子代理。", "",
        "| 配置 | 已完成 | 严格解析 | 给定证据时与该条件金标一致 | SUPPORTS / REFUTES / NEI |",
        "| --- | ---: | ---: | ---: | --- |",
    ]
    panels = defaultdict(list)
    for row in scores:
        panels[row["configured_model"], row["condition"]].append(row)
    for model in MODELS:
        subset = [row for row in scores if row["configured_model"] == model]
        counts = Counter(row["verdict"] for row in subset)
        evidence_rows = [row for row in subset if row["condition"] != "CLAIM-ONLY"]
        correct = sum(row["verdict"] == row["gold"] for row in evidence_rows)
        distribution = " / ".join(str(counts[v]) for v in ("SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"))
        lines.append(
            f"| {model} | {len(subset)} | {len(subset) - counts[None]} | {correct}/{len(evidence_rows)} | {distribution} |"
        )
    lines.extend(("", "## 分条件结果", "",
                  "| 配置 | 条件 | 严格解析／题数 | 与金标一致 | NEI | 回到原人审标签 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"))
    for (model, condition), rows in sorted(panels.items()):
        valid = sum(row["verdict"] is not None for row in rows)
        nei = sum(row["verdict"] == "NOT_ENOUGH_INFO" for row in rows)
        original = sum(row["original_gold"] == row["verdict"] for row in rows)
        if condition == "CLAIM-ONLY":
            agreement = "—"
        else:
            correct = sum(row["gold"] == row["verdict"] for row in rows)
            agreement = f"{correct}/{len(rows)}"
        lines.append(f"| {model} | {condition} | {valid}/{len(rows)} | {agreement} | {nei} | {original} |")
    luna = {row["request_id"]: row["verdict"] for row in scores if row["configured_model"] == "gpt-6-luna"}
    sol = {row["request_id"]: row["verdict"] for row in scores if row["configured_model"] == "gpt-6.1-sol"}
    same = sum(luna[key] is not None and luna[key] == sol[key] for key in luna)
    lines.extend(("", f"两配置对同一道题给出相同的有效答案 {same}/{len(luna)} 条。"
                  "CLAIM-ONLY 的计划金标保存原人审标签，该条件用 NEI 和回到原标签的次数描述。"))
    lines.extend(("", "## 账户额度", "",
                  "| 核对点 | Pro 周用量显示 | credits 余额 |",
                  "| --- | ---: | ---: |"))
    for row in readings:
        usage = row["usage"]
        lines.append(f"| {row.get('label', '开跑前')} | {usage['used']}% | {usage['credits']} |")
    if all(row["usage"]["credits"] == readings[0]["usage"]["credits"] for row in readings):
        lines.extend(("", "核对期间未观察到账户 credits 余额下降。"))
    if len({row["usage"]["reset"] for row in readings}) != 1 or len({row["usage"]["used"] for row in readings}) == 1:
        lines.extend(("", "现有面板读数无法估算单请求消耗或正式档的周数。"))
    else:
        lines.extend(("", "面板读数为账号合计。调度和同窗其他活动与试点用量混合，缺少逐请求归因。"))
    lines.extend(("", "## 复算范围", "",
                  "表中的模型是创建子代理时指定的配置。保存的回执是 App 可见的最终文本。"
                  "这个入口无法逐条取得服务端模型标识、完整工具轨迹和用量。"
                  "结果只用于原生子代理开发试点和讨论后续设计。", "",
                  "[试点规则](GPT_NATIVE_PILOT_RULES.md) · [原始回执与额度](GPT_NATIVE_PILOT_JOURNAL.jsonl) · [逐题评分](GPT_NATIVE_PILOT_SCORES.jsonl)", ""))
    return "\n".join(lines)


def main():
    scores, readings = replay()
    (STAGE / "GPT_NATIVE_PILOT_SCORES.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in scores), encoding="utf-8"
    )
    (STAGE / "GPT_NATIVE_PILOT_REPORT.md").write_text(report(scores, readings), encoding="utf-8")
    print(f"Scored {len(scores)} native pilot responses")


if __name__ == "__main__":
    main()
