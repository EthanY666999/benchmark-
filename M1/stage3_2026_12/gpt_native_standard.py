"""Checkpoint and replay the native Codex standard-tier M1 replication."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import stat
import sys

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
sys.path.insert(0, str(ROOT))

from m1_run import json_bytes, sha256, strict_loads
from m1_score import META, output_verdict
from stage3_2026_12.gpt_cli import frozen_plan, objects


TIER = "standard"
RULES = "GPT_NATIVE_STANDARD_RULES.md"
JOURNAL = "GPT_NATIVE_STANDARD_JOURNAL.jsonl"
MODELS = {"gpt-6-luna": "medium", "gpt-6.1-sol": "low"}
TERMINAL = {
    "completed", "cancelled", "failed", "transport_failure", "process_error",
    "process_timeout", "finish_length", "finish_content_filter", "tools_used", "input_unverified",
}


def inputs(stage):
    plan, plan_sha = frozen_plan(TIER, stage)
    rules_sha = sha256((stage / RULES).read_bytes())
    if (stage / Path(RULES).with_suffix(".sha256")).read_text().split() != [rules_sha, RULES]:
        raise ValueError("Native standard rules digest does not match")
    return plan, plan_sha, rules_sha


@contextmanager
def journal_file(stage, *, writing=False):
    flags = (os.O_RDWR | os.O_CREAT if writing else os.O_RDONLY) | os.O_NOFOLLOW
    descriptor = os.open(stage / JOURNAL, flags, 0o600)
    with os.fdopen(descriptor, "r+b" if writing else "rb") as journal:
        description = os.fstat(journal.fileno())
        if not stat.S_ISREG(description.st_mode):
            raise ValueError("Native journal must be a regular file")
        fcntl.flock(journal.fileno(), fcntl.LOCK_EX if writing else fcntl.LOCK_SH)
        yield journal


def read_state(events, plan, plan_sha, rules_sha):
    records = iter(events)
    start = next(records, None)
    if start is None or any(start.get(key) != value for key, value in {
        "event": "start", "tier": TIER, "candidate_sha256": plan_sha, "rules_sha256": rules_sha,
    }.items()):
        raise ValueError("Native standard journal does not bind to the frozen plan and rules")
    dispatched, finished, agents = {}, {}, set()
    count = Counter()
    usage = []
    for row in records:
        event = row.get("event")
        if event == "usage":
            usage.append(row)
            continue
        model, index, agent = row.get("model"), row.get("index"), row.get("agent")
        if (
            not isinstance(model, str) or model not in MODELS
            or type(index) is not int or not 1 <= index <= len(plan)
            or row.get("request_id") != plan[index - 1]["request_id"]
            or not isinstance(agent, str) or not agent.strip()
        ):
            raise ValueError("Journal event has an unknown configuration, task, or agent")
        key = model, index
        if event == "dispatched":
            if (
                key in dispatched or agent in agents or index != count[model] + 1
                or row.get("effort") != MODELS[model]
                or not isinstance(row.get("transport"), str) or not row["transport"].strip()
            ):
                raise ValueError("Dispatch duplicated, out of plan order, or outside the frozen configuration")
            count[model] = index
            dispatched[key] = row
            agents.add(agent)
        elif event == "finished":
            status, reply = row.get("status"), row.get("text")
            if (
                key in finished or key not in dispatched or dispatched[key]["agent"] != agent
                or not isinstance(status, str) or status not in TERMINAL
                or "text" not in row or (reply is not None and not isinstance(reply, str))
                or (status == "completed" and not isinstance(reply, str))
            ):
                raise ValueError("Duplicate or unmatched terminal receipt, or invalid reply")
            if row.get("returned_model") is not None:
                raise ValueError("The native journal cannot assert a returned model")
            finished[key] = row
        else:
            raise ValueError("Unknown native journal event")
    return start, dispatched, finished, usage


def load(stage=STAGE):
    plan, plan_sha, rules_sha = inputs(stage)
    try:
        with journal_file(stage) as journal:
            raw = journal.read()
    except FileNotFoundError:
        raw = b""
    state = read_state(objects(raw), plan, plan_sha, rules_sha) if raw else None
    return plan, state


def append_events(events, *, stage=STAGE):
    """Validate the complete append before touching the journal payload."""
    if not isinstance(events, list) or not events or any(not isinstance(row, dict) for row in events):
        raise ValueError("Expected a nonempty list of native journal event objects")
    plan, plan_sha, rules_sha = inputs(stage)
    with journal_file(stage, writing=True) as journal:
        before = list(objects(journal.read()))
        state = read_state((*before, *events), plan, plan_sha, rules_sha)
        journal.seek(0, os.SEEK_END)
        journal.write(b"".join(json_bytes(row) + b"\n" for row in events))
        journal.flush()
        os.fsync(journal.fileno())
    return progress(plan, state)


def progress(plan, state):
    start, dispatched, finished, usage = state or (None, {}, {}, [])
    by_model = {}
    for model in MODELS:
        starts = [index for name, index in dispatched if name == model]
        pending = [
            {key: dispatched[model, index][key] for key in ("index", "request_id", "agent")}
            for index in starts if (model, index) not in finished
        ]
        by_model[model] = {
            "planned": len(plan), "dispatched": len(starts), "terminal": len(starts) - len(pending),
            "next_index": len(starts) + 1 if len(starts) < len(plan) else None, "pending": pending,
        }
    return {
        "tier": TIER, "planned": len(plan) * len(MODELS), "terminal": len(finished), "models": by_model,
        "last_usage": usage[-1] if usage else (start if start and "usage" in start else None),
    }


def next_requests(plan, state, model, count):
    if count < 1:
        raise ValueError("Requested count must be positive")
    first = progress(plan, state)["models"][model]["next_index"]
    if first is None:
        return []
    return [
        {
            "model": model, "effort": MODELS[model], "index": index, "request_id": row["request_id"],
            "message": "\n\n".join(message["content"] for message in row["messages"]),
        }
        for index, row in enumerate(plan[first - 1:first - 1 + count], first)
    ]


def score_all(plan, state):
    _, dispatched, finished, _ = state
    if len(finished) != len(plan) * len(MODELS):
        raise ValueError(f"Native standard run is incomplete: {len(finished)}/{len(plan) * len(MODELS)} terminal")
    scores = defaultdict(list)
    for (model, index), receipt in sorted(finished.items()):
        row = plan[index - 1]
        score, reason = None, receipt["status"]
        if receipt["status"] == "completed":
            reply = {"choices": [{"finish_reason": "stop", "message": {"content": receipt["text"]}}]}
            score, reason = output_verdict({"outcome": "success", "response_text": json.dumps(reply)})
        metadata = {field: model if field == "model" else row[field] for field in META}
        scores[model].append({
            **metadata, "request_id": f"{model}:{row['request_id']}",
            "candidate_request_id": row["request_id"], "agent": receipt["agent"],
            "configured_model": model, "configured_effort": dispatched[model, index]["effort"],
            "returned_model": None, "verdict": score, "failure_reason": reason,
        })
    return scores


def analyze(plan, state, scores, root=ROOT):
    from stage3_2026_12.gpt_analysis import (
        OMIT, RESAMPLES, SEED, dosage_statistics, dose_items, first_round_comparator, holm, item_key,
        panel_statistics, verify_inputs,
    )

    clusters = sorted({row["cluster_id"] for row in plan})
    keys = {item_key(row): row["cluster_id"] for row in plan if row["condition"] == OMIT and row["prompt_variant"] == "base"}
    omissions = defaultdict(dict)
    for model, rows in scores.items():
        for row in rows:
            if row["condition"] == OMIT and row["prompt_variant"] == "base":
                omissions[row["item_id"]][model] = row
    verify_inputs(root)
    data_manifest = json.loads((root / "DATA_MANIFEST.json").read_bytes())
    dosage = dose_items(root, data_manifest, set(omissions), omissions)
    model_stats = {}
    for model, rows in scores.items():
        stats = panel_statistics(rows, clusters, with_interventions=True)
        if stats["g3"]["matched_items"] != 400:
            raise ValueError("The frozen strict and loose standard panel needs 400 matched items")
        stats["g4_exploratory"] = dosage_statistics(dosage, rows, clusters)
        stats["terminal_failures"] = dict(Counter(row["failure_reason"] for row in rows if row["failure_reason"]))
        stats["valid"] = sum(row["verdict"] is not None for row in rows)
        for gate in ("g1", "g2"):
            stats[gate]["nominal_gate"] = stats[gate].pop("pass")
        model_stats[model] = stats
    adjusted = holm({model: item["g3"]["p_one_sided"] for model, item in model_stats.items()})
    for model, stats in model_stats.items():
        g3 = stats["g3"]
        p_value = g3["p_holm"] = adjusted[model]
        g3["nominal_gate"] = None if p_value is None else g3["criterion_strict_minus_loose"]["estimate"] > 0 and p_value < 0.05
    start, _, _, usage = state
    return {
        "status": "exploratory_native_desktop", "tier": TIER, "configured_models": MODELS,
        "model_return_identity": "unverified", "tool_trace": "incomplete",
        "candidate_sha256": start["candidate_sha256"], "rules_sha256": start["rules_sha256"],
        "bootstrap_seed": SEED, "bootstrap_resamples": RESAMPLES, "bootstrap_clusters": len(clusters),
        "usage_snapshots": ([start] if "usage" in start else []) + usage,
        "configured_model_results": model_stats,
        "first_round_comparator": first_round_comparator(root, keys, clusters), "first_round_channel": "智星云",
    }


def render(result):
    from stage3_2026_12.gpt_analysis import _format_estimate, _format_rate

    lines = [
        "# GPT 桌面原生标准版", "",
        "两种配置各运行 4,150 个标准版请求。当前桌面回执可记录指定模型和可见最终文本，"
        "服务端模型身份与完整工具轨迹仍待核验。以下是相同题目和统计规则下的探索性结果。", "",
        "| 指定模型 | 有效回答 | G1 锚定差百分点（95% CI） | G2 同向率（95% CI） | G3 Δc（95% CI） | Holm p | G4 余留比例每 10 个百分点 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, stats in result["configured_model_results"].items():
        g1, g2, g3 = (stats[key] for key in ("g1", "g2", "g3"))
        slope = stats["g4_exploratory"]["overall"]["joint_slopes"]["retained_fraction_per_10pp"]
        p_value = "不可估计" if g3["p_holm"] is None else f"{g3['p_holm']:.6g}"
        lines.append(
            f"| {model} | {stats['valid']}/4,150 | {_format_estimate(g1['omit_minus_claim_anchoring'], 100)}"
            f" | {_format_rate(g2['retention_given_directional'])} | {_format_estimate(g3['criterion_strict_minus_loose'])}"
            f" | {p_value} | {_format_estimate(slope, 100)} |"
        )
    lines.extend(("", "聚类自助法、条件分层、各请求状态、名义判定阈值和第一轮对照见结果 JSON。", "",
                  "[运行回执](GPT_NATIVE_STANDARD_JOURNAL.jsonl) · [逐题评分](GPT_NATIVE_STANDARD_SCORES.jsonl)"
                  " · [结果 JSON](GPT_NATIVE_STANDARD_RESULTS.json)", ""))
    return "\n".join(lines)


def report(stage=STAGE):
    plan, plan_sha, rules_sha = inputs(stage)
    with journal_file(stage) as journal:
        raw = journal.read()
    state = read_state(objects(raw), plan, plan_sha, rules_sha)
    scores = score_all(plan, state)
    result = analyze(plan, state, scores, root=stage.parent)
    result["raw_journal_sha256"] = sha256(raw)
    (stage / "GPT_NATIVE_STANDARD_SCORES.jsonl").write_bytes(
        b"".join(json_bytes(row) + b"\n" for rows in scores.values() for row in rows)
    )
    (stage / "GPT_NATIVE_STANDARD_RESULTS.json").write_bytes(json_bytes(result) + b"\n")
    (stage / "GPT_NATIVE_STANDARD_REPORT.md").write_text(render(result), encoding="utf-8")
    return progress(plan, state)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("progress")
    commands.add_parser("append")
    commands.add_parser("report")
    batch = commands.add_parser("next")
    batch.add_argument("--model", choices=MODELS, required=True)
    batch.add_argument("--count", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        if args.command == "append":
            payload = strict_loads(sys.stdin.buffer.read())
            result = append_events([payload] if isinstance(payload, dict) else payload)
        elif args.command == "report":
            result = report()
        else:
            plan, state = load()
            result = progress(plan, state) if args.command == "progress" else next_requests(plan, state, args.model, args.count)
        print(json.dumps(result, ensure_ascii=False))
    except (ValueError, OSError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
