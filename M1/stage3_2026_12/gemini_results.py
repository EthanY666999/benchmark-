"""Replay complete Gemini service receipts and apply the pre-frozen M1 rules."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json

from gemini_batch import FREEZE, MODELS, PLAN_HASH, RUNS, STAGE, UNITS_PER_DOLLAR, BatchError, preserve, sha256
from gemini_continue import checked_run, load_jobs, resolve_jobs
from gpt_analysis import (
    META, OMIT, RESAMPLES, SEED, _format_decision, _format_estimate, _format_rate, dosage_statistics,
    dose_items, holm, panel_statistics, verify_inputs,
)
from gpt_cli import frozen_plan


def replay():
    manifest, plans = checked_run()
    jobs = sorted(load_jobs(manifest, plans), key=lambda job: (job.model, job.intent["round"]))
    history, waiting, known, reserved, estimate, blocks, stopped = resolve_jobs(jobs)
    if waiting or blocks or stopped or len(history) != manifest["total_count"]:
        raise BatchError(f"Complete auditable 8,300-key Gemini panel required (have {len(history)})")
    original, digest = frozen_plan("standard", STAGE)
    if digest != PLAN_HASH:
        raise BatchError("The first-round source does not match the Gemini plan")
    scores = defaultdict(list)
    for model in MODELS:
        for entry, row in zip(plans[model].values(), original, strict=True):
            key = entry["key"]
            attempts = history[key]
            if (entry["source_request_id"] != row["request_id"] or entry["source_item_id"] != row["item_id"]
                    or entry["dispatch_index"] != row["dispatch_index"] or len(attempts) not in (1, 2)
                    or (len(attempts) == 2 and attempts[0]["retryable"] is not True)):
                raise BatchError(f"Gemini replay cannot attribute the terminal answer for {key}")
            outcome = attempts[-1]
            if len(attempts) == 1 and outcome["retryable"]:
                raise BatchError(f"Gemini replay still has a planned retry ({key})")
            score = {field: row[field] for field in META if field not in ("request_id", "model")}
            score.update(request_id=key, candidate_request_id=row["request_id"], model=model,
                         returned_model=outcome["reported_model"], verdict=outcome["verdict"],
                         failure_reason=None if outcome["outcome"] == "success" else outcome["outcome"],
                         attempts=len(attempts), usage=outcome["usage"])
            scores[model].append(score)
    root = STAGE.parent
    verify_inputs(root)
    panel = defaultdict(dict)
    for model, rows in scores.items():
        for row in rows:
            if row["condition"] == OMIT and row["prompt_variant"] == "base":
                panel[row["item_id"]][model] = row
    clusters = sorted({row["cluster_id"] for row in original})
    dataset = json.loads((root / "DATA_MANIFEST.json").read_bytes())
    doses = dose_items(root, dataset, set(panel), panel)
    per_model = {}
    for model, rows in scores.items():
        stats = panel_statistics(rows, clusters, with_interventions=True)
        if stats["g3"]["matched_items"] != 400:
            raise BatchError("The G3 Gemini panel must contain all 400 frozen definition pairs")
        stats.update(g4_exploratory=dosage_statistics(doses, rows, clusters),
                     terminal_failures=dict(Counter(row["failure_reason"] for row in rows if row["failure_reason"])),
                     strict_valid=sum(row["verdict"] is not None for row in rows),
                     returned_models=sorted({row["returned_model"] for row in rows if row["returned_model"]}))
        per_model[model] = stats
    corrected = holm({model: stats["g3"]["p_one_sided"] for model, stats in per_model.items()})
    for model, stats in per_model.items():
        g3, p = stats["g3"], corrected[model]
        g3.update(p_holm=p, **{"pass": None if p is None else g3["criterion_strict_minus_loose"]["estimate"] > 0 and p < 0.05})
    result = {"tier": "standard", "channel": "Gemini Developer API Batch", "formal_rows": manifest["total_count"],
              "deployment_sha256": sha256((STAGE / FREEZE).read_bytes()), "source_sha256": PLAN_HASH,
              "bootstrap_clusters": len(clusters), "bootstrap_seed": SEED, "bootstrap_resamples": RESAMPLES,
              "g1_g3_confirmed_both": all(row[gate]["pass"] is True for row in per_model.values() for gate in ("g1", "g3")),
              "budget": {"published_rate_usage_usd": estimate / UNITS_PER_DOLLAR,
                         "upper_priced_usage_usd": known / UNITS_PER_DOLLAR,
                         "retained_reservation_usd": reserved / UNITS_PER_DOLLAR},
              "terminal_sha256": {str(job.directory.relative_to(RUNS)): sha256((job.directory / "terminal.raw.json").read_bytes())
                                  for job in jobs},
              "models": per_model}
    return result, scores


def render(result):
    union = "通过" if result["g1_g3_confirmed_both"] else "未建立"
    lines = ["# M1 任务 C · Gemini 标准版结果", "",
             f"Gemini 标准版完成 {result['formal_rows']:,} 条正式请求。两模型联合 G1、G3 按预注册判定为**{union}**。"
             f"区间按 {result['bootstrap_clusters']} 个主张聚类重抽 {RESAMPLES:,} 次。", "",
             "## G1–G3 预注册判定", "",
             "| 模型与实际返回版本 | 严格可评分 | G1 锚定差（百分点，95% 区间） | G1 | G2 同向率（%，95% 区间） | G2 | G3 Δc（95% 区间） | Holm p | G3 |",
             "| --- | ---: | --- | --- | --- | --- | --- | ---: | --- |"]
    for model, stats in result["models"].items():
        g1, g2, g3 = (stats[key] for key in ("g1", "g2", "g3"))
        p = g3["p_holm"]
        reported = ", ".join(stats["returned_models"])
        lines.append(f"| {model} · {reported} | {stats['strict_valid']} | {_format_estimate(g1['omit_minus_claim_anchoring'], 100)} | "
                     f"{_format_decision(g1['pass'])} | {_format_rate(g2['retention_given_directional'])} | "
                     f"{_format_decision(g2['pass'])} | {_format_estimate(g3['criterion_strict_minus_loose'])} | "
                     f"{'—' if p is None else format(p, '.6g')} | {_format_decision(g3['pass'])} |")
    lines.extend(("", "## Gemini 独立比较面板", "",
                  "| 模型 | 题目组 | 省略证据锚定率（%，原义队列） | H（%，95% 区间） | F（%，95% 区间） | d′ | c |",
                  "| --- | --- | --- | --- | --- | --- | --- |"))
    for model, stats in result["models"].items():
        for variant, fit in stats["sdt"].items():
            anchor = _format_rate(stats["g1"]["conditions"][OMIT]["anchoring"]) if variant == "cohort_base" else "—"
            measures = [_format_estimate(fit[field], multiplier) for field, multiplier in (
                ("hit_rate_interval", 100), ("false_alarm_rate_interval", 100), ("d_prime_interval", 1), ("criterion_interval", 1))]
            lines.append(f"| {model} | {variant} | {anchor} | {' | '.join(measures)} |")
    lines.extend(("", "## G4 剂量效应（探索性）", "",
                  "| 模型 | 来源 | 余留比例每 10 个百分点 | log₂(1 + 删除词数) 每单位 |",
                  "| --- | --- | --- | --- |"))
    for model, stats in result["models"].items():
        g4 = stats["g4_exploratory"]
        for source, group in (("全部", g4["overall"]), *g4["by_source"].items()):
            slopes = group["joint_slopes"]
            lines.append(f"| {model} | {source} | {_format_estimate(slopes['retained_fraction_per_10pp'], 100)} | "
                         f"{_format_estimate(slopes['log2_one_plus_deleted_words'], 100)} |")
    lines.extend(("", "G2 来源与原标签分层、各条件的失败计数、配对敏感性统计和批次哈希见结果 JSON。",
                  f"按原始用量和公开费率账本估计支出 ${result['budget']['published_rate_usage_usd']:.4f}。",
                  "", "[预注册](PREREG_GEMINI.md) · [完整结果](gemini_results.json) · [逐题评分](gemini_scores.jsonl)", ""))
    return "\n".join(lines)


def write_results():
    result, scores = replay()
    artifacts = {
        "gemini_results.json": (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode(),
        "gemini_scores.jsonl": b"".join((json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
                                         for rows in scores.values() for row in rows),
        "GEMINI_RESULTS.md": render(result).encode(),
    }
    for name, payload in artifacts.items():
        preserve(STAGE / name, payload)
    print(f"Wrote the verified {result['formal_rows']}-row Gemini standard panel", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-run", action="store_true")
    args = parser.parse_args()
    if not args.after_run:
        write_results()
        return
    # Wait for the single authorized continuation writer to release the ledger.
    with (RUNS / ".lock").open("rb") as ledger:
        fcntl.flock(ledger, fcntl.LOCK_SH)
        write_results()


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
