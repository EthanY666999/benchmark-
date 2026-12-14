"""Score the complete MIME-only Gemini v2 panel in its independent run directory."""

import argparse
from collections import Counter, defaultdict
import fcntl
import json

from gemini_batch import MODELS, PLAN_HASH, STAGE, UNITS_PER_DOLLAR, BatchError, encoded, preserve, sha256
from gemini_continue import resolve_jobs
from gemini_results import render as render_metrics
from gemini_v2_batch import RUNS, checked_deployment, checked_plan, load_jobs
from gpt_analysis import META, OMIT, RESAMPLES, SEED, dosage_statistics, dose_items, holm, panel_statistics, verify_inputs
from gpt_cli import frozen_plan


def score_rows(manifest, plans, history):
    source, digest = frozen_plan("standard", STAGE)
    if digest != PLAN_HASH or len(history) != manifest["total_count"]:
        raise BatchError("Gemini v2 result requires the full frozen 8,300-request panel")
    scores = defaultdict(list)
    for model in MODELS:
        for request, row in zip(plans[model].values(), source, strict=True):
            key = request["key"]
            attempts = history[key]
            if (request["source_request_id"] != row["request_id"] or request["source_item_id"] != row["item_id"]
                    or request["dispatch_index"] != row["dispatch_index"] or len(attempts) not in (1, 2)
                    or (len(attempts) == 2 and attempts[0]["retryable"] is not True)
                    or (len(attempts) == 1 and attempts[-1]["retryable"] is True)):
                raise BatchError(f"Gemini v2 replay cannot attribute the terminal response ({key})")
            outcome = attempts[-1]
            score = {name: row[name] for name in META if name not in ("request_id", "model")}
            score.update(request_id=key, candidate_request_id=row["request_id"], model=model,
                         returned_model=outcome["reported_model"], verdict=outcome["verdict"],
                         failure_reason=None if outcome["outcome"] == "success" else outcome["outcome"],
                         attempts=len(attempts), usage=outcome["usage"])
            scores[model].append(score)
    return source, scores


def statistics(source, scores):
    root = STAGE.parent
    verify_inputs(root)
    panel = defaultdict(dict)
    for model, rows in scores.items():
        for row in rows:
            if row["condition"] == OMIT and row["prompt_variant"] == "base":
                panel[row["item_id"]][model] = row
    clusters = sorted({row["cluster_id"] for row in source})
    dataset = json.loads((root / "DATA_MANIFEST.json").read_bytes())
    doses = dose_items(root, dataset, set(panel), panel)
    results = {}
    for model, rows in scores.items():
        stats = panel_statistics(rows, clusters, with_interventions=True)
        if stats["g3"]["matched_items"] != 400:
            raise BatchError("The G3 Gemini v2 panel must contain all 400 frozen definition pairs")
        stats.update(g4_exploratory=dosage_statistics(doses, rows, clusters),
                     terminal_failures=dict(Counter(row["failure_reason"] for row in rows if row["failure_reason"])),
                     strict_valid=sum(row["verdict"] is not None for row in rows),
                     returned_models=sorted({row["returned_model"] for row in rows if row["returned_model"]}))
        results[model] = stats
    corrected = holm({model: stats["g3"]["p_one_sided"] for model, stats in results.items()})
    for model, stats in results.items():
        g3, p = stats["g3"], corrected[model]
        g3["p_holm"] = p
        g3["pass"] = None if p is None else g3["criterion_strict_minus_loose"]["estimate"] > 0 and p < 0.05
    return len(clusters), results


def replay():
    manifest, plan_hash, plans = checked_plan()
    deployment, deployment_sha = checked_deployment(plan_hash)
    jobs = load_jobs(manifest, plans, deployment_sha)
    history, waiting, known, reserved, estimate, blocks, stopped = resolve_jobs(jobs)
    if waiting or blocks or stopped or len(history) != manifest["total_count"]:
        raise BatchError(f"Complete auditable 8,300-key Gemini v2 panel required (have {len(history)})")
    source, scores = score_rows(manifest, plans, history)
    cluster_count, per_model = statistics(source, scores)
    return {"tier": "standard", "campaign": "gemini-v2-mime-only", "formal_rows": manifest["total_count"],
            "channel": "Gemini Developer API Batch", "deployment_sha256": deployment_sha,
            "v1_settlement_sha256": deployment["v1_settlement_sha256"], "source_sha256": PLAN_HASH,
            "bootstrap_clusters": cluster_count, "bootstrap_seed": SEED, "bootstrap_resamples": RESAMPLES,
            "g1_g3_confirmed_both": all(stats[gate]["pass"] is True for stats in per_model.values() for gate in ("g1", "g3")),
            "budget": {"published_rate_usage_usd": estimate / UNITS_PER_DOLLAR,
                       "upper_priced_usage_usd": known / UNITS_PER_DOLLAR,
                       "retained_reservation_usd": reserved / UNITS_PER_DOLLAR,
                       "v1_debit_and_reserved_usd": deployment["v1_offset_units"] / UNITS_PER_DOLLAR},
            "terminal_sha256": {str(job.directory.relative_to(RUNS)): sha256((job.directory / "terminal.raw.json").read_bytes())
                                for job in jobs}, "models": per_model}, scores


def write_outputs():
    result, scores = replay()
    report = render_metrics(result)
    report = report.replace("# M1 任务 C · Gemini 标准版结果", "# M1 任务 C · Gemini v2 标准版结果", 1)
    report = report.replace("[预注册](PREREG_GEMINI.md)", "[v2 预注册](../PREREG_GEMINI_V2.md)", 1)
    extra = "\nv2 模型请求只新增 JSON MIME 类型。v1 回执留作格式调试与账单复盘。代入共同上限的 v1 支出和预留为 "
    report += f"{extra}${result['budget']['v1_debit_and_reserved_usd']:.6f}。\n"
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False).encode("utf-8") + b"\n"
    preserve(RUNS / "gemini_results.json", payload)
    preserve(RUNS / "gemini_scores.jsonl", b"".join(encoded(row) for rows in scores.values() for row in rows))
    preserve(RUNS / "GEMINI_RESULTS.md", report.encode("utf-8"))
    print(f"Wrote {result['formal_rows']} scored Gemini v2 requests", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--after-run", action="store_true")
    args = parser.parse_args()
    if args.after_run:
        with (RUNS / ".lock").open("rb") as ledger:
            fcntl.flock(ledger, fcntl.LOCK_SH)
            write_outputs()
    else:
        write_outputs()


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
