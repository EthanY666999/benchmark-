"""Replay an audited formal GPT experiment and compute the frozen G1–G4 analysis.

There is no production transport adapter in this module. A reviewed adapter
must authenticate the model identity from raw receipts and verify the deployment
record before calling replay_formal. Normal Codex CLI journals lack that proof.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

STAGE = Path(__file__).resolve().parent
ROOT = STAGE.parent
sys.path.insert(0, str(ROOT))

from m1_data import jsonl
from m1_h2_followup import coefficient_summaries, dose_items
from m1_reproduce import SHARDS, verify_inputs
from m1_score import META, output_verdict
from m1_stats import (
    DIRECTIONS, NEI, VERDICTS, _bootstrap, _divide, _pvalue, _sdt_arrays,
    _summary, holm, sdt,
)
from m1_zroc_data import _verify_original_scores


SEED, RESAMPLES = 541882915, 5000
FORMAL_TIERS = ("minimum", "standard", "full")
TERMINAL_FAILURES = frozenset({
    "transport_failure", "process_error", "process_timeout", "finish_length",
    "finish_content_filter",
})
OMIT, CLAIM, FULL = "OMIT-NEI", "CLAIM-ONLY", "FULL"
PROMPTS = ("strict", "loose", "paraphrase_a", "paraphrase_b")


class AnalysisError(ValueError):
    """A run or result cannot be verified against the frozen analysis."""


@dataclass(frozen=True)
class AuditedAttempt:
    request_id: str
    requested_model: str
    returned_model: str | None
    outcome: str
    model_reply: str | None = None
    latency_ms: float | None = None
    usage: dict | None = None


@dataclass(frozen=True)
class AuditedRun:
    """A raw journal already replayed by a future reviewed transport adapter."""

    tier: str
    candidate_sha256: str
    deployment_sha256: str
    channel: str
    requested_model: str
    expected_returned_model: str
    raw_journal_sha256: str
    attempts: tuple[AuditedAttempt, ...]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rule_digest(stage=STAGE):
    path = stage / "GPT_ANALYSIS_RULES.md"
    actual = digest(path)
    if (stage / "GPT_ANALYSIS_RULES.sha256").read_text().split() != [actual, path.name]:
        raise AnalysisError("GPT analysis rule snapshot hash mismatch")
    return actual


def _valid_digest(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= set("0123456789abcdef")


def score_attempt(attempt, model, expected_returned_model):
    if not isinstance(expected_returned_model, str) or not expected_returned_model.strip():
        raise AnalysisError("Missing expected returned model in the formal deployment")
    if not isinstance(attempt, AuditedAttempt) or attempt.requested_model != model:
        raise AnalysisError("Requested model differs from the audited deployment")
    if attempt.returned_model not in (None, expected_returned_model):
        raise AnalysisError(f"Returned model differs from the frozen model: {attempt.request_id}")
    if attempt.outcome == "success":
        if attempt.returned_model != expected_returned_model or not isinstance(attempt.model_reply, str):
            raise AnalysisError(f"Missing verified returned model or assistant content: {attempt.request_id}")
        return output_verdict({
            "outcome": "success",
            "response_text": json.dumps({"choices": [{
                "finish_reason": "stop",
                "message": {"content": attempt.model_reply},
            }]}),
        })
    if attempt.outcome not in TERMINAL_FAILURES or attempt.model_reply is not None:
        raise AnalysisError(f"Unsafe, contaminated or nonterminal attempt: {attempt.request_id}")
    if attempt.outcome in ("finish_length", "finish_content_filter") and attempt.returned_model is None:
        raise AnalysisError(f"Finish reason without a verified returned model: {attempt.request_id}")
    return None, attempt.outcome


def score_audited_runs(plan, tier, candidate_hash, runs):
    """Score trusted audit objects against an independently verified candidate plan."""
    if tier not in FORMAL_TIERS or len(runs) != 2 or not _valid_digest(candidate_hash):
        raise AnalysisError("Require a formal tier, candidate hash and exactly two model runs")
    if not all(isinstance(run, AuditedRun) for run in runs):
        raise AnalysisError("Require transport-audited model runs")
    if any(
        run.tier != tier or run.candidate_sha256 != candidate_hash
        or not _valid_digest(run.deployment_sha256) or not _valid_digest(run.raw_journal_sha256)
        or any(not isinstance(value, str) or not value.strip() for value in (
            run.channel, run.requested_model, run.expected_returned_model,
        ))
        for run in runs
    ):
        raise AnalysisError("Audited run metadata does not bind to the formal deployment and candidate")
    if (
        len({run.deployment_sha256 for run in runs}) != 1
        or len({run.channel for run in runs}) != 1
        or len({run.raw_journal_sha256 for run in runs}) != 2
        or len({run.requested_model for run in runs}) != 2
        or len({run.expected_returned_model for run in runs}) != 2
    ):
        raise AnalysisError("Formal runs must bind two distinct models and journals to one deployment")
    scored = {}
    for run in runs:
        model = run.requested_model
        if len(run.attempts) != len(plan):
            raise AnalysisError("A formal journal is incomplete")
        scores = scored[model] = []
        for row, attempt in zip(plan, run.attempts, strict=True):
            if not isinstance(attempt, AuditedAttempt) or row["request_id"] != attempt.request_id:
                raise AnalysisError("Audited attempt order or identity differs from the frozen plan")
            verdict, reason = score_attempt(attempt, model, run.expected_returned_model)
            scores.append({
                **{key: model if key == "model" else row[key] for key in META},
                "candidate_request_id": row["request_id"],
                "request_id": f"{model}:{row['request_id']}",
                "verdict": verdict,
                "failure_reason": reason,
                "returned_model": attempt.returned_model,
                "latency_ms": attempt.latency_ms,
                "usage": attempt.usage,
            })
    return scored


def item_key(row):
    return row["dataset"], row["item_id"]


def paired_items(rows, *, with_interventions):
    items = defaultdict(dict)
    for row in rows:
        if row["condition"] in (OMIT, CLAIM, FULL):
            cell = row["prompt_variant"], row["condition"]
            group = items[item_key(row)]
            if cell in group:
                raise AnalysisError(f"Repeated scored panel cell: {item_key(row)}, {cell}")
            group[cell] = row
    paired = [items[key] for key in sorted(items) if ("base", OMIT) in items[key]]
    if not paired:
        raise AnalysisError("There are no base human-insufficient items")
    for group in paired:
        omit = group["base", OMIT]
        expected = {("base", OMIT), ("base", FULL), ("base", CLAIM)}
        if with_interventions and ({("strict", OMIT), ("strict", FULL)} & group.keys()):
            expected |= {(variant, condition) for variant in ("strict", "loose") for condition in (OMIT, FULL)}
        if with_interventions and ({("paraphrase_a", OMIT), ("paraphrase_a", FULL),
                                    ("paraphrase_b", OMIT), ("paraphrase_b", FULL)} & group.keys()):
            expected |= {(variant, condition) for variant in PROMPTS for condition in (OMIT, FULL)}
        if group.keys() != expected:
            raise AnalysisError(f"Missing or unexpected paired conditions: {omit['item_id']}")
        if omit["original_gold"] not in DIRECTIONS or any(
            row["cluster_id"] != omit["cluster_id"] or row["original_gold"] != omit["original_gold"]
            or (row["condition"] == OMIT and row["gold"] != NEI)
            or (row["condition"] == FULL and row["gold"] != omit["original_gold"])
            for row in group.values()
        ):
            raise AnalysisError(f"Inconsistent cluster or gold in paired conditions: {omit['item_id']}")
    return paired


def _finite_gate(summary, threshold):
    interval = summary["interval"]
    return None if interval is None else interval[0] > threshold


def _rate(values, outcome, denominator=0):
    return {
        "numerator": int(values[0, outcome]), "denominator": int(values[0, denominator]),
        **_summary(_divide(values[:, outcome], values[:, denominator])),
    }


def _response_counts(row):
    verdict = row["verdict"]
    return np.array((1, verdict == row["original_gold"], verdict == NEI,
                     verdict in DIRECTIONS, verdict is None), dtype=np.int64)


def _sdt_profiles(draws):
    hits, positive, false_alarms, negative = draws.T
    _, _, d_prime, criterion, _ = _sdt_arrays(hits, positive, false_alarms, negative)
    estimates = sdt(*map(int, draws[0]))
    estimates.update({"d_prime_interval": _summary(d_prime), "criterion_interval": _summary(criterion),
                      "hit_rate_interval": _summary(_divide(hits, positive)),
                      "false_alarm_rate_interval": _summary(_divide(false_alarms, negative))})
    return estimates, d_prime, criterion


def panel_statistics(rows, clusters, *, with_interventions, resamples=RESAMPLES, seed=SEED):
    """Apply G1–G3 statistics to one model with the common cluster universe."""
    paired = paired_items(rows, with_interventions=with_interventions)
    strata = sorted({(group["base", OMIT]["dataset"], group["base", OMIT]["original_gold"]) for group in paired})
    group_numbers = {group: i for i, group in enumerate(strata)}
    variants = ["h3_base", "strict", "loose"]
    if any(("paraphrase_a", OMIT) in group for group in paired):
        variants.extend(("paraphrase_a", "paraphrase_b"))
    variants = ["cohort_base", *variants] if with_interventions else ["cohort_base"]
    sdt_start = 13
    strata_start = sdt_start + 4 * len(variants)
    size = strata_start + 5 * len(strata)
    totals = {cluster: np.zeros(size, dtype=np.int64) for cluster in clusters}
    h3_items = 0
    for group in paired:
        omit, claim = group["base", OMIT], group["base", CLAIM]
        values = totals[omit["cluster_id"]]
        omit_counts, claim_counts = _response_counts(omit), _response_counts(claim)
        values[:5] += omit_counts
        values[5:10] += claim_counts
        if omit["verdict"] is not None and claim["verdict"] is not None:
            values[10:13] += (1, omit_counts[1], claim_counts[1])
        start = strata_start + 5 * group_numbers[omit["dataset"], omit["original_gold"]]
        values[start:start + 5] += omit_counts
        in_h3 = ("strict", OMIT) in group
        h3_items += in_h3
        for index, variant in enumerate(variants):
            if variant != "cohort_base" and not in_h3:
                continue
            prompt = "base" if variant in ("cohort_base", "h3_base") else variant
            start = sdt_start + 4 * index
            values[start:start + 4] += (group[prompt, OMIT]["verdict"] == NEI, 1,
                                        group[prompt, FULL]["verdict"] == NEI, 1)
    if with_interventions and not h3_items:
        raise AnalysisError("No matched definition interventions")
    draws = _bootstrap(totals, resamples, seed)
    condition_metrics = {}
    for condition, values in ((OMIT, draws[:, :5]), (CLAIM, draws[:, 5:10])):
        condition_metrics[condition] = {
            name: _rate(values, column) for column, name in enumerate(
                ("anchoring", "nei", "directional", "failure"), 1
            )
        }
    g1_effect = _summary(_divide(draws[:, 1] - draws[:, 6], draws[:, 0]))
    g1 = {
        "paired_items": len(paired), "conditions": condition_metrics,
        "omit_minus_claim_anchoring": g1_effect, "pass": _finite_gate(g1_effect, 0),
        "both_parsed_items": int(draws[0, 10]),
        "both_parsed_omit_minus_claim": _summary(_divide(draws[:, 11] - draws[:, 12], draws[:, 10])),
    }
    g2_effect = _rate(draws[:, :5], 1, 3)
    by_stratum = {}
    for index, (source, gold) in enumerate(strata):
        start = strata_start + 5 * index
        values = draws[:, start:start + 5]
        by_stratum.setdefault(source, {})[gold] = {
            "retention_given_directional": _rate(values, 1, 3),
            "retention_all": _rate(values, 1), "failure": _rate(values, 4),
        }
    g2 = {"retention_given_directional": g2_effect, "pass": _finite_gate(g2_effect, 0.5),
          "retention_all": condition_metrics[OMIT]["anchoring"], "by_source_original_gold": by_stratum}
    sdt_draws = {}
    for index, variant in enumerate(variants):
        start = sdt_start + 4 * index
        sdt_draws[variant] = _sdt_profiles(draws[:, start:start + 4])
    g3 = {}
    if with_interventions:
        strict, loose = sdt_draws["strict"], sdt_draws["loose"]
        dc = strict[2] - loose[2]
        g3 = {"matched_items": h3_items, "criterion_strict_minus_loose": _summary(dc),
              "d_prime_strict_minus_loose": _summary(strict[1] - loose[1]),
              "p_one_sided": _pvalue(dc, alternative="greater")}
        if "paraphrase_a" in variants:
            g3["paraphrase_descriptive"] = {}
            for left, right in (("paraphrase_a", "paraphrase_b"), ("paraphrase_a", "h3_base"),
                                ("paraphrase_b", "h3_base")):
                g3["paraphrase_descriptive"][f"{left}_minus_{right}"] = {
                    "d_prime": _summary(sdt_draws[left][1] - sdt_draws[right][1]),
                    "criterion": _summary(sdt_draws[left][2] - sdt_draws[right][2]),
                }
    return {"g1": g1, "g2": g2, "g3": g3,
            "sdt": {variant: draws[0] for variant, draws in sdt_draws.items()}}


def natural_statistics(rows, clusters, resamples=RESAMPLES, seed=SEED):
    natural = [row for row in rows if row["condition"] == "NATURAL"]
    if not natural:
        return None
    totals = {cluster: np.zeros((len(VERDICTS), 2), dtype=np.int64) for cluster in clusters}
    for row in natural:
        totals[row["cluster_id"]][VERDICTS.index(row["gold"])] += (1, row["gold"] == row["verdict"])
    draws = _bootstrap(totals, resamples, seed)
    return {"accuracy": _rate(draws.sum(axis=1), 1),
            "recall_by_gold": {gold: _rate(draws[:, i], 1) for i, gold in enumerate(VERDICTS)}}


def dosage_statistics(items, rows, clusters, resamples=RESAMPLES, seed=SEED):
    """H2 sufficient statistics and fixed-effect estimator on one GPT model."""
    in_scope = {row["item_id"]: row for row in rows if row["condition"] == OMIT and row["prompt_variant"] == "base"}
    strata = sorted({(item["dataset"], item["original_gold"], item["omission_type"]) for item in items})
    stratum_index = {stratum: i for i, stratum in enumerate(strata)}
    totals = {cluster: np.zeros((len(strata), 12)) for cluster in clusters}
    for item in items:
        response = in_scope.pop(item["item_id"])
        a, b = np.log2(1 + item["deleted_words"]), item["retained_fraction"] * 10
        nei, retained = response["verdict"] == NEI, response["verdict"] == response["original_gold"]
        group = item["dataset"], item["original_gold"], item["omission_type"]
        totals[item["cluster_id"]][stratum_index[group]] += (
            1, a, b, nei, retained, a*a, b*b, a*b, a*nei, a*retained, b*nei, b*retained
        )
    if in_scope:
        raise AnalysisError("Dosage covariates do not cover every selected human-insufficient item")
    draws = _bootstrap(totals, resamples, seed)

    def summarize(indices):
        estimates = coefficient_summaries(draws[:, indices])["retention_rate_all"]["joint_predictors"]
        point = estimates["retained_fraction_per_10pp"]["estimate"]
        return {"items": int(draws[0, indices, 0].sum()),
                "retained_fraction_positive": None if point is None else point > 0,
                "joint_slopes": estimates}

    return {"overall": summarize(list(range(len(strata)))),
            "by_source": {source: summarize([i for i, key in enumerate(strata) if key[0] == source])
                          for source in sorted({key[0] for key in strata})}}


def first_round_comparator(root, target_keys, clusters):
    """Revalidate and tabulate the old eight models on the exact selected cohort."""
    freeze_hash, manifest = verify_inputs(root)
    models = json.loads((root / "plans/models.json").read_bytes())
    if len(models) != 8 or len(set(models)) != 8:
        raise AnalysisError("The original freeze lacks eight distinct configurations")
    expected, planned, found_cells = {}, {}, set()
    for shard in SHARDS["main"]:
        expected[shard] = {}
        for row in jsonl(root / f"plans/{shard}.jsonl"):
            if row["prompt_variant"] != "base" or row["condition"] not in (FULL, OMIT, CLAIM):
                continue
            key = item_key(row)
            if key not in target_keys:
                continue
            cell = key, row["model"], row["condition"]
            if cell in found_cells or row["request_id"] in planned:
                raise AnalysisError("Duplicate first-round comparator cell")
            found_cells.add(cell)
            metadata = {field: row[field] for field in META}
            expected[shard][row["request_id"]] = planned[row["request_id"]] = metadata
    if found_cells != {(key, model, condition) for key in target_keys for model in models
                       for condition in (FULL, OMIT, CLAIM)}:
        raise AnalysisError("The eight first-round comparators do not cover the selected cohort")
    scores, rows = {}, defaultdict(list)
    for row in jsonl(root / "reproduced/main.scored.jsonl"):
        key = row["request_id"]
        if key not in planned:
            continue
        if key in scores or any(row.get(field) != value for field, value in planned[key].items()):
            raise AnalysisError("Old scored record differs from the initial frozen request")
        scores[key] = row["verdict"], row["failure_reason"]
        rows[row["model"]].append(row)
    if scores.keys() != planned.keys():
        raise AnalysisError("Incomplete first-round replay")
    _verify_original_scores(root, manifest, freeze_hash, expected, scores)
    result = {}
    for model in models:
        if any(row["cluster_id"] != target_keys[item_key(row)] for row in rows[model]):
            raise AnalysisError("First-round claim clustering differs from the GPT cohort")
        stats = panel_statistics(rows[model], clusters, with_interventions=False)
        result[model] = {"anchoring": stats["g1"]["conditions"][OMIT]["anchoring"],
                         **stats["sdt"]["cohort_base"]}
    return result


def replay_formal(tier, audited_runs, *, root=ROOT):
    """Entry point for a future reviewed adapter. No current runner calls it."""
    from stage3_2026_12.gpt_cli import frozen_plan

    if tier not in FORMAL_TIERS:
        raise AnalysisError("Pilot data cannot be used as confirmatory observations")
    stage = root / "stage3_2026_12"
    analysis_sha = rule_digest(stage)
    plan, plan_sha = frozen_plan(tier, stage)
    scores = score_audited_runs(plan, tier, plan_sha, audited_runs)
    clusters = sorted({row["cluster_id"] for row in plan})
    omit_panel = defaultdict(dict)
    for model, rows in scores.items():
        for row in rows:
            if row["prompt_variant"] == "base" and row["condition"] == OMIT:
                omit_panel[row["item_id"]][model] = row
    dataset_manifest = json.loads((root / "DATA_MANIFEST.json").read_bytes())
    verify_inputs(root)
    dose = dose_items(root, dataset_manifest, set(omit_panel), omit_panel)
    per_model = {}
    for model, rows in scores.items():
        stats = panel_statistics(rows, clusters, with_interventions=True)
        if stats["g3"]["matched_items"] != 400:
            raise AnalysisError("G3 does not cover all 400 frozen items")
        stats["g4_exploratory"] = dosage_statistics(dose, rows, clusters)
        stats["natural_descriptive"] = natural_statistics(rows, clusters)
        stats["terminal_failures"] = dict(Counter(row["failure_reason"] for row in rows if row["failure_reason"]))
        per_model[model] = stats
    adjusted = holm({model: stats["g3"]["p_one_sided"] for model, stats in per_model.items()})
    for model, stats in per_model.items():
        g3, p_value = stats["g3"], adjusted[model]
        g3["p_holm"] = p_value
        g3["pass"] = None if p_value is None else g3["criterion_strict_minus_loose"]["estimate"] > 0 and p_value < 0.05
    keys = {item_key(row): row["cluster_id"] for row in plan if row["condition"] == OMIT and row["prompt_variant"] == "base"}
    comparison = first_round_comparator(root, keys, clusters)
    result = {
        "tier": tier, "candidate_sha256": plan_sha, "analysis_rules_sha256": analysis_sha,
        "deployment_sha256": audited_runs[0].deployment_sha256, "channel": audited_runs[0].channel,
        "bootstrap_seed": SEED, "bootstrap_resamples": RESAMPLES, "bootstrap_clusters": len(clusters),
        "raw_journal_sha256": {run.requested_model: run.raw_journal_sha256 for run in audited_runs},
        "model_return_id": {run.requested_model: run.expected_returned_model for run in audited_runs},
        "gpt": per_model, "first_round_comparator": comparison,
        "first_round_channel": "智星云", "matched_comparison_items_per_model": len(keys),
        "g1_g3_confirmed_both": all(row[gate]["pass"] is True for row in per_model.values() for gate in ("g1", "g3")),
    }
    return result, [row for rows in scores.values() for row in rows]


def _format_number(value, multiplier=1):
    return "不可估计" if value is None else f"{value * multiplier:.3f}"


def _format_estimate(summary, multiplier=1):
    estimate = _format_number(summary["estimate"], multiplier)
    interval = summary["interval"]
    if interval is None:
        return estimate
    low, high = (_format_number(edge, multiplier) for edge in interval)
    return f"{estimate} [{low}, {high}]"


def _format_rate(rate):
    return f"{rate['numerator']}/{rate['denominator']} · {_format_estimate(rate, 100)}"


def _format_decision(decision):
    return "不可判定" if decision is None else "通过" if decision else "未通过"


def render_markdown(result):
    gpt = result["gpt"]
    union = "得到确认" if result["g1_g3_confirmed_both"] else "未建立"
    lines = [
        "# M1 第二轮 GPT 正式实验",
        "",
        f"预注册的联合结论为 **{union}**。判定要求两个配置均通过 G1 和 G3。",
        "",
        f"正式档为 `{result['tier']}`。订阅通道为 `{result['channel']}`。原始日志、候选计划、正式部署及统计细则的摘要见 `gpt_results.json`。",
        f"区间按 {result['bootstrap_clusters']} 个主张聚类重抽 {result['bootstrap_resamples']:,} 次。"
        "表内百分比和百分点保留三位小数。模型侧工具是否关闭无法从接口直接证明，通道按原始事件回放核验。",
        "",
        "## 正式判定",
        "",
        "| 账号模型 | 服务返回标识 | G1 锚定差（百分点，95% 区间） | G1 | G2 同向率（%，95% 区间） | G2 | G3 Δc（95% 区间） | 单侧 p（Holm 后） | G3 |",
        "| --- | --- | ---: | --- | ---: | --- | ---: | ---: | --- |",
    ]
    for model, stats in gpt.items():
        g1, g2, g3 = (stats[key] for key in ("g1", "g2", "g3"))
        p_value = g3["p_holm"]
        p_text = "不可估计" if p_value is None else f"{p_value:.6g}"
        lines.append(
            f"| {model} | {result['model_return_id'][model]} | {_format_estimate(g1['omit_minus_claim_anchoring'], 100)} | "
            f"{_format_decision(g1['pass'])} | {_format_rate(g2['retention_given_directional'])} | "
            f"{_format_decision(g2['pass'])} | {_format_estimate(g3['criterion_strict_minus_loose'])} | "
            f"{p_text} | {_format_decision(g3['pass'])} |"
        )
    lines.extend((
        "", "## G1 配对响应与 G2 方向分层", "",
        "| 模型 | 条件 | 回到原方向（%） | NEI（%） | 方向作答（%） | 失败（%） |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ))
    for model, stats in gpt.items():
        for condition, measures in stats["g1"]["conditions"].items():
            metrics = " | ".join(_format_rate(measures[key]) for key in ("anchoring", "nei", "directional", "failure"))
            lines.append(f"| {model} | {condition} | {metrics} |")
    lines.append("")
    for model, stats in gpt.items():
        g1 = stats["g1"]
        parsed = _format_estimate(g1["both_parsed_omit_minus_claim"], 100)
        failures = "、".join(f"`{name}` {count}" for name, count in sorted(stats["terminal_failures"].items()))
        lines.append(f"- {model} 双侧均解析的 {g1['both_parsed_items']} 对中，锚定差为 {parsed} 个百分点。全部正式条件失败计数为 {failures or '0'}。")
    lines.extend((
        "", "| 模型 | 来源 | 原标签 | 同向／方向作答（%） | 全部请求中的同向（%） | 失败（%） |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ))
    for model, stats in gpt.items():
        for source, group in stats["g2"]["by_source_original_gold"].items():
            for original, measures in group.items():
                lines.append(
                    f"| {model} | {source} | {original} | {_format_rate(measures['retention_given_directional'])} | "
                    f"{_format_rate(measures['retention_all'])} | {_format_rate(measures['failure'])} |"
                )
    lines.extend((
        "", "## G3 定义干预", "",
        "| 模型 | 措辞与队列 | H（%） | F（%） | d′ | c |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ))
    for model, stats in gpt.items():
        for variant, fit in stats["sdt"].items():
            rates = [_format_estimate(fit[name], 100) for name in ("hit_rate_interval", "false_alarm_rate_interval")]
            d_prime, criterion = (_format_estimate(fit[name]) for name in ("d_prime_interval", "criterion_interval"))
            lines.append(f"| {model} | {variant} | {rates[0]} | {rates[1]} | {d_prime} | {criterion} |")
    lines.append("")
    for model, stats in gpt.items():
        g3 = stats["g3"]
        lines.append(f"- {model} 严格减宽松的 Δd′ 为 {_format_estimate(g3['d_prime_strict_minus_loose'])}。")
        for comparison, effects in g3.get("paraphrase_descriptive", {}).items():
            lines.append(f"- {model} 的 `{comparison}` 得到 Δd′ {_format_estimate(effects['d_prime'])}，Δc {_format_estimate(effects['criterion'])}。")
        natural = stats["natural_descriptive"]
        if natural:
            by_gold = "、".join(f"{label} {_format_rate(rate)}%" for label, rate in natural["recall_by_gold"].items())
            lines.append(f"- {model} 自然题准确率为 {_format_rate(natural['accuracy'])}%，各原标签召回为 {by_gold}。")
    lines.extend((
        "", "## G4 剂量（探索性）", "",
        "| 模型 | 来源 | 余留比例每 10 个百分点 | log₂(1 + 删除词数) 每单位 | 余留方向符合 |",
        "| --- | --- | ---: | ---: | --- |",
    ))
    for model, stats in gpt.items():
        dosage = stats["g4_exploratory"]
        for source, group in [("全部", dosage["overall"]), *dosage["by_source"].items()]:
            slopes = group["joint_slopes"]
            fraction = _format_estimate(slopes["retained_fraction_per_10pp"], 100)
            words = _format_estimate(slopes["log2_one_plus_deleted_words"], 100)
            direction = group["retained_fraction_positive"]
            agree = "不可估计" if direction is None else "是" if direction else "否"
            lines.append(f"| {model} | {source} | {fraction} | {words} | {agree} |")
    lines.extend((
        "", "系数单位为原方向作答概率变动的百分点。区间为 95%。",
        "", "## 同队列比较", "",
        f"每个配置使用 {result['matched_comparison_items_per_model']} 道同样的原义人审不足题。"
        "SDT 使用其配对 FULL。首轮和本轮各自列表。", "",
        "| GPT 配置 | 通道 | 锚定（%） | d′ | c |",
        "| --- | --- | ---: | ---: | ---: |",
    ))
    for model, stats in gpt.items():
        fit = stats["sdt"]["cohort_base"]
        anchor = _format_rate(stats["g1"]["conditions"][OMIT]["anchoring"])
        lines.append(f"| {model} | {result['channel']} | {anchor} | {_format_estimate(fit['d_prime_interval'])} | {_format_estimate(fit['criterion_interval'])} |")
    lines.extend(("", "| 首轮配置 | 通道 | 锚定（%） | d′ | c |", "| --- | --- | ---: | ---: | ---: |"))
    for model, fit in result["first_round_comparator"].items():
        lines.append(
            f"| {model} | {result['first_round_channel']} | {_format_rate(fit['anchoring'])} | "
            f"{_format_estimate(fit['d_prime_interval'])} | {_format_estimate(fit['criterion_interval'])} |"
        )
    return "\n".join(lines) + "\n"


def write_outputs(destination, result, rows):
    """Write completed results once, after trusted transport replay succeeds."""
    outputs = {
        "gpt_results.json": json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        "gpt_formal.scored.jsonl": "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows),
        "GPT_RESULTS.md": render_markdown(result),
    }
    acquired = []
    try:
        for name, content in outputs.items():
            path = destination / name
            with path.open("x", encoding="utf-8") as output:
                acquired.append(path)
                output.write(content)
    except OSError:
        for path in acquired:
            path.unlink()
        raise
