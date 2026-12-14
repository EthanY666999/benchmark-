"""Replay Gemini v2 and report its frozen first-round comparator offline."""

from collections import Counter, defaultdict
import json

from gemini_batch import LIMIT, MODELS, PLAN_HASH, STAGE, UNITS_PER_DOLLAR, BatchError, encoded, preserve, sha256, strict_loads
from gemini_continue import resolve_jobs
from gemini_v2_batch import RUNS, checked_artifact
from gemini_v2_flash_replacement import read_policy_seal, use_formal_attempts
from gemini_v2_measured import MEASURED, POLICY, all_jobs, checked_policy, measure
from gemini_v2_results import score_rows, statistics
from gemini_v2_resume import checked_run
from gpt_analysis import OMIT, RESAMPLES, SEED, _format_decision, _format_estimate, _format_rate
from gpt_analysis import first_round_comparator, item_key, rule_digest
from m1_reproduce import SHARDS, file_digest


def trace_scores(confirmed, scores, duplicates):
    batches = {}
    operations = defaultdict(list)
    overages = defaultdict(list)
    for job in confirmed:
        directory = str(job.directory.relative_to(RUNS))
        terminal = job.directory / "terminal.raw.json"
        audit_path = job.directory / "audit.json"
        digest = sha256(terminal.read_bytes())
        audit = strict_loads(audit_path.read_bytes())
        keys = [row["key"] for row in audit["rows"]]
        if audit["terminal_sha256"] != digest or keys != job.intent["keys"]:
            raise BatchError(f"Saved audit does not match the terminal record ({job.operation})")
        batches[directory] = {"operation": job.operation, "keys": len(keys),
                              "terminal_sha256": digest, "audit_sha256": sha256(audit_path.read_bytes()),
                              "request_sha256": job.intent["request_sha256"]}
        for entry, row in zip(job.entries, audit["rows"], strict=True):
            key = row["key"]
            operations[key].append((job.operation, f"{directory}/terminal.raw.json", digest))
            if row["projection_outlier"]:
                overages[job.operation].append({"key": key, "outcome": row["outcome"], "usage": row["usage"],
                    "request_max_output_tokens": entry["request"]["generationConfig"]["maxOutputTokens"]})
    for rows in scores.values():
        for row in rows:
            key = row["request_id"]
            shadow = duplicates.get(key, {}).get("preserved_unscored_operation")
            usable = [receipt for receipt in operations[key] if receipt[0] != shadow]
            if len(usable) != row["attempts"]:
                raise BatchError(f"Terminal receipt provenance does not match the scored attempt count ({key})")
            row["terminal_operation"], row["terminal_path"], row["terminal_sha256"] = usable[-1]
    return batches, overages


def replay():
    scorer = STAGE / "gemini_v2_results.py"
    digest = sha256(scorer.read_bytes())
    if (STAGE / "GEMINI_V2_SCORER.sha256").read_text(encoding="ascii").split() != [digest, scorer.name]:
        raise BatchError("The original Gemini v2 scorer has changed")

    runtime = checked_run()
    manifest, plans, deployment, budget, _ = runtime
    policy, recovery = read_policy_seal(runtime)
    measured, measured_hash = checked_artifact(POLICY)
    if any(measured.get(key) != value for key, value in checked_policy(runtime, recovery).items()):
        raise BatchError("The measured batch ledger does not match the sealed deployment")
    jobs = all_jobs(runtime, measured_hash)
    confirmed = [job for job in jobs if job.operation]
    unconfirmed = [job for job in jobs if not job.operation]
    original = next(job for job in jobs if job.intent["display_name"] == policy["original_display_name"])
    replacement_names = {group["display_name"] for group in policy["planned_groups"]}
    unsent = [job for job in unconfirmed if original.operation and job.intent["display_name"] in replacement_names
              and not any((job.directory / name).exists() for name in (
                  "replacement_send.once.json", "replacement_create_status.json", "create.raw.json"))]
    if any(job != original and job not in unsent for job in unconfirmed):
        raise BatchError("A submission other than the original Flash batch is still unconfirmed")

    raw_history, waiting, known, _, estimate, issues, stopped = resolve_jobs(confirmed)
    original_billing = issues & {f"unverified spend for {original.operation}"}
    if waiting or stopped or len(raw_history) != manifest["total_count"]:
        raise BatchError(f"Complete auditable Gemini v2 panel required (have {len(raw_history)} of {manifest['total_count']})")

    history, duplicate_receipts = use_formal_attempts(jobs, policy)
    source, scores = score_rows(manifest, plans, history)
    counts = {model: len(rows) for model, rows in scores.items()}
    if counts != dict.fromkeys(MODELS, 4150) or len({row["request_id"] for rows in scores.values() for row in rows}) != 8300:
        raise BatchError("Each Gemini model must have exactly 4,150 unique, terminal formal keys")
    batches, overages = trace_scores(confirmed, scores, duplicate_receipts)
    # The retired token projection is an accounting notice for a metered, terminal truncation.
    truncation_notices = {f"observed token count above the planned projection for {operation}"
                          for operation, rows in overages.items()
                          if all(row["outcome"] == "MAX_TOKENS" and row["usage"] is not None
                                 and row["usage"]["answer"] == 0
                                 and row["usage"]["thinking"] > row["request_max_output_tokens"] for row in rows)}
    if unresolved := issues - original_billing - truncation_notices:
        raise BatchError(f"Unresolved Gemini audit notices: {sorted(unresolved)}")
    clusters, per_model = statistics(source, scores)
    base_omissions = [row for row in source if row["prompt_variant"] == "base" and row["condition"] in (OMIT, "OMIT-EI")]
    base_counts = dict(Counter(row["condition"] for row in base_omissions))
    matched = {item_key(row): row["cluster_id"] for row in base_omissions if row["condition"] == OMIT}
    if base_counts != {OMIT: 650, "OMIT-EI": 200} or len(matched) != base_counts[OMIT]:
        raise BatchError("The common frozen cohort requires 650 human-insufficient and 200 still-sufficient original-prompt items")
    root = STAGE.parent
    comparison = first_round_comparator(root, matched, sorted({row["cluster_id"] for row in source}))
    first_round_sources = [root / "FREEZE_MANIFEST.json", root / "reproduced/main.scored.jsonl",
                           *(root / f"runs/{shard}.journal.jsonl" for shard in SHARDS["main"])]
    exposure, _, _ = measure(runtime, jobs, policy)
    checkpoint = MEASURED / "final_checkpoint.json"
    if checkpoint.is_file():
        recorded = strict_loads(checkpoint.read_bytes())
        if all(recorded[key] == exposure[key] for key in ("complete_keys", "strict_valid", "metered_basis")):
            exposure = recorded
    if exposure["booked_units"] > LIMIT:
        raise BatchError("Metered Gemini usage and remaining reserves exceed the shared experiment cap")
    if [(job.directory, job.operation) for job in jobs] != [(job.directory, job.operation) for job in all_jobs(runtime, measured_hash)]:
        raise BatchError("The batch ledger changed during replay")
    result = {
        "tier": "standard", "campaign": "gemini-v2-mime-only", "formal_rows": manifest["total_count"],
        "channel": "Gemini Developer API Batch", "deployment_sha256": deployment,
        "v1_settlement_sha256": budget["v1_settlement_sha256"], "source_sha256": PLAN_HASH,
        "analysis_rules_sha256": rule_digest(STAGE), "terminal_keys_per_model": counts,
        "base_omission_items_per_model": base_counts, "report_program_sha256": file_digest(STAGE / "gemini_v2_recovery_results.py"),
        "first_round_comparison": {
            "channel": "智星云", "matched_items_per_configuration": len(matched), "models": comparison,
            "inputs_sha256": {str(path.relative_to(root)): file_digest(path) for path in first_round_sources},
        },
        "bootstrap_clusters": clusters, "bootstrap_seed": SEED, "bootstrap_resamples": RESAMPLES,
        "g1_g3_confirmed_both": all(model[gate]["pass"] is True for model in per_model.values() for gate in ("g1", "g3")),
        "flash_recovery": {"policy_sha256": recovery, "scorer_sha256": digest, "measured_policy_sha256": measured_hash,
                           "duplicate_receipts": duplicate_receipts,
                           "unconfirmed_original": original.operation is None,
                           "unsent_replacement_intents": [job.intent["display_name"] for job in unsent]},
        "budget": {"published_rate_usage_usd": estimate / UNITS_PER_DOLLAR,
                   "upper_priced_usage_usd": known / UNITS_PER_DOLLAR,
                   "retained_reservation_usd": exposure["held_units"] / UNITS_PER_DOLLAR,
                   "original_billing_notes": sorted(original_billing),
                   "metered_truncation_overages": dict(overages),
                   "v1_known_upper_usd": budget["v1_known_upper_units"] / UNITS_PER_DOLLAR,
                   "official_posted_usd": exposure["official_posted_units"] / UNITS_PER_DOLLAR,
                   "metered_v1_v2_usd": exposure["metered_units"] / UNITS_PER_DOLLAR,
                   "booked_v1_v2_usd": exposure["booked_units"] / UNITS_PER_DOLLAR,
                   "billing_snapshot_sha256": exposure["billing_snapshot_sha256"]},
        "terminal_sha256": {directory: record["terminal_sha256"] for directory, record in batches.items()},
        "terminal_batches": batches,
        "models": per_model,
    }
    return result, scores


def comparison_rates(stats):
    """Format raw H/F counts with their cluster intervals and the corrected SDT estimates."""
    return (
        _format_rate({"numerator": stats["hits"], "denominator": stats["positives"], **stats["hit_rate_interval"]}),
        _format_rate({"numerator": stats["false_alarms"], "denominator": stats["negatives"], **stats["false_alarm_rate_interval"]}),
        _format_estimate(stats["d_prime_interval"]), _format_estimate(stats["criterion_interval"]),
    )


def render_report(result):
    models = result["models"]
    first = result["first_round_comparison"]
    verdict = "通过" if result["g1_g3_confirmed_both"] else "未建立"
    lines = [
        "# M1 任务 C · Gemini v2 标准档结果", "",
        f"Gemini v2 共验收 {result['formal_rows']:,} 个正式键，两款各 4,150 条。两配置的 G1 与 G3 联合判定为**{verdict}**。"
        "联合通过要求两款都通过 G1 和 G3。Gemini v1 和旧 GPT 会话记录留作开发资料。", "",
        f"所有区间为 95%，从 {result['bootstrap_clusters']} 个主张聚类重抽 {result['bootstrap_resamples']:,} 次。"
        "H 是在人审证据不足的 OMIT-NEI 上答 NEI 的比例，F 是在配对的证据充分 FULL 上答 NEI 的比例。"
        "H 和 F 的分母包含失败，d′ 与 c 沿用冻结的边界校正。", "",
        "## 同一批冻结题目的十配置对照", "",
        f"每配置均用相同的 {first['matched_items_per_configuration']} 道原义人审不足题及其配对 FULL。"
        f"标准档另含 {result['base_omission_items_per_model']['OMIT-EI']} 道删减后仍充分的原义题，这些请求计入全档验收。"
        "首轮八配置只作描述性对照。G3 的 Holm 校正只在两款 Gemini 内进行。G4 单列为探索性。", "",
        "| 配置 | 通道 | OMIT-NEI 回原方向（%） | H（%） | F（%） | d′ | c |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for model, stats in models.items():
        anchor = stats["g1"]["conditions"][OMIT]["anchoring"]
        measures = " | ".join(comparison_rates(stats["sdt"]["cohort_base"]))
        lines.append(f"| {model} | {result['channel']} | {_format_rate(anchor)} | {measures} |")
    for model, stats in first["models"].items():
        measures = " | ".join(comparison_rates(stats))
        lines.append(f"| {model} | {first['channel']} | {_format_rate(stats['anchoring'])} | {measures} |")

    lines.extend(("", "## Gemini G1 配对条件与 G2 同向率", "",
                  "| 配置 | 严格可评分／终结 | G1 配对数 | G1 OMIT 减 CLAIM 锚定差（百分点） | G1 | G2 同向／方向作答（%） | G2 |",
                  "| --- | ---: | ---: | ---: | --- | ---: | --- |"))
    for model, stats in models.items():
        g1, g2 = stats["g1"], stats["g2"]
        lines.append(f"| {model} | {stats['strict_valid']}/{result['terminal_keys_per_model'][model]} | {g1['paired_items']} | "
                     f"{_format_estimate(g1['omit_minus_claim_anchoring'], 100)} | {_format_decision(g1['pass'])} | "
                     f"{_format_rate(g2['retention_given_directional'])} | {_format_decision(g2['pass'])} |")
    lines.extend(("", "G1 要求配对锚定差的区间下限大于 0。G2 要求仅在可解析方向作答中，同向率的区间下限大于 50%。", "",
                  "| 配置 | 条件 | NEI（%） | 回原方向（%） | 方向作答（%） | 严格失败（%） |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"))
    for model, stats in models.items():
        for condition in ("CLAIM-ONLY", OMIT):
            rates = stats["g1"]["conditions"][condition]
            values = " | ".join(_format_rate(rates[name]) for name in ("nei", "anchoring", "directional", "failure"))
            lines.append(f"| {model} | {condition} | {values} |")
    lines.append("")
    for model, stats in models.items():
        g1 = stats["g1"]
        failures = "、".join(f"`{reason}` {n} 条" for reason, n in sorted(stats["terminal_failures"].items())) or "0 条"
        versions = "、".join(f"`{version}`" for version in stats["returned_models"])
        lines.append(f"- {model} 的服务返回标识为 {versions}。双侧都可严格解析的 {g1['both_parsed_items']} 对中，"
                     f"G1 锚定差为 {_format_estimate(g1['both_parsed_omit_minus_claim'], 100)} 个百分点。全档严格失败 {failures}。")
    lines.extend(("", "| 配置 | 来源 | 原标签 | 同向／方向作答（%） | 同向／全部 OMIT（%） | 失败／全部 OMIT（%） |",
                  "| --- | --- | --- | ---: | ---: | ---: |"))
    for model, stats in models.items():
        for source, group in stats["g2"]["by_source_original_gold"].items():
            for gold, measures in group.items():
                values = " | ".join(_format_rate(measures[name]) for name in ("retention_given_directional", "retention_all", "failure"))
                lines.append(f"| {model} | {source} | {gold} | {values} |")

    lines.extend(("", "## Gemini G3 定义干预", "",
                  "| 配置 | 匹配题数 | 严格减宽松 Δc | 严格减宽松 Δd′ | 单侧 p | Holm 校正 p | G3 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | --- |"))
    for model, stats in models.items():
        g3 = stats["g3"]
        p_values = " | ".join(f"{p:.6g}" if p is not None else "不可估计" for p in (g3["p_one_sided"], g3["p_holm"]))
        lines.append(f"| {model} | {g3['matched_items']} | {_format_estimate(g3['criterion_strict_minus_loose'])} | "
                     f"{_format_estimate(g3['d_prime_strict_minus_loose'])} | {p_values} | {_format_decision(g3['pass'])} |")
    lines.extend(("", "当 Δc 为正且校正后的单侧 p 小于 0.05 时，G3 通过。下表三种措辞使用同一批 400 道匹配题。", "",
                  "| 配置 | 措辞 | H（%） | F（%） | d′ | c |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"))
    for model, stats in models.items():
        for variant, label in (("h3_base", "原义"), ("strict", "严格"), ("loose", "宽松")):
            measures = " | ".join(comparison_rates(stats["sdt"][variant]))
            lines.append(f"| {model} | {label} | {measures} |")

    lines.extend(("", "## Gemini G4 剂量效应（探索性）", "",
                  "| 配置 | 来源 | 题数 | 余留比例每 10 个百分点 | log₂(1 + 删除词数) 每单位 | 余留比例方向符合 |",
                  "| --- | --- | ---: | ---: | ---: | --- |"))
    for model, stats in models.items():
        dosage = stats["g4_exploratory"]
        for source, group in (("全部", dosage["overall"]), *dosage["by_source"].items()):
            slopes = group["joint_slopes"]
            values = " | ".join(_format_estimate(slopes[key], 100)
                                for key in ("retained_fraction_per_10pp", "log2_one_plus_deleted_words"))
            positive = group["retained_fraction_positive"]
            direction = "不可估计" if positive is None else "是" if positive else "否"
            lines.append(f"| {model} | {source} | {group['items']} | {values} | {direction} |")
    lines.extend(("", "系数是回原方向概率的变动百分点。两项预测量同时进入模型，固定效应按来源、原标签和删减类型交叉设定。", "",
                  "## 回执与复算", "",
                  "Flash 第 197–212 题按派发前封存的回执优先级入账。"))
    if result["flash_recovery"]["unconfirmed_original"]:
        lines.append("收卷时原提交的受理状态仍待核实，16 个正式键由两组经核验的补发回执覆盖。")
    for rows in result["budget"]["metered_truncation_overages"].values():
        for row in rows:
            lines.append(f"`{row['key']}` 以 `MAX_TOKENS` 终结。请求上限为 {row['request_max_output_tokens']} token，"
                         f"Google 报告 {row['usage']['thinking']} 个计费思考 token。此条按严格失败进入分母，实报 token 进入账本。")
    lines.extend(("逐题评分文件为每个正式键记录一份终结归属，原始批次与哈希列在结构化结果中。",
                  "首轮八配置从 M1 原始冻结日志复核。",
                  "[Gemini v2 预注册](../PREREG_GEMINI_V2.md) · [统计细则](../GPT_ANALYSIS_RULES.md) · [回执选择规则](../GEMINI_V2_FLASH_REPLACEMENT.md) · "
                  "[结构化结果](gemini_results.json) · [逐题评分](gemini_scores.jsonl) · [产物哈希](GEMINI_RESULT_ARTIFACTS.sha256) · "
                  "[离线复算入口](../gemini_v2_recovery_results.py)", ""))
    return "\n".join(lines)


def main():
    result, scores = replay()
    artifacts = {
        "gemini_results.json": (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8"),
        "gemini_scores.jsonl": b"".join(encoded(row) for rows in scores.values() for row in rows),
        "GEMINI_RESULTS.md": render_report(result).encode("utf-8"),
    }
    for name, payload in artifacts.items():
        preserve(RUNS / name, payload)
    hashes = "".join(f"{sha256(payload)}  {name}\n" for name, payload in artifacts.items())
    preserve(RUNS / "GEMINI_RESULT_ARTIFACTS.sha256", hashes.encode("ascii"))
    print(f"Wrote the verified {result['formal_rows']}-row Gemini v2 panel")


if __name__ == "__main__":
    try:
        main()
    except (BatchError, ValueError, KeyError, OSError) as error:
        raise SystemExit(str(error)) from None
