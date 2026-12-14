"""Estimate Stage 4 per-model spend from frozen request sizes and local billing evidence."""

from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
import json

from formal_plan import C_DIR, CANDIDATE, GEMINI
from m1_cost import MILLION, amount, journal_attempts, quote_attempt, tariff_tier, usage_tokens
from m1_run import sha256
from select_items import ROOT, STAGE, jsonl, write_once


HEADROOM = Decimal("1.5")
BATCH_MARGIN = Decimal("1.2")
WEEKDAY_PEAK = datetime(2026, 12, 14, 2, tzinfo=timezone.utc)
GEMINI_CHECKPOINT = C_DIR + "gemini_standard_v2/measured_batches/final_checkpoint.json"
GEMINI_RATES = {
    GEMINI[0]: {"through_2026": ("0.375", "1.875"), "starting_2027": ("0.75", "3.75")},
    GEMINI[1]: {"through_2026": ("1.50", "7.50"), "starting_2027": ("1.50", "7.50")},
}


def info(path):
    return json.loads((ROOT / path).read_bytes())


def message_bytes(row):
    return sum(len(msg["content"].encode()) for msg in row["messages"])


def add_usage(group, input_tokens, output_tokens, byte_length, historical_cost=None):
    group["attempts"] += 1
    if input_tokens is not None and output_tokens is not None:
        group["measured"] += 1
        group["sample_bytes"] += byte_length
        group["input_tokens"] += input_tokens
        group["billable_output_tokens"] += output_tokens
    if historical_cost is not None:
        group["listed_price_actual_tokens_cny"] += Decimal(historical_cost)


def by_journal(plans, catalog):
    samples = defaultdict(lambda: defaultdict(int))
    for plan, journal, source in plans:
        rows = {row["request_id"]: row for row in jsonl(ROOT / plan)}
        for _, event in journal_attempts([ROOT / journal]):
            row = rows[event["request_id"]]
            if event["requested_model"] != row["model"]:
                raise ValueError(f"Usage/model mismatch in {journal}")
            if source == "first_round_main":
                task = "D2" if row["condition"] == "NATURAL" else "D3"
            else:
                task = {"D2-PILOT": "D2", "E-PILOT": "E"}.get(row["block"], "E")
            usage = usage_tokens(event.get("usage") or {})
            quoted = quote_attempt(event, catalog)["estimated_cost_cny"]
            add_usage(samples[row["model"], task, source], usage["prompt"], usage["completion"], message_bytes(row), quoted)
    return samples


def summarize_pilot_billing(manifest):
    billing_path = STAGE / "pilot_run/billing.jsonl"
    events = list(jsonl(billing_path))
    start = next(e["ledger"] for e in events if e["event"] == "pilot_start")
    before = {e["plan"]: e["ledger"] for e in events if e["event"] == "batch_admission"}
    after = {e["plan"]: e for e in events if e["event"] == "batch_terminal"}
    expected = {b["path"] for b in manifest["batches"]}
    if set(before) != expected or set(after) != expected or len(events) != 1 + 2 * len(expected):
        raise ValueError("A complete pilot budget ledger is required")
    changes = defaultdict(Decimal)
    entries = []
    for batch in manifest["batches"]:
        key = batch["path"]
        relative = "stage4/pilot_run/" + key.removeprefix("pilot_plans/").removesuffix(".jsonl") + ".journal.jsonl"
        if sha256((ROOT / relative).read_bytes()) != after[key]["journal_sha256"]:
            raise ValueError(f"Pilot usage journal differs from the terminal audit hash: {relative}")
        entries.append(("stage4/" + key, relative, "stage4_pilot"))
        end = after[key]["ledger"]
        if end["quota_per_cny"] != before[key]["quota_per_cny"]:
            raise ValueError("Provider quota conversion changed between the batch reads")
        change = Decimal(end["used_quota"] - before[key]["used_quota"]) / end["quota_per_cny"]
        if change < 0:
            raise ValueError("Provider quota counter decreased in a completed batch")
        changes[batch["model"]] += change
    end = events[-1]["ledger"]
    whole = Decimal(end["used_quota"] - start["used_quota"]) / start["quota_per_cny"]
    return entries, {"start": start, "end": end, "cny_delta": amount(whole),
                     "cny_during_model_batches": {m: amount(v) for m, v in changes.items()},
                     "cny_between_measured_batches": amount(whole - sum(changes.values())),
                     "ledger_sha256": sha256(billing_path.read_bytes())}


def gemini_sample():
    campaign = info(GEMINI_CHECKPOINT)
    scores = C_DIR + "gemini_standard_v2/gemini_scores.jsonl"
    source = {row["request_id"]: row for row in jsonl(ROOT / CANDIDATE)}
    summaries = defaultdict(lambda: defaultdict(int))
    for row in jsonl(ROOT / scores):
        usage = row["usage"]
        add_usage(summaries[row["model"]], usage["input"], usage["answer"] + usage["thinking"],
                  message_bytes(source[row["candidate_request_id"]]))
    actuals = {}
    for model in GEMINI:
        summary = summaries[model]
        usable = [summary[k] for k in ("measured", "input_tokens", "billable_output_tokens")]
        if usable != campaign["metered_basis"][model] or usable[0] != 4150:
            raise ValueError(f"Mismatched Task C billed token basis for {model}")
        price_in, price_out = map(Decimal, GEMINI_RATES[model]["through_2026"])
        actuals[model] = amount((usable[1] * price_in + usable[2] * price_out) / MILLION)
    return summaries, {"v2_metered_cost_usd": actuals, "official_earlier_project_snapshot_usd":
                       amount(Decimal(campaign["official_posted_units"]) / 8_000_000),
                       "checkpoint_sha256": sha256((ROOT / GEMINI_CHECKPOINT).read_bytes()),
                       "scores_sha256": sha256((ROOT / scores).read_bytes())}


def projection(summary, count, byte_length, rates, *, rate_id):
    measured = summary["measured"]
    if not (measured and summary["sample_bytes"]):
        raise ValueError("No billed token baseline for this stage/model")
    projected_input = Decimal(summary["input_tokens"]) * byte_length / summary["sample_bytes"]
    projected_output = Decimal(summary["billable_output_tokens"]) * count / measured
    price_in, price_out = map(Decimal, rates)
    return {"calls": count, "formal_prompt_bytes": byte_length, "billing_sample": dict(summary), "price_basis": rate_id,
            "input_rate_per_million": amount(price_in), "output_rate_per_million": amount(price_out),
            "estimated_input_tokens": amount(projected_input), "estimated_billable_output_tokens": amount(projected_output),
            "estimate": amount((projected_input * price_in + projected_output * price_out) / MILLION)}


def spent_by_task(formal, catalog, domestic, gemini):
    models = {}
    for model, spec in formal["models"].items():
        tasks, year_2027 = {}, {}
        for task, count in spec["calls_by_task"].items():
            length = spec["message_bytes_by_task"][task]
            if model in GEMINI:
                price = GEMINI_RATES[model]
                tasks[task] = projection(gemini[model], count, length, price["through_2026"], rate_id="task_c_v2_batch_2026")
                year_2027[task] = projection(gemini[model], count, length, price["starting_2027"], rate_id="task_c_v2_batch_2027")
                continue
            sample = domestic[model, task, "stage4_pilot"]
            basis = "stage4_pilot"
            if not sample["measured"]:
                basis = "first_round_h3" if task == "E" else "first_round_main"
                sample = domestic[model, task, basis]
            tier = tariff_tier(catalog["models"][model], catalog, length // count, WEEKDAY_PEAK)
            rates = tier["rates_cny_per_million"]
            tasks[task] = projection(sample, count, length, (rates["input"], rates["output"]), rate_id=f"{basis}:{tier['id']}")
        estimate = sum(Decimal(t["estimate"]) for t in tasks.values())
        record = {"currency": "USD" if model in GEMINI else "CNY", "calls": spec["new_calls"], "by_task": tasks,
                  "estimate": amount(estimate), "per_call": amount(estimate / spec["new_calls"])}
        if year_2027:
            record["starting_2027"] = {"by_task": year_2027, "estimate": amount(sum(Decimal(t["estimate"]) for t in year_2027.values()))}
        models[model] = record
    return models


def round_cap(values):
    return amount((sum(map(Decimal, values)) * HEADROOM / 5).to_integral_value(rounding=ROUND_CEILING) * 5)


def render(result):
    lines = ["# 第四阶段逐模型正式费用预测", "",
             "输入按计费样本每字节 token 比率映射到冻结题面长度。输出用实测平均计费 token，含思考。智星云按适用工作日高峰费率、未享缓存优惠估价，三个低价模型的 D2 和 E 用开发试跑记录更新，其余用 M1 首轮计费 token。Gemini 用任务 C v2 的 8,300 条计费用量，分别列出跨年费率。", "",
             "| 模型 | 新请求 | D2 | D3 | E | 合计 | 每题 |", "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for model, row in result["models"].items():
        costs = [f"{Decimal(row['by_task'][task]['estimate']):.2f}" for task in ("D2", "D3", "E")]
        lines.append(f"| {model} | {row['calls']:,} | {' | '.join(costs)} | {Decimal(row['estimate']):.2f} {row['currency']} | {Decimal(row['per_call']):.6f} |")
    totals, caps = result["totals"], result["suggested_caps"]
    lines += ["", f"智星云合计约 **¥{Decimal(totals['CNY']):.2f}**，建议正式上限 **¥{caps['CNY']}**。",
              f"Gemini 按 2026 年价约 **${Decimal(totals['USD_through_2026']):.2f}**，按 2027 年价约 **${Decimal(totals['USD_starting_2027']):.2f}**，建议阶段四独立上限 **${caps['USD']}**。",
              "建议上限按较高费用场景乘 1.5 后向上取整至 5 个货币单位，包含结算差、输出变长及重试的余量。正式运行前使用实时可用余额或额度，每批需能覆盖预测预留的 1.2 倍。实际扣费与未入账款项、在途请求及不确定重试分别核算。", "",
              f"开发试跑的官方 key 档差额为 ¥{Decimal(result['pilot_bill']['cny_delta']):.6f}。逐模型的试跑账面差额按运行时段归属，项目或 key 级账单与按量估价分别留存。任务 C 的 Gemini v2 两款计量来自真实输入和输出 token，末次锁定的项目支出网页读数比用量账本早，可能未包括结算中的费用。任务 B 的 GPT 记录来自订阅开发试跑，未发现可用于正式费用预测的逐题付费 API 实际账单。", "",
              "[Google 官方 Batch 费率 · 3.8 Flash](https://aistudio.google.com/docs/pricing#gemini-3-8-flash) · [Google 官方 Batch 费率 · 4 Neon](https://aistudio.google.com/docs/pricing#gemini-4-neon) · [逐任务计费分子及复算输入](STAGE4_BUDGET.json)", ""]
    return "\n".join(lines)


def main():
    formal = info("stage4/FORMAL_PLAN.json")
    pilot, billing = summarize_pilot_billing(info("stage4/PILOT_PLAN_MANIFEST.json"))
    originals = [(f"plans/{block}.{shard}.jsonl", f"runs/{block}.{shard}.journal.jsonl", f"first_round_{block}")
                 for block in ("main", "h3") for shard in ("a", "b")]
    catalog = info("MODEL_PRICES.json")
    domestic = by_journal(originals + pilot, catalog)
    gemini, c_basis = gemini_sample()
    models = spent_by_task(formal, catalog, domestic, gemini)
    cost = {"CNY": [r["estimate"] for r in models.values() if r["currency"] == "CNY"],
            "USD_through_2026": [models[m]["estimate"] for m in GEMINI],
            "USD_starting_2027": [models[m]["starting_2027"]["estimate"] for m in GEMINI]}
    result = {"models": models, "totals": {k: amount(sum(map(Decimal, v))) for k, v in cost.items()},
              "suggested_caps": {"CNY": round_cap(cost["CNY"]), "USD": round_cap(cost["USD_starting_2027"])},
              "batch_available_to_reserved_margin": amount(BATCH_MARGIN), "budget_scenario_headroom": amount(HEADROOM),
              "tariff_observation_version": catalog["pricing_version"], "pilot_bill": billing, "task_c_basis": c_basis,
              "historical_journals_and_plans_sha256": {name: sha256((ROOT / name).read_bytes())
                                                       for plan, journal, _ in originals for name in (plan, journal)}}
    write_once(STAGE / "STAGE4_BUDGET.json", (json.dumps(result, default=str, indent=2, ensure_ascii=False) + "\n").encode())
    write_once(STAGE / "STAGE4_BUDGET.md", render(result).encode())
    print(result["totals"], result["suggested_caps"])


if __name__ == "__main__":
    main()
