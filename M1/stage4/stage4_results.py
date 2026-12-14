"""Reproduce the Stage 4 report once all frozen formal keys have scored receipts."""

import argparse
from collections import Counter
from itertools import chain
import json
from pathlib import Path

from formal_plan import C_DIR, GEMINI, H3_STATES, build, index, summarize
from select_items import ROOT, STAGE, digest, jsonl, write_once
from m1_reproduce import SHARDS, verify_inputs
from m1_score import META
from m1_zroc_data import _verify_original_scores
from stage4_statistics import OUTPUTS, analyze_d2, analyze_d3, analyze_e


def verify_seal(path, base=ROOT):
    for line in path.read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        if digest((base / name).read_bytes()) != expected:
            raise ValueError(f"An offline input did not match its stored digest: {name}")


def checked_row(actual, planned):
    if any(actual.get(k) != planned[k] for k in META):
        raise ValueError(f"Scoring metadata differs from the frozen request {planned['request_id']}")
    if (actual["verdict"] not in OUTPUTS or (actual["failure_reason"] is None) != (actual["verdict"] is not None)):
        raise ValueError(f"Bad verdict or terminal failure for {planned['request_id']}")
    return actual


def historical_domestic(h3_ids):
    freeze, manifest = verify_inputs(ROOT)
    for block in ("main", "h3"):
        selected = {}
        for shard in SHARDS[block]:
            selected[shard] = {r["request_id"]: {k: r[k] for k in META} for r in jsonl(ROOT / f"plans/{shard}.jsonl")
                               if r["repeat"] == 0 and (r["condition"] == "NATURAL"
                                  or r["item_id"] in h3_ids and r["condition"] in H3_STATES)}
        planned = dict(chain.from_iterable(pairs.items() for pairs in selected.values()))
        path = ROOT / f"reproduced/{block}.scored.jsonl"
        accepted = index((checked_row(r, planned[r["request_id"]]) for r in jsonl(path) if r["request_id"] in planned),
                         lambda r: r["request_id"])
        if set(accepted) != set(planned):
            raise ValueError(f"Historical comparator is incomplete in {block}")
        _verify_original_scores(ROOT, manifest, freeze, selected,
                                {k: (r["verdict"], r["failure_reason"]) for k, r in accepted.items()})
        for row in accepted.values():
            yield {**row, "block": "D2" if row["condition"] == "NATURAL" else "E", "cohort_origin": "first_round"}


def historical_gemini(h3_ids):
    folder = ROOT / C_DIR / "gemini_standard_v2"
    verify_seal(folder / "GEMINI_RESULT_ARTIFACTS.sha256", folder)
    rows = [row for row in jsonl(folder / "gemini_scores.jsonl") if row["item_id"] in h3_ids and row["condition"] in H3_STATES]
    digests = {name: digest((folder / name).read_bytes()) for name in {r["terminal_path"] for r in rows}}
    cells = index(rows, lambda r: (r["model"], r["item_id"], r["condition"], r["prompt_variant"]))
    expected = {(model, identifier, condition, v) for model in GEMINI for identifier in h3_ids for condition in H3_STATES
                for v in ("base", "strict", "loose")}
    if set(cells) != expected or any(digests[row["terminal_path"]] != row["terminal_sha256"] for row in rows):
        raise ValueError("Task C v2 H3 baseline is incomplete or an accepted raw reply changed")
    return [{**row, "block": "E", "cohort_origin": "task_c_v2"} for row in rows]


def collect(score_path):
    verify_seal(STAGE / "STAGE4_RULES.sha256")
    plan = json.loads((STAGE / "FORMAL_PLAN.json").read_bytes())
    scores = index(jsonl(score_path), lambda row: row["request_id"])
    if len(scores) != plan["total_new_calls"]:
        raise ValueError(f"Full formal coverage is required ({len(scores)} of {plan['total_new_calls']} keys)")
    rows = []
    for model, compiled in build():
        if summarize(compiled) != plan["models"][model]:
            raise ValueError("Recreated formal plan differs from its frozen digest")
        for request in compiled:
            key = request["request_id"]
            if key not in scores:
                raise ValueError(f"No accepted formal score for {key}")
            rows.append({**checked_row(scores.pop(key), request), "cohort_origin": "stage4"})
    if scores:
        raise ValueError("Submitted formal scores include keys outside the sealed plan")
    h3_ids = {row["item_id"] for row in rows if row["block"] == "E"}
    history = [*historical_domestic(h3_ids), *historical_gemini(h3_ids)]
    models = tuple(plan["models"])
    return rows, history, models


def number(value, *, rate=False):
    if value is None:
        return "不可估"
    return f"{100 * value:.2f} pp" if rate else f"{value:.3f}"


def report_interval(stat, *, rate=False):
    value = number(stat["estimate"], rate=rate)
    lo, hi = stat["interval"] or (None, None)
    return f"{value} [{number(lo, rate=rate)}, {number(hi, rate=rate)}]"


def counted_rate(stat):
    return f"{stat['numerator']}/{stat['denominator']} · {stat['estimate']:.2%}"


def format_gate(passed):
    return "通过" if passed else "未通过"


def render(result):
    d2, d3, e = result["D2"], result["D3"], result["E"]
    phrasing = ("同一批主张和证据采用 FEVER 与 AVeriTeC 的定义引文时，NEI 工作点的差异达到预设门槛。"
                "这两套评测定义下的 NEI 得分不可直接比较。" if e["E-b_passed"] else
                "现有两条原生定义的差异未达到预设门槛，定义松紧的适用范围以 D-a 与 E-a 的逐模型判定为准。")
    lines = ["# M1 第四阶段结果", "", phrasing, "", "## D · 数据集广度与证据条件", "",
             "D2 各条件有 1,800 道自然题，D-b 比较其中 600 道原生 NEI。D3 有 600 道新主张，删后不足按构造，未经逐条人审。", "",
             "| 模型 | D-a ΔH_nat | D-a ΔF_nat | 双方向一致 | D-a | D-b 只给主张减证据 | D-b | D-c 删后减只给主张 | D-c |",
             "| --- | --- | --- | ---: | --- | --- | --- | --- | --- |"]
    for model, row in d2["models"].items():
        model_d3 = d3[model]
        stats = row["effects"]
        first = [report_interval(stats[k], rate=True) for k in ("H_strict_minus_loose", "F_strict_minus_loose")]
        second = report_interval(stats["H_claim_only_minus_evidence"], rate=True)
        third = report_interval(model_d3["groups"]["pooled"]["difference"], rate=True)
        lines.append(f"| {model} | {' | '.join(first)} | {len(row['coherent_sources'])}/6 | {format_gate(row['D-a'])} | "
                     f"{second} | {format_gate(row['D-b'])} | {third} | {format_gate(model_d3['D-c'])} |")
    lines.extend(("", "D3 的混合噪声敏感性以 M1 的 692/2,816 为参照，逐模型范围及 D-b 的实际方向变化与失败均在附表数据。", ""))
    for metric, item in d2["rank_reversals"].items():
        f = item['fraction']
        lo, hi = f['interval']
        lines.append(f"- {metric} 严格与宽松之间 {item['reversed_pairs']}/{item['pairs']} 对逆序，{item['pairs_tied_in_either_condition']} 对在至少一条定义下同分。逆序比例为 {f['estimate']:.2%} [{lo:.2%}, {hi:.2%}]。")
        for condition in ("strict", "loose"):
            ordered = sorted(item["model_scores"].items(), key=lambda pair: -pair[1][condition]["estimate"])
            scores = "、".join(f"{model} ({values[condition]['estimate']:.3f})" for model, values in ordered)
            lines.append(f"  - {'严格' if condition == 'strict' else '宽松'}排序为 {scores}。")
    lines.extend(("", "## E · 定义写法", "",
                  f"原生定义达到差异门槛的模型为 **{e['E-b_models_meeting_threshold']}/10**，合并判定为 **{'有差别' if e['E-b_passed'] else '未见差别'}**。各工作点有 400 公认不足及 400 公认有方向题。", "",
                  "| 模型 | E-a Δc | Holm p | E-a | E-b 原生 ΔH | E-b 原生 ΔF | H 门槛 | 双正态 A_z | H 于 F=0.05 |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"))
    for model, row in e["models"].items():
        a, b = row["E-a"], row["E-b"]
        fit = row["ROC_fits"]["raw_common"]
        native = [report_interval(b["native1_minus_native2"][k], rate=True) for k in ("H", "F")]
        h_std = report_interval(fit["standardized_H"]) + ("（外推）" if fit["target_extrapolated"] else "")
        auc = report_interval(fit["a_z"]) + ("（拟合不稳）" if not fit["stable"] else "")
        lines.append(f"| {model} | {report_interval(a['delta_c'])} | {number(a['p_holm'])} | {format_gate(a['passed'])} | "
                     f"{' | '.join(native)} | {format_gate(b['model_threshold_met'])} | {auc} | {h_std} |")
    lines.extend(("", "### 各定义的工作点", "",
                  "模型内校准使用该模型的共享斜率。预测稀疏与观察稀疏分别标记。", "",
                  "| 模型 | 定义 | F | H | 共享斜率 A_z | H 于 F=0.05 | 稀疏标记 |",
                  "| --- | --- | --- | --- | --- | --- | --- |"))
    for model, row in e["models"].items():
        fit = row["ROC_fits"]["raw_common"]
        for definition, point in row["definition_working_points"].items():
            calibration = fit["shared_slope_points"].get(definition)
            az = report_interval(calibration["A_z"]) if calibration else "—"
            norm = report_interval(calibration["H_at_target_F"]) if calibration else "—"
            sparse = [v for k, v in (("predicted_sparse_F", "预测"), ("observed_sparse_F", "观察")) if point[k]]
            lines.append(f"| {model} | {definition} | {counted_rate(point['F'])} | {counted_rate(point['H'])} | "
                         f"{az} | {norm} | {'、'.join(sparse) or '—'} |")
    lines.extend(("", "历史首轮与任务 C v2 的复用分母在附表单列。两个通道分别使用 JSON object 与 JSON MIME，推理配置和返回标识的核验能力也不同。", "",
                  "[逐定义工作点、按来源差异和敏感性](STAGE4_RESULTS.json) · [D1 首轮原义自然题](D1_RESULTS.md) · [冻结规则](PREREG_STAGE4.md)", ""))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="complete JSONL replay from the accepted formal terminal receipts")
    args = parser.parse_args()
    rows, historical, models = collect(args.scores)
    pilot_json = json.loads((STAGE / "PILOT_RESULTS.json").read_bytes())
    all_rows = rows + historical
    result = {"formal_new_keys": len(rows), "counts_by_cohort_and_block": dict(Counter(
        f"{r['cohort_origin']}:{r['block']}" for r in all_rows)), "formal_scores_sha256": digest(args.scores.read_bytes()),
        "D2": analyze_d2([r for r in all_rows if r["block"] == "D2"], models),
        "D3": analyze_d3([r for r in rows if r["block"] == "D3"], models),
        "E": analyze_e([r for r in all_rows if r["block"] == "E"], models, pilot_json["groups"])}
    write_once(STAGE / "STAGE4_RESULTS.json", (json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode())
    write_once(STAGE / "STAGE4_REPORT.md", render(result).encode())


if __name__ == "__main__":
    main()
