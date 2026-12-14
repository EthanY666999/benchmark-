"""Create the preapproval brief and seal Stage 4 outputs after the dev pilot."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
import json

from select_items import ROOT, STAGE, digest, write_once
from stage4_results import verify_seal


APPROVAL_FILES = (
    "STAGE4_RULES.sha256", "PREREG_STAGE4.md", "FORMAL_PLAN.json", "DATA_AUDIT.md", "DATA_SELECTION.sha256",
    "PILOT_PLAN_MANIFEST.sha256", "PILOT_MARKET_AMENDMENT.sha256", "PILOT_READ_RECOVERY.sha256",
    "PILOT_RESULTS.md", "PILOT_RESULTS.json", "D3_BLIND_AUDIT_100.sha256",
    "stage4_budget.py", "STAGE4_BUDGET.json", "STAGE4_BUDGET.md", "STAGE4_APPROVAL_BRIEF.md",
    "stage4_statistics.py", "stage4_results.py", "test_stage4_statistics.py", "stage4_review.py",
)


def read(name):
    return json.loads((STAGE / name).read_bytes())


def render(pilot, budget):
    rows = defaultdict(list)
    for row in pilot["groups"]:
        rows[row["model"]].append(row)
    result = read("D1_RESULTS.json")["by_source"]
    sample_bounds = {}
    for measure in ("H_nat", "F_nat"):
        values = [stats[measure]["estimate"] for models in result.values() for stats in models.values()]
        sample_bounds[measure] = f"{min(values):.1%}–{max(values):.1%}"
    totals, caps = budget["totals"], budget["suggested_caps"]
    lines = ["# M1 第四阶段 · 正式运行审批说明", "",
             "## 已完成", "",
             f"D1 离线复算 900 道首轮原义自然题、8 个配置的 7,200 条回执。跨数据集和模型的描述范围为 `H_nat` {sample_bounds['H_nat']}，`F_nat` {sample_bounds['F_nat']}。D2 冻结 SciFact、HealthVer、Check-COVID，加原有三组后共 1,800 题，每组 300 题且三标签等量。D3 冻结 SciFact 和 FEVER 各 300 题，删后不足按构造。E 的四条新定义在试跑前封存。", "",
             f"开发试跑 1,200 条，智星云官方 key 账面共增加 **¥{Decimal(pilot['key_scoped_delta_cny']):.6f}**。", "",
             "| 低价配置 | 严格 JSON 通过 | E 严格二的 FULL 虚报 | E 宽松二的 FULL 虚报 |", "| --- | ---: | ---: | ---: |"]
    failure_counts = Counter()
    for model, group in rows.items():
        scores = {r["definition"]: r for r in group if r["task"] == "E-PILOT" and r["condition"] == "FULL"}
        strict = sum(r["strict"] for r in group)
        count = sum(r["count"] for r in group)
        for row in group:
            failure_counts.update(row["failures"])
        flash = [f"{scores[v]['false_alarms']}/{scores[v]['directional_gold']}" for v in ("strict_2", "loose_2")]
        lines.append(f"| {model} | {strict}/{count} | {' | '.join(flash)} |")
    failures = "、".join(f"{name} {count} 条" for name, count in sorted(failure_counts.items())) or "0 条"
    lines.extend(("", f"严格评分失败为 {failures}。试跑的虚报分母只有 20，稀疏率只做开发诊断，定义及门槛保持事先封存的版本。", "",
                  "## 申请放行的正式实验", "",
                  "| 通道 | 新调用 | 费用预测 | 建议独立上限 |", "| --- | ---: | ---: | ---: |",
                  f"| 智星云 8 配置 | 90,400 | ¥{Decimal(totals['CNY']):.2f} | ¥{caps['CNY']} |",
                  f"| Gemini 3.8 Flash、4 Neon | 24,400 | ${Decimal(totals['USD_through_2026']):.2f}，跨年价 ${Decimal(totals['USD_starting_2027']):.2f} | ${caps['USD']} |", "",
                  f"试跑最后一次读取的智星云 key 余额为 ¥{Decimal(budget['pilot_bill']['end']['balance_cny']):.2f}。正式运行仍以每批最新读数为准。智星云先跑。Gemini 接在本模型的任务 C 之后，第四阶段费用单列。每批核对余额或额度，需覆盖该批预测预留的 1.2 倍，重试与未结算请求计入相应阶段。", "",
                  "HealthVer 与 Check-COVID 领域有重叠。D3 报告同时给构造噪声敏感性，E-b 的结果决定论文能否写到现有评测之间的可比性。", "",
                  "请确认是否按表中两项上限启动 114,800 个正式新请求。", "",
                  "[数据和许可](DATA_AUDIT.md) · [试跑明细](PILOT_RESULTS.md) · [逐模型预算](STAGE4_BUDGET.md) · [预注册](PREREG_STAGE4.md) · [可选的 D3 人工抽查](D3_BLIND_AUDIT_100.md)", ""))
    return "\n".join(lines)


def main():
    for name in ("STAGE4_RULES.sha256", "PILOT_MARKET_AMENDMENT.sha256", "PILOT_READ_RECOVERY.sha256"):
        verify_seal(STAGE / name)
    for name in ("DEFINITIONS.sha256", "D3_BLIND_AUDIT_100.sha256"):
        verify_seal(STAGE / name, STAGE)
    pilot, budget, plan = (read(name) for name in ("PILOT_RESULTS.json", "STAGE4_BUDGET.json", "FORMAL_PLAN.json"))
    if Decimal(pilot["key_scoped_delta_cny"]) != Decimal(budget["pilot_bill"]["cny_delta"]):
        raise ValueError("Pilot results and actual quota ledger do not agree")
    if sum(row["count"] for row in pilot["groups"]) != 1200 or plan["total_new_calls"] != 114_800:
        raise ValueError("The requested pilot or formal panel is incomplete")
    brief = render(pilot, budget).encode()
    write_once(STAGE / "STAGE4_APPROVAL_BRIEF.md", brief)
    manifest = "".join(f"{digest((STAGE / name).read_bytes())}  stage4/{name}\n" for name in APPROVAL_FILES).encode()
    write_once(STAGE / "STAGE4_APPROVAL.sha256", manifest)
    verify_seal(STAGE / "STAGE4_APPROVAL.sha256")
    sha = digest(manifest)
    decisions = ROOT / "DECISIONS.md"
    if sha not in decisions.read_text():
        stamp = datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")
        with decisions.open("a", encoding="utf-8") as log:
            log.write(f"\n### {stamp} · 第四阶段开发回执验收及正式开跑审批封存\n\n"
                      f"1,200 条开发键已终结。逐配置正式费用按回执和公开价更新。审批说明 `stage4/STAGE4_APPROVAL_BRIEF.md`，"
                      f"预注册及预算清单 `stage4/STAGE4_APPROVAL.sha256`，清单 SHA-256 `{sha}`。等待用户对正式阶段和独立预算上限放行。\n")
    print(sha)


if __name__ == "__main__":
    main()
