"""Render the completed isolated Codex pilot quota report without inference."""

from datetime import datetime, timedelta, timezone
from statistics import median

from gpt_cli import GateError, TIERS, frozen_plan, sha256
from gpt_codex_legacy import write_once
from gpt_codex_quota import WEEK_MINUTES, WEEK_STOP_PERCENT
from gpt_codex_standard import MODELS, STAGE, activation, artifact, pilot_qualification_complete, read_state


REPORT = "GPT_CODEX_TERRA_PILOT_REPORT.md"
STANDARD_REQUESTS = TIERS["standard"] * len(MODELS)
BEIJING = timezone(timedelta(hours=8))


def total_tokens(outcome):
    usage = outcome.get("token_usage")
    total = usage.get("total") if isinstance(usage, dict) else None
    count = total.get("totalTokens") if isinstance(total, dict) else None
    return count if type(count) is int and count >= 0 else None


def quota_summary(outcomes, *, full_pilot=True):
    snapshots = [outcome.get(phase) for outcome in outcomes for phase in ("quota_before", "quota_after")]
    valid = [snap for snap in snapshots if isinstance(snap, dict) and snap.get("plan") == "pro"
             and snap.get("mins") == WEEK_MINUTES and type(snap.get("reset")) is int
             and type(snap.get("used")) is int and 0 <= snap["used"] <= 100]
    summary = [f"账本保存了 {len(valid)}/{len(snapshots)} 个有效账号周用量读数。每题前后读取整数百分比。该读数涵盖同账号同期活动，无法据此拆出逐条或分模型的套餐用量。"]
    resets = {snap["reset"] for snap in valid}
    if len(valid) != len(snapshots) or len(resets) != 1:
        summary.append("用量读数缺失或跨越不同周窗口，无法从本次试点给出阶段用量的可比外推。")
        return summary
    start, end = valid[0]["used"], valid[-1]["used"]
    reset = datetime.fromtimestamp(resets.pop(), BEIJING).isoformat(timespec="seconds")
    summary.append(f"试点开始前为 **{start}%**，最后一题结束后为 **{end}%**。两次读数的窗口重置时间均为北京时间 `{reset}`。")
    if not full_pilot:
        summary.append("本次部署仅以开发集首对题作为换模与通道核验。这个样本不用于估算正式档的套餐消耗。")
        return summary
    change = end - start
    monotone = all(a["used"] <= b["used"] for a, b in zip(valid, valid[1:]))
    if change <= 0 or not monotone:
        summary.append("整数读数未显示单调的正增量，8,300 条的套餐用量无法据此估计。")
        return summary
    weekly = change / 100 * STANDARD_REQUESTS / len(outcomes)
    summary.append(
        f"按账号整数读数线性放大，8,300 条对应 **约 {weekly:.2f} 份完整周额度**。"
        f"正式派发按单题前测达到 {WEEK_STOP_PERCENT}% 暂停，此粗估保留整数读数的舍入误差及同账号其他用量。"
    )
    return summary


def render(stage=STAGE):
    plan, plan_hash = frozen_plan("pilot", stage)
    binding = activation(stage, "pilot", plan_hash)
    filename = artifact("pilot", "JOURNAL.jsonl")
    journal = (stage / filename).read_bytes()
    _, eligible, incomplete, _, blocked = read_state(journal, plan, binding, stage)
    if incomplete or blocked or not pilot_qualification_complete(eligible):
        raise GateError("report requires the first development pair to pass audit")
    outcomes = [entry["result"] for entry in eligible.values()]
    lines = [
        "# M1 任务 B · Terra 通道开发试点用量", "",
        f"{len(outcomes)} 条冻结开发题均完成逐题回执审计。按指定配置汇报。通道缺少可靠的逐条服务端模型字段。",
        "", "| 指定模型 | 推理强度 | 完成 | 有 token 读数 | 总 token 合计 | 每题总 token 中位数 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for model, effort in MODELS.items():
        subset = [outcome for outcome in outcomes if outcome["requested_model"] == model]
        tokens = [count for outcome in subset if (count := total_tokens(outcome)) is not None]
        total = f"{sum(tokens):,}" if tokens else "—"
        middle = f"{median(tokens):,}" if tokens else "—"
        lines.append(f"| `{model}` | `{effort}` | {len(subset)} | {len(tokens)} | {total} | {middle} |")
    lines.extend(["", "## 账号周用量", ""])
    for paragraph in quota_summary(outcomes, full_pilot=len(outcomes) == len(plan) * len(MODELS)):
        lines.extend((paragraph, ""))
    lines.extend((f"试点账本 SHA-256 为 `{sha256(journal)}`。 [原始试点账本]({filename})", ""))
    return "\n".join(lines)


if __name__ == "__main__":
    write_once(STAGE / REPORT, render().encode("utf-8"))
