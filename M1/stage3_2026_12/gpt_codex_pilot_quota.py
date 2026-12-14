"""Render the old-route token and subscription-usage review without inference."""

from datetime import datetime, timedelta, timezone
from math import ceil
from pathlib import Path
from statistics import median

from gpt_cli import objects, strict_loads
from gpt_codex_legacy import LOGS, PILOT, STAGE
from gpt_native_standard import JOURNAL, MODELS


ROOT_THREAD = "01a26f33-639a-7e43-821a-bf2da3819db3"
REPORT = "GPT_PILOT_QUOTA.md"
STANDARD_REQUESTS = 8_300
SESSION_FILES = Path.home() / ".codex/sessions/2026/12/14"
TOKEN_KEYS = ("inputTokens", "cachedInputTokens", "outputTokens", "reasoningOutputTokens", "totalTokens")
ROLLOUT_KEYS = ("input_tokens", "cached_input_tokens", "output_tokens", "reasoning_output_tokens", "total_tokens")


def token_counts(source, keys):
    counts = tuple(source[key] for key in keys)
    inp, cached, out, reasoning, total = counts
    if any(type(value) is not int or value < 0 for value in counts) or cached > inp or reasoning > out or inp + out != total:
        raise ValueError("unexpected token count relationships")
    return counts


def local_rollouts(wanted):
    found = {}
    for path in sorted(SESSION_FILES.glob("rollout-*.jsonl")):
        with path.open("rb") as stream:
            meta = strict_loads(stream.readline())["payload"]
            agent = meta.get("agent_path")
            if agent not in wanted or meta.get("parent_thread_id") != ROOT_THREAD:
                continue
            hits = []
            for line, raw in enumerate(stream, 2):
                payload = strict_loads(raw).get("payload", {})
                if payload.get("type") == "token_count" and payload.get("info"):
                    info = payload["info"]
                    if info["total_token_usage"] != info["last_token_usage"]:
                        raise ValueError(f"historical worker has multiple model responses: {agent}")
                    hits.append((line, token_counts(info["total_token_usage"], ROLLOUT_KEYS)))
        if agent in found or len(hits) != 1:
            raise ValueError(f"ambiguous token usage for historical worker {agent}")
        line, tokens = hits[0]
        found[agent] = (tokens, f"`{meta['id']}` · 本机会话事件 {line}")
    return found


def app_events(wanted):
    found = {}
    for path in sorted(LOGS.glob("*.app-events.jsonl")):
        for line, row in enumerate(objects(path.read_bytes()), 1):
            params = row["params"]
            agent = params.get("threadId")
            if agent not in wanted or row["method"] != "thread/tokenUsage/updated":
                continue
            usage = params["tokenUsage"]
            if agent in found or usage["total"] != usage["last"]:
                raise ValueError(f"ambiguous App Server token usage for worker {agent}")
            tokens = token_counts(usage["total"], TOKEN_KEYS)
            found[agent] = (tokens, f"[{path.name[:4]} · 事件 {line}](native_standard_batches/{path.name})")
    return found


def review():
    journals = {name: list(objects((STAGE / path).read_bytes()))
                for name, path in (("开发试点", PILOT), ("旧标准版", JOURNAL))}
    rows = [(name, row) for name, journal in journals.items()
            for row in journal if row["event"] == "finished"]
    paths = {row["agent"] for _, row in rows if row["agent"].startswith("/root/")}
    ids = {row["agent"] for _, row in rows} - paths
    usage = {**local_rollouts(paths), **app_events(ids)}
    if usage.keys() != paths | ids or len(usage) != len(rows):
        raise ValueError("historical token telemetry does not match all terminal workers")
    readings = {name: [row["usage"] for row in journal if "usage" in row]
                for name, journal in journals.items()}
    snapshots = [record for records in readings.values() for record in records]
    if (any(snapshot["plan"] != "pro" or snapshot["ordinary"] is not True or snapshot["mins"] != 10080
            for snapshot in snapshots) or len({x["credits"] for x in snapshots}) != 1
            or len({x["reset"] for x in snapshots}) != 1):
        raise ValueError("historical account snapshots are not comparable")
    first = readings["开发试点"][0]["used"]
    middle = readings["开发试点"][-1]["used"]
    last = readings["旧标准版"][-1]["used"]
    if middle != readings["旧标准版"][0]["used"]:
        raise ValueError("pooling would span an extra change across runs")
    return rows, usage, first, middle, last, snapshots[0]


def render():
    rows, usage, first, middle, last, snapshot = review()
    reset = datetime.fromtimestamp(snapshot["reset"], timezone(timedelta(hours=8)))
    projected_weekly_allowances = STANDARD_REQUESTS * (last - first) / len(rows) / 100
    lines = [
        "# M1 任务 B · 旧通道试点用量复盘", "",
        f"旧通道 {len(rows)} 次终结会话均找到了逐会话 token 计数。账号 Pro 周用量读数从 {first}% 到 {last}%。将这段历史读数线性外推至 8,300 条，约需 {projected_weekly_allowances:.2f} 份完整周额度。新通道尚无实测。", "",
        "## 账号套餐额度与标准版外推", "",
        f"相关快照记录同一 10,080 分钟窗口，重置时刻为北京时间 {reset:%Y-%m-%d %H:%M:%S}，credits 余额均显示 {float(snapshot['credits']):,.0f}。已保存的响应元数据没有逐请求的消费量，账号整数百分比含编排及同账号其他使用。无法将套餐额度或 credits 逐条归给会话，也无法用 token 换算。保存的快照没有 5 小时窗口读数。", "",
        "| 外推依据 | 终结会话 | 周用量读数 | 平均百分点／会话 | 8,300 条所需完整周额度 | 从空白累计至 100% | 按旧 80% 停点及最近读数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    counts = {name: sum(group == name for group, _ in rows) for name in ("开发试点", "旧标准版")}
    for label, count, start, end in (("开发试点", counts["开发试点"], first, middle),
                                     ("旧标准版启动", counts["旧标准版"], middle, last),
                                     ("合并", len(rows), first, last)):
        per_request = (end - start) / count
        needed = STANDARD_REQUESTS * per_request
        capped = 1 + ceil(max(0, needed - (80 - last)) / 80)
        lines.append(f"| {label} | {count} | {start}% → {end}% | {per_request:.4f} | {needed / 100:.2f} | {ceil(needed / 100)} 个窗口 | {capped} 个窗口 |")

    lines += ["", f"80% 列沿用旧标准版的停点做情景换算。历史末次读数为 {last}%，该窗口按 {80 - last} 个百分点可用计算，之后每窗按 80 个百分点计算。表中的窗口数包含起始窗口，实际日历工期还取决于下次重置、并发、运行速度和其他用量。三种估算以 48 条旧回执、旧通道开销和粗粒度读数为依据，属于情景比较。暂停时的 4 条调度预留缺少子会话启动事件，未纳入。", "",
              f"[开发试点账号快照]({PILOT}) · [旧标准版账号快照]({JOURNAL}) · [旧 80% 停点](GPT_NATIVE_STANDARD_RULES.md) · [排除与补跑清单](GPT_CODEX_SESSION_LEGACY_EXCLUSIONS.json)", "",
              "## 逐会话 token", "",
              "子代理的完整累计 token 含输入、输出和运行环境提示。缓存输入已计入输入，推理 token 已计入输出。开发试点全部 30 条及旧标准版手工派发的 4 条取本机逐会话 `token_count`。旧标准版其他 14 条由账本中的 `agent` 关联到 App Server 的 `thread/tokenUsage/updated`，其中 4 条题面不可核验，仅用于额度复盘。", "",
              "| 阶段 | 配置 | 题号 | 状态 | 输入 | 缓存输入 | 输出 | 推理 | 总计 | 原始事件 |",
              "| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for name, row in sorted(rows, key=lambda pair: (pair[0] != "开发试点", pair[1]["model"], pair[1]["index"])):
        counts, source = usage[row["agent"]]
        short = "Luna medium" if row["model"] == "gpt-6-luna" else "6.1 Sol low"
        status = "不可核验" if row["status"] == "input_unverified" else "完成"
        values = " | ".join(f"{count:,}" for count in counts)
        lines.append(f"| {name} | {short} | {row['index']} | {status} | {values} | {source} |")
    lines += ["", "| 阶段 | 模型配置 | n | 总 token 中位数 | 总 token 范围 |", "| --- | --- | ---: | ---: | ---: |"]
    for phase in ("开发试点", "旧标准版"):
        for model in MODELS:
            totals = [usage[row["agent"]][0][-1] for name, row in rows if name == phase and row["model"] == model]
            lines.append(f"| {phase} | {model} | {len(totals)} | {median(totals):,g} | {min(totals):,}–{max(totals):,} |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
