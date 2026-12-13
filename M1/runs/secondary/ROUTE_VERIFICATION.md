# 次矩阵通道与未运行计划

检查于 2026-12-13 完成，未调用被测模型。四份独立计划均为 600 道请求，共 2,400 次计划请求，当前全部未运行。样本来自主矩阵中全部八款模型共有且任务文本一致的条件。100 道不足删减和 50 道充分删减各保留其 FULL 和 CLAIM-ONLY，另抽 150 道公开自然题。按数据集及人工标签分层抽样，每个主张簇跨采样组只入选一次，系统指令、主张和证据沿用冻结主计划，只替换位置 ID。抽样种子、分层和文件 SHA-256 记录在 [计划索引](EXPLORATORY_PLAN_MANIFEST.json)。[复算脚本](build_exploratory_plans.py)

## Codex

本机 0.171.0-alpha.13 的离线目录将 GPT-6 Luna、GPT-6.1 Terra 和 GPT-6.2 Sol 标为 `code_mode_only`，并为三者枚举实验工具。可公开检视的客户端源代码在构造 Responses 请求时设置 `tool_choice: "auto"`，模型目录 `ToolMode` 枚举值只有 Direct、CodeMode、CodeModeOnly。官方配置 schema 不提供请求体 `tool_choice`，自定义 provider 的能力覆盖也不含通用的工具禁用选项。本机 App Server 离线生成的实验 schema 中，线程与回合入参都没有空工具集开关。Responses API 本身支持 `tool_choice: "none"`，但该字段未通过当前 Codex 子代理或 CLI 入口向调用方开放。 [Codex 客户端源码](https://github.com/openai/codex/blob/a7bb0088b71ee078364f8c5a94bfb3596878019d/codex-rs/core/src/client.rs#L1462-L1469) · [模型目录工具模式](https://github.com/openai/codex/blob/a7bb0088b71ee078364f8c5a94bfb3596878019d/codex-rs/protocol/src/openai_models.rs#L365-L371) · [配置 schema](https://github.com/openai/codex/blob/a7bb0088b71ee078364f8c5a94bfb3596878019d/codex-rs/core/config.schema.json) · [Responses 工具控制](https://developers.openai.com/api/docs/guides/function-calling)

## Claude Code 与 Desktop

本机只发现一个可执行的 Claude Code CLI，版本 2.1.345。使用公开 `auth status --json` 在干净环境中核验为未登录，检查只输出布尔鉴权状态。CLI 的 `--tools ""`、严格空 MCP 配置和临时会话选项可用于已有订阅鉴权后的严谨运行。官方 Desktop 的 `--desktop` 入口打开图形界面或接续终端会话，并未提供把桌面认证授予免持久化本地 CLI 的接口，也未提供等价的无工具批处理入口。两者共享项目配置和记忆的说明不能证明共享认证。桌面既有交互会话未被改变。 [Claude Code Desktop 与 CLI](https://code.claude.com/docs/en/desktop) · [Claude Code 管理工具与配置](https://code.claude.com/docs/en/settings)
