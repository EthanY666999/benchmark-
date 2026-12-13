# GPT 次矩阵修订

按新的范围，计划只包含 `gpt-6-luna` 与 `gpt-6.1-sol`。每个模型使用此前分层抽出的同一批 600 个条件单元，顺序、系统指令、主张、证据和提示内位置号完全相同。两份共 1,200 个新请求 ID，与旧计划互不重复。旧次矩阵的四份计划均按已有 SHA-256 核验保留。Claude 延后。当前没有次矩阵模型调用。 [请求计划与哈希](PLAN_MANIFEST.json)

## 已核实的 Codex 条件

本机 CLI 的登录状态确认使用 ChatGPT 账号。随版本 0.171.0-alpha.13 发放的离线目录确认两个精确模型 ID 均存在，工具模式均为 `code_mode_only`。当前 Codex 配置和 App Server 入口没有关闭模型全部可见工具的支持参数，公开客户端构建请求时使用 `tool_choice: "auto"`。已有 ChatGPT 登录无法改变这个条件。 [客户端源码](https://github.com/openai/codex/blob/a7bb0088b71ee078364f8c5a94bfb3596878019d/codex-rs/core/src/client.rs#L1462-L1469) · [配置参考](https://developers.openai.com/codex/config-reference)

## 两种不同的后续条件

- **继续严格零工具。** 官方 Sign in with ChatGPT 提供使用 ChatGPT 额度的直接 Responses 通道。可省略工具定义，按原文本传入 system 指令和用户题面。官方示例包含准确的 `gpt-6.1-sol` 标识，`gpt-6-luna` 需用 OAuth 授权后的账号目录确认。该入口需要独立注册聊天计划用量客户端和用户浏览器同意，作为次矩阵的另一个明确通道。 [OAuth 授权与用量能力](https://developers.openai.com/siwc/token-sharing-open-source) · [账号模型目录与无工具调用示例](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference)
- **继续使用当前的 Codex 订阅会话。** 只有在明确允许模型可见工具定义且以完整审计中零工具事件为纳入标准时，才适合另开探索性条件。应逐题开启 `--ephemeral --json`，禁用可配置的网络、应用、插件和工具，拒绝可拦截的本地工具请求，保留原始事件并将工具请求或轨迹不可核验的实例计为失败，不补抽。官方明确说明 hosted 与部分特殊工具路径不经过钩子，因此可观察事件的阴性证据无法证明模型在完全关闭工具的条件下运行。 [Codex 钩子覆盖和边界](https://learn.chatgpt.com/docs/hooks)
