# M1 任务 B · OpenAI API 待执行方案

2026-12-14（北京时间）。GPT 的正式实验计划改用 OpenAI API。已有 Codex 会话数据保留为开发记录。API 额度由 Ethan 准备，试点和正式请求均待放行。本次准备未上传输入文件，未创建批次或发生成请求。

## 模型和请求

- 使用 `gpt-6-luna`、`gpt-6.1-terra`、`gpt-6.2-sol`。同一正式标准档 [standard.jsonl](GPT_PLAN_CANDIDATES/standard.jsonl) 各 4,150 条，共 12,450 条。根据原冻结计划复核系统词、题面、条件、顺序和配对。
- 首选 OpenAI Batch API 的 `/v1/chat/completions`。一个输入文件对应一款模型。请求体统一设 `reasoning_effort: "low"`、`response_format: {"type": "json_object"}`。保留题面已有的 JSON 指令。省略 `tools` 和 `functions`，无工具、检索或续接历史。不添加标签 schema。
- 为每条请求绑定 `custom_id`、模型和冻结题目位置。原始上传和受理回执、输出文件、错误文件及逐条返回 `model` 和用量分开留档。按 `custom_id` 对齐，保留 `finish_reason`、推理 token 和失败记录。沿用首轮的严格标签评分。模型返回标识缺失、相异或发生工具输出时单列并复核。
- 项目可用模型、请求体兼容性、最终输出上限和三模型统计判定在实际试点及正式派发前各自锁定。正式比较仅使用新 API 通道的合格正式回执。

[Batch 行格式与接口](https://developers.openai.com/api/docs/guides/batch) · [Chat Completions 参数](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create) · [Luna 模型卡](https://developers.openai.com/api/docs/models/gpt-6-luna) · [Terra 模型卡](https://developers.openai.com/api/docs/models/gpt-6.1-terra) · [Sol 模型卡](https://developers.openai.com/api/docs/models/gpt-6.2-sol)

## 系统代理

本机 macOS 系统 HTTPS 代理在本次核对时为 `127.0.0.1:15236`。经该代理到 `api.openai.com:443` 的 CONNECT 和证书校验 TLS 握手已成功，握手后即断开。未向 OpenAI API 发送 HTTP 请求或密钥。

启动时重新读取启用的系统 HTTPS 代理。未来 API 客户端显式绑定该代理，例如通过 `httpx.Client(proxy=system_proxy, trust_env=False)` 提供给 OpenAI SDK，确保上传、创建批次、查状态及下载都走同一代理。代理不可用时不直接连接。保留证书核验，连接检查不代表账户或项目已获 API 授权。

## 试点门槛与预算

Ethan 确认额度准备好且放行后，在 M1 开发集上为三模型使用同一批冻结的 30 条试点请求，共 90 条。试点与正式题按主张隔离。每款模型单独达到至少 98% 严格通过率，30 条试点即要求 30/30。留存全部 90 条的原始结果和实际计费 token。试点通过后按实测刷新预算，再冻结和提交正式标准档。

下面按每题 345 输入 token、301–1,000 计费输出 token估算。计费输出含推理 token，使用短上下文 Batch 公示价，未假定缓存折扣，未加重试和税费。

| 模型 | Batch 输入／输出每百万 token | 4,150 条 |
| --- | ---: | ---: |
| GPT-6 Luna | $0.05 / $0.25 | $0.38–$1.11 |
| GPT-6.1 Terra | $0.50 / $2.50 | $3.84–$11.09 |
| GPT-6.2 Sol | $1.00 / $5.00 | $7.68–$22.18 |
| 合计 | | **$11.90–$34.38** |

[官方 API 价目](https://developers.openai.com/api/docs/pricing)
