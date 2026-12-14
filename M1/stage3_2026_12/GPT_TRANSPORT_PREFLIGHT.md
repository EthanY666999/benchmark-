# M1 任务 B · 订阅通道核查

北京时间 2026-12-14。候选计划已复核，部署冻结待定。试点提交 **0/30**，正式提交 **0**，实验费用 **¥0**。本轮查询本地 CLI 和官方公开资料，并用受限的回环地址模拟响应验证诊断路径。已有 CLI 登录状态显示 ChatGPT 会话存在，浏览器授权、账号目录和付费保护仍未按本实验核验。

## Codex CLI 的返回模型证据

本机版本为 `codex-cli 0.171.0-alpha.13`，可执行文件 SHA-256 为 `3b6d00deea5fabc50ad34be1872b8e4ead1638d23c68fabb7837edc07f0cf1e0`。官方 `codex exec --json` 的完成事件提供用量，启动事件和助手消息也未记录服务端返回模型。用本机 CLI 离线生成的 App Server 协议显示以下字段。 [CLI JSONL 文档](https://learn.chatgpt.com/docs/non-interactive-mode#make-output-machine-readable) · [App Server 文档](https://learn.chatgpt.com/docs/app-server)

| 接口 | 可核实的内容 |
| --- | --- |
| `thread/start` 返回的 `model`、`reasoningEffort` | 会话采用的配置 |
| `turn/start`、`turn/completed` | 回合 ID、状态、计时、条目，均无返回模型 |
| `item/completed`、实验性 `rawResponseItem/completed` | 条目数据，无通用的逐响应模型标识 |
| 实验性 `rawResponse/completed` | 响应 ID、会话和回合 ID、用量及用量元数据，无协议声明的返回模型 |
| `model/rerouted` | 发生受报告的改路时有 `fromModel`、`toModel` 和回合 ID。静默的常规完成无正向核验 |
| `model/list`、`account/rateLimits/read` | 目录建议的默认强度、账户额度快照。目录可能来自缓存或内置数据 |

以上证据不足以让当前 CLI 路线通过逐请求模型审计。CLI 指定的模型、用量计数、事后用量面板和模型自报均不作为推理返回标识。以下命令可离线复核协议，只写入本地临时目录。

```sh
schema_dir=$(mktemp -d)
codex app-server generate-json-schema --experimental --out "$schema_dir"
```

### CLI 诊断日志的本地复现

使用公开支持的 `RUST_LOG` 可在 stderr 看到服务端上报的模型。模拟服务给出匹配标识、不同标识及省略标识时，安装版能分别输出匹配、告警和无记录。额外反例在同一无工具回合里发出两次推理，第一条应答提供匹配模型，最终应答省略模型。整次进程仍出现一条匹配日志。因此，即便一条题一个进程，也须把证据绑定到产出最终判决的响应。 [RUST_LOG 官方说明](https://learn.chatgpt.com/docs/config-file/environment-variables#diagnostics) · [锁定版本的日志来源](https://github.com/openai/codex/blob/581161ab41e643d942e1e1b5f561034060bf18e3/codex-rs/core/src/session/mod.rs#L4621-L4645)

在 HTTP 流的模拟中，额外开启 SSE 追踪可看到 `response.created`、输出项与 `response.completed`。服务端在终结应答填报模型时，可以用同一个响应 ID 对齐。本版公开配置不能将内置 OpenAI provider 强制改为 HTTP。其 WebSocket 实现还可能复用从握手读到的模型标识，公开遥测只提供消息类型等统计。即使它能数清应答条数，握手模型也无法证明是最终应答的模型。`gpt_cli.py` 将诊断信号单列，正式派发和评分仍需要逐响应审计。 [锁定版本的 SSE 追踪](https://github.com/openai/codex/blob/581161ab41e643d942e1e1b5f561034060bf18e3/codex-rs/codex-api/src/sse/responses.rs#L628-L655) · [WebSocket 模型事件实现](https://github.com/openai/codex/blob/581161ab41e643d942e1e1b5f561034060bf18e3/codex-rs/codex-api/src/endpoint/responses_websocket.rs#L669-L679) · [内置 provider 配置说明](https://learn.chatgpt.com/docs/config-file/config-advanced)

复现脚本将 CLI 的网络权限限制在模拟服务的回环端口，使用空白状态目录。五个用例均通过，包括只返回连接标识、无终结模型以及一个回合内两次推理的反例。 [复现脚本](gpt_transport_loopback.py) · [五项用例的原始核验输出](GPT_TRANSPORT_LOOPBACK.jsonl)

Codex 的订阅内额度耗尽后，已有的付费 credits 可能自动被使用。关闭自动充值只控制新购买。当前实验未核验此账号的余额和设置，CLI 登录状态也不携带这些保证。 [OpenAI 的套餐用量、credits 与自动充值说明](https://help.openai.com/en/articles/12642688-using-credits-for-flexible-usage-in-chatgpt-personal-plans)

## 可供决策的官方订阅直连

OpenAI 的 Sign in with ChatGPT 支持对获授权账号查实际可用模型，并用浏览器授权取得的 ChatGPT 用量许可直接请求公开的 Responses 接口。完成事件含服务端 `response.model` 和 `usage`，可逐条留存原始 SSE，审计模型和工具项目。每条请求可以独立提交，采用 `store: false`，以 `instructions` 字段传原系统指令，以用户消息传一道题，省略工具和续接字段。已有次矩阵代码实现了部分检查，任务 B 的授权和部署仍独立核验。 [官方订阅推理文档](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference) · [预览通道限制](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations) · [Responses 完成事件](https://developers.openai.com/api/reference/resources/responses/streaming-events#response.completed)

直连改变了任务书规定的推理通道与默认强度来源，计量可能经 ChatGPT 的应用用量限制。若选直连，先经用户同意并在部署冻结中记录实际支持的模型、推理强度取值及其来源、生效的用量口径，以及付费 credits 禁用证据。个人计划可在 ChatGPT「设置 → 用量」核实允许其他应用在订阅额度用完后使用 credits 的选项关闭。OpenAI 也记载单个应用的用量上限低于 100% 时，该应用不能使用 credits。实际可用控件取决于账号或工作区。 [应用用量、上限与付费控制](https://help.openai.com/en/articles/20001542-using-your-chatgpt-plan-in-other-apps-and-sites) · [授权与额度错误](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery)

## 试点前与试点后

1. 先确定能逐请求核验返回模型的通道。使用订阅直连需要确认变更，并由 Ethan 完成浏览器授权、核实订阅内限额和禁用付费 fallback。当前未启动或重试授权。
2. 账号目录应明确列出最终两款模型。冻结通道、两款模型及核实的实际默认强度或经同意的固定强度、候选试点计划哈希、执行程序版本和原始日志审计规则。
3. 先跑每模型 15 条开发题。分别记录同一窗口的起止用量、窗口重置时间、面板显示精度和同窗其他活动。实测读数与每模型 4,150 条的标准档需求一起写入试点额度报告。若有可用的周窗口读数，同时估算周数。遇到取整、跨窗或其他活动导致无法可靠归因时，报告不确定性。
4. 试点后由 Ethan 选正式档位。正式冻结后才派发。Claude 和 Gemini 等待单独决定。

[GPT 候选预注册](PREREG_GPT.md) · [候选哈希清单](GPT_CANDIDATE_FREEZE.json) · [正式评分细则](GPT_ANALYSIS_RULES.md)
