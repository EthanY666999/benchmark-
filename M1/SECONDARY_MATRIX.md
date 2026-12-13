# 次矩阵运行条件

次矩阵属于阶段 4。入口接受同一 JSONL 请求计划的 `request_id`、`model`、`messages`，按调用通道拆分计划。一个临时会话只接收一道题，系统指令以原串附加，用户输入按原字节从标准输入传入。CLI 使用其默认推理配置，计划里的 API 参数单独记录。原始 stdout、stderr、模型标识、工具清单、耗时及用量按请求落入独立日志。离线评分只读取该日志，按原回答校验三分类 JSON，生成带 `exploratory_secondary` 和通道字段的结果。

## Claude Code

加锁并逐条运行。Sonnet 5.5 固定标识为 `claude-sonnet-5-5`。本机 Claude Code 2.1.345 文档支持空内建工具集、严格空 MCP 配置、禁用 Chrome、安全和限制模式，以及不保留会话。CLI 按第一方个人订阅鉴权。运行前应在账户用量页核实付费用量积分关闭，因为开启后订阅额用尽会自动转为按量计费，CLI 鉴权状态不能证明此账户设置。工具清单和模型标识从每次原始事件核验。存在工具、钩子、模型替换或额度警告时保留该次状态并停止。实际 CLI 鉴权检查显示当前未登录，尚无 Sonnet 实验调用。 [Claude Code 设置与策略](https://code.claude.com/docs/en/settings) · [Claude 用量积分](https://support.claude.com/en/articles/12429409-manage-usage-credits-for-paid-claude-plans) · [Sonnet 5.5 固定标识](https://platform.claude.com/docs/en/models/sonnet-5-5/overview)

```sh
python3 m1_secondary.py run --channel claude-code --input plans/secondary-sonnet.jsonl \
  --output runs/secondary-sonnet.raw.jsonl --usage-credits-off-verified
python3 m1_secondary.py score --input plans/secondary-sonnet.jsonl \
  --journal runs/secondary-sonnet.raw.jsonl --output runs/secondary-sonnet.scores.jsonl
```

## Codex

本地 0.171.0-alpha.13 的离线模型目录已核实 `gpt-6-luna`、`gpt-6.1-terra`、`gpt-6.2-sol` 三个精确标识。CLI 的 `exec --help` 和本地生成的 App Server `ThreadStartParams`、`TurnStartParams` 协议只提供单项开关、沙箱或附加工具控制，当前没有可证明模型侧工具集合为空的受支持入口。次矩阵命令在任何 GPT 请求发出前退出。现有子代理调用的模型参数不足以证明工具禁用。 [OpenAI Codex 集成说明](https://developers.openai.com/blog/codex-as-a-platform)
