# M1 任务 B · 发送前 WebSocket 故障续跑修订

北京时间 2026-12-14T16:00:59+08:00 记录。模型目录超时监督启动后，Luna 第 25 题先遇到周用量读取 `-32603`，原有运行器按规则重读。下一次读取确认个人 Pro 周用量为 33%，但 App Server 在发送前报告 `codex_api::endpoint::responses_websocket` 的单条 `failed to connect to Responses WebSocket stage=Unknown`。两次尝试均无 `turn/start` 或其他回合事件，原回执照原样保留。 [计量重读回执](codex_terra_standard_sessions/00025-gpt-6-luna-1e2824a2e0de479f808490afe6f24b31/receipt.json) · [WebSocket 原始诊断](codex_terra_standard_sessions/00025-gpt-6-luna-61c0a49c8d184c8f8f3f0e4019d0d39d/stderr.log)

监督程序扩大到这两种已观察到的单条、精确匹配诊断，继续执行原补充规则的原始字节、哈希、无回合和空会话核验。只在该条件通过后等待 15 秒，由冻结运行器创建新的尝试。每次发送前仍重读实际 Pro 周用量，达到 90% 即停止。原有计量读失败重读逻辑保留。历史百分比只用于核验旧记录。其他 stderr、来源不明的诊断、已发送和未核验的回执都无法触发此处自动恢复。题面、方法、模型配置、事件审计、原始账本和正式档部署封存保持原样。 [模型目录超时续跑规则](GPT_CODEX_TERRA_CATALOG_RECOVERY.md)
