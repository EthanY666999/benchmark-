# M1 任务 C · Gemini v2 格式修订预注册

本版沿用 Gemini 标准版的 8,300 条请求，`gemini-3.8-flash` 和 `gemini-4-neon` 各 4,150 条。指定模型、批处理接口、顺序、配对、原始系统与用户文本、推理强度 `LOW`、1,024 生成 token 上限、工具和 Grounding 关闭、评分及 G1–G4 判定均沿用 v1。来源计划 SHA-256 为 `411b4b57c5d376e69f1f5270b737da19f054bc3a28c9417b83f7740835901beb`。

每条请求唯一生成参数差异为新增 `generationConfig.responseMimeType: "application/json"`。不加 `responseSchema`、`responseJsonSchema`、JSON 枚举、字段约束或提示词变更。解析继续使用同一严格 JSON 评分，要求唯一键 `verdict` 及既有标签。v2 从两配置各自的第 1 条起重新派发，所有 v1 题面与回执保留作格式调试和成本记录，在 v2 正式分析中排除。运行、评分和结果都位于独立的 `gemini_standard_v2` 目录，批次显示名额外标识 v2 供恢复校验。

v2 的首批每个模型按冻结顺序提交 4 条正式题，两批全部通过严格 JSON、题目键、返回模型、工具与价格核验后再接续。首批通过的回执继续计入 v2 的正式分母。若任一首批格式未通过，保留状态和原始响应，暂停后续派发。统计沿用首轮冻结样本与任务 B 的 G1–G4，其中 G4 标为探索性。跨版本均不根据答复标签选择样本或改工具审计。

两版共用 $80 上限。启动前核验封存的 v1 成本记录和待结算预留，计算 v2 剩余预算。每批沿用官方 Batch 费率、目录上限和 20% 余量作在途硬预留，并纳入两版所有未决请求与重试。另作剩余全量预测，输入以文本字节数加 128，输出以每模型已审计的账单 token 为基准。取 512、两倍观察均值、两倍第 95 百分位的最大值，上限 1,024，再为合计增计 20%。预测随每批用量更新，报告时和在途硬预留分别列示。新配置、代码、两模型请求计划、v1 成本凭证与正式运行记录分别冻结并校验 SHA-256。

[Gemini v1 预注册](PREREG_GEMINI.md) · [G1–G4 冻结规则](GPT_ANALYSIS_RULES.md) · [官方 GenerateContent 参数](https://aistudio.google.com/api-reference/generate-content) · [官方 Batch API](https://aistudio.google.com/docs/batch-api)
