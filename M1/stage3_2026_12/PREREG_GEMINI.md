# M1 任务 C · Gemini 标准版预注册

Ethan 授权与任务 B 并行运行 Gemini，选择标准版和 Google Gemini Developer Batch API。部署冻结时间、模型目录版本、参数、各计划和代码的 SHA-256 记入 `GEMINI_STANDARD_FREEZE.json`。金额单位为美元，实验总上限 $80，包含重试。充值由 Ethan 处理。

## 样本和模型

`gemini-3.8-flash` 和 `gemini-4-neon` 各 4,150 条，两款模型均使用同一个已冻结的 `GPT_PLAN_CANDIDATES/standard.jsonl`。其 SHA-256 为 `411b4b57c5d376e69f1f5270b737da19f054bc3a28c9417b83f7740835901beb`。原题逐条验证系统文字、用户题面、题号、条件和配对，保持既有顺序。每项发送单独的系统文字和一条用户信息，不加研究标签或上下文。批处理关联键放在 `metadata.key`，仅用于本地联结。候选 `position`、标签等资料仅留本地。两款模型各 850 道原义配对题和 400 道严格、宽松定义配对题，共 8,300 个正式请求。

使用目录中的稳定模型 ID。冻结目录返回的版本元数据，并保存每条应答的 `modelVersion`。同一模型应答中的服务版本只接受精确模型名或从该精确 ID 可辨认的日期版，并核对批间一致性。缺失与改路各自留档。两模型固定 `thinkingLevel=LOW`、总生成上限 `maxOutputTokens=1024`，不请求思考摘要。采样温度等沿用各模型服务默认，按目录快照记录。可见回复依原提示生成严格 JSON，保留原义评分行为。请求不声明检索、Grounding、外部功能、代码执行、其他工具、缓存或续写。若原始回应出现工具调用或 Grounding 证据则该条失效并停止该模型提交，保留回复供审计。

## 任务 B 规则的应用

复用 `GPT_ANALYSIS_RULES.md` 中的预先定义，以及 `gpt_analysis.py` 的统计内核和严格 JSON 评分。唯一有效输出为 JSON 对象、唯一键 `verdict`，值为 `SUPPORTS`、`REFUTES` 或 `NOT_ENOUGH_INFO`。只读取终结回答，不将思考、错误文字、自然语言或原标签当成模型回答。完整正式样本可在离线分析中复原，连接故障或失败样本在全计划分母中计未命中，解析后分母作敏感性对照。

- G1 按主张聚类，考察人审不足题上原义 OMIT-NEI 与 CLAIM-ONLY 的回原向率差。模型区间下限大于 0 为通过。
- G2 对有方向错答考察回原向率。模型区间下限大于 0.5 为通过。按来源与原标签分层。
- G3 在同一 400 道定义干预题计算严格减宽松的 Δc。保持同版地板校正，作单侧中心化聚类检验，两配置做 Holm 校正。差值正且校正后 p 小于 0.05 为通过。d′、原始命中和虚报单列。
- G4 剂量效应标为探索性。余留比例每 10 个百分点的斜率控制来源、原标签和删减类型，分析同任务 B。种子 `541882915`、5,000 次主张聚类自助。两 Gemini 配置都通过 G1 与 G3 才判定测得的联合主张。按 Gemini 独立面板汇报，不并入首轮或 GPT。

## 派发、留档和计费

每款模型首批按冻结顺序提交四条正式题，用于验证通道，同时可在审计通过后计入正式样本。完成后核对请求键、服务版本、用量、结束状态、工具痕迹和预算再提交后续批。写入请求和计费预留后才送 POST。Google 创建批次不保证幂等。响应丢失时先按本地批次显示名查核，不能确认则保留预留并暂停该批重发。每批原始请求、受理回执、终结响应和逐题状态单独保存。失败且确认没有可评分答案时可用同配置重试一次，计入统计的终结回应依请求键核对，所有费用仍记录。

官方 Batch 每百万文本输入／输出（含思考）费率为 Flash $0.375／$1.875（截至 2026-12-31，之后 $0.75／$3.75），Neon $1.50／$7.50。派发预留按较高已公告费率。首批预留使用目录输入上限与 65,536 单段模型输出上限。后续按冻结系统与用户文本的 UTF-8 字节数加每请求 128 预算 token 作为保守输入估计，输出按 1,024 上限，以 20% 浮动范围额外保护全实验提交。每次只允许一组新批次的未决开销，保留未返回用量及重试的全部预留。已终结批按 `promptTokenCount` 及 `candidatesTokenCount + thoughtsTokenCount` 核算，以未折扣输入价保守对账。观测超过预留、用量缺失、来源不明或预测可能突破 $80 时暂停提交新批。剩余实际预付额无法通过模型目录核验，账单计算与是否到账分别记录。

[Gemini Developer API 定价](https://aistudio.google.com/docs/pricing#gemini-3.8-flash) · [Gemini 4 Neon 定价](https://aistudio.google.com/docs/pricing#gemini-4-neon) · [Gemini Batch API](https://aistudio.google.com/docs/batch-api) · [GenerateContent 生成参数](https://docs.cloud.google.com/gemini/platform/models/capabilities/content-generation-parameters)
