# M1 Gemini 标准版 · 批次续跑记录

首批按原预注册受理后，封存 `gemini_continue.py` 供原始回执核验和续跑。下一组在两批首批终结并完成审计后提交。后续每组只保留一批／模型在途。每次发起前，用目录的 1,048,576 输入上限和 65,536 单段输出上限、大于或等于实际的 Batch 价格及 20% 余量锁定全部在途开销。主请求仍使用原来冻结的 `LOW` 与 1,024 总生成上限，不增加上下文。查询成功终结后以逐条 `usageMetadata` 结算已知消耗，对缺失计量或提交结果未决的份额继续预留。实际账单由 Google 结算，日志中的计价由用量乘费率得到。

按照 Google AI Studio 的 Batch 说明，供给同一 `GenerateContent` 生成配置。官方参数文档描述其生成上限包含思考和可见令牌。批处理单独的上限语义无额外约定，派发预算仍采用较大的模型目录上限。对剩余完整队列，另以冻结文本字节数、128 输入缓冲、1,024 输出及 20% 余量作预测，未完成费用预测可能令合计越过 $80 就停止提交。

同一批次建立不具备幂等性。预留和请求落盘先于 POST，结果超时时尝试通过 `batches.list` 的唯一显示名恢复，不盲目重复 POST。只能对已经返回且未得到可评分回答的暂时性行级失败尝试一次。历史费用和未决费用均计入 $80。400、401、402、403 等拒绝类别报明。403 或 402 的支付、余额问题由 Ethan 处理。每组成功后逐条以元数据键联结，不按返回顺序猜测，对异常原始记录保真留档。

[独立预注册](PREREG_GEMINI.md) · [官方 Batch API](https://aistudio.google.com/docs/batch-api) · [官方生成参数](https://docs.cloud.google.com/gemini/platform/models/capabilities/content-generation-parameters) · [Google AI Studio Neon 模型](https://aistudio.google.com/docs/models/gemini-4-neon)
