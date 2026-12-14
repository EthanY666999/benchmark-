# Gemini v2 实测用量与批量调整

两款模型从 v2 已保存的断点继续。每款每批目标 200 条，每款同时最多有一组在途。每次送出前核对本批逐题请求与冻结队列，包括键、顺序、原题、JSON MIME、模型和推理参数。严格评分沿用原冻结版本。此前已经受理的批次继续等待原操作；受理未确定的提交只做只读对账。

按各模型所有可核验的 v2 计费回应计算平均输入 token 和平均计费输出 token。计费输出包含答案与思考。两个均值分别乘 3，按适用的官方 Batch 文本费率乘以待定请求数，并向上取整。新批、在途批次及受理不明的批次都用这套计算。目录理论上限预留留在旧账本供追溯。 [Google 官方 Flash 费率](https://aistudio.google.com/docs/pricing#gemini-3.8-flash) · [Google 官方 Neon 费率](https://aistudio.google.com/docs/pricing#gemini-4-neon)

已入账金额读取同一 Google AI Studio 项目的封存快照。项目费用和实验回执估计覆盖同一批 Gemini 用量，以两者较高者作为已完成用量基数，随后加上未取得计费用量的请求预留。项目费用读数只有汇总值，无法逐条匹配入账回执。每条计费回执在估算账本仅计一次。两版和重试共享 $80 上限，派发只检查当前用量及预留。

原 Flash 197–212 未确定的历史意向继续只读查询并计入预留。经核验的补发覆盖全部 16 个冻结键，允许后续同模型接续。原 batch 如果迟到，按已封存的回执来源规则逐题取一份评分，保留双方原始回执及各自用量。新批原始请求、意向、操作编号和回执写入 v2 下独立的实测批次账本，共用同一写锁和原 v2 冻结。 [Flash 回执规则](GEMINI_V2_FLASH_REPLACEMENT.md) · [Google Batch 提交规则](https://aistudio.google.com/docs/batch-api#best-practices)
