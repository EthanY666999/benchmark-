# 第四阶段来源核查与取样口径

D2 选 SciFact、HealthVer、Check-COVID。目标每来源 300 个未见正式主张，每标签 100 个。每来源另取 20 个开发主张，按支持、反驳、证据不足各 7、7、6 取样。预先保存规范化主张散列和原始来源编号。跨开发、D2、D3 以及 SufficientFacts 按去标点、大小写及 Unicode 差异归一后的主张排除重复。同一原始主张在 D2 只取一次。源模型的任何回答都不参与选题。两个新增来源都涉及新冠，报告应把这种领域重叠列为限制。

| 数据集 | 原生标签及证据 | 许可与决定 |
| --- | --- | --- |
| SciFact | 采用作者释放的带标签 train/dev，以原标注支持或反驳摘要为方向依据。无支持或反驳标注的条目采用随题已列的被引摘要，标签按作者任务的 NOINFO。 | 主张与标注 CC BY 4.0，摘要库标明 ODC-By 1.0。纳入 D2，另从未入 D2 的方向主张构造 D3。[数据格式](https://github.com/allenai/scifact/blob/master/doc/data.md) · [许可](https://github.com/allenai/scifact/blob/master/LICENSE.md) |
| HealthVer | `Supports`、`Refutes`、`Neutral` 是人工判断随题证据与主张的关系。用原证据陈述，每个规范化主张只持有一份原生有标签配对。 | 作者明确采用 CC BY 4.0。纳入 D2。[官方数据及许可](https://github.com/sarrouti/HealthVer#license--citation) |
| Check-COVID | `SUPPORT`、`REFUTE`、`NOTENOUGHINFO` 配作者提供的固定摘要及标注句。使用 `cord_id` 对应的完整摘要作为供给证据，并保留标注 ID。每组派生主张只取一个，避免原句及其改写跨集合。 | 作者论文与仓库均明确释放数据供研究，采用 MIT。底层 CORD-19 第三方摘录的再发布权单独核对。纳入 D2。[论文](https://aclanthology.org/2023.findings-acl.888/) · [许可](https://github.com/posuer/Check-COVID/blob/main/LICENSE) |
| Climate-FEVER | 随题附五条维基句子，原生标签包含 NEI 和第四类 `DISPUTED`。 | 作者数据卡的许可标为未知，排除。[作者数据卡](https://huggingface.co/datasets/tdiggelm/climate_fever/raw/main/README.md) |
| AmbiFC | 原生任务收集同一主张与段落的多位标注者观点。论文保留可相互冲突的支持、反驳和中立判断。 | 未核到数据的明确许可，论文自身许可与数据许可分别处理，排除。[作者仓库](https://github.com/CambridgeNLIP/verification-real-world-info-needs) · [论文](https://aclanthology.org/2024.tacl-1.1/) |
| PubHealth | `unproven` 是网站标签并类，还包含待调查、未确认来源和非官方等。解释字段由核查作者写成。 | 仓库有 MIT，原始网址各有条款。并类的金标与同题证据不足的对应较弱，排除。[原文附录表 9](https://aclanthology.org/2020.emnlp-main.623.pdf#page=15) · [许可](https://github.com/neemakot/Health-Fact-Checking/blob/master/LICENSE) |
| FEVEROUS | 三种原生标签，证据含句子和表格元素的版本化 ID。 | 作者允许按对应维基条目许可使用，缺失页采用 CC BY-SA 3.0。源标签与许可均合格。正式三来源以已能直读的固定证据为准，FEVEROUS 当备选。其证据正文依赖约 10 GB 的原版页包。[数据与证据格式](https://fever.ai/dataset/feverous.html) · [许可说明](https://arxiv.org/html/2106.05707) |
| AttrEval-GenSearch | 手工校对的出处评测，原生 `Extrapolatory` 表示来源不足。 | 作者允许研究使用。公开手工集只有 242 条，未达到 300 条要求，排除。[作者说明](https://github.com/OSU-NLP-Group/AttrScore) |

D3 的来源为 SciFact 和 FEVER。只选原金标支持或反驳、有原生句子级证据组且存在非空删后证据的主张。SciFact 使用被标注摘要的句子索引。FEVER 使用官方 2017 版维基的原证据句索引，取一个完整的原标注证据组并配左右邻句。在已提供的文本内按原索引贪心删除最少可复现的证据，直至每个完整可见的标注组都被命中，且删后仍有正文。贪心每步优先覆盖更多尚未命中的组，同数时依字典序选句。D3 的人审金标仅适用于原完整证据，删后证据不足是按构造。FEVER 原文证据按训练与共享任务许可获取，并保存具体语料分片出处。[FEVER 数据与证据格式](https://fever.ai/dataset/fever.html) · [FEVER 许可](https://fever.ai/download/fever/license.html)
