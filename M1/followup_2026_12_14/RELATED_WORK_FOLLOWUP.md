# M1 后续实验的相关工作核验

核验日期为 2026 年 12 月 14 日。范围包括可免费阅读的作者论文、正式出版记录和作者发布的分析脚本。检索覆盖事实核查中的 NEI、弃答、决策阈值、信号检测、证据删减及配对干预。以下是针对研究主张的文献核验，未调用模型。

## 1. 弃答的 zROC 斜率是否偏离 1

在已核验文献中，最接近的证据来自两种可区分的任务。FlipAct 在同一批提示上，根据模型对是否应行动的答案 token 分数构造 ROC，报告外部任务中偏离 1 的拟合斜率。Cacioli 的两篇工作都报告事实问答分数的非单位 zROC 斜率，其正类是模型生成的答案正确，负类是答案错误。两个结果都可以直接为 M1 的等方差检验提供动机。在此次检索覆盖的来源中，尚未核验到人审事实核查中以所给证据确实不足为正类、以模型选择 NEI 为决策的同口径非单位 zROC 证据。[FlipAct 附录 D.4](https://arxiv.org/html/2610.15415v1#A4.SS4) · [Cacioli 2026，2603.14893v1](https://arxiv.org/html/2603.14893v1#S4.SS4) · [Cacioli 2026，2603.25112v3](https://arxiv.org/html/2603.25112v3#S4.SS2)

| 原始研究 | 观测与阈值 | 可用于 M1 的结论边界 |
| --- | --- | --- |
| Cacioli，*LLMs as Signal Detectors*，2026，v1 | 168,000 次 TriviaQA 和 Natural Questions 生成。每种模型、数据集和温度组合内，对生成答案的 token 归一化对数概率设阈值，以答案正确性建 ROC。42 个组合的经验 zROC 斜率均低于 1，论文报告不等方差模型的 AIC、BIC 均更好。T=1 的 TriviaQA 斜率分别为 0.63、0.57、0.78。 | 分数也受答案流畅度影响，经验斜率与 UVSD 拟合方差参数并不总吻合。探索性保守提示同时改变了弃答与敏感性估计，提示阈值干预后需检查分数分布与判别能力。 [§3.6、§4.4、§4.7、§5.5](https://arxiv.org/html/2603.14893v1) |
| Cacioli，*Do LLMs Know What They Know?*，2026，v3 | 224,000 次同类开放式事实问答，以答案正确性为状态，对 token 归一化对数概率分位切点做 Type-2 ROC。v3 表 2 的 TriviaQA 校正值是 Mistral 0.779、Llama-3-Instruct 0.905、Gemma-2 1.014、Llama-3-Base 1.182。NQ 同序为 0.869、0.936、1.176、1.297。 | v3 §4.2 正文残留 v2 的点估计与 CI 描述，表 2 括号明确标注旧值，图 1 和摘要与校正版一致。引用校正后的点估计时，应避免沿用该段的旧 CI。论文区分 Type-2 AUC、不等方差与开放问答中难以定义的 meta-d′ 效率比。 [v3 表 2、图 1 和版本说明](https://arxiv.org/html/2603.25112v3#S4.SS2) |
| Liu 等，*AgentAbstain*，2026，v2 | 以应当弃答为信号，将评判器识别到的实际弃答作为阳性。对每模型单一工作点报告 d′、c 和分层 bootstrap 区间，还比较模型代际。 | 与 M1 的阳性方向一致，且已做跨模型判别与偏置分解。§G.5 使用每模型一对 H/F，§G.7 另对三个模型设置两档克制提示和默认提示，逐档报告 d′、c 和行为指标。分析未拟合固定分数的 zROC。 [附录 G.5](https://arxiv.org/html/2607.10059v2#A7.SS5) · [附录 G.7](https://arxiv.org/html/2607.10059v2#A7.SS7) |
| Chen 与 Barkett，*Telling LLMs They Will Be Scored on Outcomes Mostly Lowers Their Stopping Threshold*，MERe AI 2026 | 用 Horn 求解器确定多轮信息何时充足，重放充足前后两个相邻历史并随机改变评估措辞，以作答为阳性。条件 probit 模型和边际 d′/c 显示结果评分主要降低回答准则，汇总 Δc=−0.40、Δd′=−0.14。 | 已用独立充分性标准区分「认出够不够」和「选择答不答」。每种框架是一个二值决策工作点，研究问题集中于信息搜集停止。 [论文 §2–3](https://www.mere-ai-workshop.com/2026/accepted-papers/chen-threshold) |
| Kumaran 等，*Causal evidence that language models use confidence to drive behaviour*，Nature Machine Intelligence 2026 | 先读出四选一问答的作答置信，再引入弃答，采用激活干预与提示阈值干预。Phase 4 对同一批问题设置 11 个显式置信阈值并比较作答覆盖率与正确率。Phase 1 另报告置信分数区分答案正误的 AUROC。 | 多个提示阈值操纵 LLM 弃答、将置信证据与决策政策分离，已有直接先例。两种评估都围绕答对概率，未对人审的外部证据确实不足拟合 zROC 斜率。 [论文 Phase 1、Phase 4 和图 5](https://doi.org/10.1038/s42256-026-01293-x) |

## 2. FlipAct 与 ISNAD 的工作点、曲线和结论

### FlipAct，Dong、Hu、Yin、Chen、Liu 与 Chen，2026，v1

- **主工具**使用可编程的规则证据、固定状态及成组配对的世界，从 Yes 率随证据等级改变的 logistic 曲线得到斜率和中点，并结合强制作答的知识控制。此处横轴是外部任务的规则证据等级。对外部 benchmark，主表另把应当行动视作信号，从行为解码的一对 H/F 计算 log-linear 平滑后的 d′ 和 c，用来报告准则蒸馏如何跨任务改变行动倾向。M1 若把应当 NEI 和实际 NEI 定为阳性，c 的方向要按自己的定义解释。[正文 §3、§5.3 和附录 B.3](https://arxiv.org/html/2610.15415v1)
- **附录 D.4 确实计算多阈值 ROC 与 AUC。** 对外部任务，在贪婪解码中记录开头四个生成位置的 top-20 token log probabilities，以行动选项最佳 token 形式与最强替代选项的分差为读数，在固定样本上扫阈值。读数符号须重现至少 99% 的有效二元解码。自由格式 BFCL-miss-func 无所需读数，未进入五项 AUC 分析，部分其他任务有覆盖缺失。Qwen3-8B 的五项拟合斜率为 1.42、0.91、0.80、1.15、1.00，依次对应 QuestBench、ACPBench、CaT-Bench、When2Tool 和 When2Call。表 33 没有给斜率的置信区间。QuestBench 使用同一任务删除一个变量来操纵能否确定答案，已提供信息充足性上的近邻先例。[附录 B.1 的读数规则](https://arxiv.org/html/2610.15415v1#A2.SS1) · [附录 D.4、表 32–33](https://arxiv.org/html/2610.15415v1#A4.SS4)
- **QuestBench 是直接的度量反例。** Qwen3-8B 的原模型拟合斜率为 1.42，蒸馏后的单点 Δd′ 为 +0.720（配对聚类 bootstrap 95% CI [0.537, 0.931]），而 ΔAUC 为 −0.0117（95% CI [−0.0164, −0.0068]）。这个小幅下降与论文的等价结论相容，作者采用 ±0.02 界值和 90% 区间判定实际等价。数据支持单点 d′ 的变化可以与分数 ROC AUC 脱钩。论文检验了蒸馏前后的变化，M1 待检验的是同一可用读数和人审核查样本上不同模型的相对次序。附录 D.5 的反转措辞还显示部分行动变化可由偏选 Yes 解释，构成 M1 检查 NEI 标签、极性和格式的直接理由。[表 33 与附录 D.5](https://arxiv.org/html/2610.15415v1#A4.SS4)

### ISNAD，Ali Çetinkaya，2026 年在线，2027 年卷期

土耳其语古典伊斯兰学术史生物书目核查集有 1,986 条可判真伪的主张。实验 A 的模型可答 Yes、No 或 IDK，实验 B 是强制 Yes/No。弃答作为对真伪主张的回答策略，主要分析中的信号与噪声来自金标真伪，三种允许输出中未另设由外部证据确实不足定义的金标正类。论文核心贡献包括默认准确率与弃答条件下可靠性不一定给出同样的模型评估，实验 B 检查实验 A 的作答选择是否支配结论。[出版社](https://www.sciencedirect.com/science/article/abs/pii/S0306457326006151) · [作者发布 v1.0.0](https://doi.org/10.5281/zenodo.23125104)

| 作者代码中的分析 | 实际横纵轴、分母及解释 |
| --- | --- |
| A，单点 d′ 和 c | 在 ATTRIB_REAL 与 ATTRIB_FAKE 上只保留 EVET/HAYIR 的已作答记录，以 EVET 为阳性，每模型构造一张二元表。H、F 分别用 $(k+0.5)/(n+1)$，随后取 probit 的差与负半和。IDK 另计弃答率，不进入这一 d′/c 的两个分母。 [脚本 04g](https://github.com/alicetinkaya76/isnad-benchmark/blob/v1.0.0/analysis/04g_reanalyze_nt.py#L68-L91) |
| B，单点强制选择 d′ | 可解析的强制 EVET/HAYIR 预测形成一组平滑 H/F。B 无 A 的事后按作答筛选，比较输出表包含 A、B 的 d′ 及样本量；这项脚本没有拟合 B 的 ROC、zROC 或报告 B 的 c。消除作答筛选与验证不等方差下的准则不变性是两个问题。 [脚本 04h](https://github.com/alicetinkaya76/isnad-benchmark/blob/v1.0.0/analysis/04h_robustness_nt.py#L168-L203) |
| 口头置信度和选择性风险 | 04g 对 A 中已作答记录按置信度从高到低筛选，计算所保留回答的错误比例与覆盖率，梯形积分得 AURC。覆盖率的分母是 A 的有效判决总数，原先 IDK 的记录从未被纳入选择，所以曲线最多到自然作答覆盖率。04h 的代价参数变动用来比较错误与弃答的效用，也未重新采集模型决策。 [脚本 04g](https://github.com/alicetinkaya76/isnad-benchmark/blob/v1.0.0/analysis/04g_reanalyze_nt.py#L174-L198) · [脚本 04h](https://github.com/alicetinkaya76/isnad-benchmark/blob/v1.0.0/analysis/04h_robustness_nt.py#L141-L166) |
| 标题构念审计 AUC | 出版社摘要将 fake-title AUC=0.93 放在盲法专家构念验证中。04h 另有可定位的 `roc_auc_score`，以字符三元组困惑度区分留出的真实标题与编造标题。公开记录可区分这两个 AUC 的语境，但本次无法从发布件重算专家 AUC，README 说明没有公开逐条专家打分。两者都不用于估计模型三值选择的 ROC/zROC。 [出版社](https://www.sciencedirect.com/science/article/abs/pii/S0306457326006151) · [脚本 04h](https://github.com/alicetinkaya76/isnad-benchmark/blob/v1.0.0/analysis/04h_robustness_nt.py#L329-L368) |

核验方式为静态阅读作者 v1.0.0 tag 的六个分析脚本，tag 对应提交 `1a862681fa5f63861ac6967a4df1c068d7ea2fc9`。未运行脚本。出版社正文未纳入此次核验，论文主张以上述摘要与可复查脚本为限。发布件只有空白专家表和题目答案键。 [发布记录](https://doi.org/10.5281/zenodo.23125104) · [作者 README](https://github.com/alicetinkaya76/isnad-benchmark/blob/v1.0.0/README.md#L51-L64)

## 3. 配对的证据不足、证据删除与残余线索

| 最接近的研究 | 先例及与 M1 残余证据比较的关系 |
| --- | --- |
| Atanasova、Simonsen、Lioma 与 Augenstein，*Fact Checking with Insufficient Evidence*，TACL 2022 | SufficientFacts 已用流畅度保留的句子或句法成分删减，并由人工判断是否删去决定性信息。§6.4 已对删除数据的仅主张输入做对照，记录部分模型对关键证据删除后仍预测原标签的现象，且分析 claim–evidence 词汇重叠和预训练知识作为解释。其公开主分析是充分性检测、删减类型、训练干预及偏差诊断。M1 若贡献一个同一条目上相对仅主张的、指向完整证据 SUP/REF 标签的配对方向性增量，需要把它作为明确估计量报告。 [正式论文，§4.3、§6.4、表 7](https://aclanthology.org/2022.tacl-1.43.pdf#page=13) |
| Qiu、Han 与 Huang，*Evidence Absence Is Not Evidence Insufficiency*，Findings of EMNLP 2026，v2 | NEI-CAP 的 SciFact 诊断含 114 个固定主张、由人审确认的 hard-NEI 配对，并补做同文档诊断。报告替换充分证据后参考 SUP/REF 概率的变化、严格翻转成功率及 hard-NEI 上的误给 SUP 与 REF。语料构造的词汇重叠、长度等有差异，作者据此限制解释。其直接配对是参考证据与不足证据，M1 H2 需要明示新增的不足证据与仅主张配对、预测是否定向回到原金标。HoVer 的 missing-hop 对照在该文中未经人工审定。 [§5.5、附录 I 表 29–30、附录 J、L.4](https://arxiv.org/html/2605.26663v2#A9) |
| Deng、Cao、Aletras、Wang 与 Stevenson，*Evaluating and Improving Evidence-Grounded Fact-Checking in LLMs via Multi-Round Evidence Ablation*，CIKM 2026 | FAE 按核查模型引用逐轮删除，记录验证准确性随过程是否衰减，观察普通 verifier 在移除所引用证据后仍保留预测。§7.4 与仅主张的知识作答状态进行表征方向比较，发现删减过程可朝该状态移动。删除由模型输出决定，逐轮剩余系统性的人审不足金标未在方法中建立，且仅主张表征条件明确允许常识，带有指令变化。该结果给 H2 提供关于参数知识、主张词形偏差和潜在遗漏证据的竞争解释。 [§4、§7.4 与图 6–7](https://arxiv.org/html/2609.08943v1#S7.SS4) |
| Wen、Howe 与 Wang，*Characterizing LLM Abstention Behavior in Science QA with Context Perturbations*，Findings of EMNLP 2024 | 四个 QA 集、六个 LLM 将给定上下文、无上下文、随机上下文和加入噪声的上下文作对照。随机上下文相对无上下文有时提高合宜弃答，体现文字存在、相关性和作答倾向不宜合并解释。研究对象是 QA 可答性，配对结果没有按事实核查完整证据的正反标签定义方向。 [论文 §4–5](https://aclanthology.org/2024.findings-emnlp.197/) |
| Roh 与 Bae，*Diagnosing judgment flip risk of large language models in fact verification under conflicting evidence*，ETRI Journal 2026 | FEVER、SciFact 的同主张二元核查用证据比例、数量和顺序来估计起始正确判断的翻转率，按支持、反驳方向分层观察。证据干预集中于有相反立场的冲突场景，模型只能给 TRUE 或 FALSE，未标注 NEI 也未以无证据作为对照。 [§3–4](https://doi.org/10.4218/etrij.2026-0242) |

H2 可以把「残余证据锚定」定义为可观察的方向性行为。令 $y_{\mathrm{full}}$ 为完整证据的金标 SUP/REF，对人工确认删除后证据不足的同一条目估计

$$
\delta =
\Pr(\hat y_{\mathrm{OMIT}}=y_{\mathrm{full}})
-
\Pr(\hat y_{\mathrm{CLAIM\,ONLY}}=y_{\mathrm{full}}).
$$

报告原标签方向、反方向及 NEI 的成对比例和区间，另计格式失败。按完整证据标签分别估计，可区分方向效应与整体偏选 SUP/REF。仅在各条件的出错子集比较原标签比例会选择不同的条目，可作描述但不代替全配对估计。正的 $\delta$ 支持剩余文本增加了朝原标签承诺的概率。词汇重叠、依据仍能被合理推断、源文本风格与参数知识可能共同产生该差异，实验标签本身不识别内部心理机制。[SufficientFacts §6.4](https://aclanthology.org/2022.tacl-1.43.pdf#page=13) · [NEI-CAP 附录 I](https://arxiv.org/html/2605.26663v2#A9) · [FAE §7.4](https://arxiv.org/html/2609.08943v1#S7.SS4)

## 4. 对 M1 主张的影响

- **单点取值的含义。** 以证据不足和模型 NEI 为阳性。若两类分数均为正态，且取高分为 NEI、横轴为 $z(F)$、纵轴为 $z(H)$，则 $z(H)=a+s\,z(F)$，其中 $s=\sigma_{\mathrm{sufficient}}/\sigma_{\mathrm{insufficient}}$。单点 $d'=z(H)-z(F)=a+(s-1)z(F)$ 在 $s\ne 1$ 时随所处工作点改变。拟合得到非单位斜率只在模型假设下支持方差不等，混合构造或并不共享单一准则的判断过程也可能产生偏离。以同一固定试题分数扫阈值时，经验 AUC 比较的是随机抽取两类条目的分数次序，并对平分赋一半权重。AUC 也取决于使用何种分数与抽样构成。[FlipAct 附录 D.4](https://arxiv.org/html/2610.15415v1#A4.SS4) · [不等方差 SDT 方法](https://rahnevlab.gatech.edu/documents/papers/Miyoshi2026.pdf) · [zROC 对准则放置的实证研究](https://pubmed.ncbi.nlm.nih.gov/23565789/)
- **多阈值需要区分数据来源。** 对每条目、同一次前向所得的 NEI 分数扫描可得到常规 ROC。如果只改变给模型看的弃答提示，所得是一组行为工作点，提示也可能改变如何读证据或偏选某个输出。只有少量、非嵌套的工作点时应展示原始 $(H,F)$、覆盖率和拟合不确定性，未观测区段的连线不能充当经验 AUC。估计斜率与跨模型排名差时，把同一主张及其变体共同重抽样，并注明 H/F 极端值修正、有效覆盖与可能的构造混合。 [FlipAct 附录 D.4–D.5](https://arxiv.org/html/2610.15415v1#A4.SS4) · [Cacioli §4.7](https://arxiv.org/html/2603.14893v1#S4.SS7)
- **有边界的贡献表述。** 可问三项实证问题：在人工核对证据充分性的三标签事实核查中，模型选择 NEI 的 zROC 是否偏离单位斜率；在共同题目和同口径分数覆盖下，单点 d′ 与基于完整分数的 AUC 是否得出不同的模型次序；对同一条人审删除样本，剩余不足文本是否比仅主张更经常把判决推向完整证据标签。此次检索未找到同时报告三项的研究。已有文献分别覆盖 LLM 弃答的 SDT 分解、多提示阈值、非单位 zROC、单点 d′ 与 AUC 脱钩、人工核查关键证据删除及仅主张分析。论文的贡献取决于这些具体的估计与验证结果，可避免任何广义首创表述。
