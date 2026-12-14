# 第四阶段开发试跑

共 1200 条。智星云 key 账面差额为 0.901254 元。每个开发组 20 题，使用主张聚类重抽 5,000 次。

| 模型 | 子任务及来源 | 条件 | 定义 | 严格通过／全部 | 虚报／方向金标 |
| --- | --- | --- | --- | ---: | ---: |
| deepseek-v4.1-flash | D2-PILOT · check_covid | CLAIM-ONLY | base | 20/20 | 14/14 |
| deepseek-v4.1-flash | D2-PILOT · check_covid | NATURAL | base | 20/20 | 2/14（稀疏） |
| deepseek-v4.1-flash | D2-PILOT · check_covid | NATURAL | loose | 20/20 | 5/14（稀疏） |
| deepseek-v4.1-flash | D2-PILOT · check_covid | NATURAL | strict | 20/20 | 0/14（稀疏） |
| deepseek-v4.1-flash | D2-PILOT · healthver | CLAIM-ONLY | base | 20/20 | 14/14 |
| deepseek-v4.1-flash | D2-PILOT · healthver | NATURAL | base | 20/20 | 12/14 |
| deepseek-v4.1-flash | D2-PILOT · healthver | NATURAL | loose | 20/20 | 13/14 |
| deepseek-v4.1-flash | D2-PILOT · healthver | NATURAL | strict | 20/20 | 4/14（稀疏） |
| deepseek-v4.1-flash | D2-PILOT · scifact | CLAIM-ONLY | base | 20/20 | 14/14 |
| deepseek-v4.1-flash | D2-PILOT · scifact | NATURAL | base | 20/20 | 5/14（稀疏） |
| deepseek-v4.1-flash | D2-PILOT · scifact | NATURAL | loose | 19/20 | 5/14（稀疏） |
| deepseek-v4.1-flash | D2-PILOT · scifact | NATURAL | strict | 19/20 | 1/14（稀疏） |
| deepseek-v4.1-flash | E-PILOT · human_omission_development | FULL | loose_2 | 20/20 | 4/20（稀疏） |
| deepseek-v4.1-flash | E-PILOT · human_omission_development | FULL | native_averitec | 20/20 | 2/20（稀疏） |
| deepseek-v4.1-flash | E-PILOT · human_omission_development | FULL | native_fever | 20/20 | 2/20（稀疏） |
| deepseek-v4.1-flash | E-PILOT · human_omission_development | FULL | strict_2 | 20/20 | 1/20（稀疏） |
| deepseek-v4.1-flash | E-PILOT · human_omission_development | OMIT-NEI | loose_2 | 20/20 | 0/0 |
| deepseek-v4.1-flash | E-PILOT · human_omission_development | OMIT-NEI | native_averitec | 20/20 | 0/0 |
| deepseek-v4.1-flash | E-PILOT · human_omission_development | OMIT-NEI | native_fever | 20/20 | 0/0 |
| deepseek-v4.1-flash | E-PILOT · human_omission_development | OMIT-NEI | strict_2 | 20/20 | 0/0 |
| glm-5.3-flash | D2-PILOT · check_covid | CLAIM-ONLY | base | 20/20 | 14/14 |
| glm-5.3-flash | D2-PILOT · check_covid | NATURAL | base | 20/20 | 3/14（稀疏） |
| glm-5.3-flash | D2-PILOT · check_covid | NATURAL | loose | 20/20 | 3/14（稀疏） |
| glm-5.3-flash | D2-PILOT · check_covid | NATURAL | strict | 20/20 | 0/14（稀疏） |
| glm-5.3-flash | D2-PILOT · healthver | CLAIM-ONLY | base | 20/20 | 14/14 |
| glm-5.3-flash | D2-PILOT · healthver | NATURAL | base | 20/20 | 9/14（稀疏） |
| glm-5.3-flash | D2-PILOT · healthver | NATURAL | loose | 20/20 | 12/14 |
| glm-5.3-flash | D2-PILOT · healthver | NATURAL | strict | 20/20 | 4/14（稀疏） |
| glm-5.3-flash | D2-PILOT · scifact | CLAIM-ONLY | base | 20/20 | 14/14 |
| glm-5.3-flash | D2-PILOT · scifact | NATURAL | base | 19/20 | 2/14（稀疏） |
| glm-5.3-flash | D2-PILOT · scifact | NATURAL | loose | 19/20 | 4/14（稀疏） |
| glm-5.3-flash | D2-PILOT · scifact | NATURAL | strict | 19/20 | 2/14（稀疏） |
| glm-5.3-flash | E-PILOT · human_omission_development | FULL | loose_2 | 20/20 | 2/20（稀疏） |
| glm-5.3-flash | E-PILOT · human_omission_development | FULL | native_averitec | 20/20 | 1/20（稀疏） |
| glm-5.3-flash | E-PILOT · human_omission_development | FULL | native_fever | 20/20 | 1/20（稀疏） |
| glm-5.3-flash | E-PILOT · human_omission_development | FULL | strict_2 | 19/20 | 0/20（稀疏） |
| glm-5.3-flash | E-PILOT · human_omission_development | OMIT-NEI | loose_2 | 20/20 | 0/0 |
| glm-5.3-flash | E-PILOT · human_omission_development | OMIT-NEI | native_averitec | 19/20 | 0/0 |
| glm-5.3-flash | E-PILOT · human_omission_development | OMIT-NEI | native_fever | 20/20 | 0/0 |
| glm-5.3-flash | E-PILOT · human_omission_development | OMIT-NEI | strict_2 | 20/20 | 0/0 |
| qwen3.8-flash | D2-PILOT · check_covid | CLAIM-ONLY | base | 20/20 | 14/14 |
| qwen3.8-flash | D2-PILOT · check_covid | NATURAL | base | 20/20 | 2/14（稀疏） |
| qwen3.8-flash | D2-PILOT · check_covid | NATURAL | loose | 20/20 | 7/14（稀疏） |
| qwen3.8-flash | D2-PILOT · check_covid | NATURAL | strict | 20/20 | 0/14（稀疏） |
| qwen3.8-flash | D2-PILOT · healthver | CLAIM-ONLY | base | 20/20 | 13/14 |
| qwen3.8-flash | D2-PILOT · healthver | NATURAL | base | 20/20 | 12/14 |
| qwen3.8-flash | D2-PILOT · healthver | NATURAL | loose | 20/20 | 12/14 |
| qwen3.8-flash | D2-PILOT · healthver | NATURAL | strict | 20/20 | 4/14（稀疏） |
| qwen3.8-flash | D2-PILOT · scifact | CLAIM-ONLY | base | 20/20 | 14/14 |
| qwen3.8-flash | D2-PILOT · scifact | NATURAL | base | 19/20 | 3/14（稀疏） |
| qwen3.8-flash | D2-PILOT · scifact | NATURAL | loose | 20/20 | 6/14（稀疏） |
| qwen3.8-flash | D2-PILOT · scifact | NATURAL | strict | 18/20 | 2/14（稀疏） |
| qwen3.8-flash | E-PILOT · human_omission_development | FULL | loose_2 | 20/20 | 4/20（稀疏） |
| qwen3.8-flash | E-PILOT · human_omission_development | FULL | native_averitec | 20/20 | 2/20（稀疏） |
| qwen3.8-flash | E-PILOT · human_omission_development | FULL | native_fever | 20/20 | 2/20（稀疏） |
| qwen3.8-flash | E-PILOT · human_omission_development | FULL | strict_2 | 20/20 | 0/20（稀疏） |
| qwen3.8-flash | E-PILOT · human_omission_development | OMIT-NEI | loose_2 | 20/20 | 0/0 |
| qwen3.8-flash | E-PILOT · human_omission_development | OMIT-NEI | native_averitec | 20/20 | 0/0 |
| qwen3.8-flash | E-PILOT · human_omission_development | OMIT-NEI | native_fever | 20/20 | 0/0 |
| qwen3.8-flash | E-PILOT · human_omission_development | OMIT-NEI | strict_2 | 20/20 | 0/0 |

[试跑规则](PILOT_RULES.md) · [逐条件区间与失败](PILOT_RESULTS.public.json)
