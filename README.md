# M1 事实核查实验归档

M1 研究事实核查模型辨别证据是否充分的能力，以及模型给出方向性判决的阈值。

- `M1/` 保存研究动机、预注册、冻结计划、数据来源、实验代码、逐题日志、统计、图表和成本账本。
- `monitoring/` 保存「实验」与「实验监控」的工作记录。
- `BACKUP_MANIFEST.json` 记录本次快照的时间、文件大小及原始 SHA-256。数据集来源、固定版本与许可见 `M1/DATA_MANIFEST.json` 和各数据集随附说明。

## 还原与核对

在仓库根目录运行以下命令，即可还原三个无损压缩的大文件并核对归档内容。

```sh
gzip -dk M1/plans/main.jsonl.gz M1/runs/main.a.journal.jsonl.gz M1/runs/main.b.journal.jsonl.gz
shasum -a 256 -c BACKUP_SHA256SUMS.txt
```

Python 依赖见 `M1/requirements.txt`。使用项目脚本 `M1/m1_reproduce.py` 可离线重放已记录的请求结果。若快照采自运行中的任务，日志保留截取时已写完的记录，其中可能有开始但尚未结束的尝试。

本公开归档保留实验成本与逐题日志。账户订阅、用量与余额的原始快照留在本地。未进入正式实验的 HealthVer 候选数据保留来源与校验信息。
