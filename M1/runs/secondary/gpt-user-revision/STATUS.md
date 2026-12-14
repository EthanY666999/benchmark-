| 模型 | 通道 | 计划 | 已提交 | 状态 |
| --- | --- | --- | --- | --- |
| GPT‑6 Luna | ChatGPT 订阅直连，零工具 | 600 | 0 | 未运行，授权未完成 |
| GPT‑6.1 Sol | ChatGPT 订阅直连，零工具 | 600 | 0 | 未运行，授权未完成 |
| Claude | 暂缓 | — | 0 | 按用户最新要求暂缓 |

两份 GPT 计划使用完全相同的题目、指令和顺序。首次授权校验遇到 HTTP 403。用旧客户端请求公开签名密钥时复现了同样的错误，修正后已从官方地址取得并预检签名密钥。第二次授权窗口到期，未取得账号级模型清单。需用户在浏览器完成 ChatGPT 授权，之后只派发账号中明确可用的模型。 [GPT 修订计划](runs/secondary/gpt-user-revision/PLAN_MANIFEST.json) [订阅通道与验证](runs/secondary/gpt-user-revision/SIWC_RUNNER.md)
