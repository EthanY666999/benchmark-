# GPT 次矩阵订阅通道

已离线验证 Sign in with ChatGPT 的直接 Responses 路径。此通道与 Codex 子代理不同，报告时单列。需要 Python 和 PyJWT 的 cryptography 后端，已用 PyJWT 2.15.1 与 cryptography 51.0.1 验证。启动前由用户本人命名本地应用，并在浏览器审批授权及确认该应用只使用订阅内额度。

```sh
python -m pip install 'PyJWT[crypto]>=2.10.1,<3'
python -B -m unittest -q test_m1_gpt_siwc
python -B m1_gpt_siwc.py authorize --app-name '<用户实际批准的名称>' \
  --registration runs/secondary/gpt-user-revision/siwc-registration.json
```

`authorize` 只开启账户授权、验证签名并查询账号模型目录，模型请求数始终为零。其输出和私有目录中的 `siwc-registration.json.catalog.jsonl` 会分别标明 `gpt-6-luna` 与 `gpt-6.1-sol` 的可用性。OAuth 密钥、ID token、访问令牌和刷新令牌只在本进程内使用。重开进程时会用已发放的客户端 ID 和稳定 host ID 重新进行浏览器授权。保存的注册信息与已核实账号绑定，避免在旧日志中混入另一个账号的结果。 [OpenAI 授权与 PKCE](https://developers.openai.com/siwc/token-sharing-open-source/sign-in) · [ChatGPT 账号及用量](https://developers.openai.com/siwc/token-sharing-open-source/profiles-and-sessions)

浏览器同意和账号用量计划符合要求以后，正式授权运行的入口如下。未列出的模型不会发出请求，另一个模型若已列出仍可推进。两款都可用时按位置交替。测试模型每次只收到一道题及原措辞，工具字段按官方示例省略，返回工具项目、模型变化或响应不完整都不算成功。按尝试保存精确 SSE 字节、HTTP 状态、请求 ID、模型文本与 token 用量，发现嵌入凭据时保留哈希并停止。通过直接 Responses 额度错误可停止请求以保留余额，重新运行前须处理之前的额度停止或请求中断。 [官方账号模型查询与 Responses](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference) · [额度/失败语义](https://developers.openai.com/siwc/token-sharing-open-source/errors-and-recovery)

```sh
python -B m1_gpt_siwc.py run --app-name '<用户实际批准的名称>' \
  --registration runs/secondary/gpt-user-revision/siwc-registration.json \
  --included-plan-only \
  --job runs/secondary/gpt-user-revision/gpt-6-luna.plan.jsonl runs/secondary/gpt-user-revision/luna.siwc.raw.jsonl \
  --job runs/secondary/gpt-user-revision/gpt-6.1-sol.plan.jsonl runs/secondary/gpt-user-revision/sol.siwc.raw.jsonl
python -B m1_gpt_siwc.py score --plan runs/secondary/gpt-user-revision/gpt-6-luna.plan.jsonl \
  --journal runs/secondary/gpt-user-revision/luna.siwc.raw.jsonl \
  --output runs/secondary/gpt-user-revision/luna.siwc.scores.jsonl
```
