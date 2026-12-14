# M1 任务 B · ChatGPT Pro 官方订阅直连补充协议

北京时间 2026-12-14 02:50:03。Ethan 同意任务 B 改走官方 Sign in with ChatGPT 订阅直连，只使用 ChatGPT Pro 的套餐内额度。该补充协议固定通道变动和试点前的核验要求。候选题、统计、阶段停点仍依原候选预注册。

- **请求。** 使用本地应用 `M1 Task B Research` 的独立 OAuth 注册。通过同一授权凭据读取官方账号目录并调用公开 Responses 接口。每次请求只含原 `instructions` 文本和一条原用户题面，`store:false`、`stream:true`，省略工具、续接 ID 和不受此订阅通道支持的参数。CLI 运行时附加的提示和工具机会随通道变化而改变。每条请求保存官方原始 SSE、有用的非敏感响应元数据、耗时和用量。终结应答的服务端 `response.model` 用于核验实际标识。 [授权与模型目录](https://developers.openai.com/siwc/token-sharing-open-source/models-and-inference) · [直连限制](https://developers.openai.com/siwc/token-sharing-open-source/preview-limitations)
- **模型与推理。** 优先 GPT‑6 Luna 与 GPT‑6.1 Sol。6.1 Sol 只有在账号目录中缺席时才启用候选备用 GPT‑6.2 Sol。Luna 使用 `medium`，6.1 Sol 与备用 6.2 Sol 使用 `low`。这是冻结到请求参数中的指定值，以本机 Codex CLI 0.171.0-alpha.13 随附目录的默认强度为依据，尽可能延续原方案。直连接口自有默认值和账号配置可能不同，故请求显式给定 `reasoning.effort`。返回值如有提供则逐条核对，并报告缺失。账号目录证据和最终选定的两个模型进入实际部署冻结。 [Responses 推理强度](https://developers.openai.com/api/docs/guides/reasoning#reasoning-mode)
- **付费保护。** OAuth 浏览器授权由 Ethan 完成，并选个人 Pro 工作区、允许应用使用 ChatGPT 套餐。试点前由 Ethan 核实「设置 → 用量」中，已保存的外部应用使用付费 credits 的开关处于关闭，或此应用的用量上限低于 100%。两者任一有明确账号侧证据即可。记录核验时间和方式。授权成功或目录可见本身无法证明付费保护。运行器没有 API Key、付费备用通道或自动购买入口。 [外部应用使用额度的控制](https://help.openai.com/en/articles/20001542-using-your-chatgpt-plan-in-other-apps-and-sites)
- **试点额度。** 仍为 15 条／模型。按每模型区段记录面板前后读数、时间、窗口或周上限重置点、取整精度和同窗其他使用。以账号上实际可见设施为准。官方说明 Pro 直连没有 Plus 的共享五小时窗口，因此 Pro 的五小时外推标为不适用。可核验周用量变化时才据此外推标准版，token 用量单独报告。 [直连套餐用量口径](https://developers.openai.com/siwc/token-sharing-open-source/profiles-and-sessions#tracking-usage)
- **停点。** 浏览器授权入口只做身份、权限和模型目录检查。付费保护、账号目录、模型、实际试点日志规则和程序指纹核验后才冻结试点部署并派发。试点报告出来后由 Ethan 选择正式档位。Claude 和 Gemini 暂缓。
