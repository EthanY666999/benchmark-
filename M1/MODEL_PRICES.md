# 智星云模型价目

模型广场公开接口当前版本为 `a42d372ccf0b5dd13ecf71203521f9d2`。默认组及 VIP 组倍率均为 1，平台人民币换算倍率为 1，每 ¥1 对应 500,000 quota。下表是当前公开费率乘以各计费组件折扣后的报价。文本均以人民币每百万 token 计费。逐请求实际费用可按 `request_id` 从账户使用日志核对。 [模型广场](https://gpu.ai-galaxy.cn/modelBusiness/deepai) [报价公式](https://gpu.ai-galaxy.cn/assets/deepai-CWWAaJvR.js) [账户使用日志](https://gpu.ai-galaxy.com/modelBusiness/bill)

授权 API 清单有 22 个 ID，公开市场有 21 个 ID，交集有 20 个。17 个获授权的普通文本模型有可用于 M1 的报价。 [公开模型名单请求](https://gpu.ai-galaxy.cn/api/deepai/get_model_list) [授权名单请求](https://token.ai-galaxy.com/v1/models)

## 普通文本模型

| 模型 ID | 厂商 | 档位 | 输入 | 输出 | 缓存读 | 缓存写 | 缓存写 1 小时 |
|---|---|---|---:|---:|---:|---:|---:|
| `deepseek-v4-flash-0731` | DeepSeek | 低谷 | 0.87 | 2.61 | 0.029 | — | — |
| `deepseek-v4-flash-0731` | DeepSeek | 高峰 | 1.74 | 5.22 | 0.058 | — | — |
| `deepseek-v4-pro-0813` | DeepSeek | 低谷 | 2.025 | 6.075 | 0.0675 | — | — |
| `deepseek-v4-pro-0813` | DeepSeek | 高峰 | 4.05 | 12.15 | 0.135 | — | — |
| `deepseek-v4.1-flash` | DeepSeek | 低谷 | 0.4 | 1.6 | 0.008 | — | — |
| `deepseek-v4.1-flash` | DeepSeek | 高峰 | 0.8 | 3.2 | 0.016 | — | — |
| `deepseek-v4.1-flash-1017` | DeepSeek | 低谷 | 0.38 | 1.52 | 0.0076 | — | — |
| `deepseek-v4.1-flash-1017` | DeepSeek | 高峰 | 0.76 | 3.04 | 0.0152 | — | — |
| `glm-5.3` | 智谱GLM | 固定 | 4 | 14 | 1 | — | — |
| `glm-5.3-flash` | 智谱GLM | 固定 | 0.44 | 1.54 | 0.1265 | — | — |
| `glm-5.3-flash-x` | 智谱GLM | 固定 | 1.5 | 5.25 | 0.4275 | — | — |
| `glm-5.4` | 智谱GLM | 固定 | 3.2 | 11.2 | 0.8 | — | — |
| `kimi-k3` | Kimi | 固定 | 10.4 | 52 | 1.04 | 10.4 | 20.8 |
| `kimi-k3.1-pro` | Kimi | 固定 | 7.28 | 38.08 | 0.728 | 7.28 | 14.56 |
| `kimi-k3.1-pro-highspeed` | Kimi | 固定 | 16.9 | 88.4 | 0.845 | 16.9 | 33.8 |
| `minimax-m3` | MiniMax | 输入 ≤ 512,000 | 1.407 | 5.628 | 0.2814 | — | — |
| `minimax-m3` | MiniMax | 输入 > 512,000 | 2.814 | 11.256 | 0.5628 | — | — |
| `MiniMax-M3.1-Flash` | MiniMax | 固定 | 0.97 | 3.88 | 0.097 | — | — |
| `MiniMax-M4` | MiniMax | 固定 | 4.65 | 18.6 | 0.279 | — | — |
| `qwen3.8-flash` | 通义千问 | 固定 | 0.48 | 1.62 | 0.06 | 0.075 | — |
| `qwen3.8-max` | 通义千问 | 固定 | 5.4 | 16.2 | 0.675 | 6.75 | — |
| `qwen4-max` | 通义千问 | 固定 | 4.5 | 13.5 | 0.225 | 5.625 | — |

DeepSeek 工作日按上海时区 09:00–12:00、14:00–18:00 收取高峰价，窗口左闭右开。工作日其他时段和周六、周日全天按低谷价。规则按星期取值。短横线表示价目未列该计费项。

## 专用模型和名单差异

| 模型 ID | 公开报价及适用范围 |
|---|---|
| `MiniMax-H3` | 视频生成 768P ¥0.175/秒、2K ¥0.28/秒，另有带输入素材及其他任务的计费规则。 |
| `wan3.0-video` | 480P ¥0.12/秒、720P ¥0.24/秒、1080P ¥0.48/秒。 |
| `wan3.0-video-prime` | 480P ¥0.2475/秒、720P ¥0.495/秒、1080P ¥0.99/秒。 |
| `doubao-seedream-5-5-261028` | 仅公开市场可见。每张成功输出随像素档位为 ¥0.091、¥0.161 或 ¥0.364。基础规则还列参考图费用，见公开原始报价。 |
| `doubao-seedance-2-0-260128`、`doubao-seedance-2-5-260628` | 仅授权清单返回。公开价目无对应报价。 |

原始价目 SHA-256 为 `5c1fec2a88499e50a4a2e80f16cc46a9771fca26d1c47ce3ceaef625da8b3b80`。`MODEL_PRICES.json` 保存每个模型的原始表达式、金额单位及两个名单的来源哈希。`m1_cost.py` 按请求使用量计算报价推算额，预算台账依据平台 key 用量的差额。后台消费记录绑定的是账号登录态，并可按请求 ID 核验费用及缓存用量。 [后台账单前端](https://gpu.ai-galaxy.cn/assets/bill-BBe0j9Ua.js)
