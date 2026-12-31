# OmegaHIP v0.1.8 for Windows x64

**加快 Qwen4 和 Muse 的长文本输入，支持共享前缀缓存和 Anthropic Messages API**

建议先使用标准模式。阅读长文档时，可在聊天输入栏选择高速模式。高速模式会改变舍入方式，答案也可能变化。

![适用于 Windows 和 AMD Radeon 的 OmegaHIP v0.1.8](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-zh-Hans.png)

## 32K 输入处理

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| 模型 | 标准 | 高速 |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

E7 测试版两次运行的平均输入速度，单位为 token/s。每次输入 32,768 个词元，关闭推测解码和 KV 复用。

[32K 输入处理 · RX 7900 XTX](../../docs/images/v018-prefill-en.png)

## 主要更新

- 在 RX 7900 XTX 上，Qwen4 标准模式采用 Block-32。使用五层 Q4_K_M 草稿模型时，DFlash 2 在验证多个候选词元时共享权重。Muse Glimmer 加快了高速模式下的长文本输入，并修复了标准模式搭配 DFlash 2 处理 32K 输入时的稳定性问题。
- 在内存预算允许时，Qwen4 和 Muse 可复用多个请求的共同前缀。兼容客户端可通过 `POST /v1/messages` 获取 JSON 或流式响应。

![Qwen4 生成 Python 代码的速度为 334.2 tok/s。32K 输入标准及高速模式下，Qwen4 为 3,334 和 5,008 tok/s，Muse 为 790 和 1,397 tok/s。](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-zh-Hans.png)

## 回答质量测试

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| 答对题数 | 原有方式 | 标准 | 高速 |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

另一次 Qwen4 测试对比了原有舍入顺序、标准和高速模式。按指定顺序找出长文中三个编号的任务，三种方式均答对 50/50 题。代码以聊天形式生成，采用 HumanEval 官方测试评分。不同方式的答案可能不同。如需原有舍入顺序，请在启动前设置 `QWEN4_B32_EXACT=0` 并选择标准模式。

![自研 HIP 内核与 120,931,840 个 FP32 logits 的逐位一致性验证](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-zh-Hans.png)

## 安装与升级

1. 从同一发布页下载 `omega-hip-v0.1.8-windows-x64.zip` 及其 `.sha256` 文件，在保存目录执行以下 PowerShell 命令，仅当返回 `True` 时继续：

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解压到新文件夹并保留旧版直至确认可用。可执行文件未签名；如出现 SmartScreen 提示，请在确认来源与文件名后选择 **更多信息 → 仍要运行**。
3. 需自行保留或配置 GGUF 模型与兼容的运行时 DLL（缺少时可先运行 `.\omega-hip.exe setup --dry-run` 再运行 `.\omega-hip.exe setup --apply`）。
4. 将模型放入 `models/`，运行 `.\omega-hip.exe doctor --report`，然后启动 `start-webui.bat`（默认端口 `19488`）。

![功能与四步安装指南](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-zh-Hans.png)
