# OmegaHIP v0.1.9 for Windows x64

**16 种架构 · 20 种 GGML 量化、通用 StdTransformer 高速引擎、三级 KV 前缀缓存与 4K–16K 批量 Prefill**

原有五个系列的专用 HIP 内核未更改。 兼容性取决于张量类型和形状。加载前请检查每个 GGUF。快速预填充可能改变生成内容。 `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-zh-Hans.png)

## RX 7900 XTX 实测亮点（StdTransformer 高速 + Graph）

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| 模型（架构） | 生成速度 Fast+Graph | 相比兼容模式 | 4K / 16K 预填充 | 第二轮前缀复用 |
|---|---:|---:|---:|---:|
| `Gemma-2-2B-it` (`gemma2`) | **215.0 tok/s** | 5.90× | — | — |
| `Ministral-3-3B` (`mistral3`) | **200.7 tok/s** | 7.12× | — | — |
| `Llama-3.2-3B` (`llama`) | **192.8 tok/s** | 6.57× | **2,474** (4K, 7.18×) / **845 tok/s** (16K, 9.59×, `-150.3 s`) | **7.72×** (`705 → 91 ms`) |
| `gpt-oss-20b-MXFP4` (`gpt-oss`) | **191.7 tok/s** | 5.52× | **918 tok/s** (4K, 4.53×, `-13.2 s`) | **24.14×** (`2,240 → 93 ms`) |
| `Qwen3-4B` (`qwen3`) | **180.0 tok/s** | 7.74× | **1,614 tok/s** (4K, 8.06×, `-14.9 s`) | — |
| `Phi-4-mini` (`phi3`) | **170.3 tok/s** | 6.93× | — | — |
| `DeepSeek-Coder-V2-Lite` (`deepseek2` Legacy MLA) | **147.0 tok/s** | 3.79× | — | — |
| `Qwen3-30B-A3B` (`qwen3moe` `IQ4_XS`) | **130.2 tok/s** | 4.25× | — | — |
| `GLM-4.7-Flash` 30B-A3B (`deepseek2` Absorbed MLA) | **92.7 tok/s** | 4.80× | **743** (4K, 9.94×) / **319 tok/s** (16K, 11.05×, `-467.4 s`) | **20.33×** (`2,790 → 137 ms`) |

![OmegaHIP v0.1.9 RX 7900 XTX 实测图](../../docs/images/v019-compat-en.png)

## 主要更新

- **16 种架构 · 20 种 GGML 量化（`F32` 至 `MXFP4`）**：新增通用 `StdTransformer` 引擎支持 `llama`/`qwen2`/`qwen3`/`qwen3moe`/`gemma2`/`gemma3`/`mistral3`/`qwen2moe`/`phi3`/`gpt-oss`（`MXFP4` + Harmony）/`deepseek2`（Absorbed & Legacy MLA），并为 5 款既有引擎启用 20 量化 `compat-quant` 回退与 `inspect-compat` 预检命令。
- **8 种 `sudot4` 高速核 + Dense/MoE/MLA HIP Graph**：12 款真实 GGUF 解码达 **`92.7–215.0 tok/s`**（相对 Compat **`3.79×–7.74×`**），Graph 开关误差 `0.0`。
- **三级多槽 KV 前缀缓存与 4K–16K 高速 Prefill**：GPU + 优先保护 RAM + NVMe `.okv` 使 Open WebUI 后台任务插队后的第 2 轮 Prefill 提速 **`7.72×–24.14×`**；无屏障 Wave32 注意力 + Marlin/FP16 WMMA + 分组 MoE 使 4K–16K Prefill 提速 **`4.53×–11.05×`**（`GLM-4.7-Flash` 16K 节省 `467.4 秒`）。

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-zh-Hans.png)

## 安装或升级

1. 从同一发布页下载 `omega-hip-v0.1.9-windows-x64.zip` 及其 `.sha256` 文件，在保存目录执行以下 PowerShell 命令，仅当返回 `True` 时继续：

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解压到新文件夹，验证通过前保留旧版。
3. 保留已有 GGUF 和运行库 DLL（或运行 `.\omega-hip.exe setup --dry-run` 后执行 `.\omega-hip.exe setup --apply`）。
4. 将模型放入 `models/`，运行 `.\omega-hip.exe doctor --report`，双击 `start-webui.bat`（端口 `19488`）。

目前仅在 RX 7900 XTX（24 GiB）完成实机验证，其他 RDNA3/RDNA4 显卡为实验支持（RDNA4 关闭 WMMA）。

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-zh-Hans.png)
