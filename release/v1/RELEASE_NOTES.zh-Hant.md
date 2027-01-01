# OmegaHIP v0.1.9 for Windows x64

**16 種架構 · 20 種 GGML 量化、通用 StdTransformer 高速引擎、三層 KV 前綴快取與 4K–16K 批次 Prefill**

原有五個系列的專用 HIP 核心未變更。 相容性取決於張量類型與形狀。載入前請檢查每個 GGUF。快速預填可能改變生成內容。 `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-zh-Hant.png)

## RX 7900 XTX 實測亮點（StdTransformer 高速 + Graph）

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| 模型（架構） | 生成速度 Fast+Graph | 相較相容模式 | 4K / 16K 預填 | 第二輪前綴重用 |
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

![OmegaHIP v0.1.9 RX 7900 XTX 實測圖](../../docs/images/v019-compat-en.png)

## 主要更新

- **16 種架構 · 20 種 GGML 量化（`F32` 至 `MXFP4`）**：新增通用 `StdTransformer` 引擎支援 `llama`/`qwen2`/`qwen3`/`qwen3moe`/`gemma2`/`gemma3`/`mistral3`/`qwen2moe`/`phi3`/`gpt-oss`（`MXFP4` + Harmony）/`deepseek2`（Absorbed & Legacy MLA），並為 5 款既有引擎啟用 20 量化 `compat-quant` 回退與 `inspect-compat` 預檢指令。
- **8 種 `sudot4` 高速核 + Dense/MoE/MLA HIP Graph**：12 款真實 GGUF 解碼達 **`92.7–215.0 tok/s`**（相對 Compat **`3.79×–7.74×`**），Graph 開關誤差 `0.0`。
- **三層多槽 KV 前綴快取與 4K–16K 高速 Prefill**：GPU + 優先保護 RAM + NVMe `.okv` 使 Open WebUI 背景任務插隊後的第 2 輪 Prefill 提速 **`7.72×–24.14×`**；無屏障 Wave32 注意力 + Marlin/FP16 WMMA + 分組 MoE 使 4K–16K Prefill 提速 **`4.53×–11.05×`**（`GLM-4.7-Flash` 16K 節省 `467.4 秒`）。

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-zh-Hant.png)

## 安裝或升級

1. 從同一發布頁下載 `omega-hip-v0.1.9-windows-x64.zip` 及其 `.sha256` 檔案，於保存目錄執行以下 PowerShell 指令，僅於回傳 `True` 時繼續：

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解壓縮至新資料夾，確認正常運作前保留舊版。
3. 沿用既有 GGUF 與執行期 DLL（或執行 `.\omega-hip.exe setup --dry-run` 後執行 `.\omega-hip.exe setup --apply`）。
4. 將模型放入 `models/`，執行 `.\omega-hip.exe doctor --report`，雙擊 `start-webui.bat`（連接埠 `19488`）。

目前僅於 RX 7900 XTX（24 GiB）完成實機驗證，其他 RDNA3/RDNA4 顯示卡為實驗支援（RDNA4 停用 WMMA）。

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-zh-Hant.png)
