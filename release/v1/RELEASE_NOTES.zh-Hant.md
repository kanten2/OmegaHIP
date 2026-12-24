# OmegaHIP v0.1.5 for Windows x64

**在 Windows 搭配 Radeon 顯示卡執行 Qwen4-35B-A3B，速度更快了。** DFlash 2 在數列生成測試中達到 **464.5 token/s**，溫度設為 0.7 時編輯程式碼達到 **381.0 token/s**。標準模式的輸入處理速度提升 55%，測試結果與基準逐位元一致。高速模式最高達到 **4,682 token/s**。

內建聊天介面目前支援英文與日文。以下圖表沿用英文版。

## Qwen4-35B-A3B 的 DFlash 2 推測解碼

![數列生成速度比較。另一項 128K 上下文測試達到 161.1 token/s。](../../docs/images/v015-launch-decode-en.png)

可將草稿模型 `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` 放在 `models/` 內與 Qwen4 分割檔相同的資料夾。路由器會自動配對，以 DFlash 2 取代內建 MTP，降低顯示記憶體用量。Q8_0 版速度最快（411 MiB），Q4_K_M 和 Q6_K 版更省顯示記憶體（240–340 MiB）。

| 工作 (`UD-IQ4_XS` + `DFlash2 Q8_0`, RX 7900 XTX) | 單一 token 生成 (M1) | 內建 MTP | DFlash 2 | 驗證結果 |
|---|---:|---:|---:|---|
| 數列 (`temp=0`) | 147.7 tok/s | 293.6 tok/s | **464.5 tok/s** | 輸出 SHA-256 與 M1 相同 |
| 編輯程式碼 (`temp=0`) | 146.3 tok/s | 275.0 tok/s | **403.9 tok/s** | 輸出 SHA-256 與 M1 相同 |
| 編輯程式碼 (`temp=0.7, top_p=0.95`) | 136.5 tok/s | — | **381.0 tok/s** | 精確推測取樣 (0-TVD) |
| 產生程式碼 (`temp=0.7, top_p=0.95`) | 137.2 tok/s | — | **214.2 tok/s** | 精確推測取樣 (0-TVD) |
| 產生 512 個 token 的文章 (`temp=0.7, top_p=0.95`) | 137.9 tok/s | — | **184.0 tok/s** | 精確推測取樣 (0-TVD) |

未提供草稿模型時，內建 MTP 搭配 4-gram 提示詞查找，產生程式碼時達到 **243.5 tok/s**。透過自動調整重試間隔，連續產生 1,023 個 token 時達到 **201.7 tok/s**。另一項 128K 上下文測試使用 `UD-IQ3_XXS`，讀入 118,865 個 token 後的生成速度為 **161.1 tok/s**。

## 長文輸入處理（不需外部 BLAS DLL）

![處理 32,768 個 token，標準模式需 18.50 秒，高速模式需 7.17 秒。](../../docs/images/v015-launch-prefill-en.png)

| 模式與量化格式 (RX 7900 XTX 24 GiB) | 輸入處理 4K | 輸入處理 32K | 說明 |
|---|---:|---:|---|
| **標準（預設）** · `UD-IQ4_XS` | 1,870.1 tok/s | 1,771.0 tok/s | 完整詞彙表 FP32，共 1,986,560 個元素 · `max_abs = 0.0` |
| **標準（預設）** · `UD-IQ3_XXS` | 2,089.2 tok/s | 1,917.6 tok/s | 逐位元一致 |
| **高速 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=512`) | 4,303.0 tok/s | 4,195.7 tok/s | 額外 VRAM 0 B · HTTP 32K Needle E2E 6.426 s |
| **高速 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=1024`) | 4,682.0 tok/s | 4,572.9 tok/s | VRAM 足夠時自動選用 · 32K Needle E2E 5.784 s |
| **高速 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ3_XXS` (`w=1024`) | — | 4,310.1 tok/s | VRAM 峰值 18.60 GiB |

內建聊天介面可透過 **Thinking** 旁的按鈕為各模型切換模式。在 4K 測試中，標準模式的輸出與基準逐位元一致。高速模式可縮短等待時間，但回答可能有所不同。

## Open WebUI 與代理程式 API

![自動產生標題後，重用 1,663 個 token 加快後續提問的處理。](../../docs/images/v015-launch-openwebui-en.png)

- **多對話前綴快取**以系統記憶體保存及還原 KV 快取、遞迴狀態與 DFlash 2 環狀 KV 緩衝區。預設為 `QWEN4_PREFIX_SLOTS=4`，RAM 預算 2 GiB，額外 VRAM 用量 **0 B**。Open WebUI 在背景產生標題後，接續對話的輸入處理時間從 **1,405.6 毫秒降至 159.5 毫秒**。另一項 DFlash 2 測試達到 **362.8 tok/s**，回答與 M1 一致。
- 取樣參數與可重現的隨機種子 — `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `seed`.
- 結構化輸出 — `response_format` (`json_object`, `json_schema`).
- Qwen4 可要求呼叫工具或指定函式，支援 OpenAI 多段文字陣列與推理強度設定 (`tool_choice: "required"`, `content`, `reasoning_effort`).
- 路由器健康檢查 — `GET /health`.
- Qwen4 新增三種 4 位元量化格式 `UD-Q4_K_M` / `UD-Q4_K_S` / `UD-IQ4_NL`。24 GiB 顯示卡可自動改用 `batch128`。在 Windows 搭配 24 GiB 顯示卡執行 `UD-Q4_K_M` 時，請關閉其他佔用 GPU 的應用程式。

## 模型切換時間

![11 種組態、110 個切換方向，中位數為 4.96 秒。](../../docs/images/v015-launch-switch-en.png)

在 Windows x64 搭配 Radeon RX 7900 XTX（24 GiB）實測，模型切換時間中位數為 **4.96 秒**，範圍為 1.38–9.24 秒。11 種組態兩兩雙向各測一次，共 110 次，包含同一主模型搭配不同草稿模型。先載入每種組態一次，保留作業系統的檔案快取，再以內建介面使用的 API 量測從開始切換到模型就緒的時間。結果不含首次載入、介面繪製與生成回答。

## 穩定性與安全檢查

- 切換對話時還原 DFlash 2 歷史，回到檢查點時重設草稿位置。
- 載入前檢查 DFlash 2 全部 81 個張量的形狀與量化區塊對齊情形。
- 統一 `width=1024` 和 DFlash 2 的 VRAM 預算計算，於 GPU 執行前阻擋 `QWEN4_REPACK=1` 與 DFlash 2 的不相容組合。
- 5 種 ISA 的 690 個預先編譯程式碼物件全數通過檢查。RDNA4 WMMA 指令與 VGPR 溢出皆為 0。Rust 單元與整合測試通過，結束後剩餘 VRAM 佔用為 0 B。

## 安裝或升級

1. 從同一發行版本下載 `omega-hip-v0.1.5-windows-x64.zip` 與 `.sha256`。在下載資料夾中執行以下 PowerShell 命令，結果為 `True` 才繼續。

~~~powershell
$z='omega-hip-v0.1.5-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解壓縮到新資料夾，確認可用後再移除舊版。此程式未簽署。若 SmartScreen 顯示提示，請先核對來源與檔名，再選擇「其他資訊 → 仍要執行」。若偵測到威脅，請停止操作。
3. 壓縮檔不含 GGUF 或執行階段 DLL，可沿用已有的相容檔案。若缺少 DLL，先執行 `.\omega-hip.exe setup --dry-run`，確認計畫後執行 `.\omega-hip.exe setup --apply`。
4. 將模型放入 `models/`，執行 `.\omega-hip.exe doctor --report`，再開啟 `start-webui.bat`。聊天介面使用本機連接埠 `19488`。

僅在 RX 7900 XTX（24 GiB）上完成實機驗證。較小的 VRAM 容量以軟體限制模擬。其他 GPU 仍屬實驗性支援，RDNA4 不使用 WMMA。
