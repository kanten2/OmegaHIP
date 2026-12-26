# OmegaHIP v0.1.7 for Windows x64

**Qwen3.6-35B-A3B 位元一致解碼提升至最高 183 tok/s（+39.6%），Dense 3 模型解碼加速，全 7 模型統一 3 層 Pinned+NVMe KV 快取，支援 Inkling 2 Mini 原生 Tool Calling + Vision 並行使用。**

雜湊一致僅限列出的文字生成結果。RDNA3 影像處理使用 FP16 WMMA，可能影響 OCR 或回答（`OMEGA_VISION_WMMA=0` 可切回舊路徑）。

內建聊天介面支援 10 種語言（English、日本語、简体中文、繁體中文、한국어、Español、Português (Brasil)、Deutsch、Français、English (Australia)）。

![Qwen4、Qwen3.6 和 Muse Glimmer 1.5 的速度提升 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · 生成速度 (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| 量化 | Phase 20 | 一般文章 | 日語 | Python | 數列 |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

僅在確認顯示卡為 RX 7900 XTX 時啟用 Phase 20。 兩種測試順序下，全部 8 項任務均有加速。若無法配置鎖頁記憶體，則改用同步傳輸。`QWEN4_PHASE20=0` 優先於各項個別設定。

32 次執行的輸出 SHA-256 前 12 碼均與一般生成（M1）一致。獨立精度測試涵蓋每種量化 11 項任務，共 934 個位置，全部 248,320 個詞元的 FP32 logits 均與 M1 逐位一致。

**ABBA + BAAB** (`F86CF897` → `6222F619`) — 修正前後均啟用 Phase 20 時，修正後的生成總耗時增加了 0.025%，IQ4_XS 的日語生成速度下降了 0.62%。

## 主要更新

- **Qwen3.6-35B-A3B 解碼最高 183 tok/s（+38.0% 至 +39.6%，SHA-256 100% 一致）**：透過 32 通道連續合併載入 Wave-per-row `Q8_0` GEMV、128-bit `uint4` LDS 傳輸與 MoE 融合核心，於 RX 7900 XTX 同執行檔 ABBA 實測 `ja_256` 達 **183.03 tok/s**、`gen_512` 達 **181.66 tok/s（-1.103 s）**，16/16 輪 SHA-256 完全一致，追加顯存 0 B（`QWEN35_MOE_FAST=0` 可回退）。
- **Dense 3 模型位元一致解碼與長文 WMMA Prefill 加速**：解碼 `Qwen3.5-9B` **98.9 → 108.0 tok/s（+9.3%）**、`Qwen3.8-27B` **42.7 → 43.7 tok/s（+2.3%）**、`Qwen3.5-27B-Q3_K_M` **49.7 → 50.5 tok/s（+1.6%）**（36/36 輪 SHA-256 完全一致）；3,982 token 長文 WMMA Prefill（預設 `TILE=128`）達 `9B` **2,196 tok/s（+75.2%）**、`3.8-27B` **616 tok/s（+39.6%）**、`27B-Q3_K_M` **680 tok/s（+51.6%）**，以及 `Qwen3.6` 可選 `QWEN35_MOE_GEMM=1` **1,607 tok/s（+78.2%）**。
- **全 7 模型統一 3 層 Pinned + NVMe `.okv` KV 快取**：`qwen35` 系 4 模型整合 GPU → Host Pinned RAM → NVMe SSD 快取，並強化 LRU 固定記憶體預算、錯誤恢復同步與 `.okv` 預先驗證。
- **HIP Graph 與 5 ISA WMMA 型別契約驗證**：新增 Qwen4 多寬度驗證 Graph（`active = 2 / 3 / 4`）、Muse DFlash 2 驗證 Graph 與融合 Post-Norm（`MUSE_VERIFY_GRAPH=1` 預設啟用，+1.8%～+2.9%，最高 **290.3 tok/s**，16/16 輪 SHA-256 一致）及 `build_hip_targets.py --verify` 700/700 自動驗證。
- **Inkling 2 Mini 原生 Tool Calling + Vision 與介面升級**：支援 `auto`/`none`/`required`/指定函式名稱與影像識別併用，內建 Web UI 支援設定保存與動態版本顯示，Open WebUI 管理工具升級至 `v0.1.7`。

## 安裝與升級

1. 從同一發布頁下載 `omega-hip-v0.1.7-windows-x64.zip` 及其 `.sha256` 檔案，於保存目錄執行以下 PowerShell 指令，僅於回傳 `True` 時繼續：

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解壓至新資料夾並保留舊版直至確認可用。執行檔未簽署；若出現 SmartScreen 提示，請確認來源與檔名後選擇 **其他資訊 → 仍要執行**。
3. 請保留既有 GGUF 模型與相容執行時期 DLL（缺少時可先執行 `.\omega-hip.exe setup --dry-run` 再執行 `.\omega-hip.exe setup --apply`）。
4. 將模型放入 `models/`，執行 `.\omega-hip.exe doctor --report`，然後啟動 `start-webui.bat`（預設埠 `19488`）。
