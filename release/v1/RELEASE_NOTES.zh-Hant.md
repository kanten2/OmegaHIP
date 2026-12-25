# OmegaHIP v0.1.6 for Windows x64

**加速 Qwen4 DFlash 2，支援 NVMe 持久快取、影像與文件輸入及 Open WebUI 整合。**

雜湊一致僅限列出的文字生成結果。RDNA3 影像處理使用 FP16 WMMA，可能改變 OCR 結果及回答。 `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

內建聊天介面支援 10 種語言（English、日本語、简体中文、繁體中文、한국어、Español、Português (Brasil)、Deutsch、Français、English (Australia)）。

## 主要更新

- **DFlash 2 短寬度輕量 HIP Graph（`active = 2 / 3 / 7`）**：追加顯存 0 B，於 RX 7900 XTX（`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`）全面超越內建 MTP：一般文章 `gen_512` **160.10 tok/s**（+12.89%，反超 MTP +5.85%）、程式碼生成 `code_256` **276.84 tok/s**、程式碼編輯 `code_edit` **251.86 tok/s**、數列 `num_96` **457.52 tok/s**，全數與 M1 SHA-256 100% 一致。
- **3 層 NVMe 持久 KV 快取（GPU → 系統記憶體 → NVMe SSD）**：自動將 Qwen4-35B-A3B 與 Muse Glimmer 1.5 的長對話快取持久化至 NVMe（預設 `OMEGA_KV_CACHE_GIB=8`，`0` 為停用）。伺服器完整重啟後還原 25,203 token（705.4 MiB `.okv`）僅需 **272.5 ms**，端到端耗時由 5.731 秒縮短至 **0.416 秒（13.76× 加速）**，SHA-256 完全一致。
- **Open WebUI 虛擬 `-Fast` 別名與顯存釋放 API**：在支援 WMMA 的 RDNA3 GPU（`gfx1100` / `gfx1101` / `gfx1102`，RDNA4 維持安全隔離）上，`/v1/models` 自動提供 `<模型ID>-Fast`（無需複製 GGUF，`OMEGA_FAST_ALIASES=0` 可關閉）；新增 `POST /v1/models/unload` 以於不關閉路由器的前提下釋放全部 VRAM；修正 Muse Glimmer 1.5 接收 Open WebUI 傳送之 `reasoning_effort: "none"` 時回傳 HTTP 400 的問題。
- **內建 Web UI 升級**：新增 IndexedDB 可收合對話歷史側邊欄（搜尋、還原、刪除、Markdown/JSON 匯出與匯入）、UTF-8 文字／程式碼檔案按鈕與拖曳附件（上限 2 MB）、依模型切換上下文長度（`auto / 4K / 16K / 32K / 64K / 128K`）。

## 全 7 模型原生視覺（Vision）、RDNA3 WMMA ViT 與掃描 PDF 自動 OCR

- **全 7 個模型系列支援原生影像輸入**：自動配對 `mmproj-*.gguf`、常駐視覺 VRAM **0 B**；RX 7900 XTX 250 題 × 7 模型實測 **1,644 / 1,750 精確正答**（Muse **250/250** 平均 `2,143 ms`、Qwen4 **240/250** 平均 `435 ms`、Inkling 2 Mini `369 ms`）。
- **文件與掃描 PDF**：內建 Web UI 支援本機擷取 PDF / Word / Excel / PowerPoint（20 MB 以內），純影像掃描 PDF 自動擷取頁面影像進行視覺 OCR，並新增左側滑動歷史側邊欄與視覺徽章。
- 僅支援以下 Ollama 介面，不支援下載、建立或刪除模型。

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  嵌入品質僅以 BGE-small-en-v1.5 F16 英文題驗證，其他模型與語言尚未驗證。 `POST /v1/embeddings` · `--idle-unload` · CORS · `--api-key` · `openwebui/openwebui_omegahip_tool.py`

## 安裝與升級

1. 從同一發佈頁下載 `omega-hip-v0.1.6-windows-x64.zip` 及其 `.sha256` 檔案，於該資料夾執行以下 PowerShell 指令，僅於回傳 `True` 時繼續：

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解壓至新資料夾並保留舊版直至確認正常運作。執行檔未簽章；若顯示 SmartScreen，請確認來源與檔名後選擇 **其他資訊 → 仍要執行**。
3. 需另行準備 GGUF 模型與相容的執行階段 DLL（缺少時請先執行 `.\omega-hip.exe setup --dry-run` 再執行 `.\omega-hip.exe setup --apply`）。
4. 將模型置於 `models/`，執行 `.\omega-hip.exe doctor --report`，再啟動 `start-webui.bat`（預設埠 `19488`）。
