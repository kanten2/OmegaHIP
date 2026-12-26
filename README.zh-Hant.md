[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · **繁體中文** · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**在 Windows 上用 AMD Radeon 執行本機 AI，直接針對圖片和文件提問。**

原生 HIP 引擎，內建聊天介面支援 10 種語言。無須安裝 Python 或 ROCm SDK。

> **程式碼生成 290.86 tok/s**　·　**文章生成 226.71 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

**[下載 Windows x64 版](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7)** · [版本說明 · v0.1.7](release/v1/RELEASE_NOTES.zh-Hant.md)

## 快速入門

1. 安裝相容的 AMD 驅動程式與 Microsoft Visual C++ x64 執行階段。下載 ZIP 和同名校驗檔，核對 SHA-256 後解壓縮。
2. 在解壓縮後的資料夾開啟 PowerShell，先檢視安裝計畫，再確認安裝執行階段。
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. 將 GGUF 放入 `models/`。Qwen4 需要兩個分片。圖片和掃描 PDF 還需要相符的 `mmproj`。
4. 按兩下 `start-webui.bat`，在瀏覽器中選擇模型。 [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

## 選擇模型

顯示記憶體較少時，先試 Qwen3.5-9B。撰寫程式與長對話可選 Qwen4。其他模型也支援圖片。

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## 實測效能 · RX 7900 XTX 24 GiB

**Qwen4-35B-A3B · DFlash 2 Q8_0 · tok/s**<br>
RX 7900 XTX · `ctx=4096` · `T=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| 量化 | Phase 20 | 一般文章 (511) | 日語 (255) | Python (255) | 數列 (95) |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

僅在確認顯示卡為 RX 7900 XTX 時啟用 Phase 20。兩種測試順序下，全部 8 項任務均有加速。若無法配置鎖頁記憶體，則改用同步傳輸。`QWEN4_PHASE20=0` 優先於各項個別設定。

括號內為不含首個輸出詞元的生成數量。生成速度取兩次執行的平均值，不計輸入處理時間。

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**切換模型** · v0.1.5 · 110 個方向的中位數 · **4.96 s**

僅在 RX 7900 XTX 實機上測試。圖片處理採用 FP16 WMMA，可能影響 OCR 和回答。

完整指南 · [English](README.md) · [日本語](README.ja.md)

## 版本歷程

| 版本 | 主要變化 |
|---|---|
| **[v0.1.7](release/v1/RELEASE_NOTES.zh-Hant.md)** | 加快 Qwen4 DFlash 2 生成速度，支援三層 KV 快取及 Inkling 圖片與工具呼叫並用 |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | 圖片和文件輸入、NVMe 持久快取及 10 種介面語言 |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 支援 DFlash 2 和更多 4 位元量化格式，改善 Open WebUI 整合 |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | 支援 Muse Glimmer 1.5，可切換標準與快速輸入模式 |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Qwen4 自適應 MTP 與長文輸入加速 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | 顯示記憶體檢查、安裝指引及四款 Qwen 模型的函式呼叫 |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | 分開控制停止生成、卸載模型和關閉伺服器 |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | 本機 GGUF 對話、自動路由與 OpenAI 相容 API |
