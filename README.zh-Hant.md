[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · **繁體中文** · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**在 Windows 上用 AMD Radeon 執行本機 AI，直接針對圖片和文件提問。**

原生 HIP 引擎，內建聊天介面支援 10 種語言。無須安裝 Python 或 ROCm SDK。

> **32K 輸入處理 · 標準 3334 token/s · 高速 5008 token/s**<br>
> Qwen4-35B-A3B UD-IQ4_XS · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`

**[下載 Windows x64 版](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)** · [版本說明 · v0.1.8](release/v1/RELEASE_NOTES.zh-Hant.md)

<!-- github-banner -->
![適用於 Windows 與 AMD Radeon 的 OmegaHIP v0.1.8](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-zh-Hant.png)
<!-- /github-banner -->

## 快速入門

1. 安裝相容的 AMD 驅動程式與 Microsoft Visual C++ x64 執行階段。下載 ZIP 和同名校驗檔，核對 SHA-256 後解壓縮。
2. 在解壓縮後的資料夾開啟 PowerShell，先檢視安裝計畫，再確認安裝執行階段。
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. 將 GGUF 放入 `models/`。Qwen4 需要兩個分片。圖片和掃描 PDF 還需要相符的 `mmproj`。
4. 按兩下 `start-webui.bat`，在瀏覽器中選擇模型。 [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

<!-- github-banner -->
<details>
<summary>功能與四步驟安裝指南</summary>

![功能與四步驟安裝指南](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-zh-Hant.png)

</details>
<!-- /github-banner -->

## 選擇模型

顯示記憶體較少時，先試 Qwen3.5-9B。撰寫程式與長對話可選 Qwen4。其他模型也支援圖片。

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## 實測效能 · RX 7900 XTX 24 GiB

<!-- github-banner -->
![Qwen4 生成 Python 程式碼的速度為 334.2 tok/s。32K 輸入標準及高速模式下，Qwen4 為 3,334 和 5,008 tok/s，Muse 為 790 和 1,397 tok/s。](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-zh-Hant.png)
<!-- /github-banner -->

**32K 輸入處理 · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| 模型 | 標準 | 高速 |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

E7 測試版執行兩次的平均輸入速度，單位為 token/s。每次輸入 32,768 個詞元，關閉推測解碼和 KV 重用。

建議先使用標準模式。閱讀長篇文件時，可在聊天輸入列選擇高速模式。高速模式會改變捨入方式，答案也可能改變。

記憶體預算允許時，Qwen4 和 Muse 可重用多個請求的共同前綴。相容的用戶端可透過 `POST /v1/messages` 取得 JSON 或串流回應。

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**切換模型** · v0.1.5 · 110 個方向的中位數 · **4.96 s**

僅在 RX 7900 XTX 實機上測試。圖片處理採用 FP16 WMMA，可能影響 OCR 和回答。

完整指南 · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
<details>
<summary>自行開發的 HIP 核心與 120,931,840 個 FP32 logits 的位元一致性驗證</summary>

![自行開發的 HIP 核心與 120,931,840 個 FP32 logits 的位元一致性驗證](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-zh-Hant.png)

</details>
<!-- /github-banner -->

## 版本歷程

| 版本 | 主要變化 |
|---|---|
| **[v0.1.8](release/v1/RELEASE_NOTES.zh-Hant.md)** | 加快 Qwen4 和 Muse 的長文輸入，支援共用前綴快取與 Anthropic Messages API |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | 加快 Qwen4 DFlash 2 生成速度，支援三層 KV 快取及 Inkling 圖片與工具呼叫並用 |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | 圖片和文件輸入、NVMe 持久快取及 10 種介面語言 |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 支援 DFlash 2 和更多 4 位元量化格式，改善 Open WebUI 整合 |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | 支援 Muse Glimmer 1.5，可切換標準與快速輸入模式 |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Qwen4 自適應 MTP 與長文輸入加速 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | 顯示記憶體檢查、安裝指引及四款 Qwen 模型的函式呼叫 |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | 分開控制停止生成、卸載模型和關閉伺服器 |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | 本機 GGUF 對話、自動路由與 OpenAI 相容 API |
