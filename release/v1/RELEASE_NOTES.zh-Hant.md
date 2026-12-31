# OmegaHIP v0.1.8 for Windows x64

**加快 Qwen4 和 Muse 的長文輸入，支援共用前綴快取與 Anthropic Messages API**

建議先使用標準模式。閱讀長篇文件時，可在聊天輸入列選擇高速模式。高速模式會改變捨入方式，答案也可能改變。

![適用於 Windows 與 AMD Radeon 的 OmegaHIP v0.1.8](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-zh-Hant.png)

## 32K 輸入處理

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| 模型 | 標準 | 高速 |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

E7 測試版執行兩次的平均輸入速度，單位為 token/s。每次輸入 32,768 個詞元，關閉推測解碼和 KV 重用。

[32K 輸入處理 · RX 7900 XTX](../../docs/images/v018-prefill-en.png)

## 主要更新

- 在 RX 7900 XTX 上，Qwen4 標準模式採用 Block-32。使用五層 Q4_K_M 草稿模型時，DFlash 2 在驗證多個候選詞元時共用權重。Muse Glimmer 加快了高速模式的長文輸入，並修正標準模式搭配 DFlash 2 處理 32K 輸入時的穩定性問題。
- 記憶體預算允許時，Qwen4 和 Muse 可重用多個請求的共同前綴。相容的用戶端可透過 `POST /v1/messages` 取得 JSON 或串流回應。

![Qwen4 生成 Python 程式碼的速度為 334.2 tok/s。32K 輸入標準及高速模式下，Qwen4 為 3,334 和 5,008 tok/s，Muse 為 790 和 1,397 tok/s。](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-zh-Hant.png)

## 回答品質檢測

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| 答對題數 | 原有方式 | 標準 | 高速 |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

另一次 Qwen4 測試比較了原有捨入順序、標準和高速模式。按指定順序找出長文中三組編號的任務，三種方式均答對 50/50 題。程式碼以聊天形式產生，採用 HumanEval 官方測試評分。各方式的答案可能不同。若要使用原有捨入順序，請在啟動前設定 `QWEN4_B32_EXACT=0` 並選擇標準模式。

![自行開發的 HIP 核心與 120,931,840 個 FP32 logits 的位元一致性驗證](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-zh-Hant.png)

## 安裝與升級

1. 從同一發布頁下載 `omega-hip-v0.1.8-windows-x64.zip` 及其 `.sha256` 檔案，於保存目錄執行以下 PowerShell 指令，僅於回傳 `True` 時繼續：

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 解壓至新資料夾並保留舊版直至確認可用。執行檔未簽署；若出現 SmartScreen 提示，請確認來源與檔名後選擇 **其他資訊 → 仍要執行**。
3. 請保留既有 GGUF 模型與相容執行時期 DLL（缺少時可先執行 `.\omega-hip.exe setup --dry-run` 再執行 `.\omega-hip.exe setup --apply`）。
4. 將模型放入 `models/`，執行 `.\omega-hip.exe doctor --report`，然後啟動 `start-webui.bat`（預設埠 `19488`）。

![功能與四步驟安裝指南](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-zh-Hant.png)
