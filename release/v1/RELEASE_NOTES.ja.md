# OmegaHIP v0.1.7 for Windows x64

**Qwen4-35B-A3B の DFlash 2 生成速度が、同一バイナリで Phase 20 を無効にした場合に比べて 7.59〜16.72% 向上しました。**

Qwen3.6-35B-A3B を最大 183 tok/s（+39.6%）へ高速化し、Dense 3 モデルデコード（最大 +9.3%）＆長文 WMMA Prefill（+39.6%〜+78.2%）、全 7 モデル 3 階層 Pinned+NVMe KV キャッシュ、Inkling 2 Mini の Tool Calling＋Vision 併用に対応しました。

ハッシュ一致は掲載したテキストデコード課題の確認結果です。RDNA3 の FP16 WMMA Prefill（`QWEN35_GEMM_PREFILL=0` で従来経路へ切替可能）および Vision（`OMEGA_VISION_WMMA=0` で切替可能）は FP16 WMMA を使うため、一部モデルで生成トークンや OCR が変わることがあります。

内蔵チャットと起動案内は全 10 言語（English / 日本語 / 简体中文 / 繁體中文 / 한국어 / Español / Português (Brasil) / Deutsch / Français / English (Australia)）に対応しています。

![Qwen4・Qwen3.6・Muse Glimmer 1.5 の処理速度の向上 (RX 7900 XTX)](../../docs/images/v017-3models-ja.png)

## Qwen4-35B-A3B · DFlash 2 · 生成速度 (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| 量子化 | Phase 20 | 一般文章 | 日本語 | Python | 数列 |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

Phase 20 は RX 7900 XTX と確認できた場合のみ有効です。 全8課題で正順・逆順ともに高速化しました。ピン留めメモリを確保できない場合は同期転送に切り替わります。`QWEN4_PHASE20=0` は個別設定より優先されます。

全32走で、出力の SHA-256 の先頭12桁が通常生成（M1）と一致しました。別の精度試験では各量子化11課題、計934位置で全248,320語彙の FP32 logits が M1 とビット単位で一致しました。

**ABBA + BAAB** (`F86CF897` → `6222F619`) — 修正前後の両版で Phase 20 を有効にした比較では、合計生成時間は +0.025%、IQ4_XS の日本語生成速度は −0.62% でした。

## Qwen3.6-35B-A3B デコード最大 183 tok/s（+38.0%〜+39.6%・SHA-256 100% 一致）

32 レーン連続結合ロードの Wave-per-row `Q8_0` GEMV、128-bit `uint4` LDS 転送、MoE Top-8／ルーター／down-projection 融合カーネルにより、厳密な逐次 `fmaf` 縮約順を維持したまま **Qwen3.6-35B-A3B** を大幅高速化しました（追加 GPU VRAM **0 B**、`QWEN35_MOE_FAST=0` で即時復帰可能）。

| 課題（`UD-Q4_K_XL`, `temp=0`, RX 7900 XTX, 同一バイナリ ABBA） | 変更前 (`OFF`) | **v0.1.7 (`ON`)** | 変化率 | デコード短縮 | 検証 |
|---|---:|---:|---:|---:|---|
| 数列 `num_96`（96 tok） | 131.99 tok/s (7.576 ms/tok) | **182.13 tok/s** (5.491 ms/tok) | **+37.98%** | -0.198 s | 4/4 SHA-256 一致 |
| コード生成 `code_256`（256 tok） | 131.05 tok/s (7.631 ms/tok) | **182.78 tok/s** (5.471 ms/tok) | **+39.48%** | -0.551 s | 4/4 SHA-256 一致 |
| 一般文章 `gen_512`（512 tok） | 130.48 tok/s (7.664 ms/tok) | **181.66 tok/s** (5.505 ms/tok) | **+39.22%** | **-1.103 s** | 4/4 SHA-256 一致 |
| 日本語 `ja_256`（256 tok） | 131.15 tok/s (7.625 ms/tok) | **183.03 tok/s** (5.464 ms/tok) | **+39.55%** | -0.551 s | 4/4 SHA-256 一致 |

## Dense 3 モデル完全一致デコード高速化（`QWEN38_U32_FAST`）＆長文 WMMA Prefill（`QWEN35_GEMM_PREFILL`）

32-bit 結合ロード、Wave-per-row `Q6_K` / `Q8_0` / `vocab_proj`、`Q4_K` / `Q5_K` / `Q3_K` ロード巻き上げ、64-bit `IQ4_XS` ロード、マルチ射影 `qkv+gate` / `Q+K+V` 入力共有 GEMV、9B 向け DeltaNet 制御融合、および融合 `M=1` FFN `gate+up+SwiGLU`（9B は CU 整合の直接 `Q8ActBlock` パック付き）により、Dense 3 モデルの全 9 課題すべてで正逆両順ともに生成速度が向上し、全 36 走で生成結果の SHA-256 が一致しました（追加 GPU VRAM **0 B**、`QWEN38_U32_FAST=0` で即時復帰可能）：

- **Qwen3.5-9B-Q4_K_M**：`98.9 → 108.0 tok/s`（**+9.2%〜+9.3%**）
- **Qwen3.8-27B-UD-Q4_K_M**：`42.7 → 43.7 tok/s`（**+2.1%〜+2.3%**）
- **Qwen3.5-27B-Q3_K_M**：`49.7 → 50.5 tok/s`（**+1.4%〜+1.6%**、全 12 走 SHA-256 一致）

長文 RDNA3 FP16 WMMA Prefill（`rdna3-fp16-gemm`、既定 `QWEN35_GEMM_TILE=128`＋エピーログ融合＋`Q6_K` 対応＋64 MiB MALL タイリング、`QWEN35_GEMM_PREFILL=0` で即時復帰）により、3,982 トークン長文入力も大幅に高速化しました（Qwen3.6 はオプトイン `QWEN35_MOE_GEMM=1` で利用可能）：

- **Qwen3.5-9B-Q4_K_M**：`1,254 → 2,196 tok/s`（**+75.2%**、`-1.36 s`、OFF と SHA-256 完全一致）
- **Qwen3.8-27B-UD-Q4_K_M**：`441 → 616 tok/s`（**+39.6%**、`-2.56 s`、OFF と SHA-256 完全一致）
- **Qwen3.5-27B-Q3_K_M**：`448 → 680 tok/s`（**+51.6%**、`-3.02 s`）
- **Qwen3.6-35B-A3B-UD-Q4_K_XL**（`QWEN35_MOE_GEMM=1`）：`902 → 1,607 tok/s`（**+78.2%**、`-1.94 s`）

## 全 7 モデル統一 3 階層 Pinned＋NVMe `.okv` KV キャッシュ

- **`qwen35` 系 4 モデル**（`Qwen3.6-35B-A3B` / `Qwen3.8-27B` / `Qwen3.5-27B` / `Qwen3.5-9B`）にも **GPU → Host Pinned RAM → NVMe SSD `.okv`** の 3 階層 KV キャッシュを統合（Qwen4・Muse を含む全 7 モデル対応、既定 `OMEGA_KV_CACHE_GIB=8`、`0` で無効、追加 GPU VRAM **0 B**）。
- **Pinned DMA と安全性の強化**：復元中スラブを含めた厳密な LRU 予算管理、非同期転送エラー時の RAII ストリーム同期と同期フォールバック、GPU 書き込み前の `.okv` DFlash／リング整合性一括検証を実装しました。

## HIP Graph 拡張と WMMA 型契約の自動検証

- **Qwen4-35B-A3B 多幅検証 HIP Graph**（`m = 2 / 3 / 4 / 8`、`QWEN4_VERIFY_GRAPH=0` / `QWEN4_DFLASH_VERIFY_GRAPH=0` で明示制御）と `PinnedBox` 非同期 DFlash 2 I/O（`QWEN4_DFLASH_PINNED_IO=0` で復帰、追加常駐 VRAM **0 B**）。
- **Muse Glimmer 1.5 DFlash 2 検証 HIP Graph＆融合ポストノルム**（RX 7900 XTX で `MUSE_VERIFY_GRAPH=1` 既定オン、`=0` で復帰）：DFlash 2 検証を単一 HIP Graph 化し、融合ポストノルム＋Tile-16 Q8 パックにより `+1.8%〜+2.9%`（最大 **290.3 tok/s**、全 16/16 走 SHA-256 完全一致）。M1 単発用 `MUSE_DECODE_GRAPH=1`（既定オフ）には `hipEvent_t` 同期付き Pinned H2D 転送を実装しました。
- **5 ISA WMMA 型契約自動ゲート**：`build_hip_targets.py --verify` で `gfx1100/1101/1102/1200/1201` 全 **700/700** カーネルを検証（RDNA4 WMMA 0 件・VGPR spill 0 件）。

## Inkling 2 Mini ネイティブ Tool Calling＋Vision・内蔵 UI・Open WebUI 管理ツール

- **Inkling 2 Mini の Tool Calling＋Vision 同時利用＆`required`/名前指定に対応**：Open WebUI で管理ツール（`omegahip_manager`）を有効にしたまま画像を添付しても画像認識とツール呼び出しが両立し、`tool_choice` の `auto` / `none` / `required` / 関数名指定に対応しました。リクエスト固有 ID（`call_ink_{seq}_{idx}`）、厳密な `parallel_tool_calls` / JSON オブジェクト引数検証、非 `data:` リモート画像 URL の HTTP 400 拒否を実装しました。
- **内蔵 Web UI 強化＆英日対応 Open WebUI 管理ツール（`openwebui/openwebui_omegahip_tool.py` v0.1.7）**：内蔵 Web UI で生成設定（温度・Top P・システムプロンプト・停止文字列）のブラウザ保存とサーバー連動バージョン表示を追加。Open WebUI 管理ツールは専用 VRAM 使用率（%）と GPU 演算使用率を明確に分離し、MTP / DFlash 2 状態表示にも対応しました。
- Ollama 互換は指定エンドポイントのみ対応（`GET /api/version`, `/api/tags`, `/api/ps`・`POST /api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`）。モデルの取得・作成・削除は対象外です。

## 導入・更新手順

1. 同じリリースから `omega-hip-v0.1.7-windows-x64.zip` とその `.sha256` を入手します。保存先で次の PowerShell コマンドを実行し、`True` の場合だけ先へ進みます。

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 新しいフォルダーへ展開し、動作確認まで旧版を残してください。実行ファイルは未署名です。SmartScreen が表示されたら入手元とファイル名を確認してから **詳細情報 → 実行** を選びます。脅威の検出時は中止してください。
3. GGUF とランタイム DLL は別途必要です。既存の対応ファイルを引き継げます。DLL が足りない場合は `.\omega-hip.exe setup --dry-run` で予定を確認後、`.\omega-hip.exe setup --apply` を実行します。
4. `models/` にモデルを置き、`.\omega-hip.exe doctor --report` で確認します。`start-webui.bat` を起動するとポート `19488` でチャットを開けます。

実機検証は RX 7900 XTX（24 GiB）に限ります。低容量 GPU の検証は容量制限によるシミュレーションです。他の GPU は実験対応で、RDNA4 では WMMA を使用しません。
