# OmegaHIP v0.1.6 for Windows x64

**Qwen4 の DFlash 2 を高速化し、再起動後の会話キャッシュ復元、画像・書類入力、Open WebUI 連携を追加しました。**

ハッシュ一致は掲載したテキスト課題の生成結果についての確認です。RDNA3 の画像処理は FP16 WMMA を使うため、OCR や回答が変わることがあります。 `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

内蔵チャットと起動案内は全 10 言語（English / 日本語 / 简体中文 / 繁體中文 / 한국어 / Español / Português (Brasil) / Deutsch / Français / English (Australia)）に対応しています。

## DFlash 2 短幅軽量グラフ（全課題で内蔵 MTP 超え）

DFlash 2 の動的幅制御が短いドラフト幅（`active = 2 / 3 / 7`）を選んだ際、語彙射影と格子選択を幅専用の事前キャプチャ HIP Graph で実行することで固定オーバーヘッドを削減しました（追加 GPU VRAM **0 B**、`QWEN4_DFLASH_SHORT_GRAPH=0` で即時復帰可能）。

| 課題（`UD-IQ4_XS`＋`DFlash2 Q8_0`, `temp=0`, RX 7900 XTX） | 内蔵 MTP | v0.1.5 DFlash 2 | **v0.1.6 DFlash 2** | 検証 |
|---|---:|---:|---:|---|
| 一般文章 `gen_512`（511 tok） | 151.25 tok/s | 141.82 tok/s | **160.10 tok/s**（+12.89% / MTP 比 +5.85%） | M1 と SHA-256 100% 一致 |
| コード生成 `code_256`（255 tok） | 225.41 tok/s | 247.65 tok/s | **276.84 tok/s**（+11.79% / MTP 比 +22.82%） | M1 と SHA-256 100% 一致 |
| コード編集 `code_edit`（255 tok） | 199.38 tok/s | 228.47 tok/s | **251.86 tok/s**（+10.24% / MTP 比 +26.32%） | M1 と SHA-256 100% 一致 |
| 数列 `num_96`（95 tok） | 258.24 tok/s | 450.48 tok/s | **457.52 tok/s**（+1.56% / MTP 比 +77.17%） | M1 と SHA-256 100% 一致 |

## 3 階層 NVMe 永続 KV キャッシュ（GPU → Host RAM → NVMe SSD）

**Qwen4-35B-A3B** と **Muse Glimmer 1.5** の長文会話キャッシュを NVMe SSD へ自動永続化します（`OMEGAKV2` 形式：32 バイトモデル／モード指紋・高速 256-bit 整合チェックサム・原子的リネーム・LRU 容量管理。既定 `OMEGA_KV_CACHE_GIB=8`, `OMEGA_KV_CACHE_MIN_TOKENS=512`, `0` で無効、追加 GPU VRAM **0 B**）。

| 25,203 トークン継続会話・サーバー完全再起動後（`UD-IQ4_XS` 高速） | `cache_n` | 入力処理 | 回答完了 E2E | 検証 |
|---|---:|---:|---:|---|
| コールド実行（`OMEGA_KV_CACHE_GIB=0`） | 0 | 5,670.6 ms | 5.731 秒 | 基準 |
| **NVMe 永続復元（`705.4 MiB .okv`）** | **25,203** | **358.2 ms**（ディスク復元 `272.5 ms`） | **0.416 秒**（**13.76× 高速・`-5.315 秒`**） | コールドと SHA-256 100% 一致 |
| モード切替（高速 → 標準） | **0** | 指紋不一致により厳密分離 | — | モード混在ゼロ |

## Open WebUI 向け仮想 `-Fast` エイリアス自動登録＆VRAM 解放 API

- **`/v1/models` 仮想 `<モデルID>-Fast` 自動登録**：全 WMMA 対応 RDNA3 GPU（`gfx1100` / `gfx1101` / `gfx1102`、RDNA4 は安全ゲート維持）で Qwen4・Muse の `-Fast` エイリアスを自動公開します（GGUF の重複保存 **0 B**、`OMEGA_FAST_ALIASES=0` で無効化）。Open WebUI でモデル一覧を更新して `<モデルID>-Fast` と標準 `<モデルID>` を選び直すだけで、高速／標準が自動で切り替わります。
- **ルーター VRAM 解放 API**：`POST /v1/models/unload`（同一オリジン JSON `{}`）を追加し、ルーターを起動したまま GPU VRAM を `0 B` へ解放できます。
- **Muse Glimmer 1.5 の Open WebUI 互換修正**：Open WebUI が送信する `reasoning_effort: "none"`（および `off` / `disabled` / `minimal` / 空文字）を受理し、HTTP 400 にせず最小思考強度へ安全にマッピングするよう修正しました。

## 内蔵 Web UI の全面強化

- **折りたたみ式会話履歴サイドバー**：ブラウザーの `IndexedDB`（`omegahip.chats.v1`）へ自動保存。検索・復元・削除・Markdown／JSON 出力・JSON 読込に対応。
- **テキスト／コードファイル添付**：添付ボタンとドラッグ＆ドロップで UTF-8 ファイル（2 MB 以下）を添付可能（推定トークンチップ表示・バイナリ拒否）。
- **モデル別コンテキスト長切替**：設定ダイアログから `auto / 4K / 16K / 32K / 64K / 128K` を選択してロード可能（`/api/models/load` 連携）。
- **重複非表示**：内蔵 Web UI のドロップダウンでは仮想 `-Fast` エイリアスを隠し、専用の標準／高速ボタンをそのまま維持します。

## 全 7 モデル ネイティブ画像認識（Vision）・RDNA3 WMMA ViT・書類／スキャン PDF 対応

- **全 7 モデルでネイティブ画像入力に対応**：`mmproj-*.gguf` を自動ペアリング（`capabilities.vision: true`）、外部クレート追加 0（Windows WIC デコード）、Vision 常駐 VRAM **0 B**。
- **RDNA3 FP16 WMMA ViT＋非同期 DMA＋Vision キャッシュ＋`mm_key` KV 再利用**：RX 7900 XTX 上の 250 問 × 全 7 モデル実機計測で **1,644 / 1,750 正答**（Muse Glimmer 1.5 **250/250**・画像平均 `2,143 ms`［基準 `9,377 ms` 比 **4.38×**］、Qwen4 **240/250**・`435 ms`［**4.01×**］、Inkling 2 Mini `369 ms`）。従来の ViT には `OMEGA_VISION_WMMA=0` で切替可能。
- **書類＆スキャン PDF 自動 OCR**：内蔵 Web UI で PDF / Word / Excel / PowerPoint（20 MB 以下）をローカル抽出し、テキスト層のないスキャン PDF は埋め込み画像を自動抽出して Vision OCR へ連携。左スライド開閉の履歴サイドバー・画像サムネイル圧縮・Vision バッジも搭載。

## Open WebUI · Ollama API · `/v1/embeddings`

- Ollama 互換は次の API に限定されます。モデルの取得・作成・削除は対象外です。

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  埋め込みの実測範囲は BGE-small-en-v1.5 F16 の英語課題です。他モデルや他言語の精度は未確認です。
- チャットでは `keep_alive: 0` ワンクリック VRAM 解放、`keep_alive` 時間指定、`options.num_ctx`、`:latest` 自動吸収、`tool_calls` 変換、`--ollama-port` による `11434` 起動対応。
- **自動アイドル解放・CORS・Bearer 認証**：`--idle-unload <秒>`（`OMEGA_IDLE_UNLOAD_SEC`）、`--cors-origin`、任意 `--api-key`（LAN `--listen` 時は必須）。
- **ネイティブ GGUF 埋め込み API（`POST /v1/embeddings`・`/api/embed`・`/api/embeddings`）**：`bert` / `nomic-bert` / `jina-bert-v2` / `xlm-roberta` / `qwen3` / `qwen2` / `llama` 埋め込み GGUF に対応。常駐チャットモデルを追い出さず追加 VRAM **0 B** で RAG 埋め込みを実行。
- **Open WebUI 管理用ツール同梱**：配布 ZIP 内の `openwebui/openwebui_omegahip_tool.py` を Open WebUI にインポートすると、VRAM 確認・モデル切替・解放・再スキャンを直接操作可能。

## 導入・更新手順

1. 同じリリースから `omega-hip-v0.1.6-windows-x64.zip` とその `.sha256` を入手します。保存先で次の PowerShell コマンドを実行し、`True` の場合だけ先へ進みます。

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 新しいフォルダーへ展開し、動作確認まで旧版を残してください。実行ファイルは未署名です。SmartScreen が表示されたら入手元とファイル名を確認してから **詳細情報 → 実行** を選びます。脅威の検出時は中止してください。
3. GGUF とランタイム DLL は別途必要です。既存の対応ファイルを引き継げます。DLL が足りない場合は `.\omega-hip.exe setup --dry-run` で予定を確認後、`.\omega-hip.exe setup --apply` を実行します。
4. `models/` にモデルを置き、`.\omega-hip.exe doctor --report` で確認します。`start-webui.bat` を起動するとポート `19488` でチャットを開けます。

実機検証は RX 7900 XTX（24 GiB）に限ります。低容量 GPU の検証は容量制限によるシミュレーションです。他の GPU は実験対応で、RDNA4 では WMMA を使用しません。
