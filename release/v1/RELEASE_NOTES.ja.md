# OmegaHIP v0.1.5 for Windows x64

**Windows の Radeon で Qwen4-35B-A3B を大幅に高速化し、Open WebUI との実用互換を全面強化しました。** 無劣化の **DFlash 2** 投機生成（温度 0 で最大 **464.5 token/s**、正温度チャットでも最大 **381.0 token/s**）、**完全ビット一致の標準 Prefill +55% 高速化**と**高速モード最大 4,682 token/s**、Unsloth 4-bit 量子化（`UD-Q4_K_M` / `UD-Q4_K_S` / `UD-IQ4_NL`）対応、追加 GPU VRAM **0 B** の複数会話 Host RAM Prefix キャッシュを搭載しています。

内蔵チャットの表示言語は英語と日本語です。

## Qwen4-35B-A3B の DFlash 2 投機生成

![数列の生成速度は単独で147.7、内蔵MTPで293.6、DFlash 2で464.5 token/s。別計測の128Kコンテキストでは161.1 token/s。](../../docs/images/v015-launch-decode-ja.png)

`models/` 内の Qwen4 本体の隣に任意の DFlash 2 ドラフト（`Qwen4-35B-A3B-DFlash2-Q8_0.gguf` 411 MiB・最速、または `Q4_K_M` / `Q6_K` 240〜340 MiB・省 VRAM）を置くと、ルーターが自動ペアリングし内蔵 MTP に代えて使用します（専用 VRAM も削減）。

| 課題（`UD-IQ4_XS`＋`DFlash2 Q8_0`、RX 7900 XTX） | 単独生成 (M1) | 内蔵 MTP | DFlash 2 | 検証 |
|---|---:|---:|---:|---|
| 数列（`temp=0`） | 147.7 tok/s | 293.6 tok/s | **464.5 tok/s** | M1 と SHA-256 100% 一致 |
| コード編集（`temp=0`） | 146.3 tok/s | 275.0 tok/s | **403.9 tok/s** | M1 と SHA-256 100% 一致 |
| コード編集（`temp=0.7, top_p=0.95`） | 136.5 tok/s | — | **381.0 tok/s** | 厳密 Speculative Sampling（0-TVD） |
| コード生成（`temp=0.7, top_p=0.95`） | 137.2 tok/s | — | **214.2 tok/s** | 厳密 Speculative Sampling（0-TVD） |
| 文章生成 512（`temp=0.7, top_p=0.95`） | 137.9 tok/s | — | **184.0 tok/s** | 厳密 Speculative Sampling（0-TVD） |

ドラフトなしでも、内蔵 MTP＋4-gram Prompt Lookup によりコード生成 **243.5 tok/s**、1,023 トークン連続生成 **201.7 tok/s**（指数バックオフ自動再プローブで速度低下を解消）を達成。128K 長文コンテキスト（`UD-IQ3_XXS`、118,865 入力トークン）の Decode も **161.1 tok/s** に到達しています。

## Qwen4-35B-A3B の長文入力処理（外部 BLAS DLL 0）

![32,768トークンの入力処理は標準18.50秒、高速7.17秒。高速では回答が変わる場合があります。](../../docs/images/v015-launch-prefill-ja.png)

| モード・量子化（RX 7900 XTX 24 GiB） | 4K 入力処理 | 32K 入力処理 | 備考 |
|---|---:|---:|---|
| **標準（既定・完全ビット一致）**・`UD-IQ4_XS` | **1,870.1 tok/s** | **1,771.0 tok/s** | 全語彙 FP32 `max_abs = 0.0`（1,986,560 要素） |
| **標準（既定・完全ビット一致）**・`UD-IQ3_XXS` | **2,089.2 tok/s** | **1,917.6 tok/s** | 100% 完全ビット一致 |
| **高速（`QWEN4_PREFILL_FAST_WMMA=1`）**・`UD-IQ4_XS`（`w=512`） | **4,303.0 tok/s** | **4,195.7 tok/s** | 追加 VRAM 0 B・HTTP 32K Needle E2E **6.426 秒** |
| **高速（`QWEN4_PREFILL_FAST_WMMA=1`）**・`UD-IQ4_XS`（`w=1024`） | **4,682.0 tok/s** | **4,572.9 tok/s** | VRAM 余裕時に自動選択・32K Needle E2E **5.784 秒** |
| **高速（`QWEN4_PREFILL_FAST_WMMA=1`）**・`UD-IQ3_XXS`（`w=1024`） | — | **4,310.1 tok/s** | ピーク VRAM 18.60 GiB |

既定の「標準」は 4K 試験で基準と完全ビット一致しました。「高速」では回答が変わる場合があります。内蔵チャット画面の「思考モード」右隣のボタンからモデルごとに標準／高速を切り替えられます。

## Open WebUI・エージェント API 互換の強化

![Open WebUIのタイトル生成後に1,663トークンを再利用し、追質問の入力処理を1,405.6ミリ秒から159.5ミリ秒に短縮。](../../docs/images/v015-launch-openwebui-ja.png)

- **複数会話 Host RAM Prefix キャッシュ**（既定 4 枠・RAM 予算 2 GiB・追加 GPU VRAM **0 B**）：Open WebUI の裏側のタイトル生成などが割り込んでも、会話の KV・再帰状態・DFlash 2 KV リングをシステム RAM へ退避・復元します。会話再開時の入力処理は **1,405.6 → 159.5 ms** に短縮しました。別の DFlash 2 試験では **362.8 tok/s** を記録し、本文は M1 と一致しました。
- **追加サンプリング**：`top_k`、`min_p`、`presence_penalty`、`frequency_penalty`、`repeat_penalty`、決定的 `seed` に対応。
- **構造化出力**：`response_format`（`json_object` / `json_schema`）に対応。
- **Qwen4 Tool Calling・チャット API**：`tool_choice: "required"`・関数名固定、OpenAI マルチパートテキスト配列、Qwen4 `reasoning_effort`、ルーター `GET /health` に対応。
- **Qwen4 4-bit 量子化の拡充**：`UD-Q4_K_M` / `UD-Q4_K_S` / `UD-IQ4_NL` に対応し、24 GiB 環境向けの `batch128` 段階 AutoConfig を追加（24 GiB Windows で `UD-Q4_K_M` を使う場合は他の GPU アプリを閉じて空き VRAM を確保してください）。

## v0.1.5 のモデル切り替え時間

![11構成の切り替え先別中央値。全110方向の中央値は4.96秒。](../../docs/images/v015-launch-switch-ja.png)

**全 110 方向の中央値は 4.96 秒**（最短 1.38 秒、最長 9.24 秒）。Windows x64・Radeon RX 7900 XTX（24 GiB）で、同じモデルのドラフト違いを含む 11 構成を、すべての組み合わせで双方向に 1 回ずつ切り替えました。

内蔵 Web UI と同じ API で、ルーターが切り替えを開始してから次のモデルが使用可能になるまでを測定しました。全構成を一度読み込み、OS のファイルキャッシュを維持しています。初回ロード、画面描画、回答生成は含みません。

## 安定性・安全性の強化

- 会話切替時に DFlash 2 の履歴を復元。チェックポイントに戻るときはドラフト位置をリセットします。
- DFlash 2 全 81 テンソルの期待形状と量子化ブロック整合を GPU 転送前に事前検査。
- 幅 1024 と DFlash 2 の VRAM 予算計算を統一し、非互換な `QWEN4_REPACK=1`＋DFlash 2 の併用を起動前に明示エラーで拒否。
- 5 ISA 計 690/690 コードオブジェクト検査合格（RDNA4 WMMA 0 件・VGPR 退避 0 件）、Rust 単体・統合テスト合格、終了後 VRAM 解放 0 B を確認。

## 導入・更新手順

1. 同じリリースから `omega-hip-v0.1.5-windows-x64.zip` とその `.sha256` を入手します。保存先で次の PowerShell コマンドを実行し、`True` の場合だけ先へ進みます。

~~~powershell
$z='omega-hip-v0.1.5-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 新しいフォルダーへ展開し、動作確認まで旧版を残してください。実行ファイルは未署名です。SmartScreen が表示されたら入手元とファイル名を確認してから **詳細情報 → 実行** を選びます。脅威の検出時は中止してください。
3. GGUF とランタイム DLL は別途必要です。既存の対応ファイルを引き継げます。DLL が足りない場合は `.\omega-hip.exe setup --dry-run` で予定を確認後、`.\omega-hip.exe setup --apply` を実行します。
4. `models/` にモデルを置き、`.\omega-hip.exe doctor --report` で確認します。`start-webui.bat` を起動するとポート `19488` でチャットを開けます。

実機検証は RX 7900 XTX（24 GiB）に限ります。低容量 GPU の検証は容量制限によるシミュレーションです。他の GPU は実験対応で、RDNA4 では WMMA を使用しません。
