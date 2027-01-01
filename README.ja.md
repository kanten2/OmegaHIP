[English](README.md) · **日本語** · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

<!-- github-banner -->
[![Release](https://img.shields.io/badge/release-v0.1.9-ff754e)](https://github.com/kanten2/OmegaHIP/releases/latest)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-38bdf8)](LICENSE-MIT)
[![Platform](https://img.shields.io/badge/Windows%20x64-Native%20HIP%20(RDNA3%2FRDNA4)-0ea5e9)](#動作環境)
[![Engine](https://img.shields.io/badge/Pure%20Rust%20%2B%20Hand--Tuned%20HIP-16%20Architectures-34d399)](docs/BENCHMARKS.md)

> **Windows の AMD Radeon 向け・純 Rust ＋手書きネイティブ HIP 推論エンジン** — RX 7900 XTX で **`llama.cpp` 比 最大 1.70×**（Qwen4-35B＋DFlash 2 で **250.6 vs 147.1 tok/s**・**20/20** 完全一致、最新 `Strata v0.2.49` 比 **+8.1%**）、32K 入力 **5,006 tok/s**（対 `llama.cpp` **1.38×**／対 `Strata` **1.45×**）。**Python も ROCm SDK の事前導入も不要**。
<!-- /github-banner -->

**Windows の Radeon で、画像も書類も読めるローカル AI チャット。**

GGUF モデルを自分の PC で動かせる、ネイティブ HIP 推論エンジンです。内蔵チャットは 10 言語に対応。配布版なら Python や ROCm SDK のインストールは不要です。

> **16 アーキテクチャ・20 種類の GGML 形式 · RX 7900 XTX 24 GiB**<br>
> 汎用 `StdTransformer` 高速＋Graph（`92.7〜215.0 tok/s`）、4K〜16K Prefill 最大 **11.05×**（`GLM-4.7-Flash` 16K `-467.4 秒`）、Turn 2 再利用 最大 **24.14×** · Qwen4 32K 標準 **3,334** / 高速 **5,008 tok/s**
>
> Qwen4 の再起動後、NVMe から 25,203 トークンを再利用した試験では、追加の質問から回答完了まで **0.416 秒**。

対応可否はテンソルの型と形状によって変わります。読み込み前に各 GGUF を確認してください。高速な入力処理で生成文が変わる場合があります。 `omega-hip.exe inspect-compat <model.gguf>`

<!-- github-banner -->
![OmegaHIP v0.1.9 vs Strata 0.1.101・llama.cpp 実機比較（RX 7900 XTX）](docs/images/v019-bench-vs-llamacpp-ja.png)

| 実測比較（RX 7900 XTX・Windows x64・`T = 0`・`ctx = 33,792`） | **OmegaHIP v0.1.9** | `Strata 0.1.101` (`v0.2.49`) | `llama.cpp b13797` | 備考 |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B ＋ DFlash 2（実用 6 課題） | **250.6 tok/s** | 231.7 tok/s* | 147.1 tok/s | 対 `llama.cpp` **1.70×**・**20/20** 完全一致（Strata 2/20） |
| Qwen4-35B-A3B 通常生成（ドラフトなし・実用 6 課題） | 138.8 tok/s | **146.0 tok/s*** | 103.7 tok/s | 対 `llama.cpp` **1.34×**・HTTP `12.21 s` vs `12.28 s` |
| Qwen4-35B-A3B 32K 入力処理（高速モード） | **5,006 tok/s** | 3,464 tok/s* | 3,629 tok/s | 対 `llama.cpp` **1.38×**・対 `Strata` **1.45×** |
| Muse 30B ＋ DFlash 2（実用 6 課題 ／ 32K 生成） | **143.7 ／ 140.5 tok/s** | 100.9 ／ 34.4 tok/s | 78.7 ／ 39.8 tok/s | 対 `llama.cpp` **1.83× ／ 3.53×**・**20/20** 一致（Strata 6/20） |

*作者の Windows 11＋RX 7900 XTX PC 条件（`--kv fp16`・固定プロンプト）での実測値です。プロンプト種別・OS・KV 精度の条件差により、他エンジンの Linux／量子化 KV 公称値とは 2 箇所で差分があります（Qwen4 DFlash 2/Prefill、および Muse の合成 16K/32K）。汎用 `StdTransformer` により 8〜24 GiB 帯の主要 GGUF モデルにもネイティブ対応：**Llama 3.2**、**Qwen2.5 / Qwen3 / Qwen3-MoE**、**Gemma 2 / 3**、**Mistral 3**、**Phi-4**、**gpt-oss（`MXFP4`）**、**DeepSeek-V2**、**GLM-4.7-Flash（MLA）** — [詳細・条件差の注記・再現手順（英語）](docs/BENCHMARKS.md)。*

<details>
<summary>v0.1.9 概要カードと内蔵チャットの画像認識例を見る</summary>

![Windows の AMD Radeon 向けローカル推論エンジン OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-ja.png)
<!-- /github-banner -->

![Qwen4 が添付した棒グラフを読み取り、数列が最速、一般文章が最も遅いと数値付きで回答した画面](docs/images/v016-chat-ja.png)

内蔵チャットで **Qwen4-35B-A3B UD-IQ3_XXS** にグラフを添付した実例です。画面の生成速度はこの回答の実測値で、グラフ内の数値は別のテキスト生成試験の結果です。

<!-- github-banner -->
</details>
<!-- /github-banner -->

**[Windows x64 版を入手](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.9)** · [v0.1.9 の変更点](release/v1/RELEASE_NOTES.ja.md) · [セットアップをエージェントに任せる](docs/AGENT_SETUP.md) · [バージョン別の歩み](#バージョン別の歩み)

| やりたいこと | OmegaHIP でできること |
|---|---|
| 画像や書類について質問する | スクリーンショットやスキャン PDF を読み取り、Word・Excel・PowerPoint からテキストを抽出 |
| 長い会話を再開する | 対応する会話の計算結果を NVMe に保存し、再開時の入力処理を短縮 |
| コードを書く | Qwen4 の内蔵 MTP や別途用意した DFlash 2 で生成を高速化 |
| いつものアプリから使う | Open WebUI や OpenAI 互換のチャット API から接続 |

## 最初のチャットまで

Windows x64、対応する AMD ドライバー、Microsoft Visual C++ x64 ランタイムを用意してください。

1. **配布版を展開**　上のリンクから `omega-hip-v0.1.9-windows-x64.zip` と `.zip.sha256` を取得し、下の手順で照合してから新しいフォルダーに展開します。
2. **ランタイムを準備**　展開先の PowerShell で `.\omega-hip.exe setup --dry-run` を実行し、内容を確認して `.\omega-hip.exe setup --apply` を実行します。
3. **モデルを追加**　本体 GGUF を `models/` に置きます。Qwen4 は同じ量子化の 2 ファイルが必要です。画像・スキャン PDF には対応する `mmproj` も置きます。
4. **チャットを開始**　`start-webui.bat` をダブルクリックし、[内蔵チャット](http://127.0.0.1:19488/) でモデルを選びます。まだモデルがなければ、画面の入手ガイドを利用できます。

<details>
<summary>PowerShell での SHA-256 照合と SmartScreen の確認</summary>

## 1. 内蔵 Web UI で始める

[公式リリース](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.9) から Windows ZIP と同名の .zip.sha256 を保存します。展開前に両方を置いたフォルダーで PowerShell を開き、次の 1 行を実行してください。ハッシュだけでは発行元を証明できません。入手元を信頼でき、**True** と表示された場合だけ進みます。

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

実行ファイルは未署名です。SmartScreen が未認識のアプリと表示した場合はファイル名と入手元を再確認してから **詳細情報 → 実行** を選びます。エラー、管理ポリシーによる禁止、脅威の検出時は中止してください。保護機能は無効にしません。

</details>

<!-- github-banner -->
<details>
<summary>主な機能と 4 ステップの導入手順</summary>

![主な機能と 4 ステップの導入手順](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-ja.png)

</details>
<!-- /github-banner -->

## モデルを選ぶ

メモリを抑えるなら **Qwen3.5-9B**、コードや長文なら **Qwen4** が出発点です。7 モデルとも対応するプロジェクターで画像を扱えます。投機生成用のドラフトは任意です。

| モデル | 検証した GGUF | 投機生成 | 画像試験時のピーク |
|---|---|---|---:|
| Qwen3.5-9B | Q4_K_M | — | 5.92 GiB |
| Qwen3.5-27B | Q3_K_M | — | 13.89 GiB |
| Muse Glimmer 1.5 30B | INT4-Q4_K | DFlash 2 | 15.65 GiB |
| Qwen3.8-27B | UD-Q4_K_M | DFlash 2 | 16.42 GiB |
| Qwen4-35B-A3B | UD-IQ3_XXS | MTP / DFlash 2 | 17.23 GiB |
| Inkling 2 Mini | UD-Q4_K_M | DFlash 2 | 21.40 GiB |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | — | 21.42 GiB |

表は **専用 VRAM の実測ピーク**です。必要最低容量ではありません。Vision Bench はコンテキスト 4,096、投機生成なしで測定しました。長い入力、別の量子化、ドラフトの追加で使用量は変わります。実機検証は **RX 7900 XTX（24 GiB）** のみ。物理 8〜16 GiB カードと RDNA4 は未検証です。

## RX 7900 XTX での実測

<!-- github-banner -->
![OmegaHIP v0.1.9 の RX 7900 XTX 実機ベンチマーク：汎用 12 モデル Decode、4K〜16K Prefill、マルチターン再利用](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-02-speed-ja.png)
<!-- /github-banner -->

**汎用 `StdTransformer`（新規 11 アーキテクチャ対応・16 系統 · 20 量子化）**

v0.1.9 では既存 5 系統に加え、`llama` / `qwen2` / `qwen3` / `qwen3moe` / `gemma2` / `gemma3` / `mistral3` / `qwen2moe` / `phi3` / `gpt-oss`（`MXFP4`） / `deepseek2`（Absorbed & Legacy MLA）の 11 アーキテクチャをネイティブ HIP 統合。8 形式 `sudot4` 高速カーネル＋HIP Graph（**`92.7〜215.0 tok/s`**）、3 階層マルチスロット KV Prefix キャッシュ（Open WebUI 補助リクエスト割り込み後の Turn 2 **`7.72×〜24.14×`**）、4K〜16K 高速バッチ Prefill（**`4.53×〜11.05×`**、`Llama-3.2-3B` 16K `-150.3 秒`、`GLM-4.7-Flash` 30B-A3B 16K `-467.4 秒`・専用 VRAM `18.25 GiB`）を備え、`omega-hip.exe inspect-compat <model.gguf>` でロード前に全テンソル互換性を診断できます。[v0.1.9 実測一覧](release/v1/RELEASE_NOTES.ja.md)

**32K の入力処理 · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| モデル | 標準 | 高速 |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

E7 計測版で 32,768 トークンを入力した 2 走の平均速度です。投機生成・KV 再利用はオフ。単位は入力 token/s です。

普段は標準で使い、長い書類を読むときはチャット入力欄の「高速」を試せます。高速では計算の丸め方が変わり、回答が変わることがあります。

Qwen4 と Muse は、RAM の予算内で複数の質問に共通する先頭部分の計算結果を再利用できます。対応クライアントから `POST /v1/messages` で JSON 応答とストリーミングを利用できます。

Qwen4 の標準モードでは、RX 7900 XTX で丸め順が変わりました。チャット形式の HumanEval は従来方式 156/164、標準 151/164、高速 154/164 問正解でした。従来の丸め順で比較する場合は、起動前に `QWEN4_B32_EXACT=0` を設定し、標準を選んでください。[回答品質の比較](release/v1/RELEASE_NOTES.ja.md)

| 課題 | 結果 | 測定条件 |
|---|---:|---|
| 長文会話の再開 | **0.358 秒** | Qwen4・再起動後の入力処理のみ（NVMe・25,203 トークン再利用） |
| Vision Bench 1 | **1,644 / 1,750 正答** | 各モデルで画像 200 問と書類 50 問 |
| モデル切り替え | **4.96 秒** | v0.1.5 の 11 構成・110 方向の中央値 |

画像・書類は v0.1.6 配布候補で確認し、Muse のみ 10 問ずつ 25 回に分けました。正答数はこの固定問題での結果です。

<details>
<summary>過去の実測グラフ（v0.1.6）</summary>

![Qwen4 UD-IQ4_XS の生成速度は一般文章 160.10、コード生成 276.84 tok/s。高速モードでの 32,768 トークン入力は 4,195.74 tok/s。](docs/images/v016-speed-ja.png)

</details>

対応する画像プロジェクター（`mmproj`）が必要です。RDNA3 の画像認識では FP16 WMMA によって OCR や回答が変わることがあります。起動前に `OMEGA_VISION_WMMA=0` を設定すると従来の画像処理に戻せます。テキスト課題のハッシュ一致は画像には適用されません。

<details>
<summary>モデル切り替えの実測図を見る（v0.1.5・11 構成・110 方向）</summary>

![各構成への切り替え時間の最短・中央値・最長。切り替え先ごとの中央値は 2.38〜8.74 秒。](docs/images/v016-switch-ja.png)

各構成へほかの 10 構成から 1 回ずつ切り替えました。横線は最短から最長、丸印は中央値です。

</details>

<!-- github-banner -->
![OmegaHIP v0.1.9 の 2 段汎用エンジン・3 階層 KV キャッシュ・0 バリア Wave32 Prefill・5 ISA 715/715 検証](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-ja.png)

## コミュニティ GPU 動作確認・ロードマップ

実機検証済みは現在 **RX 7900 XTX（24 GiB）** のみです。**他の Radeon GPU での動作報告を募集しています** — `.\omega-hip.exe doctor --report` の出力を [**GPU Compatibility & Benchmark Report**](https://github.com/kanten2/OmegaHIP/issues/new?template=gpu_report.yml) に貼るだけで報告できます（ローカルパスやユーザー名は自動で除去されます）。

| Radeon GPU | ISA | 状況 | 最初に試しやすいモデル |
|---|---|---|---|
| RX 7900 XTX（24 GiB） | `gfx1100` | 実機検証・計測済み | 全対応モデル（Qwen4-35B・Muse 30B・GLM-4.7-Flash・`gpt-oss-20b`） |
| RX 7900 XT / 7900 GRE / 7800 XT（16–20 GiB） | `gfx1100` / `gfx1101` | テスター募集中 | `Qwen3-30B-A3B`・`gpt-oss-20b`・`Qwen3.5-9B` |
| RX 7700 XT / 7600 / 7600 XT（8–16 GiB） | `gfx1101` / `gfx1102` | テスター募集中 | `Llama-3.2-3B`・`Qwen3-4B`・`Gemma-3-4B`・`Phi-4-mini` |
| RX 9070 / 9070 XT（RDNA4・16 GiB） | `gfx1200` / `gfx1201` | 実験的（WMMA 無効）・募集中 | `Qwen3-4B`・`Llama-3.2-3B`・`Qwen3.5-9B` |

**今後の優先ロードマップ：**
- **Linux ROCm 対応**（Windows x64 に続く展開）
- **主要モデルの対 `llama.cpp` 比較拡充**（`Llama 3` / `Qwen3` / `Gemma 3` / `gpt-oss-20b` / `GLM-4.7-Flash`）
- **コミュニティ実機報告に基づく RDNA4 WMMA 有効化・8〜16 GiB 向け調整**
<!-- /github-banner -->

## バージョン別の歩み

| バージョン | できるようになったこと |
|---|---|
| **[v0.1.9](release/v1/RELEASE_NOTES.ja.md)** | 16 アーキテクチャ · 20 GGML 量子化対応（`StdTransformer`・`MXFP4`・DeepSeek/GLM MLA）、`inspect-compat` 事前診断、3 階層 KV Prefix キャッシュと 4K〜16K 高速 Prefill |
| [v0.1.8](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)<br>2027-01-01 | Qwen4 と Muse の長文入力を高速化。共通部分のキャッシュ再利用と Anthropic Messages API に対応 |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | Qwen4 の DFlash 2 生成を高速化。3 階層の KV キャッシュと Inkling の画像・ツール併用に対応 |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | 画像や書類への質問、NVMe からの会話キャッシュ復元、10 言語のチャット画面に対応 |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 で DFlash 2 と追加の 4 ビット量子化に対応。Open WebUI との連携を強化 |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 に対応。入力処理を「標準／高速」から選択可能に |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Qwen4 に Adaptive MTP を導入し、長文の読み込みも高速化 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM の自動判定と導入ガイドを追加。Qwen 4 機種で関数呼び出しに対応 |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | 生成だけを止める、モデルを解放する、サーバーを終了する操作を分離 |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | GGUF を使ったローカルチャット、自動ルーター、OpenAI 互換 API を初公開 |

## 使い方と技術資料

<details>
<summary>対応 GPU・メモリとモデルの入手方法</summary>

## 動作環境

|Radeon GPU・ターゲット|Windows x64 での検証状況|
|---|---|
|AMD Radeon RX 7900 XTX（`gfx1100`、24 GiB）|実機検証・ベンチマークを実施した唯一の GPU（Windows 11）|
|`gfx1101`・`gfx1102`|実験的。プリビルド済みカーネルの静的検査のみ合格。実機未検証。|
|RDNA4（`gfx1200`・`gfx1201`）|実験的。プリビルド済みカーネルの静的検査のみ合格。実機未検証。安全のため WMMA は無効です。数値の挙動と速度は実機での確認が必要です。|

大規模モデルとベンチマークは **VRAM 24 GiB** が基準です。**16 GiB 以下**では、本体・任意のドラフト・作業領域が VRAM に収まらない場合があります。Qwen4 のシステム RAM は **64 GiB 推奨**、実測は 128 GiB 環境です。32 GiB は最低候補で、32 GiB・64 GiB でのメモリ圧迫時の動作は未検証です。

別の GPU または VRAM 24 GiB 未満の環境では、空きメモリと DLL の適合を先に確認してください。まず本体だけで短い質問を送り、生成上限を小さく設定します（例として 32 トークン）。回答とメモリ使用量を確かめてから、上限を増やすかドラフトを追加してください。

### モデル選択と入力処理の切り替え

フォルダー版ルーターの内蔵チャットで **Muse Glimmer 1.5 30B** または **Qwen4-35B-A3B**（`UD-IQ3_XXS` / `UD-IQ4_XS` / `UD-IQ4_NL` / `UD-Q4_K_S` / `UD-Q4_K_M`）を選びます。24 GiB の Windows 環境では、内蔵 MTP や DFlash 2 と併用する常用枠として `UD-IQ4_XS`（18.55 GiB）を推奨します。`UD-Q4_K_M`（21.48 GiB）を使う場合は、共有 RAM への退避を避けるため他の GPU アプリを閉じて空き VRAM を確保してください（または 32 GiB 以上の GPU 向け）。また、任意の `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`（411 MiB・最速）または `Q4_K_M` / `Q6_K`（240〜340 MiB・省 VRAM）を `models/` 内の Qwen4 本体と同じ場所に置く（または `--draft <パス>` / `QWEN4_DFLASH_GGUF=<パス>` を指定する）と、内蔵 MTP に代えて無劣化の DFlash 2 投機生成へ自動切替します（調整用：`QWEN4_DFLASH_ADAPTIVE=0` / `QWEN4_DFLASH_GRAPH=0` / `QWEN4_DFLASH_PL=1`）。対応環境では、入力欄の **「思考モード」の右隣** に現在の入力処理モードが表示されます。

| ボタン | 使いどころ |
|---|---|
| **標準**（既定・グレー） | 普段の会話や、標準設定と同じ条件で回答を比較したいとき |
| **高速**（ミントグリーン） | 長い文書を読み込んでから回答が始まるまでの待ち時間を短くしたいとき。丸めの違いで回答が変わる場合があります |

ボタンを押すとモードが切り替わり、モデルを再読み込みします。下書きと思考モードの選択は残ります。ブラウザーはモデル ID ごとに設定を保存するので、Qwen4 の量子化違いも別々に選べます。高速が有効になると「高速入力」バッジが付きます。簡易ベンチマークには実行時のモード（`prefill_mode`）も記録されます。

Open WebUI 等の外部クライアント向けには、対応 RDNA3 GPU（`gfx1100` / `gfx1101` / `gfx1102`）で `/v1/models` に `<モデルID>-Fast` 仮想エイリアスが自動登録されます（GGUF の重複保存は不要、`OMEGA_FAST_ALIASES=0` で無効化）。`<モデルID>-Fast` と標準 `<モデルID>` を切り替えるだけで高速／標準が自動で切り替わり、同一ホストから `POST /v1/models/unload`（JSON `{}`）を呼ぶことでルーターを終了せずに VRAM を解放できます。また、内蔵 Web UI では左サイドバーの会話履歴（IndexedDB 保存・検索・Markdown/JSON 出力）、テキスト／コードファイルの添付、コンテキスト長選択（`auto` / `4K`〜`128K`）に対応し、長文 KV キャッシュは NVMe ディスクへ自動永続化されます（既定 `OMEGA_KV_CACHE_GIB=8`, `OMEGA_KV_CACHE_MIN_TOKENS=512`, `0` で無効）。Host RAM のプレフィックスキャッシュは搭載 RAM に応じて自動拡張され（128 GiB 機で既定 32 GiB／手動最大 96 GiB：`OMEGA_PREFIX_RAM_MIB`・`<MODEL>_PREFIX_RAM_MIB`、既定 64 枠／最大 128 枠：`OMEGA_PREFIX_SLOTS`、ピン留め DMA 枠：`OMEGA_PINNED_KV_MIB`）、Qwen4 および Muse Glimmer 1.5 では 0-bit 完全一致の固定グリッド・ブロック共有 Radix プレフィックス再利用（`QWEN4_RADIX_STRIDE=2048` / `MUSE_RADIX_STRIDE=2048`、`0` または `OMEGA_RADIX_CACHE=0` で無効化；Muse は SWA 2,048 窓リングおよび DFlash 2 リングを分岐越しに完全復元）と `/api/status` の `prefix_cache` 統計出力に対応します。再ビルドは `cargo build --release --locked` です。

モデル選択欄では「推奨」を省き、「省メモリ」「VRAM 不足」「RAM 注意」などを表示します。「DFlash 2 認識済み」はドラフトの検出、「内蔵 MTP 対応」は Qwen4 の機能を示します。実際の有効状態はロード後のステータス欄で確認してください。

### ロード前にメモリを確認する

`models/` が空でもフォルダー版ルーターは起動できます。ガイドから配布元を開き、必要な `hf` コマンドをコピーしてアプリのフォルダーで実行します。アプリはモデル本体を取得しません。全シャードと対応する DFlash 2 を本体と同じ場所に配置し、使用中のモデルを解放して「モデルを再スキャン」を押します。全タブの適合表示が更新されます。同一オリジンから `/api/models/rescan` へ JSON の `{}` を POST しても更新できます。

実機検証済みは RX 7900 XTX（24 GiB）です。他の GPU は実験的対応です。`doctor --json` の `fitness` は GGUF の GPU 転送領域、作業領域、コンテキスト、ドラフトと WDDM 予約 1 GiB を含む目安です。ロード時に空き容量も再確認します。`recommended` は通常設定、`fits_reduced` は MTP／ドラフト停止、キャッシュと対応モデルの Prefill 幅縮小、自動コンテキスト短縮の順で調整します。指定したコンテキストは固定です。`insufficient_vram` ならロードを拒否します。8・12・16 GiB では、まず下記の Qwen3.5-9B Q4_K_M をお試しください。ファイルや GPU を判定できない場合は確認を促します。

Qwen4 の PLE はシステム RAM も使います。64 GiB 以上を推奨し、切替時の空きも確認してください。32 GiB 以下または空き 8 GiB 未満で警告します。検証用の `OMEGA_VRAM_LIMIT_GIB` と `OMEGA_RAM_LIMIT_GIB` は正の整数 GiB で判定容量を制限します。解除すると実容量に戻ります。実機の速度や OS の確保制限は再現しません。再ビルドは `cargo build --release --locked` です。

### 8 / 12 / 16 GiB の候補

[Qwen3.5-9B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)（5.68 GB、ここではテキスト入力で検証）を選びます。コンテキストは 2,048、ドラフトなしです。RX 7900 XTX に各容量の判定上限を設定して検証しました。物理 8 / 12 / 16 GiB GPU は未検証です。他の 9B 量子化や画像入力の互換性は保証しません。

初回は空のモデル画面からコマンドをコピーし、容量を確認して OmegaHIP フォルダーで実行します。取得後に「モデルを再スキャン」を押し、モデル選択欄にメモリの注意表示がないか確認してください。標準設定で収まる場合は「推奨」を表示しません。詳細は `doctor --json` の `fitness` で確認できます。

    hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf --revision 3885219b6810b007914f3a7950a8d1b469d598a5 --local-dir models

SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`

**16 GiB 向け追加候補**　[Qwen3.5-27B-Q3_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/3221f178a6b842d04f1fb42f1c413534adcc0a6a)（13.51 GB）を `models/` に置き、再スキャン後に `doctor --json` で確認します。DFlash 2 なし、既定は 2,048 です。4,096 を試す場合は起動前に `QWEN35_Q3K_CONTEXT=4096` を設定します。RX 7900 XTX の 16 GiB 制限試験で専用ピークは順に 13.67／13.79 GiB でした。物理 16 GiB GPU は未検証で、初回導入の推奨は引き続き 9B です。

RX 7900 XTX の自動設定では、幅 64 の Q3_K FFN に WMMA を使うほか（`QWEN35_Q3K_PREFILL_FAST=0` で復帰）、Qwen3.8 / Qwen3.5 の生 GGUF `Q4_K`（`m=192..512` 全幅）・`Q6_K`（`m<=384`）Prefill へ Track B Phase 4 オンライン逆量子化融合 Marlin-RDNA3 FP16 WMMA を自動適用し（既定 `QWEN35_MARLIN_RDNA3=1`、`0` で旧 2 パスへ即時復帰；`dequant_12`/`dequant_14`＋`gemm_128x128` と 0-bit 完全一致・追加 VRAM `0 MiB`・リパック不要、Qwen3.5-9B 最大 `+26.8%`・Qwen3.8-27B 最大 `+5.0%`）、Qwen4 高速モード（`QWEN4_PREFILL_FAST_WMMA=1`）では Track C Phase C1 コアレス LDS＋64 トークン MoE（`QWEN4_MOE_FAST_V3=1`）・Phase C3 パイプライン化 `split_k=1` 融合 QSA FlashAttention-2 v3（`QWEN4_QSA_FLASH_V3=1`）・Phase C2 Dense `Q5_K`/`Q6_K`/`Q8_0` 直接 FP16 WMMA（`QWEN4_DENSE_F16_V3=1`、いずれも既定 ON・`0` で復帰；追加 VRAM `0 MiB`・32K `w=1024` `5,007 tok/s` / `6.54 s`）、Qwen4 標準モード（エンジン内部全経路 0-bit 完全一致）では Track D/E1〜E3（`QWEN4_B32_EXACT=1` 統一ブロック 32 完全一致契約［`Q5_K`/`Q4_K`/`Q8_0`/`Q6_K`/`IQ4_XS`］＋`QWEN4_EXACT_DENSE_V3=1`・`QWEN4_EXACT_GQA_V3=1`、既定 ON・`0` で復帰；追加 VRAM `0 MiB`・4K `3,472 tok/s` / 32K `3,283 tok/s`［`9.98 秒`、`w=1024` で `3,547 tok/s` / `9.24 秒`］、`M=1 == Batch == MTP` 100% 一致）を自動適用します。RDNA4 には適用しません。

カーネル再ビルド時は `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen35-embed-q3k qwen35-q3k-prefill marlin-rdna3-q4k` を実行し、末尾の `--only ...` を `--verify` に替えて全件検査後、`cargo build --release --locked` を実行します。



## Muse Glimmer 1.5 でチャットする

| 使いたい機能 | `models/` に置くファイル |
|---|---|
| テキストチャット | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| DFlash 2 | 本体の隣に `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` を追加 |

モデルを再スキャンするか、ルーターを再起動します。`omega-hip.exe doctor --report` の Muse Glimmer 1.5 欄に `Q4_K / paired` と出れば、ドラフトを検出しています。実際に有効になるかは起動時の VRAM 予算で決まります。

`/v1/chat/completions` で JSON・SSE、複数の関数呼び出しと結果を返す継続会話に対応します。関数の実行はクライアント側で行います。Muse の `reasoning_effort` は `low`、`medium`、`high`、`xhigh` から選べます。入力はテキストのみで、`mmproj` は不要です。

| 環境変数 | 既定値 | 用途 |
|---|---:|---|
| `MUSE_DFLASH` | 1 | ドラフトを自動認識。0 で本体のみ |
| `MUSE_DFLASH_SAMPLE` | 1 | 温度が 0 より高い場合も投機生成を使用 |
| `MUSE_DFLASH_FALLBACK` | 1 | 採択率が落ちたときに通常生成へ自動復帰 |
| `MUSE_REPACK` | 1 | ロード時に重みを並べ替える |
| `MUSE_PREFIX_SLOTS` | 自動 (64) | 会話を切り替えた後に再利用できる履歴の枠数（最大 128、共通 `OMEGA_PREFIX_SLOTS` でも指定可） |
| `MUSE_PREFIX_RAM_MIB` | 自動 | 履歴保存用のシステム RAM 予算（MiB。128 GiB 機で既定 32 GiB・手動最大 96 GiB、共通 `OMEGA_PREFIX_RAM_MIB` でも指定可） |
| `MUSE_EXACT_SHORT_GQA` | 1 | 512 トークン以下の位置正規化 4 分割厳密 GQA（`mg_gqa_exact_split4` / `_dev`、`m=1`・バッチ Prefill・DFlash 2 検証間の 0-bit 一致、`0` で旧経路へ復帰） |
| `MUSE_EXACT_LONG_GQA` | 1 | 513 トークン以上（最大 128K）の位置正規化 16 分割 `Bc=8` 厳密 GQA（`(b & 15) == s`・4-head/CTA・`float4` 結合、`m=1`・バッチ Prefill・DFlash 2 検証間の 0-bit 一致、`0` で旧経路へ復帰） |
| `MUSE_PHASE26C` | 1 | RX 7900 XTX 向けの Phase 26-C 標準（0-bit 一致）Prefill 刷新：ゼロバリア 2 パス `BN=64` `INT8 WMMA`＋融合 SwiGLU/`Q8ActTile16` パック＋融合 PostNorm/RMS パック（`MUSE_P26C_I8_LARGE=1`）および 8-head/CTA `float4` LDS 高速長文 GQA（`MUSE_P26C_GQA_FAST=1`）。`0` で一括復帰（4K〜29K で `+19.8%〜+24.9%`、ビット差 0・追加 VRAM 0 MiB） |
| `MUSE_PHASE26E` | 1 | RX 7900 XTX 向けの Phase 26-E DFlash 2 `m<=16` Verify 強化：ゼロバリア `BN=16` `INT8 WMMA v3`＋融合 SwiGLU/`Q8ActTile16` パック（`MUSE_P26E_I8_M16=1`, `MUSE_P26E_M16_BN=16`）、8-head/CTA 高速長文 GQA Verify v2（`MUSE_P26E_GQA_VERIFY=1`）、単一グラフ内適応型 2 分岐 0-bit Tree（`MUSE_P26E_TREE=1`, `P1=0.85`, `P2=0.08`）。`0` で一括復帰（9 課題合計 `+10.9%`・29K `+18.4%`・正温度 4-way Seeded Exact `+3.8%`・ビット差 0・追加 VRAM 0 MiB；厳格 `>=8`-gram Lookup は `MUSE_P26E_LOOKUP=1` で任意有効化） |
| `MUSE_PHASE27` | 1 | RX 7900 XTX 向けの Phase 27 長文強化。**標準モード（`MUSE_WMMA=0`）** では純 FP32 `M=1` v2（`MUSE_P27_M1_FP32_V2=1`）＋既定 Decode HIP Graph（`MUSE_P27_DECODE_GRAPH=1`）により Phase 26-E と **0-bit 完全一致のまま 4K Decode `+5.3%`・32K Decode `+17.8%`（`41.06 tok/s`）**、追加 VRAM `0 MiB`。**高速モード（`MUSE_WMMA=1` / `-Fast`）** では 16-head 正規化 FP16 WMMA FlashAttention（`MUSE_P27_FA_WMMA` 自動 ON）＋融合 `gemm_*_swiglu_f16`（`MUSE_P27_FAST_FUSE=1`）により **32K Prefill `+58.7%`・32K Decode `+27.4%`（`44.40 tok/s`, 4K→32K `-2.37%`）**。`0` で一括復帰 |
| `MUSE_P27_FA_WMMA` | 自動 | 16-head 正規化 FP16 WMMA FlashAttention の個別切替。既定は **高速モード（`MUSE_WMMA=1`）時のみ ON**（標準モードでは純 FP32 0-bit 完全一致維持のため OFF）。標準モードで Attention のみ FA16 WMMA を試す場合は `1`、高速モードで純 FP32 GQA に戻す場合は `0` または `MUSE_EXACT_FP32_GQA=1` |
| `MUSE_WMMA_MIN_M` | 256 (Marlin) / 384 | 高速モード（`MUSE_WMMA=1`）で FP16 WMMA GEMM へ切り替える最小バッチ幅（`MUSE_MARLIN_RDNA3=1` 時既定 `256`・`=0` 時既定 `384`、最小 `17`）。`m < min_m` の短文では単一パス `INT8 WMMA`＋`FA16 WMMA` Attention を使い全入力長で無退行を維持 |
| `MUSE_MARLIN_RDNA3` | 1 | Track B Phase 1＋1b オンライン逆量子化融合 Q4_K FP16 WMMA Prefill（`marlin-rdna3-q4k`、`R=8, S=1`＋`0x5400` ゼロシフト復号＋1-Launch 融合 `mr_ffn_gu_swiglu_f16_m128n64_r8` [`91.15 TFLOPS`]、RX 7900 XTX の高速モード `MUSE_WMMA=1`＋`MUSE_REPACK=1` で既定 ON）：追加常駐 VRAM `0 MiB`（`w_f16` スクラッチ `96 MiB` 削減）、`M=256 +15.08%`・**`M=512 +37.17%`（`1,594 tok/s`）**・**4K `+37.12%`（`1,541 tok/s`, `-0.986 s`）**・**32K `+34.11%`（`1,392.5 tok/s`, `-8.027 s`）**、4K まで全語彙 0-bit 一致・標準モード・DFlash 2 受理率へ非影響。`0` で旧 2 パスへ復帰 |
| `MUSE_PHASE28` | 1 | RX 7900 XTX 向けの Phase 28 標準（純 FP32 0-bit 一致）長文 Prefill 強化：8-Way Reduce-Scatter＋二重バッファ LDS 長文 GQA v3（`MUSE_P28A_GQA_V3=1`）および `BM=64, BN=32` 厳密 `INT8 WMMA v4`（`MUSE_P28B_I8_V4=1`, `qkvg`/`o_proj`/`ffn_down`）。`0` で一括復帰（4K `+8.3%`・16K `+13.2%`・32K `+17.5%`［`-7.26 s`］・全語彙 `36,974,784` 値ビット差 `0`・追加 VRAM `0 MiB`） |
| `MUSE_PHASE29` | 1 | RX 7900 XTX 向けの Phase 29-A 動的最適ドラフト木 DDTree（`MUSE_P29A_DDTREE=1`, `MUSE_P29A_VERIFY_M=16`, `MUSE_P29A_TEMP=0.60`）および Phase 29-B セッション横断 SuffixDecoding（`MUSE_P29B_SUFFIX=1`, `MUSE_P29B_SUFFIX_MIN=10`、Qwen4 側は `QWEN4_P29B_SUFFIX=1`）。`0` で一括復帰（Muse 標準 6 課題 `+14.0%`・高速 `+11.5%`・`cross_turn_edit +11.9%`・Qwen4 `cross_turn_edit +16.6%`・全語彙 0-bit 一致・追加 VRAM `0 MiB`） |
| `QWEN4_PHASE30` / `MUSE_PHASE30` | 0 | オプトイン（既定 OFF）：Qwen4 の 5 層 DFlash 2 Persistent Megakernel（`draft_mega_5L_p30`, `72→1` 起動, `QWEN4_P30_MEGA_GRID=384`）および Muse DFlash 2 融合（`105→69` 起動）。既設 HIP Graph 上で実測差が微差（Qwen4 `+0.03%`・Muse 標準 `-0.29%`・高速 `+0.17%`）のため既定 OFF 維持、`1` で検証有効化（全走 0-bit 一致・追加 VRAM `0 MiB`） |
| `QWEN4_PHASE31` / `MUSE_PHASE31` | 0 | オプトイン（既定 OFF）：Phase 31 単一 GPU 向け Saguaro-Hybrid 短 N-gram 先読み＋Online TTS 棄却補正＋動的 DDTree 温度制御（個別フラグ：`QWEN4_P31_TTS`, `QWEN4_P31_SAGUARO` / `MUSE_P31_ADAPT_TEMP`, `MUSE_P31_TTS`, `MUSE_P31_SAGUARO`）。実測差 Qwen4 `+0.40%`・Muse 高速 `+0.39%`・Muse 標準 `-1.02%` のため既定 OFF 維持、`1` で有効化（全語彙 `65,463,552` 値 0-bit 一致・追加 VRAM `0 MiB`） |
| `MUSE_PROPOSE_GRAPH` | 1 | RX 7900 XTX 向けの融合 DFlash 2 Propose+Verify HIP Graph（単一同期 Pinned H2D/D2H、0-bit 一致、`0` で旧経路へ復帰） |
| `MUSE_GPU_SAMPLE` | 1 | 正温度の GPU 完結サンプリング＋融合 Sample HIP Graph（M1・DFlash 2 間で 0-bit シード完全一致、`0` で CPU 経路へ復帰） |
| `MUSE_COUPLED_SAMPLE` | 1 | 正温度の Direct M1-Coupled 投機サンプリング（先頭 `K=4` 行を Graph 内収録、0-TVD＋M1 と 100% シード完全一致、`0` で旧 Rejection 方式へ復帰） |
| `MUSE_WMMA` | 0 | RX 7900 XTX で高速モード（16-head FA16 WMMA FlashAttention［Prefill/Decode/Verify 統一］＋`gemm_*_swiglu_f16`＋融合 PostNorm）を有効化。丸めの違いで回答が変わる場合あり |

環境変数は起動前に設定し、変更後は再起動します。診断 CLI では `MUSE_DRAFT_GGUF` でドラフトを指定し、`MUSE_PROFILE_PREFILL=1` で区間時間を確認できます。`MUSE_VERIFY_GRAPH` と `MUSE_DECODE_GRAPH` は RX 7900 XTX で既定オン（`0` で無効）、`MUSE_LOOKUP=1` は固定幅（`m=8/16`, `6→5`-gram）の 0-bit 一致 Prompt Lookup を有効化（転記・編集向け任意・既定オフ）、`MUSE_TREE` は実験用で既定オフです。

- **再ビルド**: `python -X utf8 tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only rdna3-fp16-gemm marlin-rdna3-q4k muse-glimmer muse-glimmer-wmma` → `--verify` → `cargo build --release --locked`。

</details>

<details>
<summary>ランタイム DLL・オフライン導入・環境診断</summary>

## ポータブル版のランタイム導入

展開先で `omega-hip.exe setup --dry-run` を実行し、一覧を確認します。信頼できる場所で `omega-hip.exe setup --apply` を実行し、内容に同意する場合は `yes` と入力してください。モデル配置後に `omega-hip.exe doctor` で確認します。起動済みサーバーのポートには警告が出ます。

- `setup --detect-hip` は配置先、HIP_PATH、ROCM_PATH、Program Files 内の AMD/ROCm、PATH を確認します。必要に応じて信頼できる SDK または bin を現在のシェルの HIP_PATH に指定します。`setup --offline --apply` はローカルの x64 HIP 一式だけをコピーします。
- 対応する Radeon Adrenalin ドライバーがあれば HIP SDK の事前導入は不要です。ローカルに一式がない場合、`setup --apply` が [AMD 公式 ROCm SDK Core 10.0.0 Windows wheel](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-win_amd64.whl)（758,050,981 バイト）の取得を提案します。Web UI では「AMD 公式 HIP を取得」の後に管理 DLL を取得します。承認後に利用者の PC から AMD へ直接接続します。OmegaHIP による再配布や SDK インストーラーの実行はありません。アーカイブと `amdhip64_7.dll`、`amd_comgr.dll`、`rocm_kpack.dll` の SHA-256 を固定値と照合し、wheel からこの 3 本だけを取り出します。`--download-hip` で AMD を明示選択でき、`--hip-only` を併用すると HIP だけが対象です。オフラインでは手動配置またはローカル SDK と `--offline` を使います。
- `setup --managed-only --apply` は Windows の curl と tar を使い、GitHub から [gfx1100 版 v0.2.3 ZIP](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3)（152 MB）を取得します。ZIP と選択した DLL の SHA-256 を固定値と照合し、llama、ggml、ggml-base、CPU に合う ggml-cpu、libomp、nvfp4_hip だけを配置します。`--skip-inkling` で nvfp4_hip を除外できます。他 GPU は実験的対応です。配布元の利用条件をご確認ください。
- 配置先は実行ファイル横の runtime/bin です。起動時に --runtime-bin を指定するとそちらが優先されます。同一ファイルは保持し、差異があれば中止します。競合時は退避してローカル NTFS の新規フォルダーで再試行してください。`--apply --yes` で確認を省略できます。通常起動・事前確認・手動配置では外部通信を行いません。第3節の手動配置も引き続き利用できます。
- **診断と導入** からブラウザーでも確認・配置できます。上部にはモデルと起動段階、子プロセスの専用 VRAM と GPU 容量、システム RAM、DFlash 2、直近の応答の速度・最初のテキストまでの時間・使用トークン数を表示します。会話はタブ別で、モデル切替・解放・終了は全クライアントに影響します。接続不可の表示は終了または通信断を示します。

**表示言語**　初回はブラウザーの優先言語が日本語なら日本語、それ以外は英語で表示します。右上の **English** または **日本語** を押すと、会話、入力中の文章、選択モデル、生成設定を保ったまま切り替わります。回答言語は必要に応じて質問で指定してください。

手動で選んだ表示言語だけをブラウザーの `localStorage` に保存します。同じブラウザープロファイルと接続先（ホスト・ポート）で次回も適用されます。保存がブロックされている場合は現在のページでのみ有効です。

|起動方法|読み込みのタイミング|
|---|---|
|BAT をダブルクリック、またはフォルダーをドロップ|本体が1件でも自動ルーターで起動。指定したフォルダーまたは既定の models を走査し、内蔵画面で選択したときに読み込みます。|
|本体 GGUF を1個だけ BAT にドロップ|単体サーバー（serve）で直ちに読み込みます。Qwen4 は第1ファイルだけをドロップします。DLL は展開先の runtime/bin を明示指定します。|
|CLI|既定ポートは serve が19488、router が19486です。ブラウザーも開くには --open を追加します。BAT は両モードとも19488です。|

同じポートで二重に起動しないでください。自動ルーターは生成中の処理が終わってから前のモデルを解放し、別のモデルを子サーバーの空きポートで起動します。切り替えても会話が残ります。履歴を送らない場合は新規チャットを開始します。

## 環境診断と簡易ベンチマーク

起動前に `omega-hip.exe doctor` を実行します。既定では実行ファイル横の models を調べます。別配置なら `--models-dir <フォルダー> --runtime-bin <フォルダー>` を追加します。DLL は下記のサーバーと同じ順で探索します。OK はファイル名・依存 DLL・HIP の前提確認です。重みの完全性やメモリへの収容は実際のロードで確認してください。WARN は未検証 GPU、VRAM、分割不足、ポート使用中などを示します。FAIL は表示された不足項目を確認してください。

共有には `omega-hip.exe doctor --report`、自動処理には `--json` を使います。内蔵 UI は「生成設定 → 環境診断・ベンチマーク」で表示・コピーできます。共有用のモデル名は標準の系列名に限定し、独自のファイル名やパスを省きます。投稿前に機器構成を確認してください。

実機で全項目を確認したのは RX 7900 XTX（24 GiB）のみです。RX 7600 / 7800 XT / 9070 XT などでの動作報告を歓迎します。`omega-hip.exe doctor --report` はローカルパス・ユーザー名・ホスト名を自動除外します。内容を確認し、モデル名・症状・再現手順を添えて [GitHub Issues](https://github.com/kanten2/OmegaHIP/issues) へお寄せください。

Ryzen 内蔵 GPU が混在する場合、非対応 GPU を飛ばし、対応する単体 GPU のうち VRAM 最大のものを優先します。起動前に PowerShell で `$env:HIP_VISIBLE_DEVICES="1"` とすると GPU 1 だけが見えます。この状態で `$env:ROCM_DEVICE="0"` は**表示範囲の先頭**を指定します。非対応 GPU を明示指定すると別のカードへ切り替えず停止します。

サーバーを起動して一覧の ID を選択し、「簡易ベンチマーク実行」を押します。CLI は `omega-hip.exe bench --url http://127.0.0.1:19488 --model "<ID>" --tokens 64 --markdown`。CLI ルーターの既定ポートは 19486。`--json` も使えます。実行中は中断できます。

計測条件は count-v1、ウォームアップ上限 4、温度 0、固定プロンプト、生成上限 64～128。起動時間は常駐プロセスの起動時の値です。TTFT は最初の非空テキスト、E2E は計測要求から完了までのサーバー内時間です。ウォームアップとロードは除外します。キャッシュ再利用分は cache_n、生成総数は generated、デコード区間の個数は decode_tokens で確認できます。専用 VRAM はワーカーの約 100 ms 間隔の標本最大値です。取得できない値は n/a と表示します。

</details>

<details>
<summary>Open WebUI・Ollama 互換 API・埋め込み・関数呼び出し</summary>

Ollama 互換は次の API に限定されます。モデルの取得・作成・削除は対象外です。

GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

埋め込みの実測範囲は BGE-small-en-v1.5 F16 の英語課題です。他モデルや他言語の精度は未確認です。 `POST /v1/embeddings`

## 2. Open WebUI と組み合わせる

|クライアント|自動ルーターでのロード|用途|
|---|---|---|
|内蔵 Web UI|モデル選択時に POST /api/models/load を呼び出す|手軽なチャット、事前ロード、生成停止|
|Open WebUI の OpenAI 互換接続|最初の生成要求時。通常は初回送信時で、一覧取得だけではロードしない|会話履歴の管理、文書検索を使う RAG など|

同じ Windows 上の Open WebUI で OpenAI 互換の接続を追加します。BAT なら **`http://127.0.0.1:19488/v1`**、CLI の自動ルーターを既定ポートで起動した場合は `http://127.0.0.1:19486/v1` をベース URL に設定し、一覧からモデルを選びます。OmegaHIP は API キーを検証しません。入力が必須なら秘密情報を含まない仮の値を使います。単体起動では起動時にロード済みです。

**タイトル自動生成・フォローアップ提案などのタスクモデルは、現在の会話と同じモデルにするか、機能をオフにしてください。** 同じルーターの別モデルを割り当てると、回答のたびに GPU のモデルを載せ替え、次の送信時にも元に戻すことがあります。OpenAI 互換接続では[外部タスクモデルの設定](https://docs.openwebui.com/reference/env-configuration/)を確認します。

**Docker Desktop 版**では Open WebUI のバックエンドから Windows への到達性が必要です。単体・自動ルーターとも `--listen 0.0.0.0:19488` は拒否されます。ループバックのまま、ブリッジ接続では `http://host.docker.internal:19488/v1` を試し、Open WebUI 側の一覧で確認します。[ホスト名の解決](https://docs.docker.com/desktop/features/networking/networking-how-tos/)だけではループバックに届く保証はありません。届かない場合は Windows 上で直接使うか、[Docker Desktop のホストネットワーク](https://docs.docker.com/engine/network/drivers/host/)を有効にした Linux コンテナ（4.34 以降、`--network host`）で上記の 127.0.0.1 の URL を使います。ホストモードはポート公開設定が無視され、ネットワーク分離も変わります。認証のない API を LAN に公開しないでください。

## チャット API の関数呼び出し

RX 7900 XTX で Qwen 4 機種 × 思考オン／オフ × JSON／SSE の 16/16 往復でプレフィックスを再利用しました。思考後も関数だけの応答では JSON の本文は null、SSE の本文は空です。自動選択では不足した引数を推測する場合があります。

Qwen4 は思考オフでも、書式例と過去の関数呼び出しに GGUF の専用トークンを使います。履歴には assistant の配列をそのまま残し、ユーザー本文に XML を埋め込まないでください。並列禁止時は Qwen4 のテンプレートに指示を追加せず、応答処理で複数呼び出しを拒否します。auto では通常回答も可能です。

Muse Glimmer 1.5、Qwen4-35B-A3B、Qwen3.8-27B、Qwen3.6-35B-A3B、Qwen3.5-9B、Qwen3.5-27B Q3_K_M、Inkling 2 Mini の単体サーバーとルーターで `POST /v1/chat/completions` に OpenAI 形式の関数を渡せます。`MODEL_ID` は `/v1/models` の ID に置き換えます。

```json
{"model":"MODEL_ID","messages":[{"role":"user","content":"Get the weather in Tokyo."}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto","parallel_tool_calls":false}
```

- 既定の `auto` では通常回答も可能です。`none` は定義を渡しません。Qwen4、Muse Glimmer 1.5、Qwen3 系（Qwen3.8 / 3.6 / 3.5-27B / 9B）、Inkling 2 Mini のすべてで `tool_choice: "required"` と名前固定強制（`{"type":"function","function":{"name":"..."}}`）に対応します。OpenCode / VS Code Custom Endpoint（BYOK）向けの MCP ドット付きツール名（最大 128 文字）、`role: "developer"`、`name` 省略の `tool_call_id` 応答も受理し、複数ツール `required` は関数名確定直後に投機デコードへ自動復帰します。
- `response_format` の `json_object` および `json_schema` はトークン単位の厳密 JSON Schema 文法制約（`$defs`/`$ref`・`properties`/`required`/`additionalProperties: false`・重複キー禁止・`array` `minItems`/`maxItems`・`string` `minLength`/`maxLength`・厳密 `integer`/`number`/`boolean`/`null`・`enum`/`const`・`anyOf`/`oneOf`/`allOf`・nullable 配列型）を直接生成・思考付き双方で強制します。
- `finish_reason: "tool_calls"` のとき、`content: null` や `reasoning_content` を含めて assistant メッセージを履歴に追加します。`function.arguments` の JSON 文字列を解析し、関数名・引数・実行権限をクライアントで検証してください。OmegaHIP と内蔵 UI は関数を実行しません。
- 各 ID に対して `{"role":"tool","tool_call_id":"CALL_ID","content":"23 C"}` を追加します。テキスト配列も使えます。プレフィックス再利用のため、同じ定義と設定で履歴を再送します。既定では複数呼び出しを許可します。
- SSE は全対応モデルで `delta.tool_calls` の index ごとに引数を連結します。単体 `serve`・`router` ともにループバック CORS `OPTIONS` に対応し、SSE 切断を 150〜200 ms 間隔で検知して長文 Prefill／Decode を即時中断しつつ退避済み KV を安全に保護します。本文と思考は別々に流れ、終了理由と `[DONE]` を確認してください。途中打ち切り、記法不正、未定義関数、並列禁止時の複数呼び出しでは `length` となり、呼び出しを返しません。必要に応じて生成上限を増やしてください。
- **Anthropic Messages API 互換（`POST /v1/messages`）**: ルーター・単体 `serve` の双方で Anthropic 形式の `/v1/messages` に対応しています。非ストリーム JSON、Anthropic SSE（`message_start` / `content_block_*` / `message_delta` / `message_stop`）、`thinking`、`tools` / `tool_use` / `tool_result` / `tool_choice`、Base64 画像ブロック、`x-api-key` 認証（`--api-key` / `OMEGA_API_KEY` 設定時）をサポートします。Claude Code 等からは `ANTHROPIC_BASE_URL=http://127.0.0.1:19486`（ルーター）または `http://127.0.0.1:19488`（単体）を指定して接続できます。

ソース版では、他の利用者がいないローカル環境で `node tools/check_tool_selection.cjs http://127.0.0.1:19488 MODEL_ID`（Node 20 以上）を実行できます。指定した Qwen にモデルが切り替わる場合があります。6 問を思考オン・オフ、JSON・SSE で計 24 回送り、関数と都市の選択、関数不要の算数、場所を省いた質問を確認します。聞き返しの内容は目視でも確認してください。関数は実行しません。末尾に `--city-guidance` を付けると、場所を推測しないよう関数の説明に追記し、日本語の気温 2 問を計 8 回試します。本文で聞き返していても呼び出しが含まれる場合があります。実行前に引数を利用者の指定と照合してください。終了コードは一致で 0、差異または要確認で 1、通信・形式エラーで 2 です。

</details>

<details>
<summary>生成停止・モデル解放・サーバー終了</summary>

## 停止と解放

RX 7900 XTX で生成停止後も Inkling 2 Mini がロードされたまま維持され、モデル解放後は OmegaHIP の専用メモリが 0 バイトに戻ることを確認しました。その後 Qwen3.8 と Inkling を往復し、Web UI、Ctrl+C、CLI の各終了方法でポートを再利用できました。

掲載の性能値は従来版の測定結果です。起動前に `omega-hip.exe --help` で版を確認します。

タブを閉じても Open WebUI から利用できます。回答だけを止めるには入力欄の停止ボタンを使います。**生成設定** の「モデル解放」「OmegaHIP 終了」は確認後に実行され、他のクライアントにも影響します。

|操作|ローカル POST|動作|
|---|---|---|
|生成停止| `/api/generation/stop` |実行中の生成をクライアント横断で中断。モデルは維持。|
|ロード中止| `/api/models/cancel` |準備中の処理を中断。別モデルの選択でも中止。|
|モデル解放| `/api/models/unload` |管理下のローカル子を回収。ルーターは次の選択・送信を受け付けます。|
|OmegaHIP 終了| `/api/system/shutdown` |処理と管理下の子を停止し、ポートを解放。|

ループバックの待受 IP または localhost に同一オリジンで `Content-Type: application/json` と本文 `{}` を送ります。単体 `serve` と外部接続のみの構成は解放に HTTP 409 を返します。単体は終了でメモリを解放します。親の強制終了時も Windows Job Object が子を回収します。

コンソールの Ctrl+C、または 127.0.0.1 なら `omega-hip.exe stop --port 19488` も使えます。CLI ルーターの既定は 19486 です。ポート使用中は対象 URL を確認してください。終了応答は受付を示し、再起動はプロセス終了後に行います。

新規の子が起動してモデル ID の照合に成功すると標準エラーに JSON が出ます。`stop_prev_ms` は旧子の終了待ちまで、`spawn_to_ready_ms` は起動からヘルスチェック成功まで、`total_switch_ms` は排他取得後から ID 照合までです。VRAM カウンターの反映には遅れがあり得ます。Rust パニック時は書き込み可能なら作業フォルダーの `logs/crash-<unix_ms>-<pid>.log` に発生位置とバックトレースを保存します。

</details>

<details>
<summary>フォルダー構成・動作確認コマンド・エージェント導入</summary>

## 3. フォルダー構成・必要 DLL・モデル登録

~~~text
<展開先>/
  omega-hip.exe
  start-webui.bat
  start-webui.ps1
  router.example.json
  README.md
  README.ja.md
  docs/AGENT_SETUP.md
  docs/images/
  release/v1/RELEASE_NOTES.md
  release/v1/RELEASE_NOTES.ja.md
  NOTICE.ja.txt
  LICENSE-MIT
  LICENSE-APACHE
  licenses/
  runtime/bin/    ← DLL を配置
  models/         ← GGUF を配置
~~~

**本体 GGUF** · [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) · [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) · [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) · [Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main)

**任意のドラフト** · [Qwen3.8-27B DFlash 2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF/tree/main) · [Inkling-2-Mini DFlash 2](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/tree/main)

下記のファイル名と量子化形式を確認し、各配布元の利用条件に従ってください。Qwen4 は分割ファイルが2つとも必要です。

Qwen と Inkling は [Unsloth](https://huggingface.co/unsloth) の量子化版で確認しました。機種・サイズ・量子化形式を合わせてください。一覧登録はファイル名による判定で、形式や空き VRAM の適合はロード時に確認します。

|本体 GGUF|HIP|llama.dll と依存 DLL|nvfp4_hip.dll|
|---|:---:|:---:|:---:|
|Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|必要|不要|不要|
|Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf ＋第2ファイル|必要|不要|不要|
|Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ＋第2ファイル|必要|不要|不要|
|Qwen3.8-27B-UD-Q4_K_M.gguf|必要|必要|不要|
|Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf|必要|必要|不要|
|Qwen3.5-9B-Q4_K_M.gguf|必要|必要|不要|
|Qwen3.5-27B-Q3_K_M.gguf|必要|必要|不要|
|Inkling-2-Mini-UD-Q4_K_M.gguf|必要|必要|必要|

ここで紹介する `llama.dll`、`nvfp4_hip.dll` などの外部 DLL は `gfx1100` でのみ実機確認しています。別の GPU では、必要な DLL と依存ファイルが使用する GPU・ドライバー・HIP ランタイムに適合するか、導入前に確認してください。

- **HIP** は [AMD の Windows 用 HIP SDK](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/) または下記の検証用 gfx1100 配布版から揃えます。確認済みは `amdhip64_7.dll`、`amd_comgr.dll`、`rocm_kpack.dll` です。追加の依存 DLL も同一ビルドで揃えます。
- **語彙用 DLL** は [Inkling 向け llama.cpp Windows gfx1100 v0.2.3](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3) の `runtime/bin/` から `llama.dll`、`ggml.dll`、`ggml-base.dll`、CPU に合う `ggml-cpu-*.dll`（検証機は haswell）、`libomp.dll` をコピーします。Inkling には同版の `nvfp4_hip.dll`（ABI 1）も追加します。不要な DLL でも、非互換のものを置くと起動に失敗する場合があります。
- **探索順** は `--runtime-bin` 指定時はその場所だけです。省略時は実行ファイル横の `runtime/bin/`、実行ファイルと同じフォルダー、PATH の順です。各場所で `amdhip64_7.dll` → `amdhip64_6.dll` → `amdhip64.dll` を探し、最初に見つかった場所を採用します。古い名前の DLL が動く保証はありません。必要な一式をまとめて置いてください。
- **自動ルーター** は起動時に指定フォルダー直下とその1階層下の GGUF を走査します。追加後は再スキャンします。大文字小文字を問わず先頭が `mmproj`、または `dflash`・`draft` を含む本体名は除外します。分割時は全片が揃った第1ファイルだけを登録します。Qwen4 は末尾が厳密に `-00001-of-00002.gguf` と `-00002-of-00002.gguf` の2個を同じ場所に置きます。ID は拡張子と分割番号を除いた名前で、大文字小文字を無視して重複すると `-2`、`-3` などを付けます。単体起動の既定 ID は分割番号を含む拡張子なしの名前で、`--model-id` で変更できます。
- **Qwen3.8 と Inkling のドラフト** は `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` または `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` を対応する本体の隣に置きます。自動ルーターとファイルドロップではこの名前で自動認識されます。Qwen3.8 の単体 `serve` では `--draft` を指定します。[厳密な条件](docs/AGENT_SETUP.md#draft-selection)も確認してください。投機には温度0を選びます。VRAM 不足時は通常生成に戻ることがあります。

## 4. 段階的な動作確認

展開先で PowerShell を開きます。次は GPU と DLL を使いません。手元にある組み合わせだけを実行し、`--hip` は付けないでください。

~~~powershell
.\omega-hip.exe --help
.\omega-hip.exe inspect-dflash .\models\Qwen3.8-27B-UD-Q4_K_M.gguf .\models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf
.\omega-hip.exe inspect-dflash .\models\Inkling-2-Mini-UD-Q4_K_M.gguf .\models\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf
~~~

ヘルプの先頭は `OmegaHIP v0.1.9`。検査成功時は終了コード0で `layers=`、`width=`、`block=`、`window=`、`mask=`、`tensors=`、`taps=` が表示されます。Qwen4・Qwen3.6 でこの検査は不要です。

**起動**　BAT 起動中なら次の2行は飛ばします。1行目はブラウザーを開かない自動ルーター、2行目は Qwen3.8 ペアの単体起動例です。どちらか1行だけ実行します。切り替えるときは自分で起動したサーバーを先に終了します。

~~~powershell
.\omega-hip.exe router --models-dir .\models --listen 127.0.0.1:19488
.\omega-hip.exe serve .\models\Qwen3.8-27B-UD-Q4_K_M.gguf --draft .\models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf
~~~

**別の PowerShell から共通の一覧確認**　ログと同じポートを使います。応答の `object` は `list` で、次のコマンドは `data` 内のモデル ID を表示します。

~~~powershell
$base = 'http://127.0.0.1:19488'
(Invoke-RestMethod "$base/v1/models").data.id
~~~

**単体起動だけ**　`status` が `ok` なら成功です。ルーターの同じパスは HTTP 404 になります。

~~~powershell
Invoke-RestMethod "$base/health"
~~~

**自動ルーターだけ**　内蔵画面で選択するか、一覧にある ID を使って次を実行します。GPU 上のモデルが切り替わる場合があります。要求した `model` と `status` が `ready` の応答を確認します。

~~~powershell
$body = @{model='Qwen3.8-27B-UD-Q4_K_M'} | ConvertTo-Json
Invoke-RestMethod "$base/api/models/load" -Method Post -ContentType 'application/json' -Body $body
~~~

最後に短い質問を送り、回答を確認します。起動に失敗したらファイルの階層、分割の欠損、DLL の配置を確認します。ポート使用中なら CLI の `--listen` で空きループバックポートを選び、接続先も変更します。

## 5. Codex・Claude Code などにセットアップを任せる

リポジトリ URL と[自動セットアップ手順](docs/AGENT_SETUP.md)を渡します。モデルの種類、保存先と空き容量を確認し、既存の GGUF と信頼できる HIP インストールを優先します。ほかの推論プロセスを止めたり、ファイアウォールを変更したりしないでください。使用モデル・接続先・検証結果・未解決の依存関係を報告します。

> このリポジトリの Windows 配布版で OmegaHIP をセットアップしてください。既存モデルと DLL を優先し、大容量のダウンロード前に確認してください。短い回答まで検証し、次回の起動方法と停止方法を教えてください。

</details>

<details>
<summary>過去の計測表・切り替えグラフ・精度設定</summary>

### Qwen4-35B-A3B の生成・入力速度（v0.1.5）

| 課題・モード（UD-IQ4_XS、RX 7900 XTX 24 GiB） | 速度 | 備考 |
|---|---:|---|
| DFlash 2（`Q8_0`）・数列 / コード編集（`temp=0`） | **464.5 / 403.9 tok/s** | 単独生成（M1）と SHA-256 100% 完全一致 |
| DFlash 2（`Q8_0`）・コード編集 / コード生成（`temp=0.7, top_p=0.95`） | **381.0 / 214.2 tok/s** | 厳密 Speculative Sampling（0-TVD） |
| 内蔵 MTP（ドラフトなし）・コード / 数列（`temp=0`） | **243.5 / 293.6 tok/s** | 完全一致の既定経路 |
| 128K 長文生成（`UD-IQ3_XXS`、118,865 入力トークン） | **161.1 tok/s** | 128K FP16 KV・指定値検索正答 |
| 入力処理 4K / 32K・標準（既定・完全ビット一致） | **1,870 / 1,771 tok/s** | `UD-IQ3_XXS` 4K は **2,089 tok/s** |
| 入力処理 4K / 32K・高速（`QWEN4_PREFILL_FAST_WMMA=1`） | **4,303〜4,682 / 4,196〜4,573 tok/s** | 32K Needle E2E **5.78〜6.43 秒**（`w=512` / `w=1024`） |

Windows x64、RX 7900 XTX（24 GiB）、Qwen4-35B-A3B、外部 BLAS DLL 0。数列やコード編集は投機生成の効果が大きい課題です。**Muse Glimmer 1.5 30B** も引き続き DFlash 2 併用でコード **119.56 tok/s**・数列 **319.80 tok/s** で動作します。

## v0.1.5 のモデル切り替え時間

**全 110 方向の中央値は 4.96 秒**（最短 1.38 秒、最長 9.24 秒）。Windows x64・Radeon RX 7900 XTX（24 GiB）で、同じモデルのドラフト違いを含む 11 構成を、すべての組み合わせで双方向に 1 回ずつ切り替えました。

各行は、ほかの 10 構成から切り替えたときの実測値です。

| 切り替え先 | 投機生成 | コンテキスト上限 | 中央値（秒） | 最短（秒） | 最長（秒） |
|---|---|---:|---:|---:|---:|
| Qwen3.5-9B-Q4_K_M | — | 2,048 | **2.38** | 1.38 | 2.69 |
| Qwen3.5-27B-Q3_K_M | — | 2,048 | **3.96** | 2.64 | 5.44 |
| Qwen4-35B-A3B-UD-IQ4_XS | DFlash 2 Q4_K_M | 4,096 | **4.63** | 4.45 | 8.07 |
| Qwen4-35B-A3B-UD-IQ4_XS | MTP | 4,096 | **4.65** | 4.30 | 5.64 |
| Qwen4-35B-A3B-UD-IQ4_XS | DFlash 2 Q8_0 | 4,096 | **4.68** | 4.57 | 8.27 |
| Muse Glimmer 1.5 30B-INT4-Q4_K | DFlash 2 | 4,096 | **6.26** | 3.61 | 6.95 |
| Qwen3.8-27B-UD-Q4_K_M | DFlash 2 Q4_K_M | 2,048 | **6.35** | 3.45 | 6.75 |
| Inkling 2 Mini-UD-Q4_K_M | DFlash 2 Q8_0 | 4,096 | **6.71** | 3.70 | 7.02 |
| Qwen4-35B-A3B-UD-IQ3_XXS | MTP | 4,096 | **6.93** | 3.84 | 7.13 |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | — | 8,192 | **7.70** | 4.18 | 8.18 |
| Qwen4-35B-A3B-UD-Q4_K_M | — | 4,096 | **8.74** | 4.96 | 9.24 |

内蔵 Web UI と同じ API で、ルーターが切り替えを開始してから次のモデルが使用可能になるまでを測定しました。全構成を一度読み込み、OS のファイルキャッシュを維持しています。初回ロード、画面描画、回答生成は含みません。

<details>
<summary>過去の画面例と v0.1.3 のモデル切り替え試験（210 回）</summary>

![OmegaHIP 内蔵 Web UI の初期画面。左上にモデル選択欄、右上に言語切り替えボタンがあります。](docs/images/chat-ja.png)

<details>
<summary>旧版の導入図。導入には冒頭の現行手順を使ってください。</summary>

![旧版の導入図。導入には冒頭の現行手順を使ってください。](docs/images/overview-ja.png)

</details>

## RX 7900 XTX での応答時間とモデル切り替え時間

以下の応答時間は過去の開発時の測定値です。モデル切り替え時間は v0.1.3 配布候補と v0.1.2 正式版で再計測しました。[v0.1.3 リリースノート](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)

内蔵チャットでは、会話を保ったままモデルを切り替えられます。Windows x64・VRAM 24 GiB で、**生成速度**、質問送信から**最初の本文が届くまで（TTFT）**、送信から**回答完了まで（E2E）**を測定しました。

|ロード済み・各128トークン生成|生成速度|TTFT|E2E|
|---|---:|---:|---:|
|Qwen4-35B-A3B・通常の生成（投機的デコードなし）、コンテキスト2,048、入力40位置中39位置を再利用|**110.46 tok/s**|**38.5 ms**|**1.188 秒**|
|Qwen3.8-27B＋DFlash 2・数列、再利用なし|**72.72 tok/s**|192.4 ms|1.970 秒|

### 内蔵 Web UI でのモデル切り替え時間

**v0.1.3 の方向別中央値は 1.474〜4.791 秒**。7 構成の全 42 方向を各 5 回、計 210 回測定しました。

Chrome でモデルを選択してから準備完了が表示されるまでを測定しました。旧モデルの解放を含み、回答生成は含みません。Windows x64・RX 7900 XTX（24 GiB）で OS キャッシュを維持し、初回ロードとウォームアップを除外しました。

**v0.1.3 の中央値（秒）**。行が切り替え元、列が切り替え先です。

|元 ↓ ／ 先 →|Q4 IQ3|Q4 IQ4|Q3.8|Q3.6|Inkling|9B|27B Q3|
|---|---:|---:|---:|---:|---:|---:|---:|
|Q4 IQ3|—|4.591|3.626|4.321|3.938|1.474|2.984|
|Q4 IQ4|4.220|—|3.673|4.351|3.971|1.548|3.005|
|Q3.8|4.041|4.679|—|4.271|3.908|1.511|2.999|
|Q3.6|4.106|4.791|3.788|—|4.009|1.598|2.982|
|Inkling|3.998|4.719|3.597|4.477|—|1.547|2.986|
|9B|3.820|4.477|3.390|4.156|3.817|—|2.842|
|27B Q3|3.998|4.668|3.504|4.373|3.930|1.475|—|

Q4 IQ3 / IQ4 は Qwen4-35B-A3B（UD-IQ3_XXS / UD-IQ4_XS、いずれも MTP 有効）。Q3.8 は Qwen3.8-27B、Q3.6 は Qwen3.6-35B-A3B、Inkling は 2 Mini です。Q3.8 と Inkling は DFlash 2 を使用。9B と 27B Q3 は Qwen3.5 の Q4_K_M と Q3_K_M です。

**v0.1.2 との比較**　共通 4 構成の 12 方向を正式版でも各 5 回再計測しました。合計と差は丸める前の中央値から計算しています。

12 方向の中央値の合計は **48.364 秒 → 48.080 秒**（-0.6%）。v0.1.3 は 7 構成、v0.1.2 は 4 構成を巡回しました。差にはファイルキャッシュの状態や切り替え順の影響も含まれます。

<details>
<summary>共通 12 方向の中央値と差（秒）</summary>

|切り替え元|切り替え先|v0.1.2|v0.1.3|差（− は短縮）|
|---|---|---:|---:|---:|
|Q4 IQ3|Q3.8|3.502|3.626|+0.124|
|Q4 IQ3|Q3.6|4.470|4.321|-0.149|
|Q4 IQ3|Inkling|4.016|3.938|-0.078|
|Q3.8|Q4 IQ3|3.981|4.041|+0.060|
|Q3.8|Q3.6|4.421|4.271|-0.150|
|Q3.8|Inkling|3.992|3.908|-0.084|
|Q3.6|Q4 IQ3|4.070|4.106|+0.036|
|Q3.6|Q3.8|3.668|3.788|+0.120|
|Q3.6|Inkling|4.157|4.009|-0.148|
|Inkling|Q4 IQ3|4.025|3.998|-0.026|
|Inkling|Q3.8|3.635|3.597|-0.038|
|Inkling|Q3.6|4.428|4.477|+0.049|

</details>

![全42方向の切り替え時間と範囲、共通12方向の前版との差](docs/images/switch-ja.png)

### 旧版の参考値 · 質問送信で切り替わる場合の E2E（各方向1回の参考値）

別の試験で、自動ルーターに富士山の高さを日本語の一文で答えるよう求めました。**質問送信から回答完了まで**の E2E には、モデルの切り替えと回答生成の両方が含まれます。上の UI 計測とは試行が異なるため、両者の差から生成時間は求められません。

|質問送信で切り替えた方向|生成数|TTFT|切り替え込みの E2E|
|---|---:|---:|---:|
|Qwen4 → Qwen3.8-27B＋DFlash 2|12|5.645 秒|**5.915 秒**|
|Qwen3.8-27B＋DFlash 2 → Qwen4|13|9.878 秒|**9.987 秒**|

</details>

## v0.1.0 公式ベンチマーク

Windows x64 / AMD Radeon RX 7900 XTX（`gfx1100`、24 GiB）での各段階の release 実測値です。他の GPU での速度は未確認です。起動後の HTTP 実測で、入力はサーバーのプリフィル時間、TTFT は送信から最初の本文、E2E は送信から回答完了までです。Qwen は最初の ID を入力に含め、残りを生成速度に算入します。専用 VRAM は構成ごとのプロセス観測ピークです。

|モデル・課題|生成数|再利用位置|入力 ms|TTFT ms|ms/token|tok/s|E2E 秒|専用 GiB|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Qwen4 2,048 通常（投機的デコードなし）|128|39|14.9|38.5|9.05|110.46|1.188|16.145|
|同 温度0.7・seed 42|128|39|15.5|25.2|8.60|116.23|1.118|16.145|
|Qwen4 4,096 通常|128|39|17.7|28.0|9.21|108.53|1.198|16.232|
|同 温度0.7・四季|128|0|72.8|82.2|8.84|113.15|1.372|16.232|
|Qwen4 富士山 → 県名（2ターン目）|16|51|56.6|68.2|9.09|109.98|0.250|16.232|
|Qwen3.8 富士山 通常|12|0|177.9|184.9|26.02|38.43|0.497|15.865|
|同 DFlash 2|12|0|182.6|190.0|19.49|51.32|0.434|17.162|
|同 県名（2ターン目・通常へ復帰）|15|24|282.3|289.9|32.09|31.16|0.768|17.162|
|Qwen3.8 DFlash 2 数列|128|0|184.7|192.4|13.75|72.72|1.970|17.162|
|Inkling DFlash 2 short256|256|0|236.2|243.6|13.87|72.12|3.793|18.910|

Qwen3.6-35B-A3B は自動ルーターでのロードと初回応答を確認済みです。

39位置再利用は40入力のウォームアップ後。投機の効果は採択率で変わります。Qwen は途中停止後の再送と入力超過の後の再試行も確認しました。Inkling はコンテキスト4,096、幅512、温度0。旧測定の98.90 tok/s は今回の条件で再現せず、26位置再利用時は190生成で終了したため別扱いです。

### Qwen4 の初回と反復

CLI、入力幅64、生成16、履歴リセット。モデルロード後の初回と同じプロセスの2〜5回目中央値です。OS キャッシュは維持し、入力は先頭 ID 確定まで、合計は生成を含みます。HTTP 時間は含みません。

|課題|OmegaHIP 入力 / 合計 秒|
|---|---:|
|日本語47 初回|0.0888 / 0.2353|
|日本語47 反復|0.0728 / 0.2152|
|長文1,293 初回|1.9379 / 2.0854|
|長文1,293 反復|1.9209 / 2.0668|

## Inkling 2 Mini の開発履歴

RX 7900 XTX で開発段階の実装を比較した記録です。図ごとに段階番号と課題が異なります。デコードの 99.68 tok/s は短文で49トークンを生成したときの値です。v0.1.0 の配布版で256トークンを生成したときは 72.12 tok/s でした。

<details>
<summary>プリフィルの推移｜1,298トークンの会話履歴、全11段階</summary>

![プリフィルの推移｜1,298トークンの会話履歴、全11段階](docs/images/prefill-ja.png)

</details>

<details>
<summary>デコードの推移｜短文・長文の生成速度、全21段階</summary>

![デコードの推移｜短文・長文の生成速度、全21段階](docs/images/decode-ja.png)

</details>

## 精度・制限・今後

プリフィルの WMMA は浮動小数点の加算順や丸めが変わり、生成系列が分岐する場合があります。Qwen3.8 は起動前に PowerShell で `$env:QWEN35_DENSE_WMMA='0'` を設定できます。Inkling は `INKLING_PREFILL_NVFP4_GATE_WMMA`、`INKLING_PREFILL_NVFP4_DOWN_WMMA`、`INKLING_PREFILL_Q_GATE_WMMA`、`INKLING_PREFILL_O_WMMA` を各0にできます。

### ローカルモデルの切替

自動ルーターはモデル切替時に HIP ワーカーを再利用します。旧サーバーの待受を閉じ、推論スレッドの終了と旧モデルの解放を済ませてから選択したモデルを読み込みます。「モデル解放」、ロード失敗、ロード中止ではワーカーごと終了します。「生成停止」ではモデルを維持します。

大きな重みは 4 スレッドで 32 MiB × 2 のピン留め領域に読み込みます。GGUF ヘッダーと索引を最大 10 件保持し、再利用前にファイル情報とヘッダーの内容を照合します。別モデルの重みの保持や次モデルの先読みは行いません。切替時間は Windows のファイルキャッシュの状態で変わります。

切り分けにはルーター起動前に PowerShell で `$env:OMEGA_REUSE_WORKER="0"` を指定すると毎回新しい子プロセスを使えます。`$env:OMEGA_FAST_LOAD="0"` では従来の逐次読込と子プロセス再起動に戻せます。再ビルドは `cargo build --release --locked`。子のヘルス応答とルーターの `model_ready` に、本体ロード実時間 `weight_wall_ms`、ステージング読込 `file_read_ms`、転送発行と読込に隠れなかった待ち時間 `gpu_upload_ms` を記録します。確保時間はドラフト分を含みます。各値に重なりがあるため単純加算はできません。

### RX 7900 XTX の長文 Prefill

実機検証した 24 GiB 版のサーバーでは、自動設定で次の 2 経路を使います。個別に戻す場合はルーターまたはサーバーの起動前に PowerShell で設定します。

- RX 7900 XTX の 27B Dense GEMM プリフィル（192〜512 行）で `QWEN35_ATTN_PREFILL_V2=1` が既定です。wave32 内積と端数の4行共有を使います。端数対応のみは `tail`、従来経路は `0`。長文直後の短い追加質問が遅くなる場合があります。再ビルド手順は以下です。 `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen38` → `cargo build --release --locked`
- RX 7900 XTX の27B Dense 幅1デコードで `QWEN35_DECODE_FAST=1` が既定です。起動前に `0` を設定すると従来経路に戻ります。`controls` は DeltaNet 制御射影の融合のみ、`wg` は GEMV のワークグループ変更のみを使います。再ビルドは上記と同じ qwen38 と release の手順です。
- RX 7900 XTX では起動前に `QWEN35_DECODE_ATTN_V2=1` を指定すると、27B Dense の幅 1 Decode で wave32 の Attention スコア計算を試せます。未指定と `0` は従来経路です。再ビルド手順は上記と共通です。
- RX 7900 XTX では Qwen4 の `QWEN4_DECODE_FAST`（幅1融合と GPU argmax）、`QWEN4_MTP_VERIFY_FAST`（検証融合）、`QWEN4_MTP_CALIBRATED`（復帰判定）の既定値は 1 です。実験用の `QWEN4_MTP_ADAPTIVE=1` は Prefill バッファが使える場合（幅192以上）に固定幅を上書きし、幅2〜4を選びます。すべて起動前に `0` を指定すると従来経路に戻ります。再ビルドは上記の HIP と Cargo の手順を使います。
- RX 7900 XTX の `QWEN4_DECODE_FUSED` は残差加算とルーティング周辺の演算を融合します。`QWEN4_DECODE_GRAPH` は通常幅 1、`QWEN4_MTP_VERIFY_GRAPH` は検証幅 2 の greedy 生成に HIP Graph を使います（要求 16 トークン以上）。各設定の既定値は `0`。全て `0` で従来経路、`1` で有効です。再ビルドは `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen4-mtp`、続いて `cargo build --release --locked` を実行します。
- RX 7900 XTX の Qwen4 Prefill は `QWEN4_MOE_WMMA_EXPS`（既定 `1`）で切替可能です。`1` は `gu_iq4xs,down_iq4xs,down_q4k`、`0` は追加分を無効化。カンマ区切りで個別指定でき、実験用に `gu_iq3xxs`、`gu_iq3s` と `all`（全 5 区分）も選べます。IQ3_S Down は独立した `QWEN4_MOE_DOWN_FAST` で制御します。再ビルドは `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen4-batch` → `cargo build --release --locked`
- 27B Dense の幅 64 が対象です。`QWEN35_PREFILL_V2=1`（既定オフ） は gfx1100 で Q4_K／Q5_K／IQ4_XS の重みを 4 タイルで共有します。`QWEN35_Q3K_MIXER=1` は Q3_K_M の DeltaNet Gate と Full Q に Q3_K FFN カーネルを使います。RX 7900 XTX のみ自動で有効になり、`QWEN35_Q3K_MIXER=0` で解除できます。事前変換と WMMA が必要です。両方 `0` で従来経路に戻ります。ソースからの再ビルドは HIP ビルド手順で `qwen38` を全 5 ISA 向けに更新し、Rust を再ビルドします。
- `$env:QWEN38_PREFILL_FAST="0"` で入力の事前変換を無効化します。高速経路は従来の FP16 WMMA の適用幅と FP32 累算を維持し、Q8 入力の変換結果を複数の出力行と Gate・Up で再利用します。
- RX 7900 XTX の Qwen4 は最大 512 行と GQA スコアの wave32 計算（64 行以上、累積 256 位置以上）を自動選択します。作業領域を追加で 864 MiB 見込みます。`QWEN4_GEMM_PREFILL=0` と `QWEN4_PREFILL_V2=0` で従来の幅 128 に戻せます。片方でも明示すると自動選択を解除します。手動で同じ構成にするには順に `wide` と `1` を指定します。手動拡幅時は `QWEN4_GEMM_MAX=256` で上限を下げられます。
- B-3b では HC Up を64行以上、DeltaNet QZ を256行以上で整数 WMMA に切り替えます。GQA V3 と共有高速化を切り、`hc`、`qz`、`1` で各射影または両方を試せます。
- Qwen4 の `QWEN4_INT8_WMMA=exact` は B-3b の密行列経路です。`full` は整数内積を厳密に保ちますが、FP32 の加算順が変わり、expert 選択や出力に差が出るため実験専用です。切り分けには `full-qz`、`full-delta`、`full-hc`、`full-gqa`、2群併用の `full-dh`、`full-dg`、`full-hg` を使えます。
- RX 7900 XTX の Qwen4 自動拡幅 Prefill では、64行以上の HC・PLE・Indexer・ルーター・Q8_0/Q6_K 射影に16行タイルを使用します。`QWEN4_PREFILL_B3=0` で B-2、`1` で HC・PLE・ルーターの8行共有、`16` で16行共有を指定できます。再生成は `--only qwen4-batch`、全ターゲットを `--verify` で検査後、`cargo build --release --locked` を実行します。
- RX 7900 XTX の Qwen4 拡幅 Prefill 用の実験機能です。`QWEN4_GQA_V3=score` は64行以上・累積256位置以上で K を4ヘッド、`value` は64行以上で V を2ヘッドで共有します。`1` は両方です。expert 8行共有時の `QWEN4_MOE_TILE16=iq3s` は256行以上の IQ3_S に16行タイルを使い、`1` は64行以上で全ルーティング型を試します。B-3c の比較候補は `value` と `iq3s` の併用、両方 `0` で復帰します。再生成・検査は上記と同じです。
- RX 7900 XTX の Qwen4 B-4a（従来オプション、Prefill 64行以上）。`QWEN4_GQA_V3=sparse` は2,052位置から非選択の完結ブロックを省き、`value-sparse` は V の2ヘッド共有も使います。共有 expert の Q8_0 射影は `QWEN4_SHARED_FAST=1` で独立に有効化します。両方 `0` で B-3b に戻ります。`qwen4-batch` を再生成し、5 ISA 検査後に `cargo build --release --locked` を実行します。
- RX 7900 XTX の Qwen4 B-4c（RX 7900 XTX の既定に採用）。`QWEN4_INT8_WMMA=exact-v3` は QZ を192行、長 K 内積を64行（HC は256行）から高速化します。`exact-v3-qz` と `exact-v3-q8` で個別に試せます。`QWEN4_MOE_DOWN_FAST=1` は IQ3_S Down の完全な8行タイル2枚を組にします。`QWEN4_INT8_WMMA=exact-v2` と `QWEN4_MOE_DOWN_FAST=0` で B-4b に戻ります。`--only qwen4-int8 qwen4-batch` で再生成し、`--verify` 後に `cargo build --release --locked` を実行します。
- RX 7900 XTX の Qwen4 Prefill（B-4b）。`QWEN4_GQA_V3=sparse-v` は疎内積と分岐なしの2ヘッド V 共有を併用し、`QWEN4_SHARED_FAST=1` は Gate/Up に pair8、Down に順序保存の整数 WMMA を使います。`QWEN4_INT8_WMMA=exact-v2` は64行から QZ・Attention Q、128行から HC Up を高速化します。`exact-v2-qz` と `exact-v2-q8` で個別比較できます。上記3設定を順に `0`、`0`、`exact` で B-3b、すべて `0` で B-3a に戻せます。`--only qwen4-int8` で再生成し、`--verify` 後に `cargo build --release --locked` を実行します。
- RX 7900 XTX の Qwen4 は 64 行以上の入力バッチで expert の整数重みを最大 8 行で共有します。`QWEN4_MOE_GROUPED=0` で従来のペア、`1` で 8 行、`4` で診断用の 4 行です。Rust ビルド前の再生成対象は `--only qwen4-batch qwen4-mtp` です。
- gfx1100 の FP16 密行列 GEMM は実験用です。`QWEN4_GEMM_PREFILL=1` は生成差やツール回答の重複を生じる場合があります。診断用に `hc`、`delta`、`attn` またはこの順で 2 種を `+` で結合した指定が使えます。補助モジュールのビルド対象は `--only qwen4-gemm` です。
- `QWEN4_EXPERT_TRACE=1` は診断用の読み戻しを伴うので速度比較では無効にします。 再ビルドと検査 `python -B tools/build_hip_targets.py --only qwen4-score` → `python -B tools/build_hip_targets.py --verify` → `cargo build --release --locked`
- `QWEN4_PREFILL_FAST_WMMA=1`（既定オフ）は gfx1100 向けの高速 Prefill 経路を有効化します（Split-KV QSA FlashAttention-2 `QWEN4_QSA_FLASH_V2=0`・Chunk-wise WY DeltaNet `QWEN4_GDN_WY=0`・二重バッファ 64×128 INT8 WMMA＋Shared Gate+Up 融合 `QWEN4_FULL128=0`・VRAM 余裕時の自動 `width=1024` `QWEN4_AUTO_W1024=0` で個別無効化可能）。`down_scatter` を省く直接合算（`QWEN4_DIRECT_MERGE=0`）および標準モードの順序保存 Gate+Up 融合（`QWEN4_EXACT_GU_FUSED=0`）は既定オンです。再ビルドは `--only qwen4-forward qwen4-batch qwen4-mtp qwen4-int8` → `--verify` → `cargo build --release --locked`。
- `$env:QWEN4_PREFILL_FAST="0"` で従来の幅 64 と V 読込に戻します。高速経路は expert のペア数に応じて起動範囲を制限し、時系列に隣り合う V をまとめて読みます。`QWEN4_PREFILL_BATCH=32` または `64` を指定すると拡幅を無効にします。KV の保存形式と MTP 検証幅は維持します。

明示的に有効化する場合は各変数を `"1"` にします。WMMA の適用条件は従来どおりで、RDNA4 は非 WMMA 経路を使います。再ビルドは `python tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen38 qwen4-forward qwen4-batch qwen4-mtp` を実行し、続けて `--only` 以降を `--verify` に置き換えて全体を検査し、`cargo build --release --locked` を実行します。

### Qwen4 内蔵 MTP

ルーターと `serve` は Radeon RX 7900 XTX（gfx1100・24 GiB）で追加重みと空きメモリがある場合、温度 0 では幅 2 から開始し、採択状況に応じて幅 3・4 も使います。幅固定は `QWEN4_MTP_ADAPTIVE=0` です。温度が正のときは `0 < top_p < 1` などの条件を満たすと幅 2 の投機生成を使います。`top_p=1` では投機を行いません。GPU の候補だけで top_p の対象を確定できない場合は全語彙を読み戻します。`QWEN4_MTP_SAMPLE=0` でサンプリング時の投機を停止できます。方式が異なると同じシードでも回答は変わる場合があります。長文に対して生成上限が小さい場合などは履歴構築を省きます。採択率が低い場合や検証が遅い場合は通常 40 層に戻ります。追加メモリはモデル解放まで保持します。

追加ロードとメモリを避けるには、起動前に PowerShell で `$env:QWEN4_MTP="0"` を指定します。`"1"` で明示的に有効化できます。他 GPU は未検証です。比較用に `QWEN4_MTP_WIDTH` で 2・3・4 を選べます。`QWEN4_MTP_FALLBACK=0` は事前判定と自動復帰を無効化し、`QWEN4_MTP_SCALAR_HISTORY=1` は診断用 CLI で履歴構築を逐次処理に戻します。

RX 7900 XTX の CLI 8 課題（452 生成、同一実行ファイル ABBA、各条件 2 回）の合計は Decode 4.185 → 3.401 秒、Prefill 込み 18.081 → 17.336 秒でした。専用 VRAM の観測ピークは 16.17 → 16.93 GiB。別途、起動時間が 0.83 秒増えました。

再ビルドは `cargo build --release --locked`。MTP カーネルを変更した場合は先に `python tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen4-mtp` を実行します。

### Qwen4 DFlash 2

Qwen4 向け DFlash 2 ドラフト GGUF（`Q8_0` / `Q6_K` / `Q4_K_M`、例：`Qwen4-35B-A3B-DFlash2-Q8_0.gguf`）をモデルフォルダへ配置する（または `--draft <path>` / `QWEN4_DFLASH_GGUF=<path>` を指定する）と、内蔵 MTP に代えて DFlash 2 が有効になります（RX 7900 XTX で内蔵 MTP 比 120〜337 MiB の VRAM 削減）。温度 0 および正温度の nucleus サンプリング（`temperature > 0, 0 < top_p <= 1`、0-TVD 厳密検証）の両方で 3 段動的幅（`3 / 4 / 8`）が既定で動作します。正温度の DFlash 2 投機を無効化する場合は `QWEN4_DFLASH_SAMPLE=0` を指定します。切り戻しスイッチ：`QWEN4_PHASE20=0`（Phase 20 の 12 施策を一括無効化、個別 `QWEN4_P20_*=0` 指定も可）・`QWEN4_HEAD_ARGMAX_FUSED=0`・`QWEN4_DFLASH_INJECT_FAST=0`・`QWEN4_DFLASH_PINNED_IO=0`・`QWEN4_DFLASH_VERIFY_GRAPH=0`。なおデコード経路は全モデル 100% SHA-256 完全一致であり、長文 RDNA3 FP16 WMMA Prefill を従来経路へ戻す場合は `QWEN35_GEMM_PREFILL=0` を指定します。再ビルドは `cargo build --release --locked`（HIP カーネル変更時は `--only dflash` と `--only qwen4-mtp` → `--verify` を先に実行）。

Phase 20 は RX 7900 XTX と確認できた場合のみ有効です。`QWEN4_PHASE20=0` は Phase 20 の個別指定に優先します。ピン留めメモリの確保に失敗した転送は同期コピーに切り替わります。

Phase 24（`QWEN4_PHASE24=1`、検証済み RX 7900 XTX で既定オン、`QWEN4_PHASE24=0` で全柱一括無効化、個別制御：`QWEN4_P24_GDN_LAZY`・`QWEN4_P24_SPLIT_ELIM`・`QWEN4_P24_VERIFY_KERNELS`・`QWEN4_P24_DRAFT_FAST`・`QWEN4_COUPLED_SAMPLE`）は、ゼロリストア遅延 GDN/PLE コミット（`restores = 0`）、`Q5_K`/`Q4_K` ロード巻き上げ＋96-CU ワイド `Q8_0` HC Up+Mix+Pack、DFlash 2 融合 `Q6_K` 語彙＋Top-K（`draft_q6_vocab_topk_m{2,3,7}`）、および Verify+Sample HIP Graph 内統合の正温度 Direct M1-Coupled GPU サンプリングを導入します（事前暖機 Greedy ABBA：`gen_512`/`ja_256`/`code_256` で `+2.45%〜+3.63%`、`num_96` 定常は `IQ4_XS +1.09%`・`IQ3_XXS -0.17%`［`~521 tok/s`］、全語彙 `231,930,880` FP32 値 0-bit 完全一致；正温度は 4 経路 Seeded Token Exact を達成し、ABBA は条件・走間差あり［`T=1.0/p=1.0` `+12.02%〜+32.31%`、`T=1.0/p=0.95` `+8.43%〜+13.06%`、`T=0.7/p=0.95` は初回 `+8.83%`・追補平均 `+3.07%`／逆順 `-0.22%`］）。再ビルドは `--only qwen4-mtp dflash` → `--verify` → `cargo build --release --locked`。

Phase 26-B（`QWEN4_PHASE26B=1`、検証済み RX 7900 XTX で既定オン・追加常駐 VRAM `0.0 MiB`、`QWEN4_PHASE26B=0` で全柱一括復帰）は、2 分岐 0-bit 一致 Tree 検証（`m=4` `1+2+1`・`m=8` `1+4+3` Verify HIP Graph、GDN `S^(1)` 退避、7 本の `*_split` 位置正規化 QSA カーネル、Branch B 勝利時非重複コンパクション：`QWEN4_P26B_TREE=1`・`QWEN4_P26B_TREE_MARGIN=0.015`）、決定論的ドラフト信頼度マージン動的幅選択（`QWEN4_P26B_CONF_WIDTH=1`）、およびオプトイン線形時間 Suffix Automaton（`QWEN4_P26B_SAM=1`、既定オフ、`QWEN4_P26B_SAM_BYPASS=12`）を導入します。全語彙 `463,861,760` FP32 値でビット差 `0`・`max_abs=0.0`（Branch B 勝利 26 回監査済み）および ABBA 全 84/84 ケース（20,736 トークン）M1 完全一致を確認済みで、公式 DFlash 2 7 課題合計 `+4.57%`（`266.28 → 278.44 tok/s`, `-0.2822 s`, 全 7/7 課題・正逆 14/14 対改善：`ja_256 +7.26%`・`code_256 +4.69%`・`gen_512 +4.47%`）、4 モデル均等合成（`25/25/25/25`）で `282.20 tok/s`（合成 OFF 比 `+3.50%`・公式 OFF 比累積 `+5.98%`）を達成します。再ビルドは `--only dflash qwen4-mtp` → `--verify` → `cargo build --release --locked`。

Phase 26-D（`QWEN4_PHASE26D=1`、検証済み RX 7900 XTX で既定オン・追加常駐 VRAM `0.0 MiB`、`QWEN4_PHASE26D=0` で一括復帰）は、16 KiB Coherent Mapped Host Mailbox 上の単一ストリーム・ゼロ SDMA（`5 → 0 SDMA/rd`）融合 `Inject+Propose` Graph（`draft_init_p26d`・`draft_walk_tree_p26d` ワープ並列化）および Verify Graph（`q4_p26d_load_stage`・`ple_unpack_coherent`・`q4_p26d_publish_ids`）を導入します。既定 `QWEN4_P26D_MODE=auto`（`auto|split|fused`、`QWEN4_P26D_TAP_COPY=0`）は適応幅時にゼロ SDMA `split` で Phase 26-B の `CONF_WIDTH` と 2 分岐 Tree を 100% 維持し、幅固定時に単一ストリーム 1-Fused Graph を選択します。全語彙 `463,861,760` FP32 値（`df` 326/326 ラウンド 100% 発動・Tree 156 回・Branch B 勝利 26 回）すべてビット差 `0`・`max_abs=0.0` および ABBA 全 56/56 ケース（13,824 トークン）M1 完全一致を確認済みで、公式 DFlash 2 7 課題合計 `277.65 → 281.17 tok/s`（`+1.27%`, `-0.0777 s`, 全 7/7 課題・正逆 14/14 対改善）、4 モデル均等合成で `282.24 → 285.49 tok/s`（`+1.15%`, `-0.0694 s`, 全 14/14 対改善・`code_256` `338.05`・`ja_256` `262.00`・公式 Phase 26-B OFF 比累積 `+7.21%`）を達成します。再ビルドは `--only qwen4-ple dflash qwen4-mtp` → `--verify` → `cargo build --release --locked`。

RX 7900 XTX では、Qwen4-35B-A3B UD-IQ4_XS と 5 層の Q4_K_M 版 DFlash 2 を標準モードで使うと、Block-32 検証に Track E7 が自動適用されます。検証時に複数トークンで重みを共有し、採択状況に応じて候補数を調整します。通常生成と長文入力の処理経路は従来どおりです。起動前に `QWEN4_E7=0` を指定すると Block-32 を保って E6 に戻せます。個別に無効化する場合は `QWEN4_E7_` に `HC`・`H8`・`UP`・`Q8`・`Q8_WIDE`・`PROPOSE` のいずれかを付けた変数を `0` にします。再ビルドは上記 SDK パスを指定して `tools/build_hip_targets.py --only qwen4-mtp` を実行し、`--only qwen4-mtp` を `--verify` に替えて検査後、`cargo build --release --locked` を実行します。

Windows WDDM 低遅延待機（`OMEGA_HIP_WAIT_MODE=driver|spin|adaptive`、既定 `driver`、オプトイン推奨 `adaptive`）は、Compute キュー上で小容量 u32 結果を Mapped Pinned ホストメモリへ直接書込＋完了通知する `omega_copy_u32_and_signal`（`decode-gpu-sample` 内、追加 VRAM `0 B`、非対応環境・2 秒超過時は `hipStreamSynchronize` へ自動復帰）により、Qwen4 DFlash 2 全 5 課題の正逆両順で改善（`+0.11%〜+0.51%`, `-19〜-59 µs/rd`, 全 40/40 走 M1 トークン ID 完全一致）を確認済みです。再ビルドは `--only decode-gpu-sample` → `--verify` → `cargo build --release --locked`。

**開発者向け回帰試験**（PowerShell 7、MSVC、ROCm、Python 3.10 以上と NumPy）。SDK ルート、ggml ヘッダーのディレクトリ、HIP の bin、各量子化の第 1 シャード、Q8_0 ドラフトを指定し、出力先には未使用のファイル名を使います。独立した gfx1100 検査版で確定位置の全語彙 FP32 を greedy M1 と比較し、通常版では既定と切り戻しの生成 ID・終了理由を照合します。

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
cargo build --release --locked
python -B -X utf8 tools/build_qwen4_logits_test.py --rocm $rocm --ggml $ggml --out target/p20-logits
./tools/test_qwen4_logits.ps1 -RuntimeBin $hipBin -IQ4Shard1 $iq4 -IQ3Shard1 $iq3 -Draft $draft -Release target/release/omega-hip.exe -Out target/q4-check.json
```


配布物の権利表示は NOTICE.ja.txt と licenses/ にあります。本体は MIT OR Apache-2.0（[LICENSE-MIT](LICENSE-MIT) または [LICENSE-APACHE](LICENSE-APACHE)）です。モデルと外部 DLL には各提供元の条件が適用されます。

</details>

<!-- github-banner -->
<details>
<summary>以前の公開版の更新内容</summary>

![OmegaHIP v0.1.2 の7つの更新内容。自動セットアップからモデル切り替えの高速化まで](docs/images/OmegaHIP-v0.1.2-seven-social.png)

[**7つの更新内容を詳しく見る** · PNG 1800 × 3160](docs/images/OmegaHIP-v0.1.2-seven-ja.png)

Qwen4 のデコード速度は、8 課題で各応答の先頭トークンを除いた計 444 トークンと合計デコード時間から算出しました。

</details>
<!-- /github-banner -->

<!-- source-only -->
## 開発

[ビルド・テスト・性能計測](CONTRIBUTING.md) · [権利表示](release/v1/NOTICE.ja.txt)
