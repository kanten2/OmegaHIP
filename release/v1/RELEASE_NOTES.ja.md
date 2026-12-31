# OmegaHIP v0.1.8 for Windows x64

**Qwen4 と Muse の長文入力を高速化。共通部分のキャッシュ再利用と Anthropic Messages API に対応**

普段は標準で使い、長い書類を読むときはチャット入力欄の「高速」を試せます。高速では計算の丸め方が変わり、回答が変わることがあります。

![Windows の AMD Radeon 向けローカル推論エンジン OmegaHIP v0.1.8](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-ja.png)

## 32K の入力処理

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| モデル | 標準 | 高速 |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

E7 計測版で 32,768 トークンを入力した 2 走の平均速度です。投機生成・KV 再利用はオフ。単位は入力 token/s です。

[32K の入力処理 · RX 7900 XTX](../../docs/images/v018-prefill-ja.png)

## 主な変更点

- RX 7900 XTX では Qwen4 の標準モードに Block-32 を採用しました。5 層の Q4_K_M ドラフトを使う DFlash 2 では、複数の候補を検証するときに重みを共有します。Muse Glimmer は高速モードの長文入力を改善し、標準＋DFlash 2 で 32K 入力時に動作が不安定になる問題を修正しました。
- Qwen4 と Muse は、RAM の予算内で複数の質問に共通する先頭部分の計算結果を再利用できます。対応クライアントから `POST /v1/messages` で JSON 応答とストリーミングを利用できます。

![Qwen4 の Python 生成は 334.2 tok/s。32K 入力の標準・高速は Qwen4 で 3,334・5,008 tok/s、Muse で 790・1,397 tok/s。](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-ja.png)

## 回答品質の確認

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| 正解数 | 従来方式 | 標準 | 高速 |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

別の Qwen4 試験で従来の丸め順・標準・高速を比較しました。長文中の番号 3 個を指定順で答える独自課題は全方式で 50/50 問正解。コードはチャット形式で生成し、HumanEval の公式テストで採点しました。方式間で個別の回答は変わります。従来の丸め順を使うには、起動前に `QWEN4_B32_EXACT=0` を設定し、標準を選択してください。

![独自 HIP カーネルと Qwen4 の全語彙 FP32 検証。120,931,840 個の値がビット単位で一致。](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-ja.png)

## 導入・更新手順

1. 同じリリースから `omega-hip-v0.1.8-windows-x64.zip` とその `.sha256` を入手します。保存先で次の PowerShell コマンドを実行し、`True` の場合だけ先へ進みます。

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 新しいフォルダーへ展開し、動作確認まで旧版を残してください。実行ファイルは未署名です。SmartScreen が表示されたら入手元とファイル名を確認してから **詳細情報 → 実行** を選びます。脅威の検出時は中止してください。
3. GGUF とランタイム DLL は別途必要です。既存の対応ファイルを引き継げます。DLL が足りない場合は `.\omega-hip.exe setup --dry-run` で予定を確認後、`.\omega-hip.exe setup --apply` を実行します。
4. `models/` にモデルを置き、`.\omega-hip.exe doctor --report` で確認します。`start-webui.bat` を起動するとポート `19488` でチャットを開けます。

実機検証は RX 7900 XTX（24 GiB）に限ります。低容量 GPU の検証は容量制限によるシミュレーションです。他の GPU は実験対応で、RDNA4 では WMMA を使用しません。

![主な機能と 4 ステップの導入手順](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-ja.png)
