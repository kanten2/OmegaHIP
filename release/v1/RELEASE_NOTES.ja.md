# OmegaHIP v0.1.1 Windows x64 版

## 今回の変更

入力欄の停止ボタンで回答だけを中断できます。**生成設定** の「モデル解放」はルーターを維持して GPU メモリを解放し、「OmegaHIP 終了」はサーバーも停止します。どちらも確認画面が表示され、外部クライアントにも影響します。タブを閉じても Open WebUI から利用できます。単体 `serve` のモデルは終了時に解放されます。

ロード途中のキャンセルと別モデルの選択に対応しました。親が異常終了しても Windows Job Object が子を回収します。二重起動時は使用中の URL を表示します。Ctrl+C または `omega-hip.exe stop --port 19488` でも終了できます。CLI ルーターの既定は 19486 です。

旧子の終了、新しい子の起動からヘルスチェックまで、切替全体の所要時間をミリ秒で記録します。Rust パニック時は書き込み可能なら `logs/` にバックトレースを保存します。下記の性能図は従来版の測定結果で、今回の推論カーネルに変更はありません。

### RX 7900 XTX での確認結果

回答の生成を中断しても同じ Inkling プロセスが残り、解放操作で OmegaHIP の専用 VRAM 使用量が 21.67 GiB から 0 バイトに戻りました。Web UI、Ctrl+C、CLI の各終了方法で終了コード 0 とポートの再利用を確認しました。

| 直接切替 | 旧子の終了 | 起動からヘルスチェック成功 | 合計 |
|---|---:|---:|---:|
| Qwen3.8 → Inkling 2 Mini | 277 ms | 5,775 ms | 6,053 ms |
| Inkling 2 Mini → Qwen3.8 | 282 ms | 10,275 ms | 10,558 ms |

各方向 1 回の実測です。合計はモデル ID の照合を含み、キュー待ちを除きます。今回の差は主に新しい子の起動からヘルスチェック成功までに生じました。HIP 初期化・重み転送・ドラフト準備の個別時間は未計測です。

GGUF モデルをローカルで実行できます。内蔵チャット、自動ルーター、OpenAI 互換チャット API を利用できます。配布 ZIP には実行ファイルと起動スクリプトが含まれ、Rust や Python の導入は不要です。

![OmegaHIP 内蔵 Web UI の初期画面。左上にモデル選択欄、右上に言語切り替えボタンがあります。](../../docs/images/chat-ja.png)

**表示言語**　初回はブラウザーの優先言語が日本語なら日本語、それ以外は英語で表示します。右上の **English** または **日本語** を押すと、会話、入力中の文章、選択モデル、生成設定を保ったまま切り替わります。回答言語は必要に応じて質問で指定してください。

手動で選んだ表示言語だけをブラウザーの `localStorage` に保存します。同じブラウザープロファイルと接続先（ホスト・ポート）で次回も適用されます。保存がブロックされている場合は現在のページでのみ有効です。

<details open>
<summary>図で見る OmegaHIP v0.1.0｜導入手順・応答性能・モデル切り替え</summary>

![図で見る OmegaHIP v0.1.0｜導入手順・応答性能・モデル切り替え](../../docs/images/overview-ja.png)

</details>

## RX 7900 XTX での応答時間とモデル切り替え時間

内蔵チャットでは、会話を保ったままモデルを切り替えられます。Windows x64・VRAM 24 GiB で、**生成速度**、質問送信から**最初の本文が届くまで（TTFT）**、送信から**回答完了まで（E2E）**を測定しました。

|ロード済み・各128トークン生成|生成速度|TTFT|E2E|
|---|---:|---:|---:|
|Qwen4-35B-A3B・通常の生成（投機的デコードなし）、コンテキスト2,048、入力40位置中39位置を再利用|**110.46 tok/s**|**38.5 ms**|**1.188 秒**|
|Qwen3.8-27B＋DFlash 2・数列、再利用なし|**72.72 tok/s**|192.4 ms|1.970 秒|

### 内蔵 Web UI でのモデル切り替え時間

**モデルを選択してから「GPU へのロード完了」が表示されるまで**を測定しました。旧モデルの解放と新モデルのロードを含みます。質問は送信せず、回答も生成していません。

**各方向5回の中央値（秒）**。行が切り替え元、列が切り替え先です。

|切り替え元 ↓ ／ 切り替え先 →|Qwen4|Qwen3.8|Qwen3.6|Inkling|
|---|---:|---:|---:|---:|
|Qwen4|—|6.188|6.778|9.694|
|Qwen3.8|10.615|—|6.682|13.110|
|Qwen3.6|10.717|6.132|—|8.567|
|Inkling|11.485|11.118|6.983|—|

Qwen4 と Qwen3.6 は 35B-A3B、Qwen3.8 は 27B、Inkling は 2 Mini です。Qwen3.8 と Inkling にはそれぞれ DFlash 2 ドラフトを組み合わせました。

ヘッドレス Chrome と同一ルーターを使い、OS キャッシュを維持しました。初回ロードとウォームアップを除き、全12方向を順序を変えて5周し、計60回を集計しました。GPU 監視で使用者を特定できなかった1回は除外して再測定しました。各回の時間には幅があり、Qwen4 から Qwen3.8 への切り替えは 5.767～10.871 秒でした。

<details>
<summary>切り替え時間の分布｜全12方向の中央値・範囲・実測60回</summary>

![切り替え時間の分布｜全12方向の中央値・範囲・実測60回](../../docs/images/switch-ja.png)

</details>

### 質問送信で切り替わる場合の E2E（各方向1回の参考値）

別の試験で、自動ルーターに富士山の高さを日本語の一文で答えるよう求めました。**質問送信から回答完了まで**の E2E には、モデルの切り替えと回答生成の両方が含まれます。上の UI 計測とは試行が異なるため、両者の差から生成時間は求められません。

|質問送信で切り替えた方向|生成数|TTFT|切り替え込みの E2E|
|---|---:|---:|---:|
|Qwen4 → Qwen3.8-27B＋DFlash 2|12|5.645 秒|**5.915 秒**|
|Qwen3.8-27B＋DFlash 2 → Qwen4|13|9.878 秒|**9.987 秒**|

## 動作環境

|Radeon GPU・ターゲット|Windows x64 での検証状況|
|---|---|
|AMD Radeon RX 7900 XTX（`gfx1100`、24 GiB）|実機検証・ベンチマークを実施した唯一の GPU（Windows 11）|
|`gfx1101`・`gfx1102`|実験的。プリビルド済みカーネルの静的検査のみ合格。実機未検証。|
|RDNA4（`gfx1200`・`gfx1201`）|実験的。プリビルド済みカーネルの静的検査のみ合格。実機未検証。安全のため WMMA は無効です。数値の挙動と速度は実機での確認が必要です。|

掲載モデルとベンチマークは **VRAM 24 GiB** が基準です。**16 GiB 以下**では、本体・任意のドラフト・作業領域が VRAM に収まらない場合があります。Qwen4 のシステム RAM は **64 GiB 推奨**、実測は 128 GiB 環境です。32 GiB は最低候補で、32 GiB・64 GiB でのメモリ圧迫時の動作は未検証です。

別の GPU または VRAM 24 GiB 未満の環境では、空きメモリと DLL の適合を先に確認してください。まず本体だけで短い質問を送り、生成上限を小さく設定します（例として 32 トークン）。回答とメモリ使用量を確かめてから、上限を増やすかドラフトを追加してください。

## Inkling 2 Mini の開発履歴

RX 7900 XTX で開発段階の実装を比較した記録です。図ごとに段階番号と課題が異なります。デコードの 99.68 tok/s は短文で49トークンを生成したときの値です。v0.1.0 の配布版で256トークンを生成したときは 72.12 tok/s でした。

<details>
<summary>プリフィルの推移｜1,298トークンの会話履歴、全11段階</summary>

![プリフィルの推移｜1,298トークンの会話履歴、全11段階](../../docs/images/prefill-ja.png)

</details>

<details>
<summary>デコードの推移｜短文・長文の生成速度、全21段階</summary>

![デコードの推移｜短文・長文の生成速度、全21段階](../../docs/images/decode-ja.png)

</details>

## 既知の制限と必要なファイル

- 掲載速度は RX 7900 XTX で README 記載の課題を実測した値です。別の GPU ではロードに失敗したり、結果が異なったりする可能性があります。
- GGUF モデルと外部 DLL は同梱していません。`README.ja.md` の対応表で量子化形式と必要な DLL を確認してください。Qwen4 は分割ファイル2個を同じ場所に置きます。ドラフトは任意です。
- ここで紹介する `llama.dll`、`nvfp4_hip.dll` などの外部 DLL は `gfx1100` でのみ実機確認しています。別の GPU では、必要な DLL と依存ファイルが使用する GPU・ドライバー・HIP ランタイムに適合するか、導入前に確認してください。全モデルに適合する HIP ランタイムが必要です。掲載の Qwen3.6・Qwen3.8・Inkling には `llama.dll` と依存 DLL、Inkling にはさらに `nvfp4_hip.dll`（ABI 1）が必要です。
- API キーは検証されません。ループバック接続のまま使用してください。

**本体 GGUF** · [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) · [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) · [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) · [Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main)

**任意のドラフト** · [Qwen3.8-27B DFlash 2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF/tree/main) · [Inkling-2-Mini DFlash 2](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/tree/main)

README のファイル名と量子化形式を確認し、各配布元の利用条件に従ってください。Qwen4 は分割ファイルが2つとも必要です。

## ZIP の検証と起動

**署名と検証**　この版の `omega-hip.exe` は未署名です。Windows が警告を表示する場合があります。[公式リリース](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1) から ZIP と同名の `.sha256` を入手し、展開前に下記の手順で照合してください。入手元を確認できない場合やハッシュが一致しない場合は実行しないでください。

このリリースから `omega-hip-v0.1.1-windows-x64.zip` と `omega-hip-v0.1.1-windows-x64.zip.sha256` をダウンロードします。展開前に保存先で PowerShell を開き、次を実行します。

```powershell
$zip = '.\omega-hip-v0.1.1-windows-x64.zip'
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
if ($expected -notmatch '^[0-9a-f]{64}$' -or $actual -ne $expected) {
    throw 'SHA-256 mismatch. Stop and download both files again.'
}
"SHA-256 OK  $actual"
```

**SHA-256 OK** と表示された場合だけ先に進みます。照合に失敗した場合は両方を再取得してください。新しいフォルダーに展開し、必要な DLL を `runtime/bin/`、本体 GGUF を `models/` に置いて `start-webui.bat` を実行します。http://127.0.0.1:19488/ でモデルを選択し、終了時はコンソールで Ctrl+C を押します。
