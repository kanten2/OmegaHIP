# OmegaHIP v0.1.3 for Windows x64

Qwen4-35B-A3B の `UD-IQ4_XS` と `UD-IQ3_XXS` を分割 GGUF のまま使えます。同じ量子化の 2 ファイルを揃えてください。推論は外部 BLAS ライブラリを使わず、HIP で実行します。

## 主な変更

- RX 7900 XTX の Qwen4 では、温度 0 のとき Adaptive MTP が検証幅を 2・3・4 から選び、採算が合わない場合は通常生成に戻ります。MTP を止めるには起動前に `QWEN4_MTP=0` を設定します。
- Prefill は標準精度が既定です。長文を速く処理したい場合は PowerShell で `$env:QWEN4_PREFILL_FAST_WMMA="1"` を設定し、再起動してください。丸めの違いで回答が変わる場合があります。`"0"` で標準に戻ります。
- 温度が正で `0 < top_p < 1` のときは幅 2 の投機生成が可能です。全語彙の確率を集計し、候補を確定できない場合は全 logits を読み戻します。`top_p=1` は通常生成です。`QWEN4_MTP_SAMPLE=0` でサンプリング時の投機を停止できます。方式が異なると同一シードでも回答が変わります。
- Qwen3.8-27B と Qwen3.5-27B Q3_K_M の長文入力を高速化しました。後者は 16 GiB 制限シミュレーションで確認した追加候補です。軽量モデルから始める場合は Qwen3.5-9B Q4_K_M を推奨します。
- 非対応 GPU を自動でスキップします。選択した GPU とドライバは `omega-hip.exe doctor --report` で確認できます。実機での総合検証は RX 7900 XTX（24 GiB）のみです。RDNA4 を含む他機種は実験的対応です。

## RX 7900 XTX での Qwen4-35B-A3B UD-IQ4_XS

|入力 → 生成|指標（token/s）|OmegaHIP 標準|高速設定|Strata 0.1.76¹|llama.cpp b13435¹|
|---|---|---:|---:|---:|---:|
|36 → 64|Decode (MTP off)|102.9|—|93.1|104.9|
|36 → 64|Decode|233.0|—|151.7|105.1|
|53 → 512|Decode|154.1|—|155.9|106.6|
|3,612 → 64|Prefill / Decode|1,167.2 / 146.1|2,240.6 / 127.1|2,036.2 / 160.5|1,659.5 / 102.9|
|14,784 → 64|Prefill / Decode|1,116.6 / 108.3|2,243.1 / 118.7|2,434.7 / 154.2|2,674.5 / 97.5|
|29,974 → 64|Prefill / Decode|—|2,203.6 / 127.6|2,507.2 / 149.4|2,681.3 / 92.1|

Windows x64、FP16 KV、空キャッシュ、温度 0、思考オフ。コンテキストは 4K・16K・32K。OmegaHIP は MTP オフの行を除き Adaptive MTP を使用しました。4K は各設定 2 走平均、MTP オフと 16K・32K は単発です。掲載した長文の埋め込み番号はすべて正答しました。32K の標準設定は GPU 競合で全 6 走を除外しました。高速設定は回答が変わり得るため別列にしています。

¹ 同じ量子化・入力長の過去記録です。オフの行を除き Strata は MTP 幅 4、llama.cpp は MTP オンです。今回の配布版との交互計測は行っていません。両参照の Decode は先頭トークンを含み、OmegaHIP は除きます。順位付けには使えません。

ツールを使う場合は必要な呼び出しが揃っているか確認してください。IQ4_XS の試験では 2 都市の天気を尋ねるだけだと東京のみ、2 件の並列呼び出しを明示すると JSON・SSE ともに東京とパリの 2 件が返りました。

## 導入と更新

[配布ページ](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3) から `omega-hip-v0.1.3-windows-x64.zip` と `.sha256` を取得し、同じフォルダーで次の PowerShell コマンドを実行します。`True` 以外の場合は中止してください。

~~~powershell
$z='omega-hip-v0.1.3-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

新しいフォルダーへ展開します。実行ファイルは未署名です。SmartScreen が表示された場合は、配布元とハッシュを確認したうえで「詳細情報」→「実行」を選びます。`.\omega-hip.exe setup --dry-run` で内容を確認し、`.\omega-hip.exe setup --apply` で導入、`.\omega-hip.exe doctor` で診断します。GGUF を `models/` に置き、`start-webui.bat` を起動します。動作確認までは旧環境を残してください。ZIP にモデルとランタイム DLL は含まれません。
