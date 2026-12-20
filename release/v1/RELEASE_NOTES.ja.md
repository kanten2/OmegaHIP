# OmegaHIP v0.1.3 for Windows x64

Qwen4-35B-A3B で長い文書を読み込み、回答を生成する速度を改善しました。RX 7900 XTX では、標準精度のまま Adaptive MTP が自動で働きます。

## v0.1.2 からの主な変更点

1. **Qwen4 の生成を自動で高速化。** RX 7900 XTX では、温度 0 のとき Adaptive MTP が一度に検証する幅を 2〜4 の間で調整します。速度が伸びないときは通常生成に戻ります。
2. **Qwen4 に `UD-IQ4_XS` を追加。** 従来の `UD-IQ3_XXS` も引き続き使えます。同じ量子化の GGUF を 2 ファイル揃えるだけで、変換は不要です。
3. **Qwen4 のコンテキスト上限を 4K から 128K へ。** 長い資料や会話履歴を扱う場合は `serve --ctx` で最大 131,072 を指定できます。実際に使える長さは量子化と空き VRAM によって変わります。
4. **長文の読み込みを高速化。** Qwen4 の標準設定で、複数の入力に対する重みの読み出しと Attention を効率化しました。さらに高速な `FAST_WMMA` は任意設定です。
5. **16 GiB 向けに 27B の選択肢を追加。** Qwen3.5-27B Q3_K_M は、RX 7900 XTX に 16 GiB の制限を設定した試験で、コンテキスト 2,048 時に専用 VRAM 約 13.67 GiB を使用しました。物理 16 GiB カードでは未検証です。
6. **27B モデルの入力処理と生成を高速化。** Qwen3.8-27B と Qwen3.5-27B Q3_K_M の行列演算を最適化しました。外部 BLAS ライブラリは不要です。
7. **起動時の GPU 選択を改善。** 非対応の内蔵 GPU をスキップし、対応する単体 GPU のうち VRAM が最大のものを優先します。`omega-hip.exe doctor --report` で選択結果とドライバーの版を確認できます。
8. **Qwen4 のサンプリング処理を改善。** 温度が正で `0 < top_p < 1` のときも投機生成に対応します。全語彙の確率を集計し、候補を絞り切れない場合は全件を確認します。

**初めての方は標準設定で始めてください。** 長文の処理を速くしたい場合は、起動前に PowerShell で `$env:QWEN4_PREFILL_FAST_WMMA="1"` を設定します。丸めの違いで回答が変わることがあります。`"0"` にして再起動すると標準設定に戻ります。

## Qwen4 の実測値

RX 7900 XTX（24 GiB）で `UD-IQ4_XS` を使用しました。Prefill は入力を読み込む速度、Decode は先頭トークンを除く生成速度です。

|入力 → 生成|指標（token/s）|OmegaHIP 標準|高速設定|
|---|---|---:|---:|
|36 → 64|Decode (MTP off)|102.9|—|
|36 → 64|Decode|233.0|—|
|53 → 512|Decode|154.1|—|
|3,612 → 64|Prefill / Decode|1,167.2 / 146.1|2,240.6 / 127.1|
|14,784 → 64|Prefill / Decode|1,116.6 / 108.3|2,243.1 / 118.7|
|29,974 → 64|Prefill / Decode|—|2,203.6 / 127.6|

Windows x64、FP16 KV、空のキャッシュ、温度 0、思考オフ。MTP オフの行を除き Adaptive MTP を使用しました。3,612 入力までは 4K で各設定 2 走平均、MTP オフと 16K・32K は単発です。32K 標準は GPU 競合で 6 走すべてを除外しました。32K 高速設定の専用 VRAM ピークは 21.42 GiB です。

## 設定と検証範囲

- `QWEN4_MTP=0` で MTP 全体を、`QWEN4_MTP_SAMPLE=0` で正温度の投機だけを停止できます。正温度で `top_p=1` の場合は通常生成です。同じシードでも方式によって本文は変わる場合があります。
- RX 7900 XTX で 6 モデル・7 構成の初回応答と終了理由を確認しました。全構成で明示解放後の専用 VRAM は 0 B となり、終了後に同じポートを再利用できました。RDNA4 を含む他の GPU は実験的対応です。

ツールを使う場合は必要な呼び出しが揃っているか確認してください。IQ4_XS の試験では 2 都市の天気を尋ねるだけだと東京のみ、2 件の並列呼び出しを明示すると JSON・SSE ともに東京とパリの 2 件が返りました。

## 導入と更新

[配布ページ](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3) から `omega-hip-v0.1.3-windows-x64.zip` と `.sha256` を取得し、同じフォルダーで次の PowerShell コマンドを実行します。`True` 以外の場合は中止してください。

~~~powershell
$z='omega-hip-v0.1.3-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

新しいフォルダーへ展開します。実行ファイルは未署名です。SmartScreen が表示された場合は、配布元とハッシュを確認したうえで「詳細情報」→「実行」を選びます。`.\omega-hip.exe setup --dry-run` で内容を確認し、`.\omega-hip.exe setup --apply` で導入、`.\omega-hip.exe doctor` で診断します。GGUF を `models/` に置き、`start-webui.bat` を起動します。動作確認までは旧環境を残してください。ZIP にモデルとランタイム DLL は含まれません。
