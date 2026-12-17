## 主な変更

- VRAM 自動判定、モデル未登録時の導入ガイド、再スキャン、英日 UI のタブ間同期を追加しました。
- Qwen 4 機種で OpenAI 互換の関数呼び出しに対応しました。JSON と SSE で思考とツール履歴を扱えます。関数の検証と実行はクライアント側で行います。必須指定・関数名指定・Inkling のツール利用は HTTP 400 です。
- 起動区間ログに加え、doctor と bench または内蔵 UI から診断と簡易ベンチマークを利用できます。

## RX 7900 XTX の測定結果

OS キャッシュ維持時の全 12 方向の切替中央値は 3.689〜4.556 秒でした。Qwen4 の greedy 生成では内蔵 MTP により 452 トークンの Decode 合計が 4.185 秒から 3.401 秒に短縮しました。Qwen4 と Qwen3.8 の長文処理も改善しました。

## 初回起動

[公式リリース](https://github.com/kanten2/OmegaHIP/releases/tag/v0.2.0) から Windows ZIP と同名の .zip.sha256 を保存します。展開前に両方を置いたフォルダーで PowerShell を開き、次の 1 行を実行してください。ハッシュだけでは発行元を証明できません。入手元を信頼でき、**True** と表示された場合だけ進みます。

~~~powershell
$z='omega-hip-v0.2.0-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

実行ファイルは未署名です。SmartScreen が未認識のアプリと表示した場合はファイル名と入手元を再確認してから **詳細情報 → 実行** を選びます。エラー、管理ポリシーによる禁止、脅威の検出時は中止してください。保護機能は無効にしません。

新しいフォルダーへ展開します。Radeon ドライバーと Visual C++ x64 ランタイムを用意し、`.\omega-hip.exe setup --dry-run` で確認後、`.\omega-hip.exe setup --apply` で導入します。ローカル HIP を優先し、不足時は AMD 公式 wheel から検証済み 3 DLL を抽出し、管理下の 6 DLL も取得できます。`models/` に GGUF を置き、`.\omega-hip.exe doctor` で確認後、`start-webui.bat` を開きます。

実機確認は RX 7900 XTX 24 GiB のみです。Qwen3.5-9B Q4_K_M の 8／12／16 GiB は容量制限による試験で、各容量の物理 GPU と RDNA4 は未検証です。モデルとランタイム DLL は別途必要です。

## 過去の開発資料

<details>
<summary>旧版の参考画像</summary>

![chat](../../docs/images/chat-ja.png)

![overview](../../docs/images/overview-ja.png)

![switch](../../docs/images/switch-ja.png)

![prefill](../../docs/images/prefill-ja.png)

![decode](../../docs/images/decode-ja.png)

</details>
