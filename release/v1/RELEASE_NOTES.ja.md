# OmegaHIP v0.1.9 for Windows x64

**16 アーキテクチャ · 20 種類の GGML 形式、汎用 StdTransformer 高速エンジン、3 階層 KV Prefix キャッシュと 4K〜16K 高速 Prefill**

既存 5 系統の専用 HIP カーネルは変更していません。 対応可否はテンソルの型と形状によって変わります。読み込み前に各 GGUF を確認してください。高速な入力処理で生成文が変わる場合があります。 `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-ja.png)

## RX 7900 XTX 実測ハイライト（StdTransformer 高速＋Graph）

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| モデル（アーキテクチャ） | 生成速度（高速＋Graph） | 互換経路比 | 入力速度（4K / 16K） | 2ターン目の再利用 |
|---|---:|---:|---:|---:|
| `Gemma-2-2B-it` (`gemma2`) | **215.0 tok/s** | 5.90× | — | — |
| `Ministral-3-3B` (`mistral3`) | **200.7 tok/s** | 7.12× | — | — |
| `Llama-3.2-3B` (`llama`) | **192.8 tok/s** | 6.57× | **2,474** (4K, 7.18×) / **845 tok/s** (16K, 9.59×, `-150.3 s`) | **7.72×** (`705 → 91 ms`) |
| `gpt-oss-20b-MXFP4` (`gpt-oss`) | **191.7 tok/s** | 5.52× | **918 tok/s** (4K, 4.53×, `-13.2 s`) | **24.14×** (`2,240 → 93 ms`) |
| `Qwen3-4B` (`qwen3`) | **180.0 tok/s** | 7.74× | **1,614 tok/s** (4K, 8.06×, `-14.9 s`) | — |
| `Phi-4-mini` (`phi3`) | **170.3 tok/s** | 6.93× | — | — |
| `DeepSeek-Coder-V2-Lite` (`deepseek2` Legacy MLA) | **147.0 tok/s** | 3.79× | — | — |
| `Qwen3-30B-A3B` (`qwen3moe` `IQ4_XS`) | **130.2 tok/s** | 4.25× | — | — |
| `GLM-4.7-Flash` 30B-A3B (`deepseek2` Absorbed MLA) | **92.7 tok/s** | 4.80× | **743** (4K, 9.94×) / **319 tok/s** (16K, 11.05×, `-467.4 s`) | **20.33×** (`2,790 → 137 ms`) |

![OmegaHIP v0.1.9 RX 7900 XTX 実機ベンチマーク（汎用 12 モデル Decode・4K〜16K Prefill・マルチターン再利用）](../../docs/images/v019-compat-ja.png)

## 主な変更点

- **16 アーキテクチャ · 20 GGML 量子化（`F32`〜`MXFP4`）対応**：`llama` / `qwen2` / `qwen3` / `qwen3moe` / `gemma2` / `gemma3` / `mistral3` / `qwen2moe` / `phi3` / `gpt-oss`（`MXFP4`・Harmony）/ `deepseek2`（Absorbed & Legacy MLA）を汎用 `StdTransformer` で統合し、既存 5 系統にも 20 量子化 `compat-quant` フォールバックと事前診断 CLI `inspect-compat` を追加しました。
- **8 形式 `sudot4` 高速カーネル＋Dense/MoE/MLA HIP Graph**：実 GGUF 12 モデルの Decode で **`92.7〜215.0 tok/s`**（Compat 比 **`3.79×〜7.74×`**）、Graph ON/OFF 差分 `0.0` を実証しました。
- **3 階層マルチスロット KV Prefix キャッシュ ＆ 4K〜16K 高速バッチ Prefill**：GPU 常駐＋優先退避 Host RAM＋NVMe `.okv`（`/api/status` 統計対応）により Open WebUI 補助リクエスト割り込み後の Turn 2 Prefill が **`7.72×〜24.14×`** 高速化。0 バリア Wave32 タイル Attention＋Marlin/FP16 WMMA＋0 同期 Expert-Grouped MoE により 4K〜16K 未キャッシュ Prefill が **`4.53×〜11.05×`** 高速化（`Llama-3.2-3B` 16K `-150.3 秒`、`GLM-4.7-Flash` 30B-A3B 16K `-467.4 秒`・専用 VRAM `18.25 GiB`）。

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-ja.png)

## 導入・更新手順

1. 同じリリースから `omega-hip-v0.1.9-windows-x64.zip` と `.sha256` を入手し、PowerShell で次を実行して `True` の場合だけ先へ進みます。

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 新しいフォルダーへ展開し、動作確認まで旧版を残してください。SmartScreen 表示時は入手元とファイル名を確認してから **詳細情報 → 実行** を選びます。
3. 既存の GGUF と対応 DLL を引き継げます。不足時は `.\omega-hip.exe setup --dry-run` 確認後に `.\omega-hip.exe setup --apply` を実行します。
4. `models/` に GGUF を配置し、`.\omega-hip.exe doctor --report`（または `inspect-compat <model.gguf>`）で確認後、`start-webui.bat`（ポート `19488`）を起動します。

実機検証は RX 7900 XTX（24 GiB）に限ります。他 RDNA3/RDNA4 は実験対応（RDNA4 は WMMA 無効）です。

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-ja.png)
