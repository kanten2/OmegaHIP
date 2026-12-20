# OmegaHIP v0.1.3 for Windows x64

Qwen4-35B-A3B processes long documents and generates answers faster. On the RX 7900 XTX, Adaptive MTP runs automatically with standard prefill precision.

**Switch between 35B-class models in around 4 seconds.**<br>
All 210 switches passed across 7 configurations and 42 directions.

Tested on Windows x64 with an RX 7900 XTX (24 GiB). We retained OS caches and excluded initial loads and warm-up. For switches between 35B-class models, median times from model selection to the ready indicator ranged from 4.106 to 4.791 seconds across directions (5 runs each).

![Eight updates covering Qwen4 generation, long prompts, 27B models and GPU selection](../../docs/images/v013-updates-en.png)

## What’s new since v0.1.2

1. **Faster Qwen4 generation with Adaptive MTP.** On the RX 7900 XTX at temperature 0, OmegaHIP adjusts the verification width from 2 to 4 and returns to ordinary decoding when speculation stops helping.
2. **A second Qwen4 quantization.** Choose `UD-IQ4_XS` or the existing `UD-IQ3_XXS`. Keep both GGUF shards of the same quantization together. No conversion is needed.
3. **Qwen4 context expands from 4K to 128K.** For long documents and conversations, direct `serve` accepts `--ctx` up to 131,072. The usable length depends on quantization and available VRAM.
4. **Faster long prompts.** Standard Qwen4 prefill reuses weights across input tokens and speeds up attention. An optional `FAST_WMMA` mode offers higher throughput.
5. **A 27B option for 16 GiB cards.** Qwen3.5-27B Q3_K_M used about 13.67 GiB of dedicated VRAM at a context of 2,048 on an RX 7900 XTX with a simulated 16 GiB limit. Physical 16 GiB cards remain untested.
6. **Faster prefill and decoding for 27B models.** Optimized matrix operations accelerate Qwen3.8-27B and Qwen3.5-27B Q3_K_M without external BLAS libraries.
7. **Better GPU selection at startup.** OmegaHIP skips unsupported integrated GPUs and prefers the supported discrete card with the most VRAM. Check the selected GPU and driver version with `omega-hip.exe doctor --report`.
8. **Improved Qwen4 sampling.** Speculative decoding now supports positive temperatures with `0 < top_p < 1`. It accounts for the entire vocabulary and checks all scores when the candidate list is insufficient.

**Start with standard prefill.** To try faster long prompts, set `$env:QWEN4_PREFILL_FAST_WMMA="1"` in PowerShell before launch. Rounding can change the answer. Set it to `"0"` and restart to restore standard prefill.

## Qwen4 speed comparison (UD-IQ3_XXS)

We tested the published v0.1.2 build and the v0.1.3 release candidate with the same model and prompts. Prefill for a 3,612-token prompt rose from **681.5 to 1,569.5 token/s (2.30×)**. Decode for a counting task with a 36-token prompt rose from **142.0 to 246.3 token/s (1.73×)**.

![Qwen4 UD-IQ3_XXS prefill and decode rates, median of four runs per build](../../docs/images/v013-speed-en.png)

RX 7900 XTX, 4,096-token context, temperature 0, thinking off, empty KV cache and 64 output tokens. Both builds used default MTP settings. Decode excludes the first token. Figures are medians of four runs per build in ABBA and BAAB order (A = v0.1.2, B = v0.1.3).

## Qwen4 performance (UD-IQ4_XS)

We tested `UD-IQ4_XS` on an RX 7900 XTX (24 GiB). Prefill measures prompt processing. Decode measures generation after the first token.

|Input → output|Metric (token/s)|OmegaHIP standard|Fast option|
|---|---|---:|---:|
|36 → 64|Decode (MTP off)|102.9|—|
|36 → 64|Decode|233.0|—|
|53 → 512|Decode|154.1|—|
|3,612 → 64|Prefill / Decode|1,167.2 / 146.1|2,240.6 / 127.1|
|14,784 → 64|Prefill / Decode|1,116.6 / 108.3|2,243.1 / 118.7|
|29,974 → 64|Prefill / Decode|—|2,203.6 / 127.6|

Windows x64, FP16 KV, empty cache, temperature 0, thinking off. Adaptive MTP was active unless marked off. Prompts through 3,612 tokens used a 4K context and two runs per setting, averaged. The MTP-off, 16K and 32K results are single runs. GPU contention excluded all six standard 32K runs. Fast mode peaked at 21.42 GiB of dedicated VRAM at 32K.

## Model switching time

![Median times for 42 directions, from 1.474 to 4.791 seconds. Rows are sources and columns are destinations.](../../docs/images/v013-switch-en.png)

## Settings and validation

- Set `QWEN4_MTP=0` to turn off MTP entirely or `QWEN4_MTP_SAMPLE=0` to turn it off only for positive temperatures. At positive temperatures, `top_p=1` uses ordinary sampling. A shared seed does not guarantee identical text across methods.
- We verified first responses and finish reasons across six models in seven configurations on the RX 7900 XTX. All seven released dedicated VRAM to 0 B on unload and allowed port reuse after shutdown. Other GPUs, including RDNA4, remain experimental.

When using function tools, check whether the model requested every call. In the IQ4_XS test, a question about two cities returned only Tokyo. Explicitly requesting two parallel calls produced both results in JSON and SSE.

## Install or update

Download `omega-hip-v0.1.3-windows-x64.zip` and its `.sha256` from the [release page](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3). Run this in the download folder and stop if the result is not `True`.

~~~powershell
$z='omega-hip-v0.1.3-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

Extract to a fresh folder. The executable is unsigned. If SmartScreen appears, check the source and hash before choosing **More info → Run anyway**. Review `.\omega-hip.exe setup --dry-run`, confirm with `.\omega-hip.exe setup --apply`, then run `.\omega-hip.exe doctor`. Place your GGUF files in `models/` and launch `start-webui.bat`. Keep your existing installation until the new one works. The ZIP contains no model weights or runtime DLLs.
