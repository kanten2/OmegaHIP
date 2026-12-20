# OmegaHIP v0.1.3 for Windows x64

Qwen4-35B-A3B now runs directly from either the `UD-IQ4_XS` or `UD-IQ3_XXS` split GGUF. Keep both shards of the same quantization together. OmegaHIP uses native HIP without external BLAS libraries.

## What changes for you

- On an RX 7900 XTX, Adaptive MTP adjusts greedy verification width between 2, 3 and 4 and can fall back to ordinary decoding. To disable MTP, set `QWEN4_MTP=0` before launch.
- Standard prefill is the default. For faster long prompts on Qwen4, set `$env:QWEN4_PREFILL_FAST_WMMA="1"` in PowerShell and restart. Rounding can change the answer. Set it to `"0"` to restore standard prefill.
- Positive-temperature Qwen4 sampling with `0 < top_p < 1` can use width-2 speculation. It accounts for the whole vocabulary and reads all logits if the candidate set is insufficient. `top_p=1` uses ordinary sampling. Set `QWEN4_MTP_SAMPLE=0` to disable speculative sampling. A seed does not guarantee the same text across methods.
- Faster long prompts for Qwen3.8-27B and Qwen3.5-27B Q3_K_M. For 16 GiB cards, the latter is an additional candidate tested under a simulated limit. For a smaller first model, try Qwen3.5-9B Q4_K_M.
- GPU selection skips unsupported devices. Run `omega-hip.exe doctor --report` to check the selected GPU and driver. Only the RX 7900 XTX (24 GiB) has full hardware validation. Other GPUs, including RDNA4, remain experimental.

## Qwen4-35B-A3B UD-IQ4_XS on RX 7900 XTX

|Input → output|Metric (token/s)|OmegaHIP standard|Fast option|Strata 0.1.76¹|llama.cpp b13435¹|
|---|---|---:|---:|---:|---:|
|36 → 64|Decode (MTP off)|102.9|—|93.1|104.9|
|36 → 64|Decode|233.0|—|151.7|105.1|
|53 → 512|Decode|154.1|—|155.9|106.6|
|3,612 → 64|Prefill / Decode|1,167.2 / 146.1|2,240.6 / 127.1|2,036.2 / 160.5|1,659.5 / 102.9|
|14,784 → 64|Prefill / Decode|1,116.6 / 108.3|2,243.1 / 118.7|2,434.7 / 154.2|2,674.5 / 97.5|
|29,974 → 64|Prefill / Decode|—|2,203.6 / 127.6|2,507.2 / 149.4|2,681.3 / 92.1|

Windows x64, FP16 KV, empty prompt cache, temperature 0, thinking off. Context sizes are 4K, 16K and 32K. OmegaHIP uses Adaptive MTP unless marked off. The two 4K runs per mode are averaged, except for the single MTP-off run. The 16K and 32K rows are single retrieval checks. All reported long runs retrieved the code. Six standard 32K runs were excluded for GPU contention. The fast option is shown separately because its output may differ.

¹ Historical measurements with the same quantization and input lengths, using Strata MTP width 4 and llama.cpp MTP on unless marked off. These engines were not rerun alongside this build. Their reported Decode rates include the first token. OmegaHIP excludes it. The numbers are provided for context.

When using function tools, check whether the model requested every call. In the IQ4_XS test, a question about two cities returned only Tokyo. Explicitly requesting two parallel calls produced both results in JSON and SSE.

## Install or update

Download `omega-hip-v0.1.3-windows-x64.zip` and its `.sha256` from the [release page](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3). Run this in the download folder and stop if the result is not `True`.

~~~powershell
$z='omega-hip-v0.1.3-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

Extract to a fresh folder. The executable is unsigned. If SmartScreen appears, check the source and hash before choosing **More info → Run anyway**. Review `.\omega-hip.exe setup --dry-run`, confirm with `.\omega-hip.exe setup --apply`, then run `.\omega-hip.exe doctor`. Place your GGUF files in `models/` and launch `start-webui.bat`. Keep your existing installation until the new one works. The ZIP contains no model weights or runtime DLLs.
