# OmegaHIP v0.1.1 for Windows x64

## What's new

Stop a reply in the composer and keep the model ready. In **Generation settings**, choose **Unload model** to free the router's GPU memory or **Exit OmegaHIP** to close the server. Both actions ask for confirmation and affect other clients. Closing the tab leaves the server available to Open WebUI. Direct `serve` requires exit to release the model.

Cancel a pending load or select a different model. Windows Job Objects reclaim child servers if the router exits unexpectedly. Duplicate launches report the occupied URL. Use Ctrl+C or `omega-hip.exe stop --port 19488` on IPv4 localhost (19486 for the default CLI router).

The router logs the previous process shutdown, startup to health check and total switch time in milliseconds. Rust panics write a backtrace under `logs/` when writable. Performance charts below describe earlier builds. This update leaves inference kernels unchanged.

### RX 7900 XTX verification

Stopping a streamed reply kept the same Inkling process alive. Unloading returned OmegaHIP's dedicated GPU memory from 21.67 GiB to zero. UI exit, Ctrl+C and CLI shutdown all returned exit code 0 and released their ports.

| Direct switch | Stop previous | Spawn to healthy | Total |
|---|---:|---:|---:|
| Qwen3.8 → Inkling 2 Mini | 277 ms | 5,775 ms | 6,053 ms |
| Inkling 2 Mini → Qwen3.8 | 282 ms | 10,275 ms | 10,558 ms |

One observation per direction. Total includes model ID verification and excludes queue time. The longer interval was startup to health. The logs do not separate HIP initialization, weight transfer and draft preparation.

Run GGUF models locally with a built-in chat page, an automatic model router and an OpenAI-compatible chat API. The Windows ZIP includes the executable and launcher. No Rust or Python installation is required.

![OmegaHIP built-in chat with the model picker at the top left and language switch at the top right.](../../docs/images/chat-en.png)

**Interface language.** The built-in chat starts in Japanese if the browser’s preferred language is Japanese and in English otherwise. Select **日本語** or **English** at the top right to switch without losing your conversation, draft, selected model or generation settings. To request a specific response language, say so in your prompt.

Only the manual language choice is saved in `localStorage`. It takes precedence on later visits in the same browser profile at the same origin (including host and port). If storage is blocked, the selection lasts for the current page only.

<details open>
<summary>OmegaHIP v0.1.0 at a glance · setup, response times and model switching</summary>

![OmegaHIP v0.1.0 at a glance · setup, response times and model switching](../../docs/images/overview-en.png)

</details>

## Response and model switching times on the RX 7900 XTX

The built-in chat keeps your conversation when you switch models. On Windows x64 with 24 GiB of VRAM, we measured **generation speed**, **time to first visible text (TTFT)** and **time to the complete answer (E2E)**. Both times start when the request is sent.

|Already loaded · 128 output tokens|Speed|TTFT|E2E|
|---|---:|---:|---:|
|Qwen4-35B-A3B · greedy sampling without speculative decoding, 2,048 context, 39 of 40 input positions reused|**110.46 tok/s**|**38.5 ms**|**1.188 s**|
|Qwen3.8-27B + DFlash 2 · number sequence, no reuse|**72.72 tok/s**|192.4 ms|1.970 s|

### Model switching in the built-in Web UI

We timed **model selection to the “GPU load complete” message**. This includes releasing the old model and loading the new one. No prompt was sent and no answer was generated.

**Median seconds over five runs per direction.** Read from the row to the column.

|From ↓ / To →|Qwen4|Qwen3.8|Qwen3.6|Inkling|
|---|---:|---:|---:|---:|
|Qwen4|—|6.188|6.778|9.694|
|Qwen3.8|10.615|—|6.682|13.110|
|Qwen3.6|10.717|6.132|—|8.567|
|Inkling|11.485|11.118|6.983|—|

Qwen4 and Qwen3.6 are the 35B-A3B models. Qwen3.8 is the 27B model and Inkling denotes Inkling-2-Mini. Both Qwen3.8 and Inkling used their respective DFlash 2 drafts.

We used headless Chrome and one router with OS caches retained. After the initial load and warm-up, we varied the order over five rounds of all 12 directions, for 60 measured switches. We discarded and repeated one switch when the GPU monitor could not identify a process. Individual times varied. For example, Qwen4 to Qwen3.8 took 5.767–10.871 seconds.

<details>
<summary>Switching times · medians, ranges and all 60 measurements</summary>

![Switching times · medians, ranges and all 60 measurements](../../docs/images/switch-en.png)

</details>

### Request-triggered E2E (one observation per direction, for reference only)

In a separate test, we asked the auto router for Mount Fuji’s height in one Japanese sentence. **Time from sending the prompt to receiving the complete answer** includes both switching and generation. The UI and E2E tests used different runs, so subtracting their times cannot isolate generation time.

|Switch triggered by the request|Output tokens|TTFT|E2E including switch|
|---|---:|---:|---:|
|Qwen4 → Qwen3.8-27B + DFlash 2|12|5.645 s|**5.915 s**|
|Qwen3.8-27B + DFlash 2 → Qwen4|13|9.878 s|**9.987 s**|

## GPU and memory requirements

|Radeon GPU or target|Windows x64 validation|
|---|---|
|AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB)|Only GPU tested on hardware and benchmarked (Windows 11)|
|`gfx1101`, `gfx1102`|Experimental. Prebuilt kernels passed static checks only. No hardware tests.|
|RDNA4 (`gfx1200`, `gfx1201`)|Experimental. Prebuilt kernels passed static checks only. No hardware tests. WMMA is disabled for safety. Numerical behavior and speed still need testing on these GPUs.|

The listed models and benchmarks assume **24 GiB of VRAM**. On cards with **16 GiB or less**, the base model, optional draft and working buffers may exceed available VRAM. For Qwen4, we recommend **64 GiB of system RAM**. Testing used 128 GiB. Treat 32 GiB as a possible minimum only. We have not tested memory pressure at 32 or 64 GiB.

On another GPU or with less than 24 GiB of VRAM, check available memory and DLL compatibility first. Start with the base alone, a short prompt and a small output limit (e.g. 32 tokens). Check the answer and memory use before increasing the limit or adding a draft.

## Inkling 2 Mini development history

These charts track experimental builds on the RX 7900 XTX. Each chart has its own stages and workloads. The historical 99.68 tok/s result used 49 output tokens on a short prompt. The v0.1.0 release test with 256 output tokens reached 72.12 tok/s.

<details>
<summary>Prefill · 11 stages with a 1,298-token conversation</summary>

![Prefill · 11 stages with a 1,298-token conversation](../../docs/images/prefill-en.png)

</details>

<details>
<summary>Decode · 21 stages with short and long prompts</summary>

![Decode · 21 stages with short and long prompts](../../docs/images/decode-en.png)

</details>

## Known limitations and dependencies

- The published speeds are specific to the RX 7900 XTX and the workloads in the README. Other GPUs may fail to load a model or produce different results.
- The ZIP contains no GGUF weights or external DLLs. Follow the model and DLL table in `README.md`. Match the quantization and keep both Qwen4 shards together. Drafts are optional.
- The external DLLs described here, including `llama.dll` and `nvfp4_hip.dll`, were tested on `gfx1100` only. For another GPU, verify the required DLLs and their dependencies against your GPU, driver and HIP runtime before using them. Use a matching HIP runtime for all models. The listed Qwen3.6, Qwen3.8 and Inkling models require `llama.dll` and its dependencies. Inkling also needs `nvfp4_hip.dll` (ABI 1).
- Keep the API on loopback. It does not authenticate API keys.

**Base GGUF files** · [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) · [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) · [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) · [Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main)

**Optional drafts** · [Qwen3.8-27B DFlash 2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF/tree/main) · [Inkling-2-Mini DFlash 2](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/tree/main)

Match the filenames and quantizations in the README and check each provider’s terms. For Qwen4, download both shards.

## Verify and launch

**Signature and verification.** This release of `omega-hip.exe` is unsigned. Windows may display a warning. Download the ZIP and its matching `.sha256` from the [official release](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1). Verify the hash before extraction using the steps below. Do not run the program if you cannot confirm the source or the hash differs.

Download `omega-hip-v0.1.1-windows-x64.zip` and `omega-hip-v0.1.1-windows-x64.zip.sha256` from this release. Open PowerShell in the download folder and run the following before extracting.

```powershell
$zip = '.\omega-hip-v0.1.1-windows-x64.zip'
$expected = ((Get-Content -LiteralPath "$zip.sha256" -Raw).Trim() -split '\s+')[0]
$actual = (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash
if ($expected -notmatch '^[0-9a-f]{64}$' -or $actual -ne $expected) {
    throw 'SHA-256 mismatch. Stop and download both files again.'
}
"SHA-256 OK  $actual"
```

Proceed only after **SHA-256 OK**. If verification fails, download both files again. Extract into a new folder, put the required DLLs in `runtime/bin/` and the base GGUF in `models/`, then run `start-webui.bat`. Open http://127.0.0.1:19488/ and wait for **GPU load complete** after selecting the model. Stop the server with Ctrl+C.
