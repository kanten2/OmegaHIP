# OmegaHIP v0.1.5 for Windows x64

**Faster Qwen4-35B-A3B on Radeon graphics cards for Windows, with improved support for Open WebUI.** This update includes lossless **DFlash 2** block-diffusion speculative decoding (up to **464.5 token/s** greedy and **381.0 token/s** at positive temperature), **+55% faster bit-exact Standard prefill** and up to **4,682 token/s Fast prefill**, Unsloth 4-bit quantisation support (`UD-Q4_K_M`, `UD-Q4_K_S`, `UD-IQ4_NL`), and multi-conversation Host RAM prefix caching with zero extra GPU VRAM.

The built-in chat interface is available in English and Japanese.

## Qwen4-35B-A3B · DFlash 2 speculative decoding

![Number sequence generation reached 147.7 token/s alone, 293.6 with MTP and 464.5 with DFlash 2. A separate 128K context test reached 161.1 token/s.](../../docs/images/v015-launch-decode-en.png)

Place an optional DFlash 2 draft (`Qwen4-35B-A3B-DFlash2-Q8_0.gguf`, 411 MiB, fastest; or `Q4_K_M` / `Q6_K`, 240–340 MiB, uses less VRAM) beside the Qwen4 shards in `models/`. The router pairs it automatically and replaces built-in MTP (reducing dedicated VRAM).

| Task (`UD-IQ4_XS` + `DFlash2 Q8_0`, RX 7900 XTX) | One token at a time (M1) | Built-in MTP | DFlash 2 | Verification |
|---|---:|---:|---:|---|
| Number sequence (`temp=0`) | 147.7 tok/s | 293.6 tok/s | **464.5 tok/s** | 100% SHA-256 match vs M1 |
| Code editing (`temp=0`) | 146.3 tok/s | 275.0 tok/s | **403.9 tok/s** | 100% SHA-256 match vs M1 |
| Code editing (`temp=0.7, top_p=0.95`) | 136.5 tok/s | — | **381.0 tok/s** | Exact speculative sampling (0-TVD) |
| Code generation (`temp=0.7, top_p=0.95`) | 137.2 tok/s | — | **214.2 tok/s** | Exact speculative sampling (0-TVD) |
| General prose 512 (`temp=0.7, top_p=0.95`) | 137.9 tok/s | — | **184.0 tok/s** | Exact speculative sampling (0-TVD) |

Without a draft file, Qwen4's built-in MTP + 4-gram Prompt Lookup reaches **243.5 tok/s** on code generation and **201.7 tok/s** on 1,023-token continuous generation (with automatic backoff re-probe), while 128K-context decode (`UD-IQ3_XXS`, 118,865 prompt tokens) reaches **161.1 tok/s**.

## Qwen4-35B-A3B · Long-context Prefill (0 external BLAS DLLs)

![Processing 32,768 tokens took 18.50 s in Standard and 7.17 s in Fast. Fast can change the answer.](../../docs/images/v015-launch-prefill-en.png)

| Mode & Model (RX 7900 XTX 24 GiB) | 4K Prefill | 32K Prefill | Notes |
|---|---:|---:|---|
| **Standard (default, bit-exact)** · `UD-IQ4_XS` | **1,870.1 tok/s** | **1,771.0 tok/s** | Full-vocab FP32 `max_abs = 0.0` (1,986,560 elems) |
| **Standard (default, bit-exact)** · `UD-IQ3_XXS` | **2,089.2 tok/s** | **1,917.6 tok/s** | 100% bit-exact |
| **Fast (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=512`) | **4,303.0 tok/s** | **4,195.7 tok/s** | 0 B extra VRAM; HTTP 32K Needle E2E **6.426 s** |
| **Fast (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=1024`) | **4,682.0 tok/s** | **4,572.9 tok/s** | Auto-enabled when VRAM allows; 32K Needle E2E **5.784 s** |
| **Fast (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ3_XXS` (`w=1024`) | — | **4,310.1 tok/s** | 18.60 GiB peak VRAM |

Standard is the default. It matched the reference bit for bit in the 4K test. Fast can change the answer. Switch between Standard and Fast per model directly from the chat UI button next to **Thinking**.

## Open WebUI & Agent API compatibility

![Reusing 1,663 tokens after Open WebUI generated a title cut follow-up prefill from 1,405.6 to 159.5 ms.](../../docs/images/v015-launch-openwebui-en.png)

- **Multi-conversation Host RAM Prefix Pool** (`QWEN4_PREFIX_SLOTS=4`, 2 GiB RAM budget, **0 B extra GPU VRAM**): Parks live KV, recurrent states, and DFlash 2 KV ring to system RAM during background requests (such as Open WebUI title generation). In one test, resuming the conversation cut prompt processing from **1,405.6 to 159.5 ms**. A separate DFlash 2 test reached **362.8 tok/s** with the same reply as M1.
- **Extended sampling**: `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, and reproducible `seed`.
- **Structured output**: `response_format` (`json_object` and `json_schema`).
- **Qwen4 Tool Calling & Chat API**: `tool_choice: "required"` and named function forcing, OpenAI multi-part text `content` arrays, Qwen4 `reasoning_effort`, and router `GET /health`.
- **Additional Qwen4 4-bit quantisations**: `UD-Q4_K_M`, `UD-Q4_K_S`, and `UD-IQ4_NL` with automatic `batch128` VRAM fallback on 24 GiB cards (close other GPU apps when using `UD-Q4_K_M` on 24 GiB Windows).

## Model switching in v0.1.5

![Median switch times by destination across 11 configurations. The overall median was 4.96 seconds.](../../docs/images/v015-launch-switch-en.png)

**The median time to switch models was 4.96 s** across 110 switches (range 1.38–9.24 s) on Windows x64 with a Radeon RX 7900 XTX (24 GiB). We tested each pair of the 11 configurations once in each direction, including changes to the draft model for the same base weights.

Using the same API as the built-in Web UI, we timed the router from the start of a switch until the next model was ready. We loaded each configuration once before testing and kept the OS file cache intact. Times exclude initial loads, UI rendering and response generation.

## Stability and safety checks

- Restored DFlash 2 history when switching conversations and reset the draft position on checkpoint rewind.
- Added pre-load tensor shape and quantisation block alignment validation across all 81 DFlash 2 tensors.
- Unified VRAM budget calculations for `width=1024` and DFlash 2, and blocked incompatible `QWEN4_REPACK=1` + DFlash 2 combinations before GPU execution.
- Verified 5-ISA 690/690 prebuilt code objects (0 RDNA4 WMMA instructions, 0 VGPR spills), Rust unit and integration tests passed, and 0 B residual GPU VRAM after exit.

## Install or update

1. Download `omega-hip-v0.1.5-windows-x64.zip` and its `.sha256` file from the same release. Open PowerShell in the download folder and run the command below. Continue only if it returns `True`.

~~~powershell
$z='omega-hip-v0.1.5-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extract to a new folder. Keep the previous installation until the new one works. The unsigned app may trigger SmartScreen. Check the source and filename before choosing **More info → Run anyway**. Stop on a threat warning.
3. Keep existing GGUF files and compatible runtime DLLs. The ZIP includes neither. To set up missing DLLs, run `.\omega-hip.exe setup --dry-run`, review the plan, then run `.\omega-hip.exe setup --apply`.
4. Put the model files in `models/`. Run `.\omega-hip.exe doctor --report`, then open `start-webui.bat`. The local page uses port `19488`.

Only the RX 7900 XTX (24 GiB) has been tested on hardware. Lower VRAM limits were simulated. Other targets are experimental and RDNA4 uses the non-WMMA path.
