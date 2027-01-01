**English** · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

<!-- github-banner -->
[![Release](https://img.shields.io/badge/release-v0.1.9-ff754e)](https://github.com/kanten2/OmegaHIP/releases/latest)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-38bdf8)](LICENSE-MIT)
[![Platform](https://img.shields.io/badge/Windows%20x64-Native%20HIP%20(RDNA3%2FRDNA4)-0ea5e9)](#gpu-and-memory-requirements)
[![Engine](https://img.shields.io/badge/Pure%20Rust%20%2B%20Hand--Tuned%20HIP-16%20Architectures-34d399)](docs/BENCHMARKS.md)

> **Pure Rust + hand-tuned native HIP LLM inference engine for AMD Radeon on Windows** — up to **1.70× faster than `llama.cpp`** (`250.6 vs 147.1 tok/s` on Qwen4-35B + DFlash 2, **20/20** 0-bit exact; **+8.1%** ahead of latest `Strata v0.2.49`) and **5,006 tok/s** 32K prefill (**1.38×** vs `llama.cpp` / **1.45×** vs `Strata`), with **no Python or ROCm SDK install**.
<!-- /github-banner -->

**Chat with local AI models, images and documents on AMD Radeon for Windows.**

OmegaHIP runs GGUF models on your GPU using native HIP. The built-in chat supports 10 languages. The Windows package needs no Python or ROCm SDK installation.

> **16 architectures · 20 GGML formats · RX 7900 XTX 24 GiB**<br>
> Universal `StdTransformer` Fast+Graph (`92.7–215.0 tok/s`), 4K–16K Prefill up to **11.05×** (`GLM-4.7-Flash` 16K `-467.4 s`), Turn-2 Prefix Reuse up to **24.14×** · Qwen4 32K Standard **3,334** / Fast **5,008 tok/s**
>
> In a Qwen4 restart test, restoring 25,203 tokens from NVMe let OmegaHIP finish a follow-up answer in **0.416 seconds**.

Compatibility depends on tensor types and shapes. Check each GGUF before loading. Fast prefill can change the generated text. `omega-hip.exe inspect-compat <model.gguf>`

<!-- github-banner -->
![OmegaHIP v0.1.9 vs Strata 0.1.101 and llama.cpp on RX 7900 XTX](docs/images/v019-bench-vs-llamacpp-en.png)

| Benchmark (RX 7900 XTX · Windows x64 · `T = 0` · `ctx = 33,792`) | **OmegaHIP v0.1.9** | `Strata 0.1.101` (`v0.2.49`) | `llama.cpp b13797` | Notes |
|---|---:|---:|---:|---|
| Qwen4-35B-A3B + DFlash 2 (6-task practical) | **250.6 tok/s** | 231.7 tok/s* | 147.1 tok/s | **1.70×** vs `llama.cpp` · **20/20** exact (Strata 2/20) |
| Qwen4-35B-A3B Standard (no draft, 6-task) | 138.8 tok/s | **146.0 tok/s*** | 103.7 tok/s | **1.34×** vs `llama.cpp` · HTTP `12.21 s` vs `12.28 s` |
| Qwen4-35B-A3B 32K Prompt Prefill (Fast mode) | **5,006 tok/s** | 3,464 tok/s* | 3,629 tok/s | **1.38×** vs `llama.cpp` · **1.45×** vs `Strata` |
| Muse 30B + DFlash 2 (6-task / 32K decode) | **143.7 / 140.5 tok/s** | 100.9 / 34.4 tok/s | 78.7 / 39.8 tok/s | **1.83× / 3.53×** vs `llama.cpp` · **20/20** exact (Strata 6/20) |

*Measured under the author's own Windows 11 + RX 7900 XTX PC conditions (`--kv fp16`, fixed prompts). Prompt type, OS, and KV precision cause 2 notable differences vs upstream Linux/quantized-KV reports (Qwen4 DFlash 2/prefill & Muse synthetic 16K/32K). Also runs popular 8–24 GiB GGUF models natively via `StdTransformer`: **Llama 3.2**, **Qwen2.5 / Qwen3 / Qwen3-MoE**, **Gemma 2 / 3**, **Mistral 3**, **Phi-4**, **gpt-oss (`MXFP4`)**, **DeepSeek-V2**, and **GLM-4.7-Flash (MLA)** — [Full methodology, disclosures & tables](docs/BENCHMARKS.md).*

<details>
<summary>See v0.1.9 overview card and built-in chat vision example</summary>

![OmegaHIP v0.1.9 for Windows and AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-en.png)
<!-- /github-banner -->

![Qwen4 reads an uploaded bar chart and identifies the fastest and slowest tasks with their values.](docs/images/v016-chat-en.png)

Actual chat with **Qwen4-35B-A3B UD-IQ3_XXS**. The chat speed indicator measures this reply. The uploaded chart shows a separate text benchmark.

<!-- github-banner -->
</details>
<!-- /github-banner -->

**[Download for Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.9)** · [What's new in v0.1.9](release/v1/RELEASE_NOTES.md) · [Agent setup guide](docs/AGENT_SETUP.md) · [Release history](#release-history)

| I want to… | What OmegaHIP offers |
|---|---|
| Ask about an image or document | Read screenshots and scanned PDFs, or extract text from Word, Excel and PowerPoint files |
| Resume a long conversation | Restore cached computations from NVMe to reduce prompt processing when a conversation matches |
| Write code | Speed up Qwen4 generation with built-in MTP or an optional DFlash 2 draft |
| Use a familiar client | Connect Open WebUI or an app that uses the OpenAI-compatible chat API |

## Start chatting

You'll need Windows x64, a compatible AMD driver and the Microsoft Visual C++ x64 runtime.

1. **Extract the Windows build.** Download `omega-hip-v0.1.9-windows-x64.zip` and its `.zip.sha256` file above. Verify the checksum below, then extract the ZIP into a new folder.
2. **Set up the runtime.** In PowerShell in the extracted folder, run `.\omega-hip.exe setup --dry-run`. Review the plan, then run `.\omega-hip.exe setup --apply`.
3. **Add a model.** Put the base GGUF in `models/`. Qwen4 needs both shards of the same quantization. Add the matching `mmproj` for images and scanned PDFs.
4. **Open chat.** Double-click `start-webui.bat` and select a model in [local chat](http://127.0.0.1:19488/). If you have no models yet, the page shows where to get one.

<details>
<summary>Verify the ZIP in PowerShell and check SmartScreen warnings</summary>

## Quick Start (Built-in Web UI)

Download the Windows ZIP and its .zip.sha256 from the [official release](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.9). Before extraction, run this line in PowerShell in the download folder. Continue only if it prints **True** and you trust the source. A checksum alone cannot identify the publisher.

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

The executable is unsigned. If SmartScreen warns about an unrecognized app, check the filename and source before choosing **More info → Run anyway**. Stop on errors, a policy block or a malware alert. Keep protection enabled.

</details>

<!-- github-banner -->
<details>
<summary>Features and setup in four steps</summary>

![Features and setup in four steps](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-en.png)

</details>
<!-- /github-banner -->

## Choose a model

Start with **Qwen3.5-9B** for lower memory use, or **Qwen4** for code and long conversations. All seven support images with the matching projector. A draft is optional.

| Model | Tested GGUF | Draft options | Vision peak |
|---|---|---|---:|
| Qwen3.5-9B | Q4_K_M | — | 5.92 GiB |
| Qwen3.5-27B | Q3_K_M | — | 13.89 GiB |
| Muse Glimmer 1.5 30B | INT4-Q4_K | DFlash 2 | 15.65 GiB |
| Qwen3.8-27B | UD-Q4_K_M | DFlash 2 | 16.42 GiB |
| Qwen4-35B-A3B | UD-IQ3_XXS | MTP / DFlash 2 | 17.23 GiB |
| Inkling 2 Mini | UD-Q4_K_M | DFlash 2 | 21.40 GiB |
| Qwen3.6-35B-A3B | UD-Q4_K_XL | — | 21.42 GiB |

These are **observed VRAM peaks**, not minimum requirements. Vision Bench used a 4,096-token context with speculation off. Longer contexts, other quantizations and drafts can use more. Only the **RX 7900 XTX (24 GiB)** has been tested on hardware. Smaller cards and RDNA4 remain unverified.

## Performance on RX 7900 XTX

<!-- github-banner -->
![OmegaHIP v0.1.9 RX 7900 XTX benchmarks across 12 universal GGUF models, 4K–16K prefill, and multi-turn prefix reuse](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-02-speed-en.png)
<!-- /github-banner -->

**Universal `StdTransformer` (11 newly supported architectures · 16 total · 20 GGML quant formats)**

OmegaHIP v0.1.9 adds native HIP support for `llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss` (`MXFP4`), and `deepseek2` (Absorbed & Legacy MLA) alongside all five core engines — with 8-format `sudot4` Fast kernels + HIP Graph (**92.7–215.0 tok/s**), 3-tier multi-slot KV Prefix Cache (**7.72×–24.14×** Turn-2 speedup after Open WebUI background tasks), and 4K–16K fast batched prefill (**4.53×–11.05×**; `Llama-3.2-3B` 16K `-150.3 s`, `GLM-4.7-Flash` 30B-A3B 16K `-467.4 s` at `18.25 GiB` VRAM). Run `omega-hip.exe inspect-compat <model.gguf>` before loading to verify every tensor's quantization and Fast/Compat status. [Full v0.1.9 tables](release/v1/RELEASE_NOTES.md)

**32K prompt processing · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| Model | Standard | Fast |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Input tokens per second, averaged over two runs on the E7 benchmark build. Each prompt contained 32,768 tokens. No draft or KV reuse.

Start with Standard. For long documents, try Fast in the chat input bar. Fast changes rounding and can change the answer.

Qwen4 and Muse can reuse common prompt prefixes in RAM when the cache budget allows. Compatible clients can send JSON or stream events through `POST /v1/messages`.

Qwen4 Standard changes the rounding order on the RX 7900 XTX. On chat-based HumanEval, the previous order passed 156/164 tasks, Standard 151/164 and Fast 154/164. To try the previous order, set `QWEN4_B32_EXACT=0` before launch and select Standard. [Quality checks](release/v1/RELEASE_NOTES.md)

| Workload | Result | Conditions |
|---|---:|---|
| Resume a long conversation | **0.358 s** | Qwen4 prompt processing after restart, 25,203 tokens restored from NVMe |
| Vision Bench 1 | **1,644 / 1,750** | 200 images and 50 documents per model |
| Model switching | **4.96 s** | v0.1.5 median across 110 directions, 11 configurations |

The vision check used the v0.1.6 ZIP. Muse ran in 25 groups of 10. The score applies to this fixed set.

<details>
<summary>Earlier benchmark chart (v0.1.6)</summary>

![Qwen4 UD-IQ4_XS generates prose at 160.10 and code at 276.84 tok/s. Fast mode processes a 32,768-token prompt at 4,195.74 tok/s.](docs/images/v016-speed-en.png)

</details>

Images require a matching projector (`mmproj`). FP16 WMMA on RDNA3 can change OCR and answers. Set `OMEGA_VISION_WMMA=0` before starting to revert the vision path. Text hash comparisons do not cover images.

<details>
<summary>View model switching times (v0.1.5 · 11 configurations · 110 directions)</summary>

![Range and median load time by destination. Medians span 2.38 to 8.74 seconds.](docs/images/v016-switch-en.png)

Each destination was loaded once from each of the other ten configurations. Lines show the range and dots mark the median.

</details>

<!-- github-banner -->
![OmegaHIP v0.1.9 two-tier universal engine, 3-tier KV prefix cache, 0-barrier Wave32 prefill, and 715/715 5-ISA verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-en.png)

## Community GPU Testing & Roadmap

Only the **RX 7900 XTX (24 GiB)** has been tested on physical hardware so far. **Reports from other Radeon GPUs are hugely appreciated** — run `.\omega-hip.exe doctor --report` and paste it into the [**GPU Compatibility & Benchmark Report**](https://github.com/kanten2/OmegaHIP/issues/new?template=gpu_report.yml) form (local paths and usernames are stripped automatically).

| Radeon GPU | Target ISA | Status | Recommended Starter Model |
|---|---|---|---|
| RX 7900 XTX (24 GiB) | `gfx1100` | Verified & benchmarked | Any (Qwen4-35B, Muse 30B, GLM-4.7-Flash, `gpt-oss-20b`) |
| RX 7900 XT / 7900 GRE / 7800 XT (16–20 GiB) | `gfx1100` / `gfx1101` | Testers wanted | `Qwen3-30B-A3B` / `gpt-oss-20b` / `Qwen3.5-9B` |
| RX 7700 XT / 7600 / 7600 XT (8–16 GiB) | `gfx1101` / `gfx1102` | Testers wanted | `Llama-3.2-3B` / `Qwen3-4B` / `Gemma-3-4B` / `Phi-4-mini` |
| RX 9070 / 9070 XT (RDNA4, 16 GiB) | `gfx1200` / `gfx1201` | Experimental (WMMA off) — Testers wanted | `Qwen3-4B` / `Llama-3.2-3B` / `Qwen3.5-9B` |

**Planned priorities:**
- **Linux ROCm support** alongside Windows x64
- **Expanded `llama.cpp` benchmarks** across mainstream `StdTransformer` models (`Llama 3`, `Qwen3`, `Gemma 3`, `gpt-oss-20b`, `GLM-4.7-Flash`)
- **RDNA4 WMMA enablement & 8–16 GiB tuning** driven by community GPU reports
<!-- /github-banner -->

## Release history

| Version | What changed |
|---|---|
| **[v0.1.9](release/v1/RELEASE_NOTES.md)** | 16 architectures · 20 GGML quantizations (`StdTransformer` + `MXFP4` + DeepSeek/GLM MLA), `inspect-compat` CLI, 3-tier multi-slot KV Prefix Cache and 4K–16K fast prefill |
| [v0.1.8](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)<br>2027-01-01 | Faster long prompts for Qwen4 and Muse, shared prefix caching and the Anthropic Messages API |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | Faster Qwen4 DFlash 2 decode, three-tier KV cache and Inkling tool calls with images |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | Image and document input, persistent NVMe cache and a 10-language chat UI |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 DFlash 2, more 4-bit formats and Open WebUI integration |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 and a choice of Standard or Fast prompt processing |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Adaptive MTP and faster long prompts for Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM checks, setup guidance and tool calling for four Qwen models |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Separate controls for stopping generation, unloading a model and shutting down |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Local GGUF chat, automatic model routing and an OpenAI-compatible API |

## Guides and technical details

<details>
<summary>Hardware, memory and model downloads</summary>

## GPU and memory requirements

|Radeon GPU or target|Windows x64 validation|
|---|---|
|AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB)|Only GPU tested on hardware and benchmarked (Windows 11)|
|`gfx1101`, `gfx1102`|Experimental. Prebuilt kernels passed static checks only. No hardware tests.|
|RDNA4 (`gfx1200`, `gfx1201`)|Experimental. Prebuilt kernels passed static checks only. No hardware tests. WMMA is disabled for safety. Numerical behavior and speed still need testing on these GPUs.|

The larger models and benchmarks assume **24 GiB of VRAM**. On cards with **16 GiB or less**, the base model, optional draft and working buffers may exceed available VRAM. For Qwen4, we recommend **64 GiB of system RAM**. Testing used 128 GiB. Treat 32 GiB as a possible minimum only. We have not tested memory pressure at 32 or 64 GiB.

On another GPU or with less than 24 GiB of VRAM, check available memory and DLL compatibility first. Start with the base alone, a short prompt and a small output limit (e.g. 32 tokens). Check the answer and memory use before increasing the limit or adding a draft.

### Choose a model and switch prompt processing modes

In the folder router’s built-in chat, select **Muse Glimmer 1.5 30B** or **Qwen4-35B-A3B** (`UD-IQ3_XXS`, `UD-IQ4_XS`, `UD-IQ4_NL`, `UD-Q4_K_S`, or `UD-Q4_K_M`). On 24 GiB Windows cards, `UD-IQ4_XS` (18.55 GiB) is recommended for daily use with built-in MTP or DFlash 2; `UD-Q4_K_M` (21.48 GiB) requires closing other GPU apps to avoid WDDM shared-RAM spillover (or using a 32 GiB+ GPU). Place an optional `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` (411 MiB, fastest) or `Q4_K_M` / `Q6_K` (240–340 MiB, saves more VRAM) beside the Qwen4 shards in `models/` (or pass `--draft <path>` / `QWEN4_DFLASH_GGUF=<path>`) to automatically switch from built-in MTP to lossless DFlash 2 block-diffusion decoding (`QWEN4_DFLASH_ADAPTIVE=0` / `QWEN4_DFLASH_GRAPH=0` / `QWEN4_DFLASH_PL=1` for tuning). On supported hardware, the button **to the right of Thinking** shows the current prompt processing mode.

| Button | When to use it |
|---|---|
| **Standard** (default, gray) | Everyday chat and comparisons with default settings |
| **Fast** (mint green) | Reduce the wait before the first reply to a long prompt. Rounding differences can change the answer. |

Click the button to switch modes and reload the model. Your draft and Thinking selection stay in place. The browser remembers the choice by model ID, so each Qwen4 quantization can use a different mode. The **Fast prefill** badge appears when Fast is active. The built-in benchmark records the mode used for the run (`prefill_mode`).

For external clients such as Open WebUI, `/v1/models` automatically exposes virtual `<ModelID>-Fast` aliases on supported RDNA3 GPUs (`gfx1100` / `gfx1101` / `gfx1102`) with zero GGUF duplication (set `OMEGA_FAST_ALIASES=0` to disable). Selecting `<ModelID>-Fast` vs `<ModelID>` switches Fast/Standard automatically, and `POST /v1/models/unload` (same-origin JSON `{}`) releases GPU VRAM while keeping the router running. The built-in Web UI adds a collapsible IndexedDB conversation history sidebar (search, export/import), UTF-8 text/code file attachment, and per-model context length selection (`auto` / `4K`–`128K`). Long-context KV caches persist across restarts on NVMe (`OMEGA_KV_CACHE_GIB=8`, `OMEGA_KV_CACHE_MIN_TOKENS=512`; `0` disables). Host RAM prefix caches auto-scale to system memory (up to 32 GiB default / 96 GiB manual via `OMEGA_PREFIX_RAM_MIB` or `<MODEL>_PREFIX_RAM_MIB`, up to 64 default / 128 max slots via `OMEGA_PREFIX_SLOTS`, conservative Windows pinned DMA budget via `OMEGA_PINNED_KV_MIB`), and both Qwen4 and Muse Glimmer 1.5 add 0-bit exact fixed-grid block-shared Radix prefix reuse (`QWEN4_RADIX_STRIDE=2048` / `MUSE_RADIX_STRIDE=2048`, `0` or `OMEGA_RADIX_CACHE=0` to disable; Muse preserves SWA 2048-window rings and DFlash 2 rings across branches) with live hit-rate telemetry exposed under `/api/status` (`prefix_cache`). Rebuild with `cargo build --release --locked`.

The picker omits the Recommended label and keeps notices such as Reduced, Insufficient VRAM and RAM warning. **DFlash 2 paired** means a draft was found. **Built-in MTP supported** describes Qwen4’s capability. Check the status bar after loading to see which features are active.

### Check memory before loading

Start the folder router even with an empty `models/`. The guide links to the model repositories. Review and copy an `hf` command, then run it yourself in the application directory. OmegaHIP does not download weights. Place all shards together and keep DFlash 2 beside its base. Unload any active model, choose **Rescan models** and check the badges in all tabs. The local router also accepts a same-origin JSON POST with `{}` at `/api/models/rescan`.

The RX 7900 XTX (24 GiB) is the tested configuration. Other cards are experimental. Check `doctor --json` for the per-model `fitness`. Estimates include the uploaded GGUF regions, workspace, context, optional draft and a 1 GiB WDDM reserve. The worker checks current free memory again. `recommended` uses normal settings. `fits_reduced` drops the draft or MTP first, then reduces cache and supported prefill widths, then limits automatic context. Explicit context stays fixed. `insufficient_vram` blocks the load. For 8, 12 or 16 GiB, start with Qwen3.5-9B Q4_K_M. Unknown means the file or device could not be assessed.

Qwen4 maps PLE in system memory. Prefer 64 GiB or more and check available RAM before switching. At 32 GiB or less, or below 8 GiB free, expect a warning. For testing only, `OMEGA_VRAM_LIMIT_GIB` and `OMEGA_RAM_LIMIT_GIB` cap reported capacities at positive whole GiB. Unset both to use physical values. These caps do not emulate slower hardware or constrain OS allocations. Rebuild with `cargo build --release --locked`.

### Candidate for 8 / 12 / 16 GiB

Use [Qwen3.5-9B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) (5.68 GB, tested here with text input) with 2,048 context and no draft. We tested simulated capacity limits on the RX 7900 XTX. Physical 8 / 12 / 16 GiB cards, other 9B quantizations and vision at these reduced limits remain unverified.

Check available space and get approval before downloading. Copy the command from the empty model guide, run it in the application directory, then select **Rescan models**. Check the model picker for memory warnings. Models that fit at standard settings have no “Recommended” label. See `fitness` in `doctor --json` for details.

    hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf --revision 3885219b6810b007914f3a7950a8d1b469d598a5 --local-dir models

SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`

**Optional 16 GiB test model.** Place [Qwen3.5-27B-Q3_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/3221f178a6b842d04f1fb42f1c413534adcc0a6a) (13.51 GB) in `models/`, rescan and check `doctor --json`. Use no DFlash 2. Context defaults to 2,048. Set `QWEN35_Q3K_CONTEXT=4096` before startup to test 4,096. The RX 7900 XTX passed both simulated 16 GiB budgets (13.67 / 13.79 GiB peak). Physical 16 GiB GPUs remain unverified. Keep 9B as the first choice.

RX 7900 XTX auto-configuration enables WMMA for 64-token Q3_K FFN tiles (`QWEN35_Q3K_PREFILL_FAST=0` to revert), Track B Phase 4 fused online-dequant Marlin-RDNA3 FP16 WMMA for raw GGUF `Q4_K` (all `m=192..512`) and `Q6_K` (`m<=384`) prefill tiles (`QWEN35_MARLIN_RDNA3=1` default ON, `0` to revert; 0-bit exact with 2-pass `dequant_12`/`dequant_14` + `gemm_128x128`, `0 MiB` extra VRAM, zero repacking, up to `+26.8%` on Qwen3.5-9B and `+5.0%` on Qwen3.8-27B), Track C Qwen4 Fast-mode kernels under `QWEN4_PREFILL_FAST_WMMA=1`: Phase C1 coalesced-LDS + 64-token MoE (`QWEN4_MOE_FAST_V3=1`), Phase C3 pipelined `split_k=1` fused QSA FlashAttention-2 v3 (`QWEN4_QSA_FLASH_V3=1`), and Phase C2 direct `Q8ActBlock->FP16` WMMA for dense `Q5_K`/`Q6_K`/`Q8_0` (`QWEN4_DENSE_F16_V3=1`; all default ON, `0` to revert; `0 MiB` extra VRAM, `5,007 tok/s` / `6.54 s` at 32K `w=1024`), and Track D/E1–E6 Qwen4 Standard-mode 0-bit internal-exact kernels (`QWEN4_B32_EXACT=1` Unified Block-32 exact contract for `Q5_K`/`Q4_K`/`Q8_0`/`Q6_K`/`IQ4_XS` across Prefill and M=1..8 Decode/Verify + `QWEN4_EXACT_DENSE_V3=1`/`QWEN4_EXACT_GQA_V3=1` + Phase 26-D zero-SDMA staging for `Q4_K_M`/`Q6_K` DFlash 2 drafts; default ON, `0` to revert; `0 MiB` extra VRAM, `3,344–3,472 tok/s` at 4K / `3,260–3,283 tok/s` [`~10.0 s`] at 32K `w=512`, `3,547 tok/s` [`9.24 s`] at 32K `w=1024`, 100% `M=1 == Batch == MTP == DFlash 2` exact parity and `0/1,489,920` full-vocab FP32 bit diffs). These optimizations exclude RDNA4.

For a kernel rebuild, run `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen35-embed-q3k qwen35-q3k-prefill marlin-rdna3-q4k`, replace `--only ...` with `--verify` for the full check, then run `cargo build --release --locked`.



## Muse Glimmer 1.5 · Text chat

| To use | Place in `models/` |
|---|---|
| Text chat | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| DFlash 2 | Add `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` next to the base |

Rescan models or restart the router. The server pairs the draft when the memory budget allows. Check `omega-hip.exe doctor --report` for `Muse Glimmer 1.5` and `Q4_K / paired`. Pairing shows file discovery. The active setting depends on available VRAM.

Use `/v1/chat/completions` for JSON or SSE, parallel function calls and follow-up turns. The client executes the functions. Muse accepts `reasoning_effort` values `low`, `medium`, `high` and `xhigh`. Text input only. No `mmproj` file is needed.

| Variable | Default | Effect |
|---|---:|---|
| `MUSE_DFLASH` | 1 | Allow draft pairing. Set 0 for base only. |
| `MUSE_DFLASH_SAMPLE` | 1 | Enable speculative sampling above temperature 0. |
| `MUSE_DFLASH_FALLBACK` | 1 | Switch back to ordinary decoding when acceptance drops. |
| `MUSE_REPACK` | 1 | Reorder weights at load time. |
| `MUSE_PREFIX_SLOTS` | auto (64) | Number of conversation prefixes to keep in Host RAM (max 128; also configurable globally via `OMEGA_PREFIX_SLOTS`) |
| `MUSE_PREFIX_RAM_MIB` | auto | Host RAM budget for saved prefixes in MiB (auto up to 32 GiB on 128 GiB hosts, manual max 96 GiB; global fallback `OMEGA_PREFIX_RAM_MIB`) |
| `MUSE_EXACT_SHORT_GQA` | 1 | Position-canonical 4-split exact GQA (`mg_gqa_exact_split4` / `_dev`) for `<= 512` tokens (0-bit parity across `m=1`, batch prefill, and DFlash 2 verify; set `0` to roll back) |
| `MUSE_EXACT_LONG_GQA` | 1 | Position-canonical cyclic 16-split `Bc=8` exact GQA (`mg_gqa_exact_long_*`, 4-head/CTA + `float4` combine) for `>= 513` tokens up to 128K (0-bit parity across `m=1`, batch prefill, and DFlash 2 verify; set `0` to roll back) |
| `MUSE_PHASE26C` | 1 | Phase 26-C 0-bit exact standard prefill refresh on RX 7900 XTX: zero-barrier 2-pass `BN=64` `INT8 WMMA` + fused SwiGLU/`Q8ActTile16` pack + fused post-norm/RMS pack (`MUSE_P26C_I8_LARGE=1`) and 8-head/CTA `float4` LDS exact long GQA (`MUSE_P26C_GQA_FAST=1`); set `0` to roll back both (`+19.8%` to `+24.9%` across 4K–29K, `0` bit diffs, `0 MiB` extra VRAM) |
| `MUSE_PHASE26E` | 1 | Phase 26-E 0-bit exact DFlash 2 `m<=16` verify boost on RX 7900 XTX: zero-barrier `BN=16` `INT8 WMMA v3` + fused SwiGLU/`Q8ActTile16` pack (`MUSE_P26E_I8_M16=1`, `MUSE_P26E_M16_BN=16`), 8-head/CTA exact long GQA verify v2 (`MUSE_P26E_GQA_VERIFY=1`), and in-graph adaptive 2-branch 0-bit tree (`MUSE_P26E_TREE=1`, `P1=0.85`, `P2=0.08`); set `0` to roll back (`+10.9%` 9-task aggregate, `+18.4%` at 29K, `+3.8%` positive-temp 4-way seeded exact, `0` bit diffs, `0 MiB` extra VRAM; opt-in strict `>=8`-gram lookup via `MUSE_P26E_LOOKUP=1`) |
| `MUSE_PHASE27` | 1 | Phase 27 long-context refresh on RX 7900 XTX. In **Standard mode (`MUSE_WMMA=0`)**, enables pure-FP32 `M=1` v2 (`MUSE_P27_M1_FP32_V2=1`) + default Decode HIP Graph (`MUSE_P27_DECODE_GRAPH=1`), keeping **strict 0-bit parity with Phase 26-E** while accelerating 4K decode `+5.3%` and 32K decode `+17.8%` (`41.06 tok/s`, `0 MiB` extra VRAM). In **Fast mode (`MUSE_WMMA=1` / `-Fast`)**, automatically enables 16-head canonical FP16 WMMA FlashAttention (`MUSE_P27_FA_WMMA`) + fused `gemm_*_swiglu_f16` (`MUSE_P27_FAST_FUSE=1`) for **`+58.7%` 32K prefill and `+27.4%` 32K decode (`44.40 tok/s`, `-2.37%` 4K->32K drop)**. Set `0` to roll back |
| `MUSE_P27_FA_WMMA` | auto | Override 16-head canonical FP16 WMMA FlashAttention. Defaults to **ON in Fast mode (`MUSE_WMMA=1`) only** (OFF in Standard mode to preserve pure-FP32 0-bit parity). Set `1` to opt in under Standard mode, or `0` / `MUSE_EXACT_FP32_GQA=1` to keep pure-FP32 GQA in Fast mode |
| `MUSE_WMMA_MIN_M` | 256 (Marlin) / 384 | Minimum chunk width for FP16 WMMA GEMM in Fast mode (`MUSE_WMMA=1`, default `256` when `MUSE_MARLIN_RDNA3=1`, `384` when `=0`, min `17`). Short prompts (`m < min_m`) use single-pass `INT8 WMMA` + `FA16 WMMA` attention for zero regression across all prompt lengths |
| `MUSE_MARLIN_RDNA3` | 1 | Track B Phase 1 + 1b fused online-dequant Q4_K FP16 WMMA Prefill (`marlin-rdna3-q4k`, `R=8, S=1` + `0x5400` zero-shift hi-nibble unpack + 1-launch fused `mr_ffn_gu_swiglu_f16_m128n64_r8` at `91.15 TFLOPS`) in Fast mode (`MUSE_WMMA=1` + `MUSE_REPACK=1` on RX 7900 XTX): `0 MiB` extra resident VRAM (`-96 MiB` scratch saved), `+15.08%` at `M=256`, **`+37.17%` (`1,594 tok/s`) at `M=512`**, **`+37.12%` (`1,541 tok/s`, `-0.986 s`) at 4K**, and **`+34.11%` (`1,392.5 tok/s`, `-8.027 s`) at 32K** with 0-bit parity through 4K and zero impact on Standard mode or DFlash 2 `AL`. Set `0` to roll back |
| `MUSE_PHASE28` | 1 | Phase 28 0-bit exact Standard-mode prefill boost on RX 7900 XTX: 8-Way Reduce-Scatter + double-buffered LDS exact long GQA v3 (`MUSE_P28A_GQA_V3=1`) and `BM=64, BN=32` exact `INT8 WMMA v4` (`MUSE_P28B_I8_V4=1`, `qkvg`/`o_proj`/`ffn_down`). Set `0` to roll back (`+8.3%` at 4K, `+13.2%` at 16K, `+17.5%` / `-7.26 s` at 32K, `0 / 36,974,784` FP32 bit diffs, `0 MiB` extra VRAM) |
| `MUSE_PHASE29` | 1 | Phase 29-A GPU Wave32 Best-First DDTree (`MUSE_P29A_DDTREE=1`, `MUSE_P29A_VERIFY_M=16`, `MUSE_P29A_TEMP=0.60`) + Phase 29-B Cross-Turn SuffixDecoding (`MUSE_P29B_SUFFIX=1`, `MUSE_P29B_SUFFIX_MIN=10`; Qwen4: `QWEN4_P29B_SUFFIX=1`). Set `0` to roll back (`+14.0%` Muse Standard 6-task aggregate, `+11.5%` Fast, `+11.9%` Muse / `+16.6%` Qwen4 cross-turn edit, `0` bit diffs, `0 MiB` extra VRAM) |
| `QWEN4_PHASE30` / `MUSE_PHASE30` | 0 | Opt-in (default OFF): Qwen4 true persistent 5-layer DFlash 2 megakernel (`draft_mega_5L_p30`, `72→1` launch, `QWEN4_P30_MEGA_GRID=384`) and Muse DFlash 2 backbone fusion (`105→69` launches). Kept opt-in because existing HIP Graphs already saturate launch overhead (`+0.03%` Qwen4 7-task, `-0.29%` Muse Std, `+0.17%` Muse Fast, `0` bit diffs, `0 MiB` extra VRAM) |
| `QWEN4_PHASE31` / `MUSE_PHASE31` | 0 | Opt-in (default OFF): Phase 31 single-GPU Saguaro-Hybrid short N-gram lookahead + Online TTS rejection-correction bias + adaptive DDTree temperature (`QWEN4_P31_TTS`, `QWEN4_P31_SAGUARO` / `MUSE_P31_ADAPT_TEMP`, `MUSE_P31_TTS`, `MUSE_P31_SAGUARO`). Kept opt-in (`+0.40%` Qwen4, `+0.39%` Muse Fast, `-1.02%` Muse Std; `0 / 65,463,552` FP32 bit diffs, `0 MiB` extra VRAM) |
| `MUSE_PROPOSE_GRAPH` | 1 | Fused DFlash 2 Propose+Verify HIP Graph with single-sync pinned H2D/D2H on RX 7900 XTX (0-bit exact; set `0` to roll back) |
| `MUSE_GPU_SAMPLE` | 1 | GPU-resident positive-temperature sampling (`decode-gpu-sample` + fused Propose+Verify Sample HIP Graph; 0-bit seeded token exact across M1 and DFlash 2; set `0` to roll back) |
| `MUSE_COUPLED_SAMPLE` | 1 | Direct M1-coupled positive-temperature speculative sampling (`K=4` rows in-graph, 0-TVD + 100% seeded token exact with M1; set `0` to roll back to legacy rejection sampling) |
| `MUSE_WMMA` | 0 | Enable Fast mode on RX 7900 XTX (16-head FA16 WMMA FlashAttention across prefill/decode/verify + `gemm_*_swiglu_f16` + fused post-norm). Rounding may change replies. |

Set variables before launch and restart after changes. Use `MUSE_DRAFT_GGUF` for the diagnostic CLI draft and `MUSE_PROFILE_PREFILL=1` for timing. `MUSE_VERIFY_GRAPH` and `MUSE_DECODE_GRAPH` are enabled by default on RX 7900 XTX (`0` to disable); `MUSE_LOOKUP=1` enables fixed-width (`m=8/16`, `6->5`-gram) 0-bit exact Prompt Lookup for verbatim copy/edit workloads (opt-in, off by default); `MUSE_TREE` is experimental and off by default.

- **Rebuild**: `python -X utf8 tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only rdna3-fp16-gemm marlin-rdna3-q4k muse-glimmer muse-glimmer-wmma` → `--verify` → `cargo build --release --locked`.

</details>

<details>
<summary>Runtime DLLs, offline setup and diagnostics</summary>

## Portable runtime setup

From the extracted folder run `omega-hip.exe setup --dry-run`. Check the listed files, then run `omega-hip.exe setup --apply` and type `yes` to approve. Use a trusted local folder. Run `omega-hip.exe doctor` after adding your models. A port warning is normal if that server is already running.

- `setup --detect-hip` checks the existing portable folder, HIP_PATH, ROCM_PATH, AMD/ROCm under Program Files and PATH. Point HIP_PATH to the trusted SDK or its bin directory for this shell. Use `setup --offline --apply` to copy only matching local x64 HIP DLLs.
- With a compatible Radeon Adrenalin driver, no preinstalled HIP SDK is required. If local detection fails, `setup --apply` offers the [AMD ROCm SDK Core 10.0.0 Windows wheel](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-win_amd64.whl) (758,050,981 bytes). In **Diagnostics & setup**, choose **Get HIP from AMD**, then get the managed DLLs. After confirmation your PC downloads directly from AMD. OmegaHIP does not redistribute AMD binaries or run an SDK installer. The archive and each of `amdhip64_7.dll`, `amd_comgr.dll` and `rocm_kpack.dll` must match pinned SHA-256 values. Only those three files are extracted from the wheel. Use `--download-hip` to select AMD explicitly, optionally with `--hip-only`. For offline use, copy files manually or use `--offline` with a local SDK.
- `setup --managed-only --apply` downloads the pinned [gfx1100 v0.2.3 ZIP](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3) from GitHub (152 MB). Windows curl and tar are required. The ZIP and each selected DLL must pass the embedded SHA-256 checks. Only llama, ggml, ggml-base, a compatible ggml-cpu, libomp and optionally nvfp4_hip are taken from that ZIP. Use `--skip-inkling` to omit nvfp4_hip. Other GPU targets are experimental. Check the upstream license terms.
- Setup writes beside the executable in runtime/bin. A custom --runtime-bin still takes precedence when serving. Matching files are kept. For a conflict, back up the current folder and use a new writable folder on local NTFS. `--yes` skips the prompt only with `--apply`. Portable startup, dry runs and manual placement require no external requests. The manual DLL table below remains applicable.
- **Diagnostics & setup** opens checks and confirmed installation in the browser. The top bar shows the active model and load stage, worker VRAM vs GPU capacity, system RAM, DFlash 2 and the last completed chat's speeds, first text latency and token usage. These are local worker measurements. Chat contents stay in each tab. Model switches, unloads and shutdown affect all clients. A disconnected server can also mean a lost connection.

**Interface language.** The built-in chat starts in Japanese if the browser’s preferred language is Japanese and in English otherwise. Select **日本語** or **English** at the top right to switch without losing your conversation, draft, selected model or generation settings. To request a specific response language, say so in your prompt.

Only the manual language choice is saved in `localStorage`. It takes precedence on later visits in the same browser profile at the same origin (including host and port). If storage is blocked, the selection lasts for the current page only.

|How you launch|What happens|
|---|---|
|Double-click the BAT or drop a folder on it|Auto router, even for one model. A folder replaces the default scan root. The built-in page loads the model on selection.|
|Drop a single base GGUF on the BAT|Direct `serve`. Loads immediately. For Qwen4 drop only shard 1. This mode explicitly uses the release’s `runtime/bin/`.|
|Run the CLI|Both BAT modes open the browser on 19488. CLI defaults are 19488 for `serve` and 19486 for `router`. Add `--open` to open a browser.|

Choose one launch method at a time. The router waits for active generation, releases the previous local model and starts the next on a private loopback port. Switching keeps the conversation. Start a new chat to avoid resending it.

## Diagnostics and quick benchmark

Run `omega-hip.exe doctor` before startup. The default model directory is models beside the executable. For a custom layout add `--models-dir <folder> --runtime-bin <folder>`. DLL resolution follows the server order below. OK checks prerequisites including filenames and HIP. Load a model to verify actual weights and fit. WARN flags experimental devices, memory pressure, missing shards or occupied ports. Check missing files and driver compatibility for FAIL.

Use `omega-hip.exe doctor --report` for Markdown or `--json` for automation. To inspect a single GGUF file before loading (architecture, dimensions, all tensor quantization formats, and Fast/Compat/Unsupported status without touching the GPU), run `omega-hip.exe inspect-compat <model.gguf>` (add `--json` for machine-readable output). Models that use non-native quantizations across all five core architectures (`qwen35`, `qwen35moe`, `qwen4exp`, `muse-glimmer`, `inkling2_loop`) as well as eleven standard/MLA Transformer GGUF architectures (`llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss`, `deepseek2` — 16 architectures total · 20 GGML quant formats, powered by `std-transformer` with 8-format RDNA3/RDNA4 `sudot4` Fast kernels including `MXFP4` + Dense/MoE/MLA HIP Graph, Absorbed & Legacy Unabsorbed MLA, DeepSeek Sigmoid/Softmax MoE, SWA/Softcap/GEGLU/Post-Norm/`hd=64,128,256`/YaRN/LongRoPE/Attn-Temp/Attention Sinks/OAI-MoE/Harmony support, 3-tier multi-slot KV Prefix Cache [GPU Live + priority-evicted Host RAM + NVMe `.okv` with `/api/status` `prefix_cache` telemetry], and 4K–32K batched prefill with 0-barrier Wave32 tiled attention, `gfx11xx` Marlin/FP16 WMMA for `M>=64`, and zero-sync Expert-Grouped Tile-4 MoE, falling back seamlessly to `compat-quant`) automatically run without adding VRAM or overhead to existing `Fast` models (tuning/rollback flags: `STD_FAST_KERNELS=0`, `STD_HIP_GRAPH=0`, `STD_PREFIX_CACHE=0`, `STD_PREFIX_SLOTS`, `STD_PREFIX_RAM_MIB`, `STD_PREFILL_WMMA=0`, `STD_PREFILL_FAST_ATTN=0`, `STD_PREFILL_CHUNK`, `QWEN35_FORCE_COMPAT=1`, `MUSE_FORCE_COMPAT=1`, `INKLING_COMPAT_GPU=0`). To scan a whole model directory or run the RX 7900 XTX compatibility regression, FP64 self-test, and ABBA suites, use `tools/check_compat_matrix.py`, `tools/run_compat_regression.ps1`, `tools/run_phase5_compat_regression.ps1`, `tools/run_phase6_std_selftest.ps1`, `tools/run_phase6b_abba.ps1`, `tools/run_phase7a_real_gguf.ps1`, `tools/run_phase7b_real_gguf.ps1`, `tools/run_phase8a_real_gguf.ps1`, and `tools/run_phase8b_verify.ps1` (rebuild `compat-quant` / `std-transformer` with `tools/build_hip_targets.py --only compat-quant std-transformer` → `--verify` → `cargo build --release --locked`). Open **Generation settings → Diagnostics & benchmark** to view or copy reports. Reports use standard family labels and omit custom filenames and paths. Review the hardware details before sharing.

Only the RX 7900 XTX (24 GiB) has had full hardware testing. Reports from RX 7600, 7800 XT, 9070 XT and other cards are welcome in [GitHub Issues](https://github.com/kanten2/OmegaHIP/issues). Review and paste the output of `omega-hip.exe doctor --report` with the model, symptoms and steps to reproduce. Local paths, user and host names are omitted automatically.

On mixed Ryzen systems OmegaHIP skips unsupported iGPUs and prefers a supported discrete GPU with the most VRAM. In PowerShell, `$env:HIP_VISIBLE_DEVICES="1"` exposes GPU 1 alone. Then `$env:ROCM_DEVICE="0"` selects the first **visible** GPU. Set these before launch. An unsupported explicit selection fails without switching cards.

Start a server, select an ID from its list and click **Run benchmark**. Alternatively run `omega-hip.exe bench --url http://127.0.0.1:19488 --model "<id>" --tokens 64 --markdown`. Use port 19486 for the default CLI router. JSON and cancellation are supported.

Protocol count-v1 uses a four-token warm-up limit and a fixed temperature-zero request capped at 64–128 tokens. Startup describes the resident worker. TTFT ends at the first nonempty text delta. E2E covers the measured stream inside the server and excludes loading and warm-up. Compare cache_n, generated and decode_tokens separately. Peak VRAM samples worker dedicated memory about every 100 ms. Unavailable values show n/a.

</details>

<details>
<summary>Open WebUI, Ollama endpoints, embeddings and function calls</summary>

Selected Ollama endpoints only. Model downloads, creation and deletion are unsupported.

GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

Embedding checks cover BGE-small-en-v1.5 F16 in English. Other models and languages need separate validation. `POST /v1/embeddings`

## Using with Open WebUI

|Client|Auto-router load trigger|Best for|
|---|---|---|
|Built-in OmegaHIP page|Selecting a model calls `POST /api/models/load`|Quick local chats, preloading and stopping generation|
|Open WebUI via OpenAI-compatible connection|First completion request for the model, usually the first send. Listing models alone does not load one.|Managed conversation history, document retrieval (RAG) and other client features|

On the same Windows host, create an OpenAI-compatible connection using **`http://127.0.0.1:19488/v1`** for the BAT. With plain CLI router defaults use `http://127.0.0.1:19486/v1`. Use the model ID from the list. OmegaHIP does not check API keys. If a client requires a value, use a non-secret placeholder. Direct mode already has its model loaded.

**Avoid repeated GPU swaps.** For automatic titles, follow-up suggestions and similar [background tasks](https://docs.openwebui.com/reference/env-configuration/), use the current chat model or turn the tasks off. A different model on the same router can trigger a swap after each answer and another on the next send. Check the external task model for OpenAI-compatible connections.

**Docker Desktop.** The Open WebUI backend must reach Windows. Both `serve` and auto `router` reject `--listen 0.0.0.0:19488`. Keep the loopback bind. In a bridge container, try `http://host.docker.internal:19488/v1` and verify the model list from Open WebUI. [The host alias](https://docs.docker.com/desktop/features/networking/networking-how-tos/) alone does not guarantee access to loopback. If unreachable, run the client on Windows, or use a Linux container with [Docker Desktop host networking](https://docs.docker.com/engine/network/drivers/host/) enabled (4.34+, `--network host`) and the localhost URL above. Host mode ignores published port mappings and changes network isolation. Do not expose this unauthenticated API to a LAN.

## Function calls over the chat API

On the RX 7900 XTX, 16/16 two-turn checks reused the prefix across four Qwen models, thinking on/off and JSON/SSE. A tool-only reply has null JSON content and no SSE text, even after thinking. Auto selection can still guess missing arguments.

Qwen4 uses the GGUF control IDs for the example and for previous function calls, including when thinking is disabled. Keep the assistant's structured calls in history. Do not insert XML into user messages. With parallel calls disabled, OmegaHIP rejects multiple calls in the response without adding an extra instruction to the Qwen4 template. In auto mode the model can still choose text.

Muse Glimmer 1.5, Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-9B, Qwen3.5-27B Q3_K_M and Inkling 2 Mini accept OpenAI function tools at `POST /v1/chat/completions` through the router or a direct server. Use the model ID from `/v1/models`.

```json
{"model":"MODEL_ID","messages":[{"role":"user","content":"Get the weather in Tokyo."}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto","parallel_tool_calls":false}
```

- With `auto` (default), a text answer is valid. `none` hides definitions. Qwen4, Muse Glimmer 1.5, Qwen3.x (`Qwen3.8` / `3.6` / `3.5-27B` / `9B`), and Inkling 2 Mini all support `tool_choice: "required"` and named function forcing (`{"type":"function","function":{"name":"..."}}`), including MCP-style dotted tool names (up to 128 chars), `role: "developer"`, and `tool_call_id`-only tool responses for OpenCode and VS Code Custom Endpoint (BYOK). Multi-tool `required` constrains only the function name and automatically resumes full-speed speculative decoding once the name finishes.
- `response_format: {"type":"json_object"}` and `{"type":"json_schema","json_schema":{"name":"...","strict":true,"schema":{...}}}` enforce incremental token-level JSON Schema grammar constraints (`$defs`/`$ref`, `properties`, `required`, `additionalProperties: false`, no duplicate keys, `array` `minItems`/`maxItems`, `string` `minLength`/`maxLength`, strict `integer`/`number`/`boolean`/`null`, `enum`/`const`, `anyOf`/`oneOf`/`allOf`, and nullable type arrays) both directly and after thinking/ATEM reasoning blocks.
- On `finish_reason: "tool_calls"`, append the assistant message including its calls, nullable content and any `reasoning_content`. Parse each `function.arguments` string as JSON. Validate the name, arguments and permissions before running anything in your client. OmegaHIP and its UI never execute functions.
- Append one `{"role":"tool","tool_call_id":"CALL_ID","content":"23 C"}` per ID. Resend the same tools, options and extended messages for prefix reuse. Text parts are accepted. Multiple calls are allowed by default.
- For SSE, concatenate `delta.tool_calls` arguments by index (split into canonical `name` + `arguments` deltas across all tool-capable models). Standalone `serve` and `router` both answer loopback CORS `OPTIONS` preflights and probe SSE disconnects every 150–200 ms to abort in-flight prefills/decodes promptly while keeping cached KV intact. Text and reasoning stream separately. Wait for the final reason and `[DONE]`. Truncated, malformed, undeclared or excess calls with parallelism disabled yield `length` without executable calls. Retry with a sufficient token limit.
- **Anthropic Messages API (`POST /v1/messages`)**: Both the router and standalone `serve` expose an Anthropic-compatible `/v1/messages` endpoint supporting non-streaming JSON, Anthropic SSE (`message_start`, `content_block_start/delta/stop`, `message_delta`, `message_stop`), `thinking`, `tools` / `tool_use` / `tool_result` / `tool_choice`, base64 `image` blocks, and `x-api-key` authentication (when `--api-key` / `OMEGA_API_KEY` is set). Point Claude Code or Anthropic SDK clients to `ANTHROPIC_BASE_URL=http://127.0.0.1:19486` (router) or `http://127.0.0.1:19488` (standalone).

From a source checkout, run `node tools/check_tool_selection.cjs http://127.0.0.1:19488 MODEL_ID` (Node 20+) against an idle local Qwen server. The probe can switch the active model. It sends 24 requests covering six prompts, thinking on/off and JSON/SSE. It checks the selected function and city, arithmetic without calls, and a missing location. Inspect clarification text manually. The probe never runs tools. Add `--city-guidance` to repeat the two Japanese temperature prompts (8 requests) with instructions against guessing the city in both function descriptions. An assistant can ask for clarification and still emit a call. Check arguments against the user’s request before execution. Exit codes are 0 for a match, 1 for a difference or review, and 2 for a request or protocol error.

</details>

<details>
<summary>Stop, unload and shut down</summary>

## Process controls

On an RX 7900 XTX, stopping a streamed reply kept Inkling 2 Mini loaded. Unloading freed all dedicated memory attributed to OmegaHIP. We then switched from Qwen3.8 to Inkling and back. Web UI exit, Ctrl+C and CLI shutdown each released the listening port.


The performance figures are from earlier builds. Check the installed version with `omega-hip.exe --help`.

Closing a tab leaves the server available to Open WebUI. Stop the current reply in the composer. Open **Generation settings** to unload or exit. Both actions require confirmation and can interrupt other clients.

|Action|Local POST|Result|
|---|---|---|
|Stop generation| `/api/generation/stop` |Interrupt active replies across clients and keep the model loaded.|
|Cancel loading| `/api/models/cancel` |Cancel pending preparation. Selecting another model does this too.|
|Unload model| `/api/models/unload` |Release the owned local child. The router accepts another selection or chat.|
|Exit OmegaHIP| `/api/system/shutdown` |Stop requests, close the listener and release owned children.|

Send `{}` with `Content-Type: application/json` to the loopback listener. Use the bound IP or localhost and the same origin. Direct `serve` and external-only configurations return HTTP 409 for unload. Exit direct `serve` to release memory. Windows Job Objects also clean up on forced router exit.

Use Ctrl+C or `omega-hip.exe stop --port 19488` for IPv4 localhost (CLI router default 19486). Check the URL first if the port is occupied. A shutdown response acknowledges the request. Wait for process exit before restarting.

New children emit a JSON record on router stderr after health and model checks. `stop_prev_ms` covers stopping and waiting for the previous process, `spawn_to_ready_ms` ends at the first successful health check, and `total_switch_ms` includes preparation and ID verification after queue acquisition. Driver memory accounting can lag. Rust panics write a location and backtrace to `logs/crash-<unix_ms>-<pid>.log` under the process working directory when writable.

</details>

<details>
<summary>Folder layout, verification commands and agent setup</summary>

## Directory Layout, Runtime DLLs & Model Rules

~~~text
<extracted folder>/
  omega-hip.exe
  start-webui.bat
  start-webui.ps1
  router.example.json
  README.md
  README.ja.md
  docs/AGENT_SETUP.md
  docs/images/
  release/v1/RELEASE_NOTES.md
  release/v1/RELEASE_NOTES.ja.md
  NOTICE.ja.txt
  LICENSE-MIT
  LICENSE-APACHE
  licenses/
  runtime/bin/    ← add DLLs here
  models/         ← add GGUF files here
~~~

**Base GGUF files** · [Qwen4-35B-A3B](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/main/UD-IQ3_XXS) · [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF/tree/main) · [Qwen3.6-35B-A3B](https://huggingface.co/unsloth/Qwen3.6-35B-A3B-GGUF/tree/main) · [Inkling-2-Mini](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF/tree/main)

**Optional drafts** · [Qwen3.8-27B DFlash 2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF/tree/main) · [Inkling-2-Mini DFlash 2](https://huggingface.co/maternion/Inkling-2-Mini-DFlash2-GGUF/tree/main)

Match the filenames and quantizations in the README and check each provider’s terms. For Qwen4, download both shards.

For Qwen and Inkling, use the tested [Unsloth](https://huggingface.co/unsloth) quantizations. Match the exact family, size and quantization. Keep the base names shown. A model listing is a filename check, not proof of compatibility or available memory.

|Base GGUF|HIP|llama.dll and dependencies|nvfp4_hip.dll|
|---|:---:|:---:|:---:|
|Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf|Yes|No|No|
|Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf + shard 2|Yes|No|No|
|Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf + shard 2|Yes|No|No|
|Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf + shard 2 *(24 GiB: MTP off; also supports UD-Q4_K_S / UD-IQ4_NL)*|Yes|No|No|
|Qwen3.8-27B-UD-Q4_K_M.gguf|Yes|Yes|No|
|Qwen3.6-35B-A3B-UD-Q4_K_XL.gguf|Yes|Yes|No|
|Qwen3.5-9B-Q4_K_M.gguf|Yes|Yes|No|
|Qwen3.5-27B-Q3_K_M.gguf|Yes|Yes|No|
|Inkling-2-Mini-UD-Q4_K_M.gguf|Yes|Yes|Yes|

The external DLLs described here, including `llama.dll` and `nvfp4_hip.dll`, were tested on `gfx1100` only. For another GPU, verify the required DLLs and their dependencies against your GPU, driver and HIP runtime before using them.

- **HIP.** Use a matching Windows runtime from [AMD HIP SDK](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/) or the tested gfx1100 bundle below. Tested files are `amdhip64_7.dll`, `amd_comgr.dll` and `rocm_kpack.dll`. Keep any additional dependencies from the same build.
- **Vocabulary and Inkling.** From the Windows gfx1100 [Inkling llama.cpp v0.2.3 release](https://github.com/kanten2/llama.cpp-inkling-rdna3/releases/tag/v0.2.3), copy `llama.dll`, `ggml.dll`, `ggml-base.dll`, a compatible `ggml-cpu-*.dll` (tested with haswell) and `libomp.dll` from its `runtime/bin/`. Add that build’s `nvfp4_hip.dll` (ABI 1) for Inkling. A broken optional DLL can still prevent loading. Avoid mixing builds.
- **Search order.** An explicit `--runtime-bin` selects only that directory. Otherwise the server checks `runtime/bin/` beside the executable, then the executable directory, then PATH in order. In each directory it tries `amdhip64_7.dll`, `amdhip64_6.dll`, then `amdhip64.dll`. The first matching directory wins. Older names are recognized but compatibility is not guaranteed. Keep the whole set together.
- **Discovery.** The auto router scans the root and one subdirectory level at startup. Rescan after file changes. Files starting with `mmproj` or containing `draft` or `dflash` are excluded as bases, case-insensitively. Only the first shard is listed and all declared pieces must exist. Qwen4 requires the exact suffix `-00001-of-00002.gguf` and its sibling `-00002-of-00002.gguf`. Router IDs omit the extension and shard suffix. Case-insensitive collisions get `-2`, `-3`, etc. Direct mode defaults to the file stem including any shard suffix unless `--model-id` is set.
- **Qwen3.8 and Inkling drafts.** Use `Qwen3.8-27B-DFlash2-Q4_K_M.gguf` or `Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf` beside the corresponding base. The router and file-drop launcher detect these names automatically. For direct Qwen3.8 `serve`, pass `--draft`. See [exact matching rules](docs/AGENT_SETUP.md#draft-selection). Use temperature 0 for speculation. Low VRAM can disable it.

## Verification Commands

Use PowerShell in the extracted directory. Run only the commands for the files you have. No GPU or runtime DLLs are needed for these checks. Do not add `--hip`.

~~~powershell
.\omega-hip.exe --help
.\omega-hip.exe inspect-dflash .\models\Qwen3.8-27B-UD-Q4_K_M.gguf .\models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf
.\omega-hip.exe inspect-dflash .\models\Inkling-2-Mini-UD-Q4_K_M.gguf .\models\Inkling-2-Mini-DFlash2-Draft-Q8_0.gguf
~~~

Help prints `OmegaHIP v0.1.9`. Each matching base/draft pair should exit with code 0 and print `layers=`, `width=`, `block=`, `window=`, `mask=`, `tensors=` and `taps=`. Skip draft inspection for Qwen4 and Qwen3.6.

**Start one server** if the BAT is not running. The first command mirrors folder mode without opening a browser. The second is a direct example for the Qwen3.8 pair. Stop the first before running the second.

~~~powershell
.\omega-hip.exe router --models-dir .\models --listen 127.0.0.1:19488
.\omega-hip.exe serve .\models\Qwen3.8-27B-UD-Q4_K_M.gguf --draft .\models\Qwen3.8-27B-DFlash2-Q4_K_M.gguf
~~~

**In a second PowerShell**, use the printed port. Both modes return `object = list` with the expected ID under `data`.

~~~powershell
$base = 'http://127.0.0.1:19488'
(Invoke-RestMethod "$base/v1/models").data.id
~~~

**Direct server only** — expect `status = ok`. The router has no health route and returns HTTP 404 here.

~~~powershell
Invoke-RestMethod "$base/health"
~~~

**Auto router only** — to verify GPU loading, select a model in the built-in page or run the following with a listed ID. Expect the requested `model` and `status = ready`. This may switch the active model.

~~~powershell
$body = @{model='Qwen3.8-27B-UD-Q4_K_M'} | ConvertTo-Json
Invoke-RestMethod "$base/api/models/load" -Method Post -ContentType 'application/json' -Body $body
~~~

Send a short prompt and check the answer. If the list is empty or startup fails, check the scan depth, missing shards and DLL directory. If the port is busy, choose a free loopback port via `--listen` and change the client URL too.

## Automated Setup Note for AI Agents

Give the agent the repository URL and [this checklist](docs/AGENT_SETUP.md). Confirm model choice, destination and free space before downloading. Reuse trusted local DLLs and GGUFs. Never terminate unrelated inference processes or change firewall settings. Report the selected model, port, checks and any missing dependencies. A list alone does not confirm inference.

> Set up OmegaHIP from this repository’s Windows release. Reuse my existing models and runtime, check before large downloads, verify a short response, and tell me how to reopen and stop the app.

</details>

<details>
<summary>Earlier benchmarks, switching charts and precision settings</summary>

### Qwen4-35B-A3B · Generation & Prefill speed (v0.1.5)

| Task / Mode (UD-IQ4_XS, RX 7900 XTX 24 GiB) | Throughput | Notes |
|---|---:|---|
| DFlash 2 (`Q8_0`) · Number sequence / Code edit (`temp=0`) | **464.5 / 403.9 tok/s** | Bit-exact match with single-token baseline |
| DFlash 2 (`Q8_0`) · Code edit / Code gen (`temp=0.7, top_p=0.95`) | **381.0 / 214.2 tok/s** | Exact speculative sampling (0-TVD) |
| Built-in MTP (no draft file) · Code / Number sequence (`temp=0`) | **243.5 / 293.6 tok/s** | Bit-exact default path |
| Long-context 128K decode (`UD-IQ3_XXS`, 118,865 prompt tokens) | **161.1 tok/s** | 128K FP16 KV, exact needle retrieval |
| Prefill 4K / 32K · Standard (default, bit-exact) | **1,870 / 1,771 tok/s** | `UD-IQ3_XXS` 4K: **2,089 tok/s** |
| Prefill 4K / 32K · Fast (`QWEN4_PREFILL_FAST_WMMA=1`) | **4,303–4,682 / 4,196–4,573 tok/s** | 32K Needle E2E **5.78–6.43 s** (`w=512` / `w=1024`) |

Windows x64 · RX 7900 XTX (24 GiB) · Qwen4-35B-A3B · 0 external BLAS DLLs. Predictable sequences and edits benefit most from speculative decoding. **Muse Glimmer 1.5 30B** continues to run at **119.56 tok/s** (code) / **319.80 tok/s** (number sequence) with DFlash 2.

## Model switching in v0.1.5

**Median switch time was 4.96 s** across 110 switches (range 1.38–9.24 s) on Windows x64 with a Radeon RX 7900 XTX (24 GiB). We tested each pair of the 11 configurations once in each direction, including changes to the draft model for the same base weights.

Each row summarizes the 10 switches into that configuration, one from each of the other configurations.

| Destination | Speculative decoding | Context limit | Median (s) | Min (s) | Max (s) |
|---|---|---:|---:|---:|---:|
| Qwen3.5-9B-Q4_K_M | — | 2,048 | **2.38** | 1.38 | 2.69 |
| Qwen3.5-27B-Q3_K_M | — | 2,048 | **3.96** | 2.64 | 5.44 |
| Qwen4-35B-A3B-UD-IQ4_XS | DFlash 2 Q4_K_M | 4,096 | **4.63** | 4.45 | 8.07 |
| Qwen4-35B-A3B-UD-IQ4_XS | MTP | 4,096 | **4.65** | 4.30 | 5.64 |
| Qwen4-35B-A3B-UD-IQ4_XS | DFlash 2 Q8_0 | 4,096 | **4.68** | 4.57 | 8.27 |
| Muse Glimmer 1.5 30B-INT4-Q4_K | DFlash 2 | 4,096 | **6.26** | 3.61 | 6.95 |
| Qwen3.8-27B-UD-Q4_K_M | DFlash 2 Q4_K_M | 2,048 | **6.35** | 3.45 | 6.75 |
| Inkling 2 Mini-UD-Q4_K_M | DFlash 2 Q8_0 | 4,096 | **6.71** | 3.70 | 7.02 |
| Qwen4-35B-A3B-UD-IQ3_XXS | MTP | 4,096 | **6.93** | 3.84 | 7.13 |
| Qwen3.6-35B-A3B-UD-Q4_K_XL | — | 8,192 | **7.70** | 4.18 | 8.18 |
| Qwen4-35B-A3B-UD-Q4_K_M | — | 4,096 | **8.74** | 4.96 | 9.24 |

Using the same API as the built-in Web UI, we timed the router from the start of a switch until the next model was ready. We loaded each configuration once before testing and kept the OS file cache intact. Times exclude initial loads, UI rendering and response generation.

<details>
<summary>Earlier versions · chat screenshots and v0.1.3 switching tests (210 switches)</summary>

![OmegaHIP built-in chat with the model picker at the top left and language switch at the top right.](docs/images/chat-en.png)

<details>
<summary>Historical setup illustration. Follow Quick Start above.</summary>

![Historical setup illustration. Follow Quick Start above.](docs/images/overview-en.png)

</details>

## Response and model switching times on the RX 7900 XTX

The response times below are historical. We retested model switching with the v0.1.3 release candidate and the published v0.1.2 build. [v0.1.3 release notes](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)

The built-in chat keeps your conversation when you switch models. On Windows x64 with 24 GiB of VRAM, we measured **generation speed**, **time to first visible text (TTFT)** and **time to the complete answer (E2E)**. Both times start when the request is sent.

|Already loaded · 128 output tokens|Speed|TTFT|E2E|
|---|---:|---:|---:|
|Qwen4-35B-A3B · greedy sampling without speculative decoding, 2,048 context, 39 of 40 input positions reused|**110.46 tok/s**|**38.5 ms**|**1.188 s**|
|Qwen3.8-27B + DFlash 2 · number sequence, no reuse|**72.72 tok/s**|192.4 ms|1.970 s|

### Model switching in the built-in Web UI

**Median switch times ranged from 1.474 to 4.791 seconds in v0.1.3.** We tested all 42 directions across seven configurations, five times each (210 switches).

We timed each switch in Chrome from model selection until the ready indicator appeared. This includes releasing the previous model and excludes answer generation. We retained OS caches on Windows x64 with an RX 7900 XTX (24 GiB) and excluded initial loads and warm-up.

**v0.1.3 medians in seconds.** Read from the source row to the destination column.

|From ↓ / To →|Q4 IQ3|Q4 IQ4|Q3.8|Q3.6|Inkling|9B|27B Q3|
|---|---:|---:|---:|---:|---:|---:|---:|
|Q4 IQ3|—|4.591|3.626|4.321|3.938|1.474|2.984|
|Q4 IQ4|4.220|—|3.673|4.351|3.971|1.548|3.005|
|Q3.8|4.041|4.679|—|4.271|3.908|1.511|2.999|
|Q3.6|4.106|4.791|3.788|—|4.009|1.598|2.982|
|Inkling|3.998|4.719|3.597|4.477|—|1.547|2.986|
|9B|3.820|4.477|3.390|4.156|3.817|—|2.842|
|27B Q3|3.998|4.668|3.504|4.373|3.930|1.475|—|

Q4 IQ3 and IQ4 are Qwen4-35B-A3B (UD-IQ3_XXS and UD-IQ4_XS, both with MTP). Q3.8 is Qwen3.8-27B, Q3.6 is Qwen3.6-35B-A3B, and Inkling is 2 Mini. Q3.8 and Inkling use DFlash 2. The 9B and 27B Q3 entries are Qwen3.5 in Q4_K_M and Q3_K_M, respectively.

**Comparison with v0.1.2.** We repeated all 12 directions shared by the four original configurations five times each on the published build. Totals and differences use unrounded medians.

The sum of the 12 directional medians changed from **48.364 s to 48.080 s** (-0.6%). The v0.1.3 test cycled through seven configurations and the v0.1.2 test through four. File caching and switch order can affect the differences.

<details>
<summary>Medians and changes for the 12 shared directions (seconds)</summary>

|From|To|v0.1.2|v0.1.3|Change (− is faster)|
|---|---|---:|---:|---:|
|Q4 IQ3|Q3.8|3.502|3.626|+0.124|
|Q4 IQ3|Q3.6|4.470|4.321|-0.149|
|Q4 IQ3|Inkling|4.016|3.938|-0.078|
|Q3.8|Q4 IQ3|3.981|4.041|+0.060|
|Q3.8|Q3.6|4.421|4.271|-0.150|
|Q3.8|Inkling|3.992|3.908|-0.084|
|Q3.6|Q4 IQ3|4.070|4.106|+0.036|
|Q3.6|Q3.8|3.668|3.788|+0.120|
|Q3.6|Inkling|4.157|4.009|-0.148|
|Inkling|Q4 IQ3|4.025|3.998|-0.026|
|Inkling|Q3.8|3.635|3.597|-0.038|
|Inkling|Q3.6|4.428|4.477|+0.049|

</details>

![Median and range for 42 directions with changes for the 12 shared directions](docs/images/switch-en.png)

### Historical · Request-triggered E2E (one observation per direction, for reference only)

In a separate test, we asked the auto router for Mount Fuji’s height in one Japanese sentence. **Time from sending the prompt to receiving the complete answer** includes both switching and generation. The UI and E2E tests used different runs, so subtracting their times cannot isolate generation time.

|Switch triggered by the request|Output tokens|TTFT|E2E including switch|
|---|---:|---:|---:|
|Qwen4 → Qwen3.8-27B + DFlash 2|12|5.645 s|**5.915 s**|
|Qwen3.8-27B + DFlash 2 → Qwen4|13|9.878 s|**9.987 s**|

</details>

## Inkling 2 Mini development history

These charts track experimental builds on the RX 7900 XTX. Each chart has its own stages and workloads. The historical 99.68 tok/s result used 49 output tokens on a short prompt. The v0.1.0 release test with 256 output tokens reached 72.12 tok/s.

<details>
<summary>Prefill · 11 stages with a 1,298-token conversation</summary>

![Prefill · 11 stages with a 1,298-token conversation](docs/images/prefill-en.png)

</details>

<details>
<summary>Decode · 21 stages with short and long prompts</summary>

![Decode · 21 stages with short and long prompts](docs/images/decode-en.png)

</details>

## Performance and limitations

These historical measurements before the prefill improvements apply only to Windows x64 on the AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB). Speeds on other GPUs are unknown. Inkling reached 72.12 tok/s on uncached short256. Warm Qwen4 prefill took 1.9209 s for 1,293 input tokens. WMMA can change rounding and generated text. See the Japanese guide for the full table and precision switches.

### Local model switching

The automatic router reuses one local HIP worker during switches. Before loading the selected model it closes the old listener, joins the inference thread and releases the old allocations. **Unload model** exits the worker. A failed or cancelled load also discards the worker. Generation stop keeps the loaded model ready.

Four readers fill two 32 MiB pinned slots for large weights. The worker caches up to ten GGUF header/index entries and checks file metadata and header bytes before reuse. It never retains a second weight bank or reads a future selection. Switch times depend on the Windows file cache.

For troubleshooting, set `$env:OMEGA_REUSE_WORKER="0"` before launching the router for a fresh process per model, or `$env:OMEGA_FAST_LOAD="0"` for the original sequential loader and fresh processes. Rebuild with `cargo build --release --locked`. The child health response and router `model_ready` log include startup timings. `weight_wall_ms` covers the main load. `file_read_ms` measures staging reads and `gpu_upload_ms` measures transfer submission and exposed waits, excluding time overlapped with reads. Allocation time includes draft allocations. The fields overlap and should not be summed.

### Long prompt processing on the RX 7900 XTX

The automatic server profile on the verified 24 GiB card uses two independent switches. Set them in PowerShell before launching the router or server.

- Qwen4 on the RX 7900 XTX uses up to 512 prompt rows and wave32 GQA scores (64+ rows, 256+ cumulative positions). Allow 864 MiB of extra workspace in the budget. Set both `QWEN4_GEMM_PREFILL=0` and `QWEN4_PREFILL_V2=0` to restore the 128-row fast path. Setting either variable overrides the automatic pair. For manual selection use `wide` and `1`, respectively. `QWEN4_GEMM_MAX=256` limits manual widening.
- On the RX 7900 XTX automatic wide Prefill path, Qwen4 uses 16-row tiles for HC, PLE, Indexer, router and Q8_0/Q6_K projections from 64 rows. Set `QWEN4_PREFILL_B3=0` to restore B-2, `1` for eight-row HC/PLE/router or `16` for the full set. Rebuild with `--only qwen4-batch`, verify all targets with `--verify`, then run `cargo build --release --locked`.
- B-3b used integer WMMA for HC Up from 64 rows and DeltaNet QZ from 256 rows. With GQA V3 and shared fast off, use `hc`, `qz`, or `1` for those individual or combined trials.
- For Qwen4 experiments, `QWEN4_INT8_WMMA=exact` selects the earlier B-3b dense path on the RX 7900 XTX. `full` keeps integer dot products exact but changes FP32 summation order. It can change expert routing and output. Use `full-qz`, `full-delta`, `full-hc`, `full-gqa`, or the pair variants `full-dh`, `full-dg`, `full-hg` for diagnosis only.
- Qwen4 experimental wide Prefill on the RX 7900 XTX (B-3c alternatives). `QWEN4_GQA_V3=score` shares keys across four heads from 64 rows and 256 total positions. `value` shares values across two heads from 64 rows. `1` enables both. With eight-row expert grouping, `QWEN4_MOE_TILE16=iq3s` uses full 16-row tiles for IQ3_S from 256 rows, while `1` tests all routed types from 64 rows. Use `value` and `iq3s` together for the B-3c trial or set both to `0` to revert. Rebuild with `--only qwen4-batch`, check all targets with `--verify`, then run `cargo build --release --locked`.
- Qwen4 B-4a on RX 7900 XTX (earlier options, Prefill ≥64 rows). `QWEN4_GQA_V3=sparse` skips unselected complete pools from 2,052 positions. `value-sparse` adds two-head V sharing. Set `QWEN4_SHARED_FAST=1` independently for the shared Q8_0 expert. Set both switches to `0` to restore B-3b. Rebuild `qwen4-batch`, verify all five targets, then run `cargo build --release --locked`.
- Qwen4 B-4c on RX 7900 XTX. Enabled automatically. `QWEN4_INT8_WMMA=exact-v3` uses ordered QZ from 192 rows and long K dot4 from 64 rows (HC from 256). Use `exact-v3-qz` or `exact-v3-q8` for one group. `QWEN4_MOE_DOWN_FAST=1` pairs two full tiles for IQ3_S Down only. Restore B-4b with `QWEN4_INT8_WMMA=exact-v2` and `QWEN4_MOE_DOWN_FAST=0`. Rebuild with `--only qwen4-int8 qwen4-batch`, run `--verify`, then `cargo build --release --locked`.
- RX 7900 XTX Qwen4 Prefill, B-4b. `QWEN4_GQA_V3=sparse-v` combines sparse scores with branchless two-head V sharing. `QWEN4_SHARED_FAST=1` uses pair8 Gate/Up and ordered integer WMMA Down. `QWEN4_INT8_WMMA=exact-v2` accelerates QZ and attention Q from 64 rows and HC Up from 128. Use `exact-v2-qz` or `exact-v2-q8` for separate trials. For B-3b set the three switches, in order, to `0`, `0`, `exact`. For B-3a use `0` for all three. Rebuild with `--only qwen4-int8`, run `--verify`, then `cargo build --release --locked`.
- Qwen4 on the RX 7900 XTX shares integer expert weights across up to eight rows for prompts processed in batches of 64 or more. Set `QWEN4_MOE_GROUPED=0` for the previous pairs, `1` for eight rows or `4` for diagnostics. Rebuild with `--only qwen4-batch qwen4-mtp` before rebuilding Rust.
- FP16 dense GEMM remains experimental on gfx1100. `QWEN4_GEMM_PREFILL=1` can change answers and repeat tool results. Diagnostic subsets are `hc`, `delta`, `attn` and two-way combinations in that order joined by `+`. To rebuild the helper, use the HIP command below with `--only qwen4-gemm`, verify all targets and run `cargo build --release --locked`.
- 27B Dense long prefill uses native HIP WMMA with FP16 weight stripes by default on the RX 7900 XTX. Set `QWEN35_GEMM_PREFILL=0` before starting the server to restore the original path, or `=1` to request GEMM on gfx1100. Requires standard prepacked inputs and batched GQA. Only chunks of 192–512 tokens use GEMM. Small chunks, decode and draft verification keep their original paths. Allow about 0.33 GiB extra scratch plus draft features. FP16 rounding can change generated tokens. To rebuild, use the HIP command below with `--only rdna3-fp16-gemm`, verify all targets, then run `cargo build --release --locked`.
- OmegaHIP enables `QWEN35_ATTN_PREFILL_V2=1` by default on the RX 7900 XTX for 27B Dense GEMM prefill (192–512 rows). It uses wave32 scores and grouped GQA tails. Use `tail` for grouped tails alone or `0` to restore the previous path. Short follow-ups can be slower after long prompts. Rebuild with `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen38` → `cargo build --release --locked`
- On the RX 7900 XTX, OmegaHIP enables `QWEN35_DECODE_FAST=1` for 27B Dense single-token decoding. Set `0` before starting the server to restore the original path. Use `controls` or `wg` to isolate DeltaNet control fusion or GEMV workgroup sizing. Rebuild the same `qwen38` module and release binary as above.
- On RX 7900 XTX, set `QWEN35_DECODE_ATTN_V2=1` before startup to test wave32 attention scores for 27B Dense single-token decoding. Unset or `0` keeps the default path. Rebuild as above.
- On RX 7900 XTX, the following Qwen4 options default to 1: `QWEN4_DECODE_FAST` (single-token fusion and GPU argmax), `QWEN4_MTP_VERIFY_FAST` (verification fusion), and `QWEN4_MTP_CALIBRATED` (fallback timing). Optional `QWEN4_MTP_ADAPTIVE=1` overrides the fixed width with widths 2–4 when the prefill buffer is available (batch ≥192). Set all four to `0` before launch to restore the previous paths. Rebuild using the HIP and Cargo commands above.
- On RX 7900 XTX, `QWEN4_DECODE_FUSED` combines residual and router operations. `QWEN4_DECODE_GRAPH` and `QWEN4_MTP_VERIFY_GRAPH` replay greedy single-token and two-token verification steps for requests of at least 16 tokens. Each defaults to `0`. Set all three to `0` for the previous path or to `1` to enable them. Rebuild with `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen4-mtp` then `cargo build --release --locked`.
- RX 7900 XTX Qwen4 Prefill uses `QWEN4_MOE_WMMA_EXPS` (default `1`). Set `1` or `all` for all five (`gu_iq3xxs,gu_iq3s,gu_iq4xs,down_iq4xs,down_q4k`, with `gu_iq3xxs`/`gu_iq3s` gated to chunks `m >= 256`), `0` to disable these extensions, or supply a comma-separated list. IQ3_S Down remains controlled by `QWEN4_MOE_DOWN_FAST`. Rebuild with `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen4-batch` → `cargo build --release --locked`
- RX 7900 XTX Qwen4 Decode (width 1 and width 2 MTP verification) enables `QWEN4_DECODE_BW=1` (`moe,dense,small`) by default with exact FP32 reduction order and 0 B extra global workspace. Set `QWEN4_DECODE_BW=0` to restore the Phase 5-B baseline decode path, or pass a comma-separated subset of `moe,hc,dense,small` / `all` for diagnostics. Rebuild with `python -B tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen4-forward qwen4-batch qwen4-mtp` → `--verify` → `cargo build --release --locked`
- 27B Dense prefill (full 64-token chunks only): `QWEN35_PREFILL_V2=1` (off by default) reuses Q4_K/Q5_K/IQ4_XS weights across four tiles on gfx1100. `QWEN35_Q3K_MIXER=1` uses the Q3_K FFN kernel for DeltaNet Gate and full Q with Q3_K_M. This mixer is automatic on the RX 7900 XTX only. Set `QWEN35_Q3K_MIXER=0` to disable it. Both require prepacking and WMMA. Set both to `0` to restore the baseline. Rebuild `qwen38` for all five targets with the HIP build command below before rebuilding Rust.
- `$env:QWEN38_PREFILL_FAST="0"` disables activation prepacking. Qwen3.8 retains the existing FP16 WMMA shapes and FP32 accumulation. Wide projections share converted Q8 inputs across output rows. Gate and Up reuse the same conversion.
- `QWEN4_EXPERT_TRACE=1` adds diagnostic readbacks. Disable it when timing. Rebuild and verify `python -B tools/build_hip_targets.py --only qwen4-score` → `python -B tools/build_hip_targets.py --verify` → `cargo build --release --locked`
- `$env:QWEN4_PREFILL_FAST="0"` restores width 64 and the original value reads. The fast path bounds the expert pair grid and reads time-adjacent V pairs. Explicit `QWEN4_PREFILL_BATCH=32` or `64` disables widening. The authoritative KV layout and the MTP verifier stay independent of this optimization.
- Qwen4 supports `--ctx 2..131072` (default `4096`). Contexts above 4,096 automatically switch to compact sparse QSA (`qsa_score_stride`, 1,024-word `qsa_select_compact`, and 4-head KV-sharing `qsa_gqa_*_compact` with a fixed 64 MiB score buffer; opt-in at 4,096 via `QWEN4_SPARSE_COMPACT=1`) and compact 2 MiB inline MTP staging (`hc_stage`), peaking at `18.40 GiB` (32K) / `19.22 GiB` (64K) / `20.88 GiB` (128K) VRAM with MTP enabled.
- `QWEN4_DECODE_BW=1` (default on RX 7900 XTX) includes bit-exact width-2/3/4 weight-sharing kernels (`q4_bw_q6_m2/m3/m4`, `q4_bw_q8_m2/m3/m4`, `q4_bw_hc_down_m2/m3/m4`) for MTP verification, `Draft::step` high-bandwidth projections, and speculative sampling for `temperature > 0` and `0 < top_p < 1` (`QWEN4_MTP_SAMPLE=0` disables non-greedy MTP; `QWEN4_DECODE_BW=0` restores the previous decode path).
- `QWEN4_MOE_DEDUP=1` (default on RX 7900 XTX with `QWEN4_DECODE_BW!=0`) enables bit-exact width-2/3/4 Q8 pair/router weight-sharing (`q4_bw_q8_pair_m2/m3/m4`, `q4_bw_router_m2/m3/m4`) across all Qwen4 models and zero-gather/scatter pair-dedup MoE (`q4_bw_moe_dedup_small`, `q4_bw_moe_gu_dedup_*`, `q4_bw_moe_down_*_dedup`) on IQ3 formats (`QWEN4_MOE_DEDUP=0` disables; `pair`/`moe` for diagnostics). Rebuild with `--only qwen4-mtp` → `--verify` → `cargo build --release --locked`.
- `QWEN4_PREFIX_SLOTS=4` / `QWEN4_PREFIX_RAM_MIB=2048` (defaults, +0 B GPU VRAM) enable Qwen4 multi-slot Host RAM prefix parking across interleaved Open WebUI utility requests (`QWEN4_PREFIX_SLOTS=1` restores single-slot mode). Long-context QSA uses bit-exact 4-token tiled `qsa_score_stride` and 11-bit MSB LDS compaction `qsa_select_compact` (rebuild with `--only qwen4-forward qwen4-batch qwen4-mtp` → `--verify` → `cargo build --release --locked`).
- `QWEN4_PREFILL_V4=1` (default on RX 7900 XTX) enables bit-exact Phase 4-B prefill optimizations: ordered INT8 WMMA for `Q5_K` `attn_qkv_gate` (`i8_v2_qz_q5k`) and `Q6_K` `hc_up` (`i8_v2_hc_q6k`), unpadded MoE WMMA tiling (`moe_tiles_wmma` + `down_q4k_v2` + `*_v2`), 8-head DPP/LDS compact QSA GQA (`qsa_gqa_scores_compact_v2` / `qsa_gqa_values_compact_v2`), and token-parallel DeltaNet Conv1D (`q4_gdn_conv_parallel`). Set `QWEN4_PREFILL_V4=0` to revert to the previous exact prefill path. Rebuild with `--only qwen4-int8 qwen4-batch` → `--verify` → `cargo build --release --locked`.
- `QWEN4_PREFILL_FAST_WMMA=1` enables optional WMMA projections, Split-KV QSA FlashAttention-2 (`QWEN4_QSA_FLASH_V2=0` disables), Chunk-wise WY DeltaNet (`QWEN4_GDN_WY=0` disables), double-buffered 64×128 INT8 WMMA and fused shared-expert Gate+Up+SiLU (`QWEN4_FULL128=0` disables), and adaptive `width=1024` when VRAM budget allows (`QWEN4_AUTO_W1024=0` disables) on gfx1100. Direct MoE down merge (`QWEN4_DIRECT_MERGE=0` disables) and bit-exact fused Gate+Up (`QWEN4_EXACT_GU_FUSED=0` disables) are enabled by default for exact prefill. Keep `QWEN4_PREFILL_FAST_WMMA` off by default for reference comparisons.
- **v0.1.7 bit-exact runtime & decode optimizations (default ON on RX 7900 XTX, +0 B permanent VRAM)**:
  - `OMEGA_PINNED_KV=1` / `OMEGA_PINNED_KV_MIB=512` enable direct pinned-slab Host↔GPU DMA transfers (with LRU demotion to pageable RAM) for Qwen4 and all `qwen35` models (Qwen3.8 / 3.6 / 3.5-27B / 9B), double-buffered pinned DMA staging for Muse Glimmer 1.5, and unified Tier-3 NVMe `.okv` persistence across all 6 native HIP engines (`OMEGA_PINNED_KV=0` reverts to pageable sync copies).
  - `QWEN4_VERIFY_GRAPH=1` replays Qwen4 MTP (`m=2,3,4`) and DFlash 2 (`m=2,3,4,8`) verification inside a single HIP Graph (explicit `QWEN4_VERIFY_GRAPH=0` disables all verify graphs regardless of legacy `QWEN4_MTP_VERIFY_GRAPH`); `MUSE_VERIFY_GRAPH=1` (default ON on RX 7900 XTX, `=0` to revert) replays Muse Glimmer 1.5 DFlash 2 verification inside a single HIP Graph with fused post-norm + Tile-16 Q8 packing (+1.8%–+2.9%, 16/16 SHA-256 bit-exact); `MUSE_PINNED_PARAMS=1` removes per-step synchronous parameter copies in Muse Glimmer 1.5 (set to `0` to revert).
  - `QWEN35_MOE_FAST=1` enables the bit-exact `qwen35-moe-fast` decode kernels for `Qwen3.6-35B-A3B` (LDS-cached coalesced Wave32 `Q8_0` + `uint4` LDS copy + 32-bit `Q6_K` loads, parallel DeltaNet control rows, parallel Top-8 selection, and 96-CU-balanced `out_proj`/`down`, lifting decode from `131` to `183 tok/s` with 100% SHA-256 identity). Set `QWEN35_MOE_FAST=0` to restore the previous `qwen35` decode path. Rebuild with `python -X utf8 tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen35-moe-fast`, verify all 700 targets with `--verify`, then run `cargo build --release --locked`.
  - `QWEN38_U32_FAST=1` enables bit-exact 32-bit unaligned loads, Wave-per-row `Q6_K`/`Q8_0`/`vocab_proj`, hoisted `Q4_K`/`Q5_K`/`Q3_K` loads, 64-bit `IQ4_XS` loads, fused `M=1` FFN `gate+up+SwiGLU` (plus CU-aligned direct `Q8ActBlock` pack on 9B), multi-projection `qkv+gate` / `Q+K+V` input-sharing GEMV, and fused 9B DeltaNet controls in `qwen38` for Dense models (`Qwen3.5-9B-Q4_K_M` +9.2%–+9.3% / `108.0 tok/s`, `Qwen3.8-27B` +2.1%–+2.3% / `43.7 tok/s`, `Qwen3.5-27B-Q3_K_M` +1.4%–+1.6% / `50.5 tok/s`, 36/36 SHA-256 identical). Set `QWEN38_U32_FAST=0` to revert; rebuild with `--only qwen38` → `--verify` → `cargo build --release --locked`.
  - `QWEN35_GEMM_PREFILL=1` (default ON on RX 7900 XTX for 9B and 27B Dense models; `=0` to restore the exact non-WMMA prefill path) uses `rdna3-fp16-gemm` with default `QWEN35_GEMM_TILE=128` (`=64` fallback), MALL-resident 64 MiB weight tiling (`QWEN35_GEMM_B_MIB=64`), fused residual-add / SwiGLU epilogues, and `Q6_K` support, boosting 3,982-token prefill to `2,196 tok/s` (+75.2% on `Qwen3.5-9B`, SHA-256 identical to OFF), `616 tok/s` (+39.6% on `Qwen3.8-27B`, SHA-256 identical to OFF), and `680 tok/s` (+51.6% on `Qwen3.5-27B-Q3_K_M`). Opt-in `QWEN35_MOE_GEMM=1` enables the same WMMA prefill path for `Qwen3.6-35B-A3B` (`902 → 1,607 tok/s`, +78.2%, `-1.94 s`). Note: all decode paths remain 100% SHA-256 bit-exact; FP16 WMMA prefill is a fast prefill path where FP16 rounding can change tokens on some models (`QWEN35_GEMM_PREFILL=0` restores exact prefill). Rebuild with `--only rdna3-fp16-gemm` → `--verify` → `cargo build --release --locked`.
  - **Qwen4-35B-A3B DFlash 2 Phase 19–20 bit-exact decode stack (default ON on RX 7900 XTX, 32/32 runs matched the first 12 hex digits of the M1 output SHA-256)**: Phase 19 (`C=1..4` MoE deduplication, 0-ULP LDS-cached fused `q4_bw_q6_argmax_m{2,3,4,8}` + `q4_bw_argmax_batch_pass2`, wave32 `df.inject`, `PinnedBox` async I/O + multi-width verify HIP Graphs) stacked with Phase 20 (`QWEN4_PHASE20=0` disables all 12 Phase 20 passes at once, individually overridable via `QWEN4_P20_*=0|1`): `S^(0)` DeltaNet journal + 30-layer single-launch `float4` replay restore (`q4_gdn_state_step_s0` / `q4_gdn_restore_all`), batched output-head HC (`q4_bw_hc_head_mix_pack`), `m=8` LDS `Q6_K` (`q4_bw_q6_lds_m8`), verify `hc_add_norm_pack` fusion, fused router+shared Gate/Up + single-WG Top-8/dedup (`q4_bw_router_shared_gu_m*` / `q4_router_select_dedup`), pinned `read_ids`, `float4`-vectorized `q4_merge_add_norm_pack`, fused routed+shared MoE Down (`IQ4_XS`/`IQ3_S`/`Q4_K`), 96-CU-wide `q4_bw_hc_up_mix_q6_wide`, 5-layer batched `df.inject` (`draft_inject_5L_kv_*` / `draft_kv_norm_rope_store_5L`), fused Q+K RoPE / `conv+res+rms`, and coalesced 4-lane/block low-VGPR `sudot4` draft kernels (`draft_conv_pack_q8` / `draft_{qkv,gu_silu,mm}_cs_q8_m8`). Rebuild with `--only dflash` and `--only qwen4-mtp` → `--verify` → `cargo build --release --locked`.

Use `"1"` to explicitly enable either path. Existing WMMA eligibility checks still apply. RDNA4 uses the non-WMMA path. To rebuild the changed modules run `python tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen38 qwen4-forward qwen4-batch qwen4-mtp`, repeat with `--verify` and without `--only` or module names, then run `cargo build --release --locked`.

### Qwen4 built-in MTP

On RX 7900 XTX, eligible greedy requests start at width 2 and can move to 3 or 4. Set `QWEN4_MTP_ADAPTIVE=0` for fixed width. Non-greedy requests use width 2 when eligible (`0 < top_p < 1`). With `top_p=1`, sampling runs without speculation. If the GPU candidate set cannot certify the nucleus, sampling reads the full vocabulary. Set `QWEN4_MTP_SAMPLE=0` to disable speculation for sampling. A shared seed does not guarantee identical text across decoding methods. A short output budget can bypass history construction. Low acceptance or slow verification can switch generation back to the 40-layer path. Draft memory remains allocated until unload.

Set `$env:QWEN4_MTP="0"` in PowerShell before starting OmegaHIP to avoid the extra load and memory, or use `"1"` for explicit opt-in. Other GPUs are unverified. For testing, `QWEN4_MTP_WIDTH` accepts 2, 3 or 4 and `QWEN4_MTP_FALLBACK=0` disables both automatic guards. `QWEN4_MTP_SCALAR_HISTORY=1` selects the sequential reference in the diagnostic CLI only.

On the RX 7900 XTX, eight CLI workloads (452 output tokens, same executable, ABBA, two runs per condition) took 4.185 → 3.401 s for decode and 18.081 → 17.336 s including prefill. Observed peak dedicated memory was 16.17 → 16.93 GiB. Startup took an extra 0.83 s, excluded from the generation timings.

Rebuild using `cargo build --release --locked`. If changing the MTP kernel, first run `python tools/build_hip_targets.py --rocm <ROCm> --ggml <ggml-src> --nvfp4 <nvfp4-src> --only qwen4-mtp`.

### Qwen4 DFlash 2

Place a Qwen4 DFlash 2 draft GGUF (`Q8_0`, `Q6_K`, or `Q4_K_M`, e.g. `Qwen4-35B-A3B-DFlash2-Q8_0.gguf`) in the model directory (or pass `--draft <path>` / `QWEN4_DFLASH_GGUF=<path>`) to replace built-in MTP with DFlash 2 (saving 120–337 MiB VRAM on RX 7900 XTX). Adaptive 3-tier width (`3 / 4 / 8`) is enabled by default for greedy decoding and for positive-temperature nucleus sampling (`temperature > 0, 0 < top_p <= 1`, 0-TVD exact). Set `QWEN4_DFLASH_SAMPLE=0` to disable DFlash 2 speculation at `temperature > 0`. Rollback switches: `QWEN4_PHASE20=0` (disables all 12 Phase 20 passes; per-feature `QWEN4_P20_*=0`), `QWEN4_HEAD_ARGMAX_FUSED=0`, `QWEN4_DFLASH_INJECT_FAST=0`, `QWEN4_DFLASH_PINNED_IO=0`, `QWEN4_DFLASH_VERIFY_GRAPH=0`. Rebuild with `cargo build --release --locked` (or `--only dflash` / `--only qwen4-mtp` → `--verify` if changing HIP kernels).

Phase 20 requires a verified RX 7900 XTX. `QWEN4_PHASE20=0` overrides individual Phase 20 switches. If pinned host allocation fails, the affected transfers use synchronous copies.

Phase 24 (`QWEN4_PHASE24=1`, default ON on verified RX 7900 XTX; `QWEN4_PHASE24=0` disables all Phase 24 passes at once, individually overridable via `QWEN4_P24_GDN_LAZY`, `QWEN4_P24_SPLIT_ELIM`, `QWEN4_P24_VERIFY_KERNELS`, `QWEN4_P24_DRAFT_FAST`, and `QWEN4_COUPLED_SAMPLE`) adds zero-restore lazy deferred GDN/PLE commits (`restores = 0`), hoisted `Q5_K`/`Q4_K` & 96-CU wide `Q8_0` HC up+mix+pack, fused DFlash 2 `Q6_K` vocab+TopK (`draft_q6_vocab_topk_m{2,3,7}`), and direct M1-coupled positive-temperature GPU sampling inside Verify+Sample HIP Graphs (warmed-up greedy ABBA: `+2.45%–+3.63%` across `gen_512`/`ja_256`/`code_256` and `num_96` steady-state `+1.09%` on `IQ4_XS` / `-0.17%` on `IQ3_XXS` at `~521 tok/s`, with `231,930,880` FP32 logits 0-bit exact; positive-temperature 4-way seeded token exact across all tested settings, with ABBA gains varying by condition—`T=1.0/p=1.0` `+12.02%–+32.31%`, `T=1.0/p=0.95` `+8.43%–+13.06%`, and `T=0.7/p=0.95` `+8.83%` initial vs `+3.07%` mean / `-0.22%` reverse on recheck). Rebuild with `--only qwen4-mtp dflash` → `--verify` → `cargo build --release --locked`.

Phase 26-B (`QWEN4_PHASE26B=1`, default ON on verified RX 7900 XTX, `0.0 MiB` extra VRAM; `QWEN4_PHASE26B=0` disables all Phase 26-B passes at once) adds 2-branch 0-bit exact speculative tree verification (`m=4` `1+2+1` and `m=8` `1+4+3` Verify HIP Graphs with GDN `S^(1)` stash, 7 position-canonical `*_split` QSA kernels, and non-overlapping Branch-B compaction; `QWEN4_P26B_TREE=1`, `QWEN4_P26B_TREE_MARGIN=0.015`), deterministic draft-confidence adaptive width selection (`QWEN4_P26B_CONF_WIDTH=1`), and an opt-in linear-time Suffix Automaton (`QWEN4_P26B_SAM=1`, off by default, `QWEN4_P26B_SAM_BYPASS=12`). Verified 0-bit exact across `463,861,760` full-vocab FP32 logits (`0` bit diffs, `max_abs=0.0`, 26 Branch-B wins audited) and 84/84 ABBA runs (`20,736` tokens), lifting 7-task official DFlash 2 decode by `+4.57%` (`266.28 → 278.44 tok/s`, `-0.2822 s`, all 7/7 tasks and 14/14 ABBA pairs faster; `ja_256 +7.26%`, `code_256 +4.69%`, `gen_512 +4.47%`) and 4-model equal blend (`25/25/25/25`) to `282.20 tok/s` (`+3.50%` over blend OFF / `+5.98%` cumulative over official OFF). Rebuild with `--only dflash qwen4-mtp` → `--verify` → `cargo build --release --locked`.

Phase 26-D (`QWEN4_PHASE26D=1`, default ON on verified RX 7900 XTX, `0.0 MiB` extra resident VRAM; `QWEN4_PHASE26D=0` disables all Phase 26-D passes at once) eliminates per-round SDMA transfers (`5 → 0 SDMA/rd`) and driver `hipStreamSynchronize` waits via a 16 KiB coherent mapped host mailbox on the existing single stream, combining a warp-parallel fused `Inject+Propose` graph (`draft_init_p26d`, `draft_walk_tree_p26d`) with zero-SDMA Verify graphs (`q4_p26d_load_stage`, `ple_unpack_coherent`, `q4_p26d_publish_ids`). Default `QWEN4_P26D_MODE=auto` (`auto|split|fused`, `QWEN4_P26D_TAP_COPY=0`) uses zero-SDMA `split` under adaptive width to preserve 100% of Phase 26-B `CONF_WIDTH` + 2-branch tree without mid-graph PCIe polling, and selects single-stream 1-fused graphs when width is locked. Verified 0-bit exact across `463,861,760` full-vocab FP32 logits (`0` bit diffs, `max_abs=0.0`, 326/326 audited `df` rounds active, 156 tree rounds / 26 Branch-B wins) and 56/56 ABBA runs (`13,824` tokens), lifting 7-task official DFlash 2 decode to `281.17 tok/s` (`277.65 → 281.17`, `+1.27%`, `-0.0777 s`, all 7/7 tasks and 14/14 ABBA pairs faster) and 4-model equal blend to `285.49 tok/s` (`282.24 → 285.49`, `+1.15%`, `-0.0694 s`, all 14/14 pairs faster; `code_256` `338.05`, `ja_256` `262.00`, `+7.21%` cumulative over Phase 26-B OFF official). Rebuild with `--only qwen4-ple dflash qwen4-mtp` → `--verify` → `cargo build --release --locked`.

On the RX 7900 XTX, Track E7 is automatic for standard Block-32 verification with Qwen4-35B-A3B UD-IQ4_XS and the five-layer Q4_K_M DFlash 2 draft. It shares weights across verification tokens and adapts the number of draft candidates. Normal generation and long prompt processing keep their existing paths. Set `QWEN4_E7=0` before startup to revert to E6 while keeping Block-32. To isolate changes, set individual `QWEN4_E7_` switches (`HC`, `H8`, `UP`, `Q8`, `Q8_WIDE`, `PROPOSE`) to `0`. Rebuild `qwen4-mtp` with `tools/build_hip_targets.py --only qwen4-mtp` and the SDK paths above, run the same script with `--verify` in place of `--only qwen4-mtp`, then run `cargo build --release --locked`.

Optional Windows WDDM low-latency wait (`OMEGA_HIP_WAIT_MODE=driver|spin|adaptive`, default `driver`; `adaptive` recommended opt-in) copies small u32 readbacks directly into mapped pinned host memory on the compute queue (`omega_copy_u32_and_signal` in `decode-gpu-sample`, `0 B` extra VRAM, automatic fallback to `hipStreamSynchronize` on timeout or unsupported devices), improving all 5 Qwen4 DFlash 2 tasks in both ABBA orders (`+0.11%–+0.51%`, `-19–59 µs/rd`, 40/40 runs M1 token-ID exact). Rebuild with `--only decode-gpu-sample` → `--verify` → `cargo build --release --locked`.

Universal standard Transformer backend (`StdTransformer`, `std-transformer` + `compat-quant` 5-ISA modules; rollback switches `STD_FAST_KERNELS=0|1` and `STD_HIP_GRAPH=0|1`, both default `1`) covers 11 additional GGUF architectures (`llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss`, and `deepseek2` with both Absorbed MLA and Legacy Unabsorbed MLA + DeepSeek MoE, bringing total support to **16 architectures · 20 quantization formats** including `MXFP4` and 8 `sudot4` fast formats). Rebuild with `--only compat-quant std-transformer` → `--verify` → `cargo build --release --locked`.

**Developer regression test** (PowerShell 7, MSVC, ROCm, Python 3.10+ with NumPy). Set the SDK root, ggml header directory, HIP bin directory, first shards for both quantizations and Q8_0 draft below. Use a fresh output path. The isolated gfx1100 test build compares committed FP32 logits against greedy M1. The regular release checks IDs and stop reasons with defaults and rollback.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
cargo build --release --locked
python -B -X utf8 tools/build_qwen4_logits_test.py --rocm $rocm --ggml $ggml --out target/p20-logits
./tools/test_qwen4_logits.ps1 -RuntimeBin $hipBin -IQ4Shard1 $iq4 -IQ3Shard1 $iq3 -Draft $draft -Release target/release/omega-hip.exe -Out target/q4-check.json
```


We also verified loading and a first response with Qwen3.6-35B-A3B on the auto router.

OmegaHIP is licensed under MIT OR Apache-2.0. See [LICENSE-MIT](LICENSE-MIT) and [LICENSE-APACHE](LICENSE-APACHE). See `NOTICE.ja.txt` and `licenses/` in the ZIP. Models and external runtimes have separate terms.

</details>

<!-- github-banner -->
<details>
<summary>Previous release highlights</summary>

![Seven updates in OmegaHIP v0.1.2 for Radeon, from automatic setup to faster model switching](docs/images/OmegaHIP-v0.1.2-seven-social-en.png)

[**View all seven updates** · PNG 1800 × 3160](docs/images/OmegaHIP-v0.1.2-seven-en.png)

Qwen4 decode rates cover 444 tokens across eight tasks, excluding the first token of each response.

</details>
<!-- /github-banner -->

<!-- source-only -->
## Development

[Build, test and benchmark](CONTRIBUTING.md) · [Notices](release/v1/NOTICE.ja.txt)
