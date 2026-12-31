[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · **English (Australia)**

# OmegaHIP

**Run local AI on AMD Radeon for Windows and ask questions about images and documents.**

The native HIP engine includes a chat interface in 10 languages. You don't need to install Python or the ROCm SDK.

> **32K prompt processing · Standard 3334 token/s · Fast 5008 token/s**<br>
> Qwen4-35B-A3B UD-IQ4_XS · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`
>
> In a Qwen4 restart test, restoring 25,203 tokens from NVMe let OmegaHIP finish a follow-up answer in **0.416 seconds**.

**[Download for Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)** · [Release notes · v0.1.8](release/v1/RELEASE_NOTES.en-AU.md)

<!-- github-banner -->
![OmegaHIP v0.1.8 for AMD Radeon on Windows](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-en-AU.png)
<!-- /github-banner -->

## Get started

1. Install a compatible AMD driver and the Microsoft Visual C++ x64 runtime. Download the ZIP and its checksum file. Verify the SHA-256 before extracting the archive.
2. Open PowerShell in the extracted folder. Review the plan, then confirm the runtime installation.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Place the GGUF in `models/`. Qwen4 needs both parts of the same quantisation. For images and scanned PDFs, add the matching `mmproj`.
4. Double-click `start-webui.bat` and select a model in the browser. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

<!-- github-banner -->
<details>
<summary>Features and getting started in four steps</summary>

![Features and getting started in four steps](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-en-AU.png)

</details>
<!-- /github-banner -->

## Choose a model

Start with Qwen3.5-9B for lower VRAM use. For coding and long conversations, try Qwen4. All seven models support images.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Measured performance · RX 7900 XTX 24 GiB

<!-- github-banner -->
![Qwen4 generates Python at 334.2 tok/s. For 32K prompts, Qwen4 processes 3,334 and 5,008 tok/s and Muse 790 and 1,397 tok/s in Standard and Fast modes.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-en-AU.png)
<!-- /github-banner -->

**32K prompt processing · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| Model | Standard | Fast |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Input tokens per second, averaged over two runs on the E7 benchmark build. Each prompt contained 32,768 tokens. No draft or KV reuse.

Start with Standard. For long documents, try Fast in the chat input bar. Fast changes rounding and can change the answer.

Qwen4 and Muse can reuse common prompt prefixes in RAM when the cache budget allows. Compatible clients can send JSON or stream events through `POST /v1/messages`.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**Model switching** · v0.1.5 · median across 110 directions · **4.96 s**

Hardware testing covers the RX 7900 XTX only. FP16 WMMA image processing can change OCR results and answers.

Full guide · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
<details>
<summary>Custom HIP kernels and bit-for-bit verification of 120,931,840 FP32 logits on Qwen4</summary>

![Custom HIP kernels and bit-for-bit verification of 120,931,840 FP32 logits on Qwen4](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-en-AU.png)

</details>
<!-- /github-banner -->

## Release history

| Version | What changed |
|---|---|
| **[v0.1.8](release/v1/RELEASE_NOTES.en-AU.md)** | Faster long prompts for Qwen4 and Muse, shared prefix caching and the Anthropic Messages API |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | Faster Qwen4 DFlash 2 decode, three-tier KV cache and Inkling tool calls with images |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | Image and document input, persistent NVMe cache and a 10-language chat UI |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 DFlash 2, more 4-bit formats and Open WebUI integration |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 and a choice of Standard or Fast prompt processing |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Adaptive MTP and faster long prompts for Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM checks, setup guidance and tool calling for four Qwen models |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Separate controls for stopping generation, unloading a model and shutting down |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Local GGUF chat, automatic model routing and an OpenAI-compatible API |
