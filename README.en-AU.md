[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · **English (Australia)**

# OmegaHIP

**Run local AI on AMD Radeon for Windows and ask questions about images and documents.**

The native HIP engine includes a chat interface in 10 languages. You don't need to install Python or the ROCm SDK.

> **Code generation 276.84 tok/s**　·　**General writing 160.10 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0
>
> In a Qwen4 restart test, restoring 25,203 tokens from NVMe let OmegaHIP finish a follow-up answer in **0.416 seconds**.

**[Download for Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6)** · [Release notes · v0.1.6](release/v1/RELEASE_NOTES.en-AU.md)

## Get started

1. Install a compatible AMD driver and the Microsoft Visual C++ x64 runtime. Download the ZIP and its checksum file. Verify the SHA-256 before extracting the archive.
2. Open PowerShell in the extracted folder. Review the plan, then confirm the runtime installation.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Place the GGUF in `models/`. Qwen4 needs both parts of the same quantisation. For images and scanned PDFs, add the matching `mmproj`.
4. Double-click `start-webui.bat` and select a model in the browser. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

## Choose a model

Start with Qwen3.5-9B for lower VRAM use. For coding and long conversations, try Qwen4. All seven models support images.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Measured performance · RX 7900 XTX 24 GiB

**Qwen4-35B-A3B** · UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

| Task | Result |
|---|---:|
| General writing (511 tokens) | **160.10 tok/s** |
| Code generation (255 tokens) | **276.84 tok/s** |

**Vision Bench 1** · 7 × 250 · **1644 / 1750**<br>
**Model switching** · v0.1.5 · median across 110 directions · **4.96 s**

Hardware testing covers the RX 7900 XTX only. FP16 WMMA image processing can change OCR results and answers.

Full guide · [English](README.md) · [日本語](README.ja.md)

## Release history

| Version | What changed |
|---|---|
| **[v0.1.6](release/v1/RELEASE_NOTES.en-AU.md)** | Image and document input, persistent NVMe cache and a 10-language chat UI |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 DFlash 2, more 4-bit formats and Open WebUI integration |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 and a choice of Standard or Fast prompt processing |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Adaptive MTP and faster long prompts for Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM checks, setup guidance and tool calling for four Qwen models |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Separate controls for stopping generation, unloading a model and shutting down |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Local GGUF chat, automatic model routing and an OpenAI-compatible API |
