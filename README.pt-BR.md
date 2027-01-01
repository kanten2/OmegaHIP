[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · **Português (Brasil)** · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**IA local para AMD Radeon no Windows: 16 arquiteturas · 20 quantizações, imagens e documentos.**

> **16 arquiteturas · 20 formatos GGML · RX 7900 XTX 24 GiB**<br>
> `StdTransformer` Fast+Graph (`92.7–215.0 tok/s`) · 4K–16K Prefill up to **11.05×** (`-467.4 s`) · Turn-2 Prefix Reuse up to **24.14×**

A compatibilidade depende do tipo e das dimensões dos tensores. Verifique cada GGUF antes de carregar. O processamento rápido pode alterar o texto gerado. `omega-hip.exe inspect-compat <model.gguf>`

**[Baixar para Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.9)** · [Notas da v0.1.9](release/v1/RELEASE_NOTES.pt-BR.md)

<!-- github-banner -->
![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-pt-BR.png)
<!-- /github-banner -->

## Primeiros passos

1. Download `omega-hip-v0.1.9-windows-x64.zip` and `.zip.sha256`, verify the SHA-256 checksum, then extract to a new folder.
2. Run `.\omega-hip.exe setup --dry-run` and `.\omega-hip.exe setup --apply` in PowerShell.
3. Place GGUF files in `models/` (check with `.\omega-hip.exe inspect-compat models\<file>.gguf`).
4. Double-click `start-webui.bat` and open [http://127.0.0.1:19488/](http://127.0.0.1:19488/).

<!-- github-banner -->
<details>
<summary>Primeiros passos (4 steps)</summary>

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-pt-BR.png)

</details>
<!-- /github-banner -->

## Escolha do modelo

**5 Flagship Engines**: Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Qwen3.8-27B · Qwen3.6-35B-A3B · Qwen3.5-9B / 27B · Inkling 2 Mini<br>
**11 Universal `StdTransformer` Architectures (All 20 GGML Quantizations)**: `llama` · `qwen2` · `qwen3` · `qwen3moe` · `gemma2` · `gemma3` · `mistral3` · `qwen2moe` · `phi3` · `gpt-oss` (`MXFP4`) · `deepseek2` (Absorbed & Legacy MLA)

## Medições · RX 7900 XTX 24 GiB

<!-- github-banner -->
![OmegaHIP v0.1.9 benchmarks](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-02-speed-pt-BR.png)
<!-- /github-banner -->

| Model | Decode Fast+Graph | 4K / 16K Prefill | Turn-2 Prefix Reuse |
|---|---:|---:|---:|
| Llama 3.2 3B Q4_K_M | **192.8 tok/s** (6.57×) | **2,474** / **845 tok/s** (9.59×) | **7.72×** |
| gpt-oss 20B MXFP4 | **191.7 tok/s** (5.52×) | **918 tok/s** (4.53×) | **24.14×** |
| Qwen3 4B Q4_K_M | **180.0 tok/s** (7.74×) | **1,614 tok/s** (8.06×) | — |
| GLM-4.7-Flash 30B-A3B | **92.7 tok/s** (4.80×) | **743** / **319 tok/s** (11.05×) | **20.33×** |
| Qwen4-35B-A3B UD-IQ4_XS | — | **3,334** Std / **5,008** Fast (32K) | 0.416 s (NVMe) |

Apenas a RX 7900 XTX (24 GiB) foi testada em hardware. Outras GPUs RDNA3/RDNA4 são experimentais (WMMA desativado na RDNA4).

Guia completo · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
![OmegaHIP v0.1.9 engine](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-pt-BR.png)
<!-- /github-banner -->

## Histórico de versões

| Version | Highlights |
|---|---|
| **[v0.1.9](release/v1/RELEASE_NOTES.pt-BR.md)** | 16 arquiteturas · 20 quantizações GGML (`StdTransformer`, `MXFP4`, DeepSeek/GLM MLA), `inspect-compat`, cache KV em 3 camadas e Prefill rápido 4K–16K |
| [v0.1.8](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)<br>2027-01-01 | Entradas longas mais rápidas no Qwen4 e Muse, cache de prefixo compartilhado e Anthropic Messages API |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7)<br>2026-12-27 | Faster Qwen4 DFlash 2 decode, 3-tier KV cache, Inkling vision + tools |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6)<br>2026-12-26 | Vision & scanned PDF OCR, persistent NVMe KV cache, 10-language UI |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 DFlash 2, 4-bit formats, Open WebUI integration |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 and Standard / Fast prefill modes |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Adaptive MTP and faster long prompts for Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM fitness checks, setup guide, tool calling |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Separate stop, unload and shutdown controls |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Local GGUF chat, auto router and OpenAI-compatible API |
