# OmegaHIP v0.1.6 for Windows x64

**Faster Qwen4 DFlash 2, persistent NVMe conversation cache, image and document input, and Open WebUI integration.**

Matching hashes refer to generated output on the listed text tests. Vision uses FP16 WMMA on RDNA3 and may change OCR or answers. `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

The built-in chat interface supports 10 languages (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

## DFlash 2 short-width lightweight graphs (beats built-in MTP on all tasks)

Pre-captured lightweight HIP graphs (`active = 2 / 3 / 7`) eliminate the fixed 7-token vocabulary projection overhead whenever DFlash 2 adapts to shorter draft widths (`0 B` extra VRAM, `QWEN4_DFLASH_SHORT_GRAPH=0` to revert).

| Task (`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`, RX 7900 XTX) | Built-in MTP | v0.1.5 DFlash 2 | **v0.1.6 DFlash 2** | Verification |
|---|---:|---:|---:|---|
| General prose `gen_512` (511 tok) | 151.25 tok/s | 141.82 tok/s | **160.10 tok/s** (+12.89% / +5.85% vs MTP) | 100% SHA-256 match vs M1 |
| Code generation `code_256` (255 tok) | 225.41 tok/s | 247.65 tok/s | **276.84 tok/s** (+11.79% / +22.82% vs MTP) | 100% SHA-256 match vs M1 |
| Code edit `code_edit` (255 tok) | 199.38 tok/s | 228.47 tok/s | **251.86 tok/s** (+10.24% / +26.32% vs MTP) | 100% SHA-256 match vs M1 |
| Number sequence `num_96` (95 tok) | 258.24 tok/s | 450.48 tok/s | **457.52 tok/s** (+1.56% / +77.17% vs MTP) | 100% SHA-256 match vs M1 |

## 3-tier persistent NVMe disk KV cache (GPU → Host RAM → NVMe SSD)

Long conversations for **Qwen4-35B-A3B** and **Muse Glimmer 1.5** now persist automatically to NVMe (`OMEGAKV2` format with 32-byte model/mode fingerprint, streaming 256-bit integrity checksum, atomic writes, and LRU budget; defaults: `OMEGA_KV_CACHE_GIB=8`, `OMEGA_KV_CACHE_MIN_TOKENS=512`, `0` to disable, `0 B` extra GPU VRAM).

| 25,203-token follow-up after full server restart (`UD-IQ4_XS` Fast) | `cache_n` | Prompt processing | End-to-end | Verification |
|---|---:|---:|---:|---|
| Cold (`OMEGA_KV_CACHE_GIB=0`) | 0 | 5,670.6 ms | 5.731 s | Baseline |
| **NVMe persistent restore (`705.4 MiB .okv`)** | **25,203** | **358.2 ms** (disk restore `272.5 ms`) | **0.416 s** (**13.76× faster**, `-5.315 s`) | 100% SHA-256 match vs Cold |
| Mode switch (Fast → Standard) | **0** | Strict fingerprint isolation | — | 0 B cross-mode contamination |

## Open WebUI automatic `-Fast` aliases & VRAM unload

- **Virtual `<ModelID>-Fast` aliases in `/v1/models`**: Automatically exposed on all WMMA-capable RDNA3 GPUs (`gfx1100` / `gfx1101` / `gfx1102`; RDNA4 stays safely gated off) for Qwen4 and Muse models with **zero GGUF duplication** (`OMEGA_FAST_ALIASES=0` to disable). Switching between `<ID>-Fast` and `<ID>` in Open WebUI automatically toggles Fast and Standard prefill modes.
- **Router VRAM unload API**: Added `POST /v1/models/unload` (same-origin JSON `{}`) to release GPU VRAM to `0 B` while keeping the router alive.
- **Muse Glimmer 1.5 Open WebUI compatibility**: Accepted `reasoning_effort: "none"` (and `off` / `disabled` / `minimal` / empty string), mapping safely to Muse's minimum reasoning strength instead of returning HTTP 400.

## Upgraded built-in Web UI

- **Collapsible IndexedDB conversation history sidebar**: Local browser storage (`omegahip.chats.v1`) with search, restore, delete, Markdown/JSON export, and JSON import.
- **Text & code file attachment**: Attach button and drag-and-drop for UTF-8 text/code files (up to 2 MB, with token estimate chips and binary rejection).
- **Per-model context length selector**: Choose `auto` / `4K` / `16K` / `32K` / `64K` / `128K` directly from Settings (wired to `/api/models/load`).
- Clean model picker: hides virtual `-Fast` aliases inside the built-in Web UI while keeping its dedicated Standard/Fast toggle button.

## Native Vision (all 7 models), RDNA3 WMMA ViT, and scanned PDF OCR

- **All 7 model families support native image input**: Auto-pairs `mmproj-*.gguf` with `capabilities.vision: true`, zero extra crates (Windows WIC decode), and `0 B` permanent Vision VRAM.
- **RDNA3 FP16 WMMA ViT + async DMA + Host RAM Vision cache + `mm_key` KV reuse**: Verified across all 250 questions × 7 models on RX 7900 XTX (**1,644 / 1,750 exact**; Muse Glimmer 1.5 **250/250** at `2,143 ms` vs `9,377 ms` baseline = **4.38×**, Qwen4 **240/250** at `435 ms` = **4.01×**, Inkling 2 Mini `369 ms`). Set `OMEGA_VISION_WMMA=0` for the previous ViT path.
- **Local document & scanned PDF extraction**: Browser-side PDF / DOCX / XLSX / PPTX extraction (`web/doc_extract.js`, up to 20 MB); text-free scanned PDFs automatically extract page images and route them to Vision OCR when a Vision model is selected.

## Open WebUI · Ollama API · `/v1/embeddings`

- Selected Ollama endpoints only. Model downloads, creation and deletion are unsupported.

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  Embedding checks cover BGE-small-en-v1.5 F16 in English. Other models and languages need separate validation.
- Chat options include `keep_alive: 0` one-click VRAM unload, `keep_alive` timer, `options.num_ctx`, `:latest` alias, `tool_calls` JSON object conversion, `--ollama-port` for `127.0.0.1:11434`.
- **Auto idle unload, CORS & Bearer auth**: `--idle-unload <sec>` (`OMEGA_IDLE_UNLOAD_SEC`), `--cors-origin` (`OMEGA_CORS_ORIGIN`), and optional `--api-key` (`OMEGA_API_KEY`; required for non-loopback `--listen`).
- **Native GGUF embeddings (`POST /v1/embeddings`, `/api/embed`, `/api/embeddings`)**: Supports `bert`, `nomic-bert`, `jina-bert-v2`, `xlm-roberta`, `qwen3`, `qwen2`, and `llama` embedding GGUFs with Matryoshka `dimensions` and `float`/`base64` output — runs with `0 B` extra GPU VRAM without evicting your active chat model.
- **Bundled Open WebUI Control Tool**: Import `openwebui/openwebui_omegahip_tool.py` into Open WebUI to inspect VRAM/speeds, switch Standard/Fast mode, rescan models, and unload VRAM directly from chat.

## Install or upgrade

1. Download `omega-hip-v0.1.6-windows-x64.zip` and its `.sha256` file from the same release. In that folder, run the following PowerShell command. Continue only if it returns `True`.

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extract to a new folder. Keep the previous installation until the new one works. The unsigned app may trigger SmartScreen. Check the source and filename before choosing **More info → Run anyway**. Stop on a threat warning.
3. Keep existing GGUF files and compatible runtime DLLs. The ZIP includes neither. To set up missing DLLs, run `.\omega-hip.exe setup --dry-run`, review the plan, then run `.\omega-hip.exe setup --apply`.
4. Put the model files in `models/`. Run `.\omega-hip.exe doctor --report`, then open `start-webui.bat`. The local page uses port `19488`.

Only the RX 7900 XTX (24 GiB) has been tested on hardware. Lower VRAM limits were simulated. Other targets are experimental and RDNA4 uses the non-WMMA path.
