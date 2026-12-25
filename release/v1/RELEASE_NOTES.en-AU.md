# OmegaHIP v0.1.6 for Windows x64

**Faster Qwen4 DFlash 2, persistent NVMe conversation cache, image and document input, and Open WebUI integration.**

Matching hashes refer to generated output on the listed text tests. Vision uses FP16 WMMA on RDNA3 and may change OCR or answers. `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

The built-in chat interface supports 10 languages (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

## Highlights

- **DFlash 2 short-width lightweight HIP graphs (`active = 2 / 3 / 7`)**: With `0 B` extra VRAM, DFlash 2 now beats built-in MTP on every task on RX 7900 XTX (`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`): general prose `gen_512` **160.10 tok/s** (+12.89% / +5.85% vs MTP), code generation `code_256` **276.84 tok/s**, code edit `code_edit` **251.86 tok/s**, and number sequence `num_96` **457.52 tok/s**, all 100% SHA-256 matched against M1.
- **3-tier persistent NVMe disk KV cache (GPU → Host RAM → NVMe SSD)**: Long conversations for Qwen4-35B-A3B and Muse Glimmer 1.5 persist automatically to NVMe (`OMEGA_KV_CACHE_GIB=8` by default, `0` to disable). Restoring 25,203 tokens (`705.4 MiB .okv`) after a full server restart takes **272.5 ms**, cutting end-to-end latency from 5.731 s to **0.416 s (13.76× faster)** with a 100% SHA-256 match.
- **Open WebUI automatic `-Fast` aliases & VRAM unload**: `/v1/models` exposes virtual `<ModelID>-Fast` entries on all WMMA-capable RDNA3 GPUs (`gfx1100` / `gfx1101` / `gfx1102`; RDNA4 stays safely gated off) with zero GGUF duplication (`OMEGA_FAST_ALIASES=0` to disable). Added `POST /v1/models/unload` to free VRAM to `0 B` without stopping the router, and updated Muse Glimmer 1.5 to accept `reasoning_effort: "none"` from Open WebUI.
- **Upgraded built-in Web UI**: Collapsible IndexedDB conversation history sidebar (search, restore, delete, Markdown/JSON export and JSON import), UTF-8 text/code file attachments via button or drag-and-drop (up to 2 MB), and per-model context length selection (`auto / 4K / 16K / 32K / 64K / 128K`).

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

1. Download `omega-hip-v0.1.6-windows-x64.zip` and its `.sha256` file from the same release. In that folder, run the following PowerShell command and continue only if it returns `True`:

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extract to a new folder and keep your previous installation until the new one is verified.
3. Keep existing GGUF files and compatible runtime DLLs (run `.\omega-hip.exe setup --dry-run` then `.\omega-hip.exe setup --apply` if DLLs are missing).
4. Place models in `models/`, run `.\omega-hip.exe doctor --report`, then launch `start-webui.bat` (port `19488`).
