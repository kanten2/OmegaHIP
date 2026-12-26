# OmegaHIP v0.1.7 for Windows x64

**Phase 20 increased Qwen4-35B-A3B DFlash 2 decode throughput by 7.59% to 16.72% over the same build with Phase 20 disabled.**

Other highlights include Qwen3.6-35B-A3B decode up to 183 tok/s (+39.6%), dense 3-model decode (+9.3%) & long-prompt WMMA prefill (+39.6% to +78.2%), 3-tier Pinned+NVMe KV cache across all 7 models, and Inkling 2 Mini native Tool Calling + Vision.

Matching hashes refer to generated output on the listed text decode tests. RDNA3 FP16 WMMA prefill (`QWEN35_GEMM_PREFILL=0` to revert) and Vision (`OMEGA_VISION_WMMA=0` to revert) use FP16 WMMA and may change generated tokens or OCR on some models.

The built-in chat interface supports 10 languages (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

![Speed gains for Qwen4, Qwen3.6 and Muse Glimmer 1.5 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · Decode speed (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| Quantization | Phase 20 | Prose | Japanese | Python | Sequences |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

Phase 20 is enabled only on a verified RX 7900 XTX. Phase 20 speeds up all eight tests in both orders. If pinned memory is unavailable, transfers fall back to synchronous copies. `QWEN4_PHASE20=0` overrides individual switches.

All 32 runs matched the first 12 hex digits of the M1 output SHA-256. In a separate test, FP32 logits matched M1 bit for bit across all 248,320 vocabulary entries at 934 positions (11 prompts per quantization).

**ABBA + BAAB** (`F86CF897` → `6222F619`) — With Phase 20 enabled in both builds, combined decode time rose by 0.025%. Japanese on IQ4_XS was 0.62% slower in throughput.

## Qwen3.6-35B-A3B decode up to 183 tok/s (+38.0% to +39.6%, 100% SHA-256 match)

Coalesced 32-lane Wave-per-row `Q8_0` GEMV, 128-bit `uint4` LDS transfers, and fused MoE Top-8 / router / down-projection paths accelerate **Qwen3.6-35B-A3B** while preserving exact sequential `fmaf` reduction order (`0 B` extra GPU VRAM, `QWEN35_MOE_FAST=0` to revert).

| Task (`UD-Q4_K_XL`, `temp=0`, RX 7900 XTX, same-binary ABBA) | Baseline (`OFF`) | **v0.1.7 (`ON`)** | Speedup | Decode saved | Verification |
|---|---:|---:|---:|---:|---|
| Number sequence `num_96` (96 tok) | 131.99 tok/s (7.576 ms/tok) | **182.13 tok/s** (5.491 ms/tok) | **+37.98%** | -0.198 s | 4/4 SHA-256 match |
| Code generation `code_256` (256 tok) | 131.05 tok/s (7.631 ms/tok) | **182.78 tok/s** (5.471 ms/tok) | **+39.48%** | -0.551 s | 4/4 SHA-256 match |
| General prose `gen_512` (512 tok) | 130.48 tok/s (7.664 ms/tok) | **181.66 tok/s** (5.505 ms/tok) | **+39.22%** | **-1.103 s** | 4/4 SHA-256 match |
| Japanese prose `ja_256` (256 tok) | 131.15 tok/s (7.625 ms/tok) | **183.03 tok/s** (5.464 ms/tok) | **+39.55%** | -0.551 s | 4/4 SHA-256 match |

## Dense 3-model bit-exact decode speedup (`QWEN38_U32_FAST`) & long-prompt WMMA prefill (`QWEN35_GEMM_PREFILL`)

Coalesced 32-bit loads, Wave-per-row `Q6_K` / `Q8_0` / `vocab_proj`, loop-hoisted `Q4_K` / `Q5_K` / `Q3_K` loads, 64-bit `IQ4_XS` loads, multi-projection `qkv+gate` / `Q+K+V` input-sharing GEMV, fused 9B DeltaNet controls, and fused `M=1` FFN `gate+up+SwiGLU` (plus CU-aligned direct `Q8ActBlock` pack on 9B) improve decode speed in both forward and reverse ABBA order across all 9 benchmark tasks on the 3 dense Qwen models (`0 B` extra GPU VRAM, `QWEN38_U32_FAST=0` to revert, 36/36 runs SHA-256 bit-exact):

- **Qwen3.5-9B-Q4_K_M**: `98.9 → 108.0 tok/s` (**+9.2% to +9.3%**)
- **Qwen3.8-27B-UD-Q4_K_M**: `42.7 → 43.7 tok/s` (**+2.1% to +2.3%**)
- **Qwen3.5-27B-Q3_K_M**: `49.7 → 50.5 tok/s` (**+1.4% to +1.6%**, all 12 runs SHA-256 bit-exact)

Long-prompt RDNA3 FP16 WMMA prefill (`rdna3-fp16-gemm`, default `QWEN35_GEMM_TILE=128` with fused residual-add / SwiGLU epilogues, `Q6_K` dequant, and 64 MiB MALL tiling; `QWEN35_GEMM_PREFILL=0` to revert) accelerates 3,982-token prefill across all 3 dense models (and opt-in `QWEN35_MOE_GEMM=1` for Qwen3.6):

- **Qwen3.5-9B-Q4_K_M**: `1,254 → 2,196 tok/s` (**+75.2%**, `-1.36 s`, SHA-256 identical to OFF)
- **Qwen3.8-27B-UD-Q4_K_M**: `441 → 616 tok/s` (**+39.6%**, `-2.56 s`, SHA-256 identical to OFF)
- **Qwen3.5-27B-Q3_K_M**: `448 → 680 tok/s` (**+51.6%**, `-3.02 s`)
- **Qwen3.6-35B-A3B-UD-Q4_K_XL** (`QWEN35_MOE_GEMM=1` opt-in): `902 → 1,607 tok/s` (**+78.2%**, `-1.94 s`)

## Direct Pinned KV Slab + 3-tier NVMe `.okv` cache unified across all 7 models

- **All 4 `qwen35` models** (`Qwen3.6-35B-A3B`, `Qwen3.8-27B`, `Qwen3.5-27B`, `Qwen3.5-9B`) now share the same 3-tier KV cache hierarchy (**GPU → Host Pinned RAM → NVMe SSD `.okv`**) alongside Qwen4 and Muse Glimmer 1.5 (`OMEGA_KV_CACHE_GIB=8`, `0` to disable, `0 B` extra GPU VRAM).
- **Pinned DMA & safety hardening**: Strict LRU pinned-memory budget enforcement (counting active restore slabs), RAII stream-sync guards with synchronous fallback on staging OOM, and full pre-restore `.okv` DFlash/ring validation before writing GPU state.

## HIP Graphs & WMMA type-contract verification

- **Qwen4-35B-A3B multi-width verify HIP Graphs** (`m = 2 / 3 / 4 / 8`, `QWEN4_VERIFY_GRAPH=0` / `QWEN4_DFLASH_VERIFY_GRAPH=0` switches) paired with `PinnedBox` async DFlash 2 I/O (`QWEN4_DFLASH_PINNED_IO=0` to revert) and zero extra permanent VRAM.
- **Muse Glimmer 1.5 DFlash 2 Verify HIP Graph & Fused Post-Norm** (`MUSE_VERIFY_GRAPH=1` default ON on RX 7900 XTX, `=0` to revert): Replays DFlash 2 verification inside a single HIP Graph with fused post-norm + Tile-16 Q8 packing (+1.8% to +2.9%, up to **290.3 tok/s**, 16/16 ABBA runs SHA-256 bit-exact). Opt-in M1 Decode Graph (`MUSE_DECODE_GRAPH=1`, default off) uses `hipEvent_t`-synchronized pinned H2D parameter transfers.
- **Automated 5-ISA WMMA type-contract gate**: `build_hip_targets.py --verify` validates **700/700** kernel targets across `gfx1100/1101/1102/1200/1201` with `0` RDNA4 WMMA instructions and `0` VGPR spills.

## Inkling 2 Mini native Tool Calling + Vision, Web UI & Open WebUI Manager Tool

- **Inkling 2 Mini native Tool Calling + Vision combined**: Supports `auto`, `none`, `required`, and named `tool_choice` alongside image attachments (including Open WebUI with `omegahip_manager` enabled), with unique per-request `call_ink_{seq}_{idx}` IDs, strict `parallel_tool_calls` / JSON-object argument validation, and HTTP 400 rejection of non-`data:` remote image URLs.
- **Built-in Web UI & Open WebUI Control Tool (`openwebui/openwebui_omegahip_tool.py` v0.1.7)**: Generation settings (`temperature`, `topP`, `system`, `stops`) persist in `localStorage`, the status bar dynamically displays the running server version, and the bilingual Open WebUI manager tool reports dedicated VRAM usage (%) separately from GPU compute utilization along with MTP / DFlash 2 status across all 7 model families.
- Selected Ollama endpoints only (`GET /api/version`, `/api/tags`, `/api/ps`; `POST /api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`). Model downloads, creation, and deletion are unsupported.

## Install or upgrade

1. Download `omega-hip-v0.1.7-windows-x64.zip` and its `.sha256` file from the same release. In that folder, run the following PowerShell command. Continue only if it returns `True`.

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extract to a new folder. Keep the previous installation until the new one works. The unsigned app may trigger SmartScreen. Check the source and filename before choosing **More info → Run anyway**. Stop on a threat warning.
3. Keep existing GGUF files and compatible runtime DLLs. The ZIP includes neither. To set up missing DLLs, run `.\omega-hip.exe setup --dry-run`, review the plan, then run `.\omega-hip.exe setup --apply`.
4. Put the model files in `models/`. Run `.\omega-hip.exe doctor --report`, then open `start-webui.bat`. The local page uses port `19488`.

Only the RX 7900 XTX (24 GiB) has been tested on hardware. Lower VRAM limits were simulated. Other targets are experimental and RDNA4 uses the non-WMMA path.
