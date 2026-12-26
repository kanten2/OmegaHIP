# OmegaHIP v0.1.7 for Windows x64

**Bit-exact Qwen3.6-35B-A3B decode up to 183 tok/s (+39.6%), dense 3-model decode speedup, 3-tier Pinned+NVMe KV cache across all 7 models, and Inkling 2 Mini native Tool Calling + Vision.**

Matching hashes refer to generated output on the listed text tests. Vision uses FP16 WMMA on RDNA3 and may change OCR or answers (`OMEGA_VISION_WMMA=0` to revert).

The built-in chat interface supports 10 languages (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

![Speed gains for Qwen4, Qwen3.6 and Muse Glimmer 1.5 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · Decode speed (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| Quantisation | Phase 20 | Prose | Japanese | Python | Sequences |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

Phase 20 is enabled only on a verified RX 7900 XTX. Phase 20 speeds up all eight tests in both orders. If pinned memory is unavailable, transfers fall back to synchronous copies. `QWEN4_PHASE20=0` overrides individual switches.

All 32 runs matched the first 12 hex digits of the M1 output SHA-256. In a separate test, FP32 logits matched M1 bit for bit across all 248,320 vocabulary entries at 934 positions (11 prompts per quantisation).

**ABBA + BAAB** (`F86CF897` → `6222F619`) — With Phase 20 enabled in both builds, combined decode time rose by 0.025%. Japanese on IQ4_XS was 0.62% slower in throughput.

## Highlights

- **Qwen3.6-35B-A3B decode up to 183 tok/s (+38.0% to +39.6%, 100% SHA-256 match)**: Coalesced 32-lane Wave-per-row `Q8_0` GEMV, 128-bit `uint4` LDS transfers, and fused MoE paths reach **183.03 tok/s** on `ja_256` and **181.66 tok/s** on `gen_512` (`-1.103 s`) on RX 7900 XTX (16/16 ABBA runs bit-exact, `0 B` extra VRAM, `QWEN35_MOE_FAST=0`).
- **Dense 3-model bit-exact decode & long-prompt WMMA prefill speedup**: Decode `Qwen3.5-9B-Q4_K_M` **98.9 → 108.0 tok/s (+9.3%)**, `Qwen3.8-27B` **42.7 → 43.7 tok/s (+2.3%)**, `Qwen3.5-27B-Q3_K_M` **49.7 → 50.5 tok/s (+1.6%)** (36/36 ABBA runs SHA-256 match); 3,982-token WMMA prefill (`TILE=128` default) reaches **2,196 tok/s (+75.2%)** on 9B, **616 tok/s (+39.6%)** on 3.8-27B, **680 tok/s (+51.6%)** on Q3_K_M, and **1,607 tok/s (+78.2%)** on Qwen3.6 (`QWEN35_MOE_GEMM=1`).
- **3-tier Pinned + NVMe `.okv` KV cache unified across all 7 models**: Brings all 4 `qwen35` models onto GPU → Host Pinned RAM → NVMe SSD caching with strict LRU pinned budget enforcement, async DMA recovery, and pre-restore `.okv` checks.
- **HIP Graphs & 5-ISA WMMA type-contract gate**: Multi-width Qwen4 verify HIP Graphs (`active = 2 / 3 / 4`), Muse DFlash 2 verify HIP Graph & fused post-norm (`MUSE_VERIFY_GRAPH=1`, +1.8% to +2.9%, up to **290.3 tok/s**, 16/16 bit-exact), and automated **700/700** verification (`build_hip_targets.py --verify`).
- **Inkling 2 Mini Tool Calling + Vision & UI upgrades**: Supports `auto`, `none`, `required`, and named `tool_choice` alongside images, persistent Web UI settings & live server version display, and Open WebUI control tool `v0.1.7`.

## Install or upgrade

1. Download `omega-hip-v0.1.7-windows-x64.zip` and its `.sha256` file from the same release. Run the PowerShell command below and continue only if it returns `True`.

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extract to a new folder and keep the previous installation until the new one works.
3. Keep existing GGUF files and compatible runtime DLLs (or run `.\omega-hip.exe setup --dry-run`, then `.\omega-hip.exe setup --apply`).
4. Place model files in `models/`, run `.\omega-hip.exe doctor --report`, then open `start-webui.bat` (port `19488`).
