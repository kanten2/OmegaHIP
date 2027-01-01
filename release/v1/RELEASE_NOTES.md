# OmegaHIP v0.1.9 for Windows x64

**16 architectures · 20 GGML quantizations, universal StdTransformer Fast+Graph engine, 3-tier KV Prefix Cache and 4K–16K fast prefill**

The dedicated HIP kernels for the original five families are unchanged. Compatibility depends on tensor types and shapes. Check each GGUF before loading. Fast prefill can change the generated text. `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-en.png)

## RX 7900 XTX highlights (StdTransformer Fast + Graph)

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| Model (architecture) | Decode Fast+Graph | vs Compat | 4K / 16K prefill | Turn 2 prefix reuse |
|---|---:|---:|---:|---:|
| `Gemma-2-2B-it` (`gemma2`) | **215.0 tok/s** | 5.90× | — | — |
| `Ministral-3-3B` (`mistral3`) | **200.7 tok/s** | 7.12× | — | — |
| `Llama-3.2-3B` (`llama`) | **192.8 tok/s** | 6.57× | **2,474** (4K, 7.18×) / **845 tok/s** (16K, 9.59×, `-150.3 s`) | **7.72×** (`705 → 91 ms`) |
| `gpt-oss-20b-MXFP4` (`gpt-oss`) | **191.7 tok/s** | 5.52× | **918 tok/s** (4K, 4.53×, `-13.2 s`) | **24.14×** (`2,240 → 93 ms`) |
| `Qwen3-4B` (`qwen3`) | **180.0 tok/s** | 7.74× | **1,614 tok/s** (4K, 8.06×, `-14.9 s`) | — |
| `Phi-4-mini` (`phi3`) | **170.3 tok/s** | 6.93× | — | — |
| `DeepSeek-Coder-V2-Lite` (`deepseek2` Legacy MLA) | **147.0 tok/s** | 3.79× | — | — |
| `Qwen3-30B-A3B` (`qwen3moe` `IQ4_XS`) | **130.2 tok/s** | 4.25× | — | — |
| `GLM-4.7-Flash` 30B-A3B (`deepseek2` Absorbed MLA) | **92.7 tok/s** | 4.80× | **743** (4K, 9.94×) / **319 tok/s** (16K, 11.05×, `-467.4 s`) | **20.33×** (`2,790 → 137 ms`) |

![OmegaHIP v0.1.9 RX 7900 XTX benchmarks across 12 GGUF models, 4K–16K prefill and multi-turn prefix reuse](../../docs/images/v019-compat-en.png)

## What changed

- **16 architectures · 20 GGML quantizations (`F32` to `MXFP4`)**: Added universal `StdTransformer` backend for `llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss` (`MXFP4` + Harmony), and `deepseek2` (Absorbed & Legacy Unabsorbed MLA), plus `compat-quant` fallback across all five core engines and pre-load `omega-hip.exe inspect-compat`.
- **8-format `sudot4` Fast kernels + Dense/MoE/MLA HIP Graph**: Real GGUF decode reaches **92.7–215.0 tok/s** (`3.79×–7.74×` vs Compat) across 12 tested models with `0.0` Graph vs Eager logit diff.
- **3-tier multi-slot KV Prefix Cache & 4K–16K fast batched prefill**: GPU Live + priority-evicted Host RAM + NVMe `.okv` (with `/api/status` `prefix_cache` telemetry) accelerates Turn-2 prefill **7.72×–24.14×** after Open WebUI background tasks. 0-barrier Wave32 tiled attention + `gfx11xx` Marlin/FP16 WMMA + zero-sync Expert-Grouped MoE accelerate 4K–16K prefill **4.53×–11.05×** (`Llama-3.2-3B` 16K `-150.3 s`, `GLM-4.7-Flash` 30B-A3B 16K `-467.4 s` at `18.25 GiB` VRAM).

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-en.png)

## Install or upgrade

1. Download `omega-hip-v0.1.9-windows-x64.zip` and its `.sha256` file from the same release. Run the PowerShell command below and continue only if it returns `True`.

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extract to a new folder and keep the previous installation until verified. For SmartScreen on the unsigned binary, confirm the source before choosing **More info → Run anyway**.
3. Keep existing GGUF files and compatible runtime DLLs, or run `.\omega-hip.exe setup --dry-run` followed by `.\omega-hip.exe setup --apply`.
4. Place GGUF files in `models/`, run `.\omega-hip.exe doctor --report` (or `inspect-compat <model.gguf>`), then open `start-webui.bat` (port `19488`).

Only the RX 7900 XTX (24 GiB) has been tested on hardware. Other RDNA3/RDNA4 targets are experimental and RDNA4 disables WMMA.

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-en.png)
