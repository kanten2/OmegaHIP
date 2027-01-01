# OmegaHIP Benchmarks & Methodology

All numbers on this page were measured on a single **Windows 11 x64** machine equipped with an **AMD Radeon RX 7900 XTX (24 GiB, `gfx1100`)**. No synthetic speedups, no warm-cache leakage across uncached runs, and zero GPU contention (enforced via a Windows named mutex and live GPU utilization monitoring).

![OmegaHIP vs llama.cpp and Strata on RX 7900 XTX](images/v019-bench-vs-llamacpp-en.png)

---

## 1. OmegaHIP vs `llama.cpp` (ROCm 10.0) & `Strata` (Track E7 · 320 Runs)

### Test Environment & Controls

| Item | Details |
|---|---|
| GPU / OS | AMD Radeon RX 7900 XTX (24 GiB) · Windows 11 x64 |
| OmegaHIP | Track E7 build (`78194915`), same engine core shipped in v0.1.8–v0.1.9 |
| `llama.cpp` | Windows ROCm 10.0 [`b13797`](https://github.com/ggml-org/llama.cpp/releases/tag/b13797) (`-fa on -ctk f16 -ctv f16 --cache-ram 0`) |
| `Strata` | Control `0.1.96` (app [`v0.2.44`](https://github.com/Niko1221/Strata/releases/tag/v0.2.44)) · Q4 Lite `0.1.94` · Glimmer `0.1.94` |
| Client & Protocol | `llama-benchy 0.4.0` (`LLMClient`), `ctx = 33,792`, FP16 KV, `T = 0`, `top_p = 1`, `seed = 123`, empty KV per task |
| Run Order | Reverse-order paired (`Standard → Fast → llama.cpp → Strata → Strata → llama.cpp → Fast → Standard`), fresh server process per configuration, arithmetic mean of 2 runs per condition (320 runs total) |

> **Fairness notes**:
> - `Strata` uses its own converted format for Qwen4 (`Q4_0` packed draft for speculation) rather than raw GGUF; `OmegaHIP` and `llama.cpp` load the identical GGUF weights directly.
> - `Qwen4-35B-A3B UD-IQ4_XS` ran with thinking disabled and `MTP=0`. `llama.cpp` placed `per_layer_token_embd` on CPU (`-ot per_layer_token_embd=CPU`) as required for 24 GiB fit; OmegaHIP keeps PLE mapped in system RAM natively.
> - `Muse Glimmer 1.5 30B INT4-Q4_K` ran with `reasoning_effort=low`. On the 4K/16K/32K and summarization prompts, all engines spent the token cap inside reasoning; the "body-only 5 tasks" table below isolates the 5 tasks where every engine emitted final answer text.

### Summary: Qwen4-35B-A3B (`UD-IQ4_XS`)

| Mode | Engine | 6-Task Decode (`tok/s`) | vs `llama.cpp` | 6-Task HTTP Total (`s`) | 32K Prefill (`tok/s`) | 32K Decode (`tok/s`) | Peak VRAM (`GiB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal | **OmegaHIP Standard** | **138.8** | **1.34×** | **12.17** | 3,334.3 | 124.7 | 20.64 |
| Normal | **OmegaHIP Fast** | **138.1** | **1.33×** | **11.82** | **5,008.0** | 123.8 | 21.51 |
| Normal | `Strata Q4 Lite`* | 135.1 | 1.30× | 14.32 | 3,387.6 | 129.1 | 21.02 |
| Normal | `llama.cpp` ROCm 10 | 103.7 | 1.00× | 15.93 | 3,629.2 | 94.9 | 19.75 |
| DFlash 2 | **OmegaHIP Standard (0-bit exact)** | **250.7** | **1.70×** | **7.30** | 3,306.1 | 130.8 | 21.07 |
| DFlash 2 | **OmegaHIP Fast** | **223.5** | **1.52×** | **7.61** | **4,966.1** | 130.1 | 21.96 |
| DFlash 2 | `Strata Q4 Lite`* | 202.2 | 1.37× | 10.21 | 3,349.9 | 132.8 | 21.51 |
| DFlash 2 | `llama.cpp` ROCm 10 | 147.1 | 1.00× | 11.75 | 3,634.1 | 102.0 | 20.58 |

#### Qwen4 + DFlash 2 Per-Task Decode (256 output tokens · `T = 0`)

| Task | OmegaHIP Std (`tok/s`) | Strata (`tok/s`) | `llama.cpp` (`tok/s`) | OmegaHIP vs `llama.cpp` | OmegaHIP HTTP (`s`) vs `llama.cpp` (`s`) |
|---|---:|---:|---:|---:|---:|
| Python Code | **334.2** | 250.2 | 184.5 | **1.81×** | **0.86 s** vs 1.55 s |
| Code Edit | **311.9** | 237.4 | 175.1 | **1.78×** | **0.93 s** vs 1.65 s |
| Summarization | **242.6** | 212.3 | 154.5 | **1.57×** | **1.50 s** vs 2.13 s |
| Prose / Writing | **188.9** | 148.2 | 115.0 | **1.64×** | **1.57 s** vs 2.40 s |
| Japanese | **154.1** | 135.9 | 99.4 | **1.55×** | **1.88 s** vs 2.73 s |
| Number Sequence | **546.4** | 379.3 | 227.1 | **2.41×** | **0.56 s** vs 1.29 s |

### Summary: Muse Glimmer 1.5 30B (`INT4-Q4_K`)

| Mode | Engine | 6-Task Decode (`tok/s`) | Body-Only 5 Tasks (`tok/s`) | 6-Task HTTP (`s`) | 32K Prefill (`tok/s`) | 32K Decode (`tok/s`) | Peak VRAM (`GiB`) |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal | **OmegaHIP Standard** | 45.2 | 44.8 | 36.43 | 790.2 | 42.4 | 15.64 |
| Normal | **OmegaHIP Fast** | 45.4 | 45.5 | 35.86 | **1,396.7** | **44.2** | 15.70 |
| Normal | `Strata Glimmer` | **47.2** | **47.8** | **35.40** | 997.4 | 37.6 | 15.12 |
| Normal | `llama.cpp` ROCm 10 | 44.4 | 44.4 | 37.76 | 1,038.5 | 43.2 | 14.98 |
| DFlash 2 | **OmegaHIP Standard (0-bit exact)** | **130.5** | **123.5** | **14.18** | 789.5 | **109.8** | 17.52 |
| DFlash 2 | **OmegaHIP Fast** | **143.0** | **137.4** | **12.76** | **1,392.0** | **141.2** | 17.58 |
| DFlash 2 | `Strata Glimmer` | 86.5 | 79.8 | 20.55 | 993.8 | 21.6 | 16.93 |
| DFlash 2 | `llama.cpp` ROCm 10 | 78.7 | 78.1 | 22.57 | 1,011.8 | 39.8 | 17.60 |

### Speculative Exactness (Normal vs DFlash 2 Output Match)

Across all 10 tasks × 2 orders (20 runs per configuration at `T = 0`), verifying exact match of final text, reasoning trace, and finish reason:

| Model | OmegaHIP Mode | Exact Match (Text + Think + Stop) | Notes |
|---|---|---:|---|
| Qwen4-35B-A3B | **Standard** | **20 / 20** | 0-bit exact Block-32 verification contract |
| Qwen4-35B-A3B | Fast | 10 / 20 | FP16 WMMA prefill rounding can diverge on long prompts |
| Muse 30B | **Standard** | **20 / 20** | 0-bit exact GQA + INT8 WMMA |
| Muse 30B | **Fast** | **20 / 20** | Exact across all 20 matched runs |

---

## 2. Universal `StdTransformer` Engine (v0.1.9 · 12 Real GGUF Models)

Same-binary ABBA (`Fast+Graph` vs `Compat` fallback) on RX 7900 XTX (`T = 0`, `ctx = 2,048` for decode; `STD_PREFIX_CACHE=0` for uncached 4K/16K prefill). All 12 models passed with `0.0` Graph vs Eager logit diff and exact SHA-256 parity.

| Model | Architecture | Quant | Decode (`tok/s`) | 4K / 16K Prefill (`tok/s`) | Turn-2 Prefix Reuse |
|---|---|---|---:|---:|---:|
| Gemma 2 2B IT | `gemma2` | `Q4_K_M` | **215.0** | — | — |
| Ministral 3 3B | `mistral3` | `Q4_K_M` | **200.7** | — | — |
| Qwen2.5 3B | `qwen2` | `Q4_K_M` | **193.7** | — | — |
| Llama 3.2 3B | `llama` | `Q4_K_M` | **192.8** | **2,474** (4K) / **845** (16K, `-150.3 s`) | **7.72×** (`705 → 91 ms`) |
| `gpt-oss-20b` | `gpt-oss` | `MXFP4` | **191.7** | **918** (4K, `-13.2 s`) | **24.14×** (`2,240 → 93 ms`) |
| Qwen3 4B | `qwen3` | `Q4_K_M` | **180.0** | **1,614** (4K, `-14.9 s`) | — |
| Phi-4-mini | `phi3` | `Q4_K_M` | **170.3** | — | — |
| Qwen1.5-MoE-A2.7B | `qwen2moe` | `Q4_K_M` | **163.8** | — | — |
| Gemma 3 4B IT | `gemma3` | `Q4_K_M` | **154.5** | — | — |
| DeepSeek-Coder-V2-Lite | `deepseek2` (Legacy MLA) | `Q4_K_M` | **147.0** | — | — |
| Qwen3 30B-A3B | `qwen3moe` | `IQ4_XS` | **130.2** | — | — |
| GLM-4.7-Flash (30B-A3B) | `deepseek2` (Absorbed MLA) | `Q4_K_M` | **92.7** | **743** (4K) / **319** (16K, `-467.4 s`) | **20.33×** (`2,790 → 137 ms`) |

---

## 3. Reproducing Benchmarks Yourself

Run the built-in benchmark CLI against a running OmegaHIP server (no external client needed):

```powershell
.\omega-hip.exe bench --url http://127.0.0.1:19488 --model "<model-id>" --tokens 128 --markdown
```

For head-to-head external comparisons with `llama-benchy 0.4.0`:

```powershell
# OmegaHIP (disable caches for clean empty-KV comparison)
$env:OMEGA_KV_CACHE_GIB = '0'
$env:OMEGA_RADIX_CACHE = '0'
$env:OMEGA_PREFIX_SLOTS = '1'
.\omega-hip.exe serve .\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  --draft .\models\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf --ctx 33792 --listen 127.0.0.1:19488

# llama.cpp (Windows ROCm 10.0)
llama-server.exe -m .\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  -ngl 999 -np 1 -c 33792 -fa on -ctk f16 -ctv f16 --cache-ram 0 `
  --reasoning off -ot per_layer_token_embd=CPU `
  --spec-type draft-dflash2 -md .\models\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf -ngld 999
```

Have an **RX 7600 / 7700 XT / 7800 XT / 7900 XT / 9070 XT**? Share your results via the [GPU Compatibility & Benchmark Report](https://github.com/kanten2/OmegaHIP/issues/new?template=gpu_report.yml) template!
