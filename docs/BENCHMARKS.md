# OmegaHIP Benchmarks & Methodology

All numbers on this page were measured on a single **Windows 11 x64** machine equipped with an **AMD Radeon RX 7900 XTX (24 GiB, `gfx1100`)** with zero GPU contention (enforced via a Windows named mutex and live GPU utilization monitoring).

![OmegaHIP v0.1.9 vs Strata 0.1.101 and llama.cpp on RX 7900 XTX](images/v019-bench-vs-llamacpp-en.png)

---

## 1. OmegaHIP v0.1.9 vs Latest `Strata` (`v0.2.49 / 0.1.101`) & `llama.cpp` (`b13797` ROCm 10.0)

### Test Environment & Controls

| Item | Details |
|---|---|
| GPU / OS | AMD Radeon RX 7900 XTX (24 GiB) · Windows 11 x64 |
| **OmegaHIP** | Official **`v0.1.9`** Windows x64 release (`omega-hip.exe`, SHA-256 `84B74894...`) |
| **`Strata` (Latest)** | **`v0.2.49`** — Control `0.1.101` + `strata-q4-lite 0.1.101` (ROCm `10.2.0`, `STRATA_XTX_Q4` default ON) + `strata-glimmer 0.1.101` (ROCm `10.2.0`), measured in the **same 240-run reverse-paired session** against OmegaHIP v0.1.9 (2027-01-02) |
| **`llama.cpp` (Ref)** | Windows ROCm 10.0 [`b13797`](https://github.com/ggml-org/llama.cpp/releases/tag/b13797) (`-fa on -ctk f16 -ctv f16 --cache-ram 0`) from the same-prompt Track E7 session (no major RDNA3 perf regressions/changes between `b13797` and `b13893`) |
| Protocol | Identical Track E7 prompts (`4K/8K/16K/32K` synthetic × 128 output tokens + 6 practical tasks × 256 output tokens), `ctx = 33,792`, FP16 KV, `T = 0`, `top_p = 1`, `seed = 123`, `cache_prompt = false`, reverse-order paired (`O → F → S → S → F → O`), fresh server process per configuration, arithmetic mean of 2 runs (`rejected = 0`) |

> **Full transparency & fairness disclosures**:
> - **Measured strictly under the author's PC conditions**: All results below were measured on a single Windows 11 + RX 7900 XTX PC under fixed uniform settings (`--kv fp16`, fixed Track E7 prompts, `T = 0`, single-GPU WDDM). They reflect behavior on this PC and do not represent every engine's peak Linux or quantized-KV configuration.
> - **Two condition-dependent differences vs upstream `Strata` Linux reports** (upstream `v0.2.47`–`v0.2.49` publishes RX 7900 XT 20 GB / Linux / ROCm `7.14.1` numbers rather than Windows RX 7900 XTX):
>   1. **Qwen4 DFlash 2 & Prefill**: Our 6-task mix includes lower-acceptance Japanese (`155.6`) and English prose (`172.5`) prompts under Windows + `--kv fp16` + `--spec 5` (our Python task hits `297.3` and numbers `391.5`), whereas upstream Linux `v0.2.48` reports `273–275 tok/s` DF2 and `4,092–4,204` 16K prefill using Linux ROCm `7.14.1` + quantized KV (`q4_0`) / `Compact` settings.
>   2. **Muse 4K / 16K / 32K synthetic prompts**: On our random-word synthetic prompts at 4K/16K/32K with `--kv fp16 --suffix 0 --prefill-fp8 0`, Muse stayed inside `[THINK]` up to the 128-token cap, lowering draft acceptance (`34.4–41.4 tok/s` on Strata and `39.8–45.5` on `llama.cpp`). On 8K (where body text was generated: `85.0 tok/s`) and practical tasks (`100.9 tok/s`), Strata closely matches its upstream `v0.2.49` Linux figures (`87.5–93.5 tok/s`).
> - **`Strata` Qwen4 pack vs GGUF**: `Strata` uses its own converted Qwen4 pack + dedicated `Q4_0` DFlash 2 pack (`--draft dflash2 --spec 5 --draft-conf 0.35`, Strata Control's default exact window for `gfx11` with `STRATA_XTX_Q4` enabled automatically), whereas `OmegaHIP` and `llama.cpp` load the identical GGUF files directly.
> - **Where `Strata 0.1.101` wins**: On Qwen4, latest `Strata 0.1.101` (`STRATA_XTX_Q4`) leads in **plain (no-draft) decode** (`146.0` vs `138.8 tok/s`, though 6-task HTTP totals are nearly tied at `12.28 s` vs `12.21 s`) and in **32K long-context DFlash 2 decode** (`150.1` vs `129.1 tok/s`).
> - **Where `OmegaHIP v0.1.9` leads**: On Qwen4 + DFlash 2 practical tasks (`250.6` vs `231.7 tok/s`, HTTP `7.33 s` vs `8.15 s`, with **20/20 exact parity** vs Strata's **2/20**), Qwen4 32K Fast prefill (**`5,006`** vs `3,464` / `3,629 tok/s`), and across **Muse 30B + DFlash 2** (`143.7` vs `100.9` / `78.7 tok/s` practical; **`140.5`** vs `34.4` / `39.8 tok/s` at 32K; **20/20** exact parity vs Strata's **6/20**).
> - **Muse cache disclosure**: In the 240-run session, OmegaHIP Muse reused the 139-token shared system-template prefix (`cache_n = 139`, 0.4% of 32K) while `Strata` had `cache_n = 0`. Pure decode speed (`tok/s`, first-to-last token interval) is unaffected and matches our strict `cache_n = 0` Track E7 session (`143.0` / `130.5 tok/s`); both the session E2E and strict `cache_n = 0` E2E (`12.76 s` / `14.18 s`) are shown below.
> - **Qwen4 Fast + DFlash 2 note**: On 24 GiB Windows WDDM at `ctx = 33,792`, Qwen4 **Standard** mode (`21.07 GiB`) is recommended for DFlash 2 (`250.6 tok/s`, 20/20 exact). Qwen4 Fast + DFlash 2 disables the E7 Block-32 fast verifier and allocates a larger prefill buffer (`21.75 GiB`), dropping to `151.2 tok/s`. Use **Standard** for daily DFlash 2 and **Fast** when prefill speed on huge prompts matters most.

### Summary: Qwen4-35B-A3B (`UD-IQ4_XS` · `cache_n = 0` across all runs)

| Mode | Engine | 6-Task Decode (`tok/s`) | 6-Task HTTP (`s`) | 32K Prefill (`tok/s`) | 32K Decode (`tok/s`) | Peak VRAM (`GiB`) | Normal == DF2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal | **`Strata 0.1.101` (`v0.2.49`)*** | **146.0** | 12.28 | 3,463.9 | **135.8** | 20.85 | — |
| Normal | **OmegaHIP v0.1.9 Standard** | 138.8 | 12.21 | 3,320.8 | 123.8 | 20.64 | — |
| Normal | **OmegaHIP v0.1.9 Fast** | 136.2 | **12.00** | **5,006.1** | 122.3 | 21.51 | — |
| Normal | `llama.cpp b13797` (ROCm 10, E7 ref) | 103.7 | 15.93 | 3,629.2 | 94.9 | 19.75 | — |
| DFlash 2 | **OmegaHIP v0.1.9 Standard** | **250.6** | **7.33** | 3,300.2 | 129.1 | 21.07 | **20 / 20** |
| DFlash 2 | **`Strata 0.1.101` (`v0.2.49`)*** | 231.7 | 8.15 | 3,462.7 | **150.1** | 21.70 | 2 / 20 |
| DFlash 2 | `llama.cpp b13797` (ROCm 10, E7 ref) | 147.1 | 11.75 | 3,634.1 | 102.0 | 20.58 | — |

#### Qwen4 + DFlash 2 Per-Task Decode (256 output tokens · `T = 0`)

| Task | **OmegaHIP v0.1.9 Std** | **`Strata 0.1.101`*** | `llama.cpp b13797` | OmegaHIP HTTP vs Strata / `llama.cpp` |
|---|---:|---:|---:|---|
| Python Code | **334.3 tok/s** | 297.3 tok/s | 184.5 tok/s | **0.86 s** vs 1.11 s / 1.55 s |
| Code Edit | **311.6 tok/s** | 266.9 tok/s | 175.1 tok/s | **0.93 s** vs 1.17 s / 1.65 s |
| Summarization | 242.5 tok/s | **249.7 tok/s** | 154.5 tok/s | 1.51 s vs **1.44 s** / 2.13 s |
| Prose / Writing | **188.7 tok/s** | 172.5 tok/s | 115.0 tok/s | **1.58 s** vs 1.70 s / 2.40 s |
| Japanese | 154.2 tok/s | **155.6 tok/s** | 99.4 tok/s | 1.89 s vs **1.88 s** / 2.73 s |
| Number Sequence | **545.6 tok/s** | 391.5 tok/s | 227.1 tok/s | **0.57 s** vs 0.85 s / 1.29 s |

### Summary: Muse Glimmer 1.5 30B (`INT4-Q4_K` · `reasoning_effort = low`)

| Mode | Engine | 6-Task Decode (`tok/s`) | 6-Task HTTP (`s`) | 32K Prefill (`tok/s`) | 32K Decode (`tok/s`) | Peak VRAM (`GiB`) | Normal == DF2 |
|---|---|---:|---:|---:|---:|---:|---:|
| Normal | **`Strata 0.1.101` (`v0.2.49`)** | **48.3** | **34.67** | 1,064.0 | **44.3** | 15.13 | — |
| Normal | **OmegaHIP v0.1.9 Fast** | 45.5 | 35.24 *(35.86 @ `cache=0`)* | **1,394.6** | **44.3** | 15.70 | — |
| Normal | **OmegaHIP v0.1.9 Standard** | 45.3 | 35.76 *(36.43 @ `cache=0`)* | 790.0 | 42.4 | 15.64 | — |
| Normal | `llama.cpp b13797` (ROCm 10, E7 ref) | 44.4 | 37.76 | 1,038.5 | 43.2 | 14.98 | — |
| DFlash 2 | **OmegaHIP v0.1.9 Fast** | **143.7** | **12.12** *(**12.76** @ `cache=0`)* | **1,387.1** | **140.5** | 17.58 | **20 / 20** |
| DFlash 2 | **OmegaHIP v0.1.9 Standard** | **130.2** | **13.53** *(**14.18** @ `cache=0`)* | 789.2 | **109.5** | 17.52 | **20 / 20** |
| DFlash 2 | **`Strata 0.1.101` (`v0.2.49`)** | 100.9 | 18.07 | 1,063.0 | 34.4 | 16.94 | 6 / 20 |
| DFlash 2 | `llama.cpp b13797` (ROCm 10, E7 ref) | 78.7 | 22.57 | 1,011.8 | 39.8 | 17.60 | — |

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

For head-to-head external comparisons:

```powershell
# OmegaHIP v0.1.9 (empty-KV comparison)
$env:OMEGA_KV_CACHE_GIB = '0'
$env:OMEGA_RADIX_CACHE = '0'
$env:OMEGA_PREFIX_SLOTS = '1'
$env:QWEN4_MTP = '0'
$env:QWEN4_PREFIX_CACHE = '0'
.\omega-hip.exe serve .\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  --draft .\models\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf --ctx 33792 --listen 127.0.0.1:19488

# llama.cpp (Windows ROCm 10.0)
llama-server.exe -m .\models\Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf `
  -ngl 999 -np 1 -c 33792 -fa on -ctk f16 -ctv f16 --cache-ram 0 `
  --reasoning off -ot per_layer_token_embd=CPU `
  --spec-type draft-dflash2 -md .\models\Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf -ngld 999
```

Have an **RX 7600 / 7700 XT / 7800 XT / 7900 XT / 9070 XT**? Share your results via the [GPU Compatibility & Benchmark Report](https://github.com/kanten2/OmegaHIP/issues/new?template=gpu_report.yml) template!
