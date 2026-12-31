# OmegaHIP v0.1.8 for Windows x64

**Faster long prompts for Qwen4 and Muse, shared prefix caching and the Anthropic Messages API**

Start with Standard. For long documents, try Fast in the chat input bar. Fast changes rounding and can change the answer.

![OmegaHIP v0.1.8 for Windows and AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-en.png)

## 32K prompt processing

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| Model | Standard | Fast |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Input tokens per second, averaged over two runs on the E7 benchmark build. Each prompt contained 32,768 tokens. No draft or KV reuse.

[32K prompt processing · RX 7900 XTX](../../docs/images/v018-prefill-en.png)

## What changed

- Qwen4 now uses Block-32 in Standard on the RX 7900 XTX. DFlash 2 verification reuses weights across draft tokens with the five-layer Q4_K_M draft. Muse Glimmer improves long prompts in Fast and fixes a stability issue with Standard and DFlash 2 at 32K.
- Qwen4 and Muse can reuse common prompt prefixes in RAM when the cache budget allows. Compatible clients can send JSON or stream events through `POST /v1/messages`.

![Qwen4 generates Python at 334.2 tok/s. At 32K, Standard and Fast process 3,334 and 5,008 tok/s on Qwen4, 790 and 1,397 tok/s on Muse.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-en.png)

## Quality checks

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| Correct answers | Previous | Standard | Fast |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

A separate Qwen4 test compared the previous rounding order, Standard and Fast. All three retrieved three codes in order in 50/50 long prompts. The code test used chat prompts and the official HumanEval checks. Individual answers differed. To use the previous rounding order, set `QWEN4_B32_EXACT=0` before starting in Standard.

![Custom HIP kernels and 120,931,840 bit-identical FP32 logits in the Qwen4 verification run](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-en.png)

## Install or upgrade

1. Download `omega-hip-v0.1.8-windows-x64.zip` and its `.sha256` file from the same release. In that folder, run the following PowerShell command. Continue only if it returns `True`.

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extract to a new folder. Keep the previous installation until the new one works. The unsigned app may trigger SmartScreen. Check the source and filename before choosing **More info → Run anyway**. Stop on a threat warning.
3. Keep existing GGUF files and compatible runtime DLLs. The ZIP includes neither. To set up missing DLLs, run `.\omega-hip.exe setup --dry-run`, review the plan, then run `.\omega-hip.exe setup --apply`.
4. Put the model files in `models/`. Run `.\omega-hip.exe doctor --report`, then open `start-webui.bat`. The local page uses port `19488`.

Only the RX 7900 XTX (24 GiB) has been tested on hardware. Lower VRAM limits were simulated. Other targets are experimental and RDNA4 uses the non-WMMA path.

![Features and setup in four steps](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-en.png)
