# OmegaHIP v0.1.4 for Windows x64

**Muse Glimmer 1.5 30B now runs locally on Windows Radeon.** Start with one text model. Add its DFlash 2 draft when you want faster generation. The built-in chat and the OpenAI-compatible API use the same model files.

| To use | Place in `models/` |
|---|---|
| Text chat | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| DFlash 2 | Add `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` next to the base |

Rescan models or restart the router. The server pairs the draft when the memory budget allows. Check `omega-hip.exe doctor --report` for `Muse Glimmer 1.5` and `Q4_K / paired`. Pairing shows file discovery. The active setting depends on available VRAM.

Use `/v1/chat/completions` for JSON or SSE, parallel function calls and follow-up turns. The client executes the functions. Muse accepts `reasoning_effort` values `low`, `medium`, `high` and `xhigh`. Text input only. No `mmproj` file is needed.

## Switch between Standard and Fast in chat

| Change | How it works |
|---|---|
| Prompt processing | Select Muse or Qwen4 on supported hardware. Click the button next to **Thinking** to switch between **Standard** (default) and **Fast**. The model reloads automatically. |
| Per-model settings | The browser saves the choice by model ID, including separate settings for Qwen4 UD-IQ3_XXS and UD-IQ4_XS. |
| Active mode | Fast turns the button mint green and adds a **Fast prefill** badge. The built-in benchmark records the mode used for the run. |
| Model picker | Memory warnings remain visible without a Recommended label. **DFlash 2 paired** indicates draft detection. **Built-in MTP supported** shows Qwen4’s capability. |

Fast targets long prompts. Rounding differences can change the answer.

## Muse generation speed

| Task | Generated tokens | Decode (token/s) | Time to finish |
|---|---:|---:|---:|
| Code | 255 | **119.56** | 2.35 s |
| English | 255 | 61.75 | 4.24 s |
| Japanese | 255 | 48.82 | 5.34 s |
| Number sequence | 247 | 319.80 | 0.85 s |

Windows x64 · RX 7900 XTX (24 GiB) · Muse Glimmer 1.5 30B INT4-Q4_K · DFlash 2 · default settings. Two HTTP runs averaged per task. Predictable sequences benefit most from speculative decoding. Use the language rows to gauge chat speed.

## Reading a long document

| Muse prefill mode | Prefill (token/s) | Decode (token/s) | Time to finish |
|---|---:|---:|---:|
| Standard | 679.0 | 62.73 | 13.25 s |
| Fast (FP16) · `MUSE_WMMA=1` | **898.2** | 61.81 | **10.45 s** |

For 7,733 input and 127 generated tokens, both modes retrieved the requested value. FP16 reduced end-to-end time by **2.80 s** in this task. Click **Fast** again in chat to return to **Standard**.

## Returning to a conversation

Muse keeps up to four conversation prefixes by default, with a 2 GiB system RAM budget. We switched to a different conversation, then returned to the first one.

| Muse history | Reused tokens | Prompt processing | Time to finish |
|---|---:|---:|---:|
| One slot | 31 | 1.684 s | 2.586 s |
| Four slots (default) | 962 | 0.117 s | **1.078 s** |

We also rechecked Qwen4-35B-A3B UD-IQ4_XS on the same development build `B8484E1E`. With standard precision and a 32K context, it read 30,294 tokens at **1,128.2 token/s** and retrieved the requested value using 21.42 GiB of dedicated VRAM. These were individual checks.

## Qwen and Inkling input processing

Selected projections now use INT8 WMMA on the RX 7900 XTX. The table shows **prefill in token/s at default settings**, including the cases that slowed down.

| Model | Input tokens | Before | After |
|---|---:|---:|---:|
| Qwen3.8-27B UD-Q4_K_M | 128 | 334.25 | **373.30** |
| Qwen3.8-27B UD-Q4_K_M | 1,219 | 709.05 | 709.75 |
| Qwen3.5-27B Q3_K_M | 128 | 242.35 | 236.40 |
| Qwen3.5-27B Q3_K_M | 1,219 | 867.75 | 864.65 |
| Qwen3.5-9B Q4_K_M | 1,219 | 1,357.75 | **1,432.95** |
| Inkling 2 Mini UD-Q4_K_M + DFlash 2 | 1,440 | 904.10 | **933.73** |

On 27B models the large-matrix path still handles most long inputs. Q3_K_M took 13 ms longer at 128 tokens and 5 ms longer at 1,219. Qwen output hashes matched across the rows above. The Inkling long answer changed and matched the reference with WMMA off.

These are development measurements on the same GPU. The Muse speed tables used build `4F77894A`. The other rows compare `4F77894A` and `6AF84656` in ABBA order, with two runs per build. They are not a comparison between published ZIPs.

## Install or upgrade

1. Download `omega-hip-v0.1.4-windows-x64.zip` and its `.sha256` file from the same release. In that folder, run the following PowerShell command. Continue only if it returns `True`.

~~~powershell
$z='omega-hip-v0.1.4-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extract to a new folder. Keep the previous installation until the new one works. The unsigned app may trigger SmartScreen. Check the source and filename before choosing **More info → Run anyway**. Stop on a threat warning.
3. Keep existing GGUF files and compatible runtime DLLs. The ZIP includes neither. To set up missing DLLs, run `.\omega-hip.exe setup --dry-run`, review the plan, then run `.\omega-hip.exe setup --apply`.
4. Put the model files in `models/`. Run `.\omega-hip.exe doctor --report`, then open `start-webui.bat`. The local page uses port `19488`.

Only the RX 7900 XTX (24 GiB) has been tested on hardware. Lower VRAM limits were simulated. Other targets are experimental and RDNA4 uses the non-WMMA path.
