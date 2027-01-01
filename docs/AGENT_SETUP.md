# OmegaHIP · Windows setup for coding agents

Given a repository URL, aim for one working local conversation. Use the [English guide](../README.md) or [日本語](../README.ja.md) for the exact filenames and PowerShell tests. Keep a record of what you started and verified.

## v0.1.9

OmegaHIP v0.1.9 expands support to **16 architectures and 20 GGML tensor formats** (`F32` through `MXFP4`). Compatibility depends on tensor types and dimensions. Alongside the five flagship engines (`qwen35`, `qwen35moe`, `qwen4exp`, `muse-glimmer`, `inkling2_loop`), the new universal `StdTransformer` backend runs `llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss`, and `deepseek2` (both Absorbed MLA and Legacy Unabsorbed MLA) with 8-format `sudot4` Fast kernels + HIP Graph, 3-tier multi-slot KV Prefix Cache (GPU Live + Host RAM + NVMe `.okv`), and 4K–16K batched prefill. Run `omega-hip.exe inspect-compat <model.gguf>` (add `--json`) before loading to verify every tensor's quantization and `Fast`/`Compat`/`Unsupported` status without touching the GPU.

Qwen4 and Muse continue to reuse shared prompt prefixes in RAM. Start with Standard. Fast can shorten input processing and may change answers. Qwen4 Standard on RX 7900 XTX uses Block-32 rounding (`QWEN4_B32_EXACT=0` to revert). Anthropic Messages clients can use `POST /v1/messages` for JSON or streaming.

Images require a matching projector (`mmproj`). FP16 WMMA on RDNA3 can change OCR and answers. Set `OMEGA_VISION_WMMA=0` before starting to revert the vision path. Text hash comparisons do not cover images.

Selected Ollama endpoints only. Model downloads, creation and deletion are unsupported.

GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

Embedding checks cover BGE-small-en-v1.5 F16 in English. Other models and languages need separate validation. `POST /v1/embeddings`


The built-in UI defaults to Japanese for Japanese browser locales and English otherwise. A manual selection at the top right overrides this for the same origin when storage is available. Look for “GPU load complete” or “GPU へのロード完了”. Changing the interface language does not set the response language.

Download the Windows ZIP and its .zip.sha256 from the [official release](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.9). Before extraction, run this line in PowerShell in the download folder. Continue only if it prints **True** and you trust the source. A checksum alone cannot identify the publisher.

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

The executable is unsigned. If SmartScreen warns about an unrecognized app, check the filename and source before choosing **More info → Run anyway**. Stop on errors, a policy block or a malware alert. Keep protection enabled.

Agents must leave SmartScreen decisions to the user.

## Runtime workflow

Check the release hash and licenses below first. Preserve portable installs. Run `omega-hip.exe setup --dry-run` to inspect a plan without networking. Set HIP_PATH to a trusted local SDK if needed. For offline use, run `setup --offline --apply` or follow the README manual placement table. For missing managed DLLs use `setup --managed-only --apply` with approval for the 152 MB v0.2.3 GitHub asset. The combined `setup --apply` verifies the pinned ZIP and individual DLLs before installation. Use `--skip-inkling` for Qwen-only deployments. Use `--yes` only when authorized. Never overwrite conflicting files. Setup does not install the AMD SDK or change custom runtime directories. Run `omega-hip.exe doctor --json` under the GPU coordination rules below before loading weights.

For Radeon Adrenalin systems without the HIP SDK, inspect `hip_source` in the preview. Prefer local HIP. If missing, review the [AMD ROCm SDK Core 10.0.0 Windows wheel](https://stable.repo.amd.com/rocm/core/whl-next/rocm-sdk-core/rocm_sdk_core-10.0.0-py3-none-win_amd64.whl) (758,050,981 bytes), its terms and the three DLL hashes with the user before approving `setup --apply`. The PC fetches directly from AMD. OmegaHIP does not redistribute the wheel. Only amdhip64_7.dll, amd_comgr.dll and rocm_kpack.dll are extracted after verification. Use `--download-hip` for explicit selection and `--hip-only` to omit the managed ZIP. Keep offline environments on `--offline` or manual setup.

Local GET `/api/status` exposes state, resource use and the last completed chat's timings without prompts. POST `/api/system/setup` accepts JSON `{"offline":true}` for a local preview or `{"managed_only":true}` for the pinned download preview. Installation additionally requires both `"apply":true` and `"confirm":true`. For AMD alone preview {"download_hip":true,"hip_only":true} as application/json and include the approved amd.sha256 as amd_sha256 on apply. Poll GET `/api/system/setup/progress` for stages. Use the built-in confirmation dialog where possible. Keep Host and Origin on the server's loopback origin.

### Check memory before loading

Start the folder router even with an empty `models/`. The guide links to the model repositories. Review and copy an `hf` command, then run it yourself in the application directory. OmegaHIP does not download weights. Place all shards together and keep DFlash 2 beside its base. Unload any active model, choose **Rescan models** and check the badges in all tabs. The local router also accepts a same-origin JSON POST with `{}` at `/api/models/rescan`.

The RX 7900 XTX (24 GiB) is the tested configuration. Other cards are experimental. Check `doctor --json` for the per-model `fitness`. Estimates include the uploaded GGUF regions, workspace, context, optional draft and a 1 GiB WDDM reserve. The worker checks current free memory again. `recommended` uses normal settings. `fits_reduced` drops the draft or MTP first, then reduces cache and supported prefill widths, then limits automatic context. Explicit context stays fixed. `insufficient_vram` blocks the load. For 8, 12 or 16 GiB, start with Qwen3.5-9B Q4_K_M. Unknown means the file or device could not be assessed.

### Muse Glimmer 1.5 (text setup)

| Item | Action |
|---|---|
| Base | Put `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` in `models/`. The HIP runtime is required. |
| Optional DFlash 2 | Place `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` beside it and rescan. Verify pairing in `doctor --report` and actual use in the startup log. |
| Memory | Start with 4,096 context on the RX 7900 XTX (24 GiB). Lower limits can disable the draft. Do not promise physical 16 GiB support. |
| Accuracy | Leave `MUSE_WMMA` unset for standard prefill. FP16 is opt-in and may change answers. |

### Qwen4

Qwen4 requires both shards of the same quantization (UD-IQ3_XXS, UD-IQ4_XS, UD-IQ4_NL, UD-Q4_K_S or UD-Q4_K_M). A compatible Qwen4 DFlash 2 draft replaces built-in MTP when paired and within budget. To use MTP, omit the draft. On the RX 7900 XTX, leave standard prefill and Adaptive MTP enabled for first use. Keep temperature at zero for deterministic comparisons. Set QWEN4_MTP_ADAPTIVE=0 to fix the verification width or QWEN4_MTP_SAMPLE=0 to disable non-greedy speculation. Sampling with `top_p=1` uses ordinary decoding. With `0 < top_p < 1`, a width-2 draft can be verified against the target distribution. QWEN4_PREFILL_FAST_WMMA=1 is optional and can change long-prompt answers. Direct serve accepts --ctx 2..131072 subject to the memory budget.

Qwen4 maps PLE in system memory. Prefer 64 GiB or more and check available RAM before switching. At 32 GiB or less, or below 8 GiB free, expect a warning. For testing only, `OMEGA_VRAM_LIMIT_GIB` and `OMEGA_RAM_LIMIT_GIB` cap reported capacities at positive whole GiB. Unset both to use physical values. These caps do not emulate slower hardware or constrain OS allocations. Rebuild with `cargo build --release --locked`.

### Candidate for 8 / 12 / 16 GiB

Use [Qwen3.5-9B Q4_K_M](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) (5.68 GB, tested here with text input) with 2,048 context and no draft. We tested simulated capacity limits on the RX 7900 XTX. Physical 8 / 12 / 16 GiB cards, other 9B quantizations and vision at these reduced limits remain unverified.

Check available space and get approval before downloading. Copy the command from the empty model guide, run it in the application directory, then select **Rescan models**. Check the recommendation and `fitness` in `doctor --json`.

    hf download unsloth/Qwen3.5-9B-GGUF Qwen3.5-9B-Q4_K_M.gguf --revision 3885219b6810b007914f3a7950a8d1b469d598a5 --local-dir models

SHA-256 `03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8`

**Optional 16 GiB test model.** Place [Qwen3.5-27B-Q3_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-27B-GGUF/tree/3221f178a6b842d04f1fb42f1c413534adcc0a6a) (13.51 GB) in `models/`, rescan and check `doctor --json`. Use no DFlash 2. Context defaults to 2,048. Set `QWEN35_Q3K_CONTEXT=4096` before startup to test 4,096. The RX 7900 XTX passed both simulated 16 GiB budgets (13.67 / 13.79 GiB peak). Physical 16 GiB GPUs remain unverified. Keep 9B as the first choice.

RX 7900 XTX auto-configuration enables WMMA for 64-token Q3_K FFN tiles. Accumulation order can change logits. Set `QWEN35_Q3K_PREFILL_FAST=0` before startup to restore the previous path. This optimization excludes single-token decode and RDNA4.



On the RX 7900 XTX, 16/16 two-turn checks reused the prefix across four Qwen models, thinking on/off and JSON/SSE. A tool-only reply has null JSON content and no SSE text, even after thinking. Auto selection can still guess missing arguments.

## Before downloading

1. Confirm the repository, tag and destination. Prefer its Windows x64 release over a source build. For v0.1.9 look for `omega-hip-v0.1.9-windows-x64.zip` and `omega-hip-v0.1.9-windows-x64.zip.sha256`. Compare the ZIP hash with the first field of the sidecar. Stop on mismatch. If assets are missing, check for a user-provided local copy and report what is missing. Do not substitute an unrelated binary.
2. Check the Radeon model, dedicated VRAM, RAM, Windows driver and free space. First locate the user's existing weights. Before large downloads confirm model, quantization, source, license, destination and total size including all shards, optional drafts and temporary copies. Do not silently download every model or overwrite existing files.
3. Inspect and extract the archive into a new directory. Look for trusted HIP installations via HIP_PATH, AMD ROCm version folders under Program Files and PATH. Setup checks these sources and ROCM_PATH. Serving uses the runtime search order in the README. Use a matched set from the README. The file-drop launcher requires runtime/bin next to the executable.
4. Never stop another inference process, reclaim a busy GPU, change firewall rules or enable Docker features without authorization. Follow applicable GPU coordination rules. If GPU availability cannot be verified, perform only offline checks and report what remains. If 19488 is occupied, use a verified free loopback port with `--listen`. Do not mistake another listener for your server.

## GPU and memory requirements

|Radeon GPU or target|Windows x64 validation|
|---|---|
|AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB)|Only GPU tested on hardware and benchmarked (Windows 11)|
|`gfx1101`, `gfx1102`|Experimental. Prebuilt kernels passed static checks only. No hardware tests.|
|RDNA4 (`gfx1200`, `gfx1201`)|Experimental. Prebuilt kernels passed static checks only. No hardware tests. WMMA is disabled for safety. Numerical behavior and speed still need testing on these GPUs.|

The larger models and benchmarks assume **24 GiB of VRAM**. On cards with **16 GiB or less**, the base model, optional draft and working buffers may exceed available VRAM. For Qwen4, we recommend **64 GiB of system RAM**. Testing used 128 GiB. Treat 32 GiB as a possible minimum only. We have not tested memory pressure at 32 or 64 GiB.

The external DLLs described here, including `llama.dll` and `nvfp4_hip.dll`, were tested on `gfx1100` only. For another GPU, verify the required DLLs and their dependencies against your GPU, driver and HIP runtime before using them.

Before downloading weights, identify the actual GPU and HIP target. For a different GPU or less than 24 GiB of VRAM, report the validation status and check free dedicated VRAM and system RAM against the base, draft and working buffers. Do not infer compatibility from the target name or promise the published speeds. If GPU availability or required DLL compatibility is unknown, limit the session to offline checks.

## Draft selection

- The folder router pairs drafts in the same directory. It ignores case, normalizes spaces and underscores to hyphens and strips a leading `dflash-` or `dflash2-` before matching the family. The keys are `Muse-Glimmer-1.5`, `Muse-Glimmer`, `Qwen3.8-27B`, `Inkling-2-Mini`, `Inkling2-Mini` and `Inkling2Mini`. Use the same key on both files. The router accepts a separate `dflash`, `dflash2` or `dflash-2` token. If multiple candidates match, the first in sorted order wins. Verify the Model and Draft log lines.
- Dropping a file uses case-insensitive PowerShell matching. It rejects names containing `draft` or `dflash` and excludes later shards. Pairing requires the base to match `^(Inkling[-_. ]?2[-_. ]?Mini|Qwen3\.8[-_. ]27B)\b`. A sibling must start with the same matched prefix followed by a word boundary, then match `.*dflash[-_. ]?2\b`. The first candidate by Sort-Object Name wins. A recognized Inkling base without a candidate disables speculation.
- In direct CLI mode pass `--draft` for deterministic selection. Qwen3.8 does not search siblings. For Muse, keep a single matching draft beside the base. Direct serve can select a sibling containing both “muse” and “dflash”. Inkling Auto-Config uses the explicit path first, then INKLING_SPEC_DRAFT_GGUF. Unless INKLING_SPEC_DFLASH2 is 0, it can fall back to the first sibling GGUF containing both “dflash” and “draft” in filesystem order without checking the family. Inspect inherited overrides, never change global settings.

## First check and performance report

After checking GPU availability, run `omega-hip.exe doctor --json` with the intended `--runtime-bin` and `--models-dir`. Inspect support, DLLs, split sets, draft pairing and ports. Use `doctor --report` for sharing. Do not upload raw logs or arbitrary model paths. Only run a benchmark on an authorized idle server after confirming the model ID in `/v1/models`. Run `omega-hip.exe bench --url http://127.0.0.1:19488 --model "<id>" --tokens 64 --json`. Use `--markdown` for a shareable table.

Check the selected HIP index, skipped devices and Windows display driver. Unsupported Ryzen iGPUs are skipped automatically. In PowerShell, `$env:HIP_VISIBLE_DEVICES="1"` exposes only GPU 1 and `$env:ROCM_DEVICE="0"` selects that visible adapter. Driver updates are advisory. Only RX 7900 XTX (24 GiB) has full hardware coverage. For other cards such as RX 7600, 7800 XT or 9070 XT, review the sanitized `doctor --report` (paths, user and host names omitted) and share it with model, symptoms and reproduction steps via [GitHub Issues](https://github.com/kanten2/OmegaHIP/issues).

GET `/api/system/doctor` and POST `/api/system/bench` with JSON `{"model":"<id>","tokens":64}` are local only. Cancel with POST `/api/system/bench/cancel` and `{}`. The startup object in worker `/health` and router model_ready logs uses milliseconds. Vocabulary can overlap upload. Do not sum the intervals.

## Lifecycle checks

Check the binary version first. On a free loopback port, test the composer stop button, then **Generation settings → Unload model** and **Exit OmegaHIP**. Closing a tab leaves the server running. Use Ctrl+C or `omega-hip.exe stop --port <port>` on 127.0.0.1 only for the instance you started.

POST `{}` as `application/json` to `/api/generation/stop`, `/api/models/cancel`, `/api/models/unload` or `/api/system/shutdown`. Check the listener survives unload and the child exits. Direct serve returns 409 for unload and requires shutdown. Verify PID disappearance, dedicated memory and port reuse separately. Capture the router's JSON fields `stop_prev_ms`, `spawn_to_ready_ms` and `total_switch_ms`. Check working-directory `logs/crash-*.log` for panics and redact paths before sharing.

## Verify and hand off

1. Run help and the applicable offline draft checks in the README. Record exit status. A matching pair does not establish GPU compatibility.
2. Start direct `serve` on the requested base (first shard for Qwen4). Wait for its Web UI log. Verify GET `/health` returns status ok and GET `/v1/models` lists the expected ID. Direct IDs include the shard suffix by default. For the first test, use a short prompt and a small output limit (e.g. `max_tokens` of 32). On another GPU or below 24 GiB, start with the base alone. Check the startup log for an automatically selected draft before sending. Verify the answer and memory use before adding a draft or increasing the limit.
3. For model switching, stop only your test process before starting the auto router. Check GET `/v1/models`, POST `/api/models/load` with the chosen ID and confirm status ready. Verify a short answer through the UI or POST `/v1/chat/completions` with that ID, a user message and a small positive max_tokens. The router has no `/health` route (404). Check health during the direct test, or mark it inapplicable if only router mode was requested. Loading can evict the active model.
4. Report release hash, installation, model and runtime locations, mode, port, browser and API URLs, model IDs, health and load responses, generation result and unresolved issues. Say whether the server is running, how to restart it and how to stop it with Ctrl+C. A model list alone does not verify inference.

## Function calls over the chat API

Qwen4 uses the GGUF control IDs for the example and for previous function calls, including when thinking is disabled. Keep the assistant's structured calls in history. Do not insert XML into user messages. With parallel calls disabled, OmegaHIP rejects multiple calls in the response without adding an extra instruction to the Qwen4 template. In auto mode the model can still choose text.

Muse Glimmer 1.5, Qwen4-35B-A3B, Qwen3.8-27B, Qwen3.6-35B-A3B, Qwen3.5-9B, Qwen3.5-27B Q3_K_M and Inkling 2 Mini accept OpenAI function tools at `POST /v1/chat/completions` through the router or a direct server. Use the model ID from `/v1/models`.

```json
{"model":"MODEL_ID","messages":[{"role":"user","content":"Get the weather in Tokyo."}],"tools":[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"tool_choice":"auto","parallel_tool_calls":false}
```

- With `auto` (default), a text answer is valid. `none` hides definitions. All seven models accept `required` and a named function declared in `tools`.
- On `finish_reason: "tool_calls"`, append the assistant message including its calls, nullable content and any `reasoning_content`. Parse each `function.arguments` string as JSON. Validate the name, arguments and permissions before running anything in your client. OmegaHIP and its UI never execute functions. `strict` is forwarded as a hint without constrained decoding.
- Append one `{"role":"tool","tool_call_id":"CALL_ID","content":"23 C"}` per ID. Resend the same tools, options and extended messages for prefix reuse. Text parts are accepted. Multiple calls are allowed by default.
- For SSE, concatenate `delta.tool_calls` arguments by index. Text and reasoning stream separately. Calls arrive after generation completes. Wait for the final reason and `[DONE]`. Truncated, malformed, undeclared or excess calls with parallelism disabled yield `length` without executable calls. Retry with a sufficient token limit.

From a source checkout, run `node tools/check_tool_selection.cjs http://127.0.0.1:19488 MODEL_ID` (Node 20+) against an idle local Qwen server. The probe can switch the active model. It sends 24 requests covering six prompts, thinking on/off and JSON/SSE. It checks the selected function and city, arithmetic without calls, and a missing location. Inspect clarification text manually. The probe never runs tools. Add `--city-guidance` to repeat the two Japanese temperature prompts (8 requests) with instructions against guessing the city in both function descriptions. An assistant can ask for clarification and still emit a call. Check arguments against the user’s request before execution. Exit codes are 0 for a match, 1 for a difference or review, and 2 for a request or protocol error.
