## What's new

- Automatic memory checks, a model guide, rescan and synchronized English/Japanese tabs.
- OpenAI function calling with JSON, SSE and tool history on four Qwen models. The client validates and runs functions. Required or named choices and active Inkling tools return HTTP 400.
- Startup stage logs, diagnostics and a short benchmark via doctor and bench or the built-in UI.

## RX 7900 XTX results

With warm OS caches, median switching times ranged from 3.689 to 4.556 seconds across 12 directions. Qwen4 greedy MTP reduced total decode time for 452 tokens from 4.185 to 3.401 seconds. Qwen4 and Qwen3.8 also have long-prompt improvements.

## First run

Download the Windows ZIP and its .zip.sha256 from the [official release](https://github.com/kanten2/OmegaHIP/releases/tag/v0.2.0). Before extraction, run this line in PowerShell in the download folder. Continue only if it prints **True** and you trust the source. A checksum alone cannot identify the publisher.

~~~powershell
$z='omega-hip-v0.2.0-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

The executable is unsigned. If SmartScreen warns about an unrecognized app, check the filename and source before choosing **More info → Run anyway**. Stop on errors, a policy block or a malware alert. Keep protection enabled.

Extract to a new writable folder. Install a compatible Radeon driver and Visual C++ x64 runtime. Preview with `.\omega-hip.exe setup --dry-run` and confirm with `.\omega-hip.exe setup --apply`. Setup prefers local HIP and can extract three verified DLLs directly from the official AMD wheel and fetch six pinned companion DLLs. Add your GGUF to `models/`, run `.\omega-hip.exe doctor` and open `start-webui.bat`.

Only the 24 GiB RX 7900 XTX was tested. Qwen3.5-9B Q4_K_M passed simulated 8/12/16 GiB limits. Physical smaller cards and RDNA4 are unverified. Models and runtime DLLs are separate.

## Earlier development charts

<details>
<summary>Historical images only</summary>

![chat](../../docs/images/chat-en.png)

![overview](../../docs/images/overview-en.png)

![switch](../../docs/images/switch-en.png)

![prefill](../../docs/images/prefill-en.png)

![decode](../../docs/images/decode-en.png)

</details>
