# Developing OmegaHIP

For installation, follow the [release guide](README.md) and [agent checklist](docs/AGENT_SETUP.md).

## Build and test on Windows x64

Use a Visual Studio x64 developer shell with the C++ tools, Windows SDK and stable MSVC Rust supporting edition 2024. Run from the repository root.

```powershell
cargo test --release --locked
cargo build --release --locked
.\target\release\omega-hip.exe --help
```

Cargo embeds the supplied HIP code objects and calibration tables. To rebuild the HIP matrix, set `$rocm` to the Windows ROCm SDK root and `$ggml` and `$nvfp4` to the directories containing the matching `ggml-common.h` and `nvfp4_hip.h`. Run `python tools/build_hip_targets.py --rocm $rocm --ggml $ggml --nvfp4 $nvfp4` before repeating the Cargo build. Keep the [ggml notice](release/v1/ggml-MIT.txt) with distributions.

## Verify a release

Use Python 3.10+ with Jinja2, regex and tokenizers, and install the Rust documentation component for the standard library notices. Set `Q4_FIRST` and `Q4_SECOND` in the process environment to the two Qwen4 shards in order. Set `$config` to the matching tokenizer/tokenizer.json with pre_pattern and ignore_merges.

```powershell
New-Item -ItemType Directory -Force target | Out-Null
$env:Q4_CASES = 'target/q4-cases.json'
python -X utf8 tools/check_qwen4_text.py $env:Q4_FIRST $config $env:Q4_CASES
python -X utf8 tools/package_release.py
python -X utf8 tools/test_setup_docs.py
```

Packaging runs both additional model layout and tokenizer tests and writes the ZIP and SHA-256 sidecar under `dist/`. An offline Cargo source configuration can be supplied with `--config <toml>` to the packaging script. The guide test uses no GPU. For live launcher tests, use [test-setup-guides.ps1](tools/test-setup-guides.ps1) in PowerShell 7 with `-Models` (four bases and two drafts), `-Runtime` (DLL directory) and `-TempParent` (scratch directory on the model volume). Reserve port 19488. BAT tests open the default browser.

To test the embedded chat in multiple browser locales, install Chrome and make Playwright available to Node.js. Run `node tools/test_ui_language.cjs .\target\release\omega-hip.exe`. This test uses temporary browser profiles and mock load and chat responses. No model weights or GPU are needed.

### Prepare the GitHub Releases body

The Markdown files in `release/v1/` use relative image links for the repository and extracted ZIP. For the GitHub Releases editor, run the following in the public checkout with PowerShell 7. Enter the public repository as `owner/repository`. The release tag must include `docs/images/`. Paste the generated English or Japanese Markdown from `dist/` into the release editor.

```powershell
$repo = Read-Host 'Public GitHub owner/repository'
if ($repo -notmatch '^[\w.-]+/[\w.-]+$') { throw 'Expected owner/repository' }
$base = "https://raw.githubusercontent.com/$repo/v0.2.0/docs/images/"
New-Item -ItemType Directory -Force dist | Out-Null
foreach ($name in 'RELEASE_NOTES.md', 'RELEASE_NOTES.ja.md') {
    $note = Get-Content "release/v1/$name" -Raw -Encoding utf8
    $note.Replace('../../docs/images/', $base) | Set-Content "dist/$name" -Encoding utf8NoBOM
}
```

## Shared GPU and performance changes

Coordinate all GPU runs on a shared RX 7900 XTX using the Windows mutex `Local\Inkling-RX7900XTX`. Hold it through the run and release it in a finally block. Dot-source [gpu-availability.ps1](tools/gpu-availability.ps1) and require an empty `Busy` from `Get-InklingGpuState` immediately before each launch. Wait for competing workloads. Never stop them. Skip GPU work if status cannot be verified. Monitor during measurement with `-Runner` set to the test process ID. Discard and repeat any run affected by contention.

For performance changes, check output correctness first. Compare the same binary with the change off, on, on, off (ABBA), keeping prompts, seeds, cache state and hardware settings fixed. Report both orders together. For each task include generated tokens, before/after ms/token and tokens/s, and seconds saved or added for the entire decode. For HTTP include the measured change in seconds from submission to completion.

Retain raw JSON privately. Update the public benchmark table and progress notes with sanitized results, verification details, build commands and remaining work. Document new flags or kernel build steps in both guides. Check for local paths and private model names before submitting changes.

## Portable setup and UI checks

Run `node tools/test_i18n.cjs` for key, placeholder and template parity. Add translations to web/i18n.js, reference them with @keys in static UI text and tr() in code, and keep model content outside translation lookup. Run `node tools/test_ui_language.cjs <exe>` for the offline two-tab and language tests. The Rust tests for managed files use a loopback fixture and the Windows system curl and tar.

The optional `node tools/test_setup_ui.cjs <exe>` test requires a trusted local HIP_PATH and explicit network approval for the pinned asset. It creates an isolated portable copy under target. For hardware checks with compatible models and a verified idle GPU, use PowerShell 7 and `./tools/test-diagnostics.ps1 -Engine $exe -Models $models -Runtime $runtime`. The script holds the GPU mutex, uses an ephemeral loopback port and writes results under target. Browser tests require Chrome and Playwright.
