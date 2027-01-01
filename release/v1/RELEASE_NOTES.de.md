# OmegaHIP v0.1.9 for Windows x64

**16 Architekturen · 20 GGML-Quantisierungen, universelle StdTransformer-Fast+Graph-Engine, 3-Stufen-KV-Präfix-Cache und 4K–16K-Prefill**

Die HIP-Spezialkernel der fünf bisherigen Modellfamilien bleiben unverändert. Die Kompatibilität hängt von Tensortypen und Dimensionen ab. Prüfen Sie jede GGUF-Datei vor dem Laden. Schnelleres Prefill kann den Ausgabetext verändern. `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-de.png)

## RX 7900 XTX Highlights (StdTransformer Fast + Graph)

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| Modell (Architektur) | Generierung Fast+Graph | Gegenüber Compat | Eingabe 4K / 16K | Präfix im 2. Durchgang |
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

![OmegaHIP v0.1.9 RX 7900 XTX Benchmarks](../../docs/images/v019-compat-en.png)

## Neuerungen

- **16 Architekturen · 20 GGML-Formate (`F32` bis `MXFP4`)**: Neue `StdTransformer`-Engine für `llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss` (`MXFP4` + Harmony) und `deepseek2` (Absorbed & Legacy MLA) sowie `compat-quant` und `inspect-compat`.
- **8 `sudot4`-Fast-Formate + Dense/MoE/MLA HIP Graph**: **`92,7–215,0 tok/s`** (`3,79×–7,80×` vs. Compat) über 12 echte GGUF-Modelle mit `0,0` Graph-Differenz.
- **3-Stufen-KV-Präfix-Cache & 4K–16K-Prefill**: GPU + Prioritäts-RAM + NVMe `.okv` beschleunigen Turn-2-Prefill um **`7,72×–24,14×`** nach Open-WebUI-Hintergrundaufgaben; barrierefreie Wave32-Attention + Marlin/FP16 WMMA + gruppiertes MoE beschleunigen 4K–16K-Prefill um **`4,53×–11,05×`** (`GLM-4.7-Flash` 16K `-467,4 s`).

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-de.png)

## Installation oder Aktualisierung

1. Lade `omega-hip-v0.1.9-windows-x64.zip` und die zugehörige `.sha256`-Datei herunter und prüfe sie in PowerShell (nur bei `True` fortfahren):

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. In einen neuen Ordner entpacken und die vorherige Version bis zum Test behalten.
3. Vorhandene GGUFs und Runtime-DLLs weiterverwenden (oder `.\omega-hip.exe setup --dry-run` und `.\omega-hip.exe setup --apply` ausführen).
4. Modelle in `models/` ablegen, `.\omega-hip.exe doctor --report` ausführen und `start-webui.bat` öffnen (Port `19488`).

Nur auf der RX 7900 XTX (24 GiB) hardwaregetestet. Weitere RDNA3/RDNA4-GPUs sind experimentell (WMMA auf RDNA4 deaktiviert).

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-de.png)
