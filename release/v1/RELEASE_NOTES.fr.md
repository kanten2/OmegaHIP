# OmegaHIP v0.1.9 for Windows x64

**16 architectures · 20 quantifications GGML, moteur universel StdTransformer Fast+Graph, cache KV 3 niveaux et Prefill rapide 4K–16K**

Les noyaux HIP dédiés aux cinq familles existantes restent inchangés. La compatibilité dépend du type et des dimensions des tenseurs. Vérifiez chaque GGUF avant le chargement. Le préremplissage rapide peut modifier le texte généré. `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-fr.png)

## Points forts sur RX 7900 XTX (StdTransformer Fast + Graph)

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| Modèle (architecture) | Génération Fast+Graph | Par rapport à Compat | Entrée 4K / 16K | Réutilisation au 2ᵉ tour |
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

![Benchmarks OmegaHIP v0.1.9 sur RX 7900 XTX](../../docs/images/v019-compat-en.png)

## Nouveautés

- **16 architectures · 20 formats GGML (`F32` à `MXFP4`)** : Nouveau moteur `StdTransformer` pour `llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss` (`MXFP4` + Harmony) et `deepseek2` (Absorbed & Legacy MLA), plus `compat-quant` et `inspect-compat`.
- **8 formats `sudot4` Fast + HIP Graph** : Décodage réel de **`92,7–215,0 tok/s`** (`3,79×–7,80×` vs Compat) sur 12 modèles GGUF avec écart `0,0` en Graph.
- **Cache KV 3 niveaux et Prefill rapide 4K–16K** : GPU + RAM protégée + NVMe `.okv` accélèrent le tour 2 de **`7,72×–24,14×`** après les tâches d'arrière-plan Open WebUI ; attention Wave32 sans barrière + Marlin/FP16 WMMA + MoE groupé accélèrent le Prefill 4K–16K de **`4,53×–11,05×`** (`GLM-4.7-Flash` 16K `-467,4 s`).

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-fr.png)

## Installation ou mise à jour

1. Téléchargez `omega-hip-v0.1.9-windows-x64.zip` et son fichier `.sha256`, puis vérifiez dans PowerShell (ne continuez que si `True` s’affiche) :

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrayez dans un nouveau dossier et gardez l’ancienne version jusqu’à vérification.
3. Réutilisez vos GGUF et DLL existants (ou lancez `.\omega-hip.exe setup --dry-run` puis `.\omega-hip.exe setup --apply`).
4. Placez les modèles dans `models/`, lancez `.\omega-hip.exe doctor --report` et ouvrez `start-webui.bat` (port `19488`).

Testé matériellement uniquement sur RX 7900 XTX (24 Go). Les autres GPU RDNA3/RDNA4 sont expérimentaux (WMMA désactivé sur RDNA4).

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-fr.png)
