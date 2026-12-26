# OmegaHIP v0.1.7 for Windows x64

**Décodage bit-exact Qwen3.6-35B-A3B jusqu’à 183 tok/s (+39,6 %), accélération des 3 modèles denses, cache KV Pinned+NVMe à 3 niveaux sur les 7 modèles et Tool Calling natif + Vision pour Inkling 2 Mini.**

Les empreintes identiques portent sur les tests texte listés. Vision utilise FP16 WMMA sur RDNA3 et peut modifier l’OCR ou les réponses (`OMEGA_VISION_WMMA=0` pour revenir en arrière).

L’interface web intégrée prend en charge 10 langues (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

![Gains de vitesse pour Qwen4, Qwen3.6 et Muse Glimmer 1.5 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · Vitesse de génération (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| Quantification | Phase 20 | Prose | Japonais | Python | Suites |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210,37 | 192,36 | 264,77 | 266,48 |
| `UD-IQ4_XS` | ON | **226,71** | **207,10** | **290,86** | **286,69** |
| `UD-IQ3_XXS` | OFF | 198,92 | 205,46 | 245,60 | 364,11 |
| `UD-IQ3_XXS` | ON | **214,97** | **222,69** | **286,66** | **411,55** |

Phase 20 ne s’active que si une RX 7900 XTX est détectée. Phase 20 a accéléré les huit tests dans les deux ordres. Si la mémoire épinglée ne peut pas être allouée, les transferts deviennent synchrones. `QWEN4_PHASE20=0` prime sur les réglages individuels.

Pour les 32 essais, les 12 premiers chiffres hexadécimaux du SHA-256 de la sortie correspondaient à ceux de M1. Un test distinct sur 11 entrées par quantification a confirmé que les logits FP32 des 248 320 éléments du vocabulaire étaient identiques bit à bit à ceux de M1 sur 934 positions.

**ABBA + BAAB** (`F86CF897` → `6222F619`) — Avec Phase 20 activée dans les deux versions, le temps total de génération a augmenté de 0,025 % après correction. Le débit en japonais avec IQ4_XS a baissé de 0,62 %.

## Nouveautés principales

- **Qwen3.6-35B-A3B jusqu’à 183 tok/s (+38,0 % à +39,6 %, 100 % SHA-256 identique)** : GEMV `Q8_0` Wave-per-row 32 voies coalescentes, LDS `uint4` 128 bits et chemins MoE fusionnés atteignent **183,03 tok/s** sur `ja_256` et **181,66 tok/s** sur `gen_512` (`-1,103 s`) sur RX 7900 XTX (16/16 passes ABBA identiques, `0 B` VRAM en plus, `QWEN35_MOE_FAST=0`).
- **Accélération bit-exacte du décodage et du prefill WMMA long sur modèles denses** : Décodage `Qwen3.5-9B` **98,9 → 108,0 tok/s (+9,3 %)**, `Qwen3.8-27B` **42,7 → 43,7 tok/s (+2,3 %)**, `Qwen3.5-27B-Q3_K_M` **49,7 → 50,5 tok/s (+1,6 %)** (36/36 SHA-256 identiques) ; prefill WMMA long (`TILE=128`, 3 982 tok) jusqu’à **2 196 tok/s (+75,2 %)** sur 9B, **616 tok/s (+39,6 %)** sur 3.8-27B, **680 tok/s (+51,6 %)** sur Q3_K_M et **1 607 tok/s (+78,2 %)** sur Qwen3.6 (`QWEN35_MOE_GEMM=1`).
- **Cache KV Pinned + NVMe `.okv` à 3 niveaux unifié sur les 7 modèles** : Intègre les 4 modèles `qwen35` (GPU → RAM épinglée → NVMe SSD) avec budget LRU strict, reprise sécurisée sur erreur DMA et pré-validation `.okv`.
- **HIP Graphs et validation de contrat WMMA 5 ISA** : Graphes de vérification multi-largeurs Qwen4 (`active = 2 / 3 / 4`), Verify Graph DFlash 2 + Post-Norm fusionnée Muse (`MUSE_VERIFY_GRAPH=1`, +1,8 % à +2,9 %, jusqu’à **290,3 tok/s**, 16/16 identiques) et contrôle automatique **700/700** (`build_hip_targets.py --verify`).
- **Inkling 2 Mini Tool Calling + Vision et interface améliorée** : Prend en charge `auto`, `none`, `required` et fonction nommée avec images, persistance des réglages Web UI et outil Open WebUI `v0.1.7`.

## Installation ou mise à jour

1. Téléchargez `omega-hip-v0.1.7-windows-x64.zip` et son fichier `.sha256`, puis vérifiez dans PowerShell (ne continuez que si `True` s’affiche) :

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrayez dans un nouveau dossier et conservez l’ancienne version jusqu’à validation.
3. Conservez vos fichiers GGUF et DLL runtime compatibles (ou lancez `.\omega-hip.exe setup --dry-run` puis `.\omega-hip.exe setup --apply`).
4. Placez les modèles dans `models/`, lancez `.\omega-hip.exe doctor --report` puis ouvrez `start-webui.bat` (port `19488`).
