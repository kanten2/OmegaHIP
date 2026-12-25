# OmegaHIP v0.1.6 for Windows x64

**DFlash 2 accéléré sur Qwen4, cache NVMe persistant, images, documents et intégration Open WebUI.**

Les empreintes concordent pour les sorties texte présentées. FP16 WMMA sur RDNA3 peut modifier la reconnaissance de texte et les réponses. `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

L'interface de chat intégrée prend en charge 10 langues (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

## Nouveautés principales

- **Graphes HIP légers à largeur courte pour DFlash 2 (`active = 2 / 3 / 7`)** : Avec `0 B` de VRAM supplémentaire, DFlash 2 dépasse désormais le MTP intégré sur toutes les tâches sur RX 7900 XTX (`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`) : texte général `gen_512` **160.10 tok/s** (+12.89 % / +5.85 % vs MTP), génération de code `code_256` **276.84 tok/s**, édition de code `code_edit` **251.86 tok/s** et suite numérique `num_96` **457.52 tok/s**, tous 100 % identiques en SHA-256 à M1.
- **Cache KV NVMe persistant à 3 niveaux (GPU → RAM → SSD NVMe)** : Les longues conversations de Qwen4-35B-A3B et Muse Glimmer 1.5 sont persistées automatiquement sur NVMe (`OMEGA_KV_CACHE_GIB=8` par défaut, `0` pour désactiver). La restauration de 25 203 tokens (`705.4 MiB .okv`) après redémarrage complet prend **272.5 ms**, réduisant la latence totale de 5.731 s à **0.416 s (13.76× plus rapide)** avec un SHA-256 identique.
- **Alias virtuels `-Fast` & libération VRAM pour Open WebUI** : `/v1/models` expose automatiquement `<ModelID>-Fast` sur tous les GPU RDNA3 compatibles WMMA (`gfx1100` / `gfx1101` / `gfx1102` ; RDNA4 reste protégé) sans dupliquer les fichiers GGUF (`OMEGA_FAST_ALIASES=0` pour désactiver). Ajout de `POST /v1/models/unload` pour libérer la VRAM à `0 B` sans arrêter le routeur, et prise en charge de `reasoning_effort: "none"` sur Muse Glimmer 1.5.
- **Web UI intégrée enrichie (10 langues)** : Barre latérale pliable d'historique IndexedDB (recherche, restauration, suppression, export Markdown/JSON et import JSON), pièces jointes texte/code UTF-8 par bouton ou glisser-déposer (jusqu'à 2 Mo) et sélecteur de contexte par modèle (`auto / 4K / 16K / 32K / 64K / 128K`).

## Vision native (7 modèles), ViT WMMA RDNA3 et OCR automatique des PDF numérisés

- **Entrée image native sur les 7 familles de modèles** : Appairage automatique `mmproj-*.gguf` avec `0 o` de VRAM permanente. Vérifié sur RX 7900 XTX (250 questions × 7 modèles : **1 644 / 1 750 exacts** ; Muse **250/250** en `2 143 ms`, Qwen4 **240/250** en `435 ms`, Inkling 2 Mini `369 ms`).
- **Documents et PDF numérisés** : Extraction locale PDF / DOCX / XLSX / PPTX (jusqu'à 20 Mo), OCR visuel automatique pour PDF numérisés, barre latérale d'historique coulissante et badge Vision.
- Seuls les points d’accès Ollama suivants sont pris en charge. Le téléchargement, la création et la suppression de modèles sont exclus.

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  Les tests de plongements portent sur BGE-small-en-v1.5 F16 en anglais. Les autres modèles et langues restent à vérifier. `POST /v1/embeddings` · `--idle-unload` · CORS · `--api-key` · `openwebui/openwebui_omegahip_tool.py`

## Installation ou mise à jour

1. Téléchargez `omega-hip-v0.1.6-windows-x64.zip` et son fichier `.sha256` depuis la même release, puis exécutez la commande PowerShell suivante. Ne continuez que si elle retourne `True` :

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrayez dans un nouveau dossier et conservez l'ancienne version jusqu'à vérification.
3. Conservez vos fichiers GGUF et DLL compatibles (si des DLL manquent, exécutez `.\omega-hip.exe setup --dry-run` puis `.\omega-hip.exe setup --apply`).
4. Placez les modèles dans `models/`, lancez `.\omega-hip.exe doctor --report`, puis ouvrez `start-webui.bat` (port `19488`).
