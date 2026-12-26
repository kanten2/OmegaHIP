[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · **Français** · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Utilisez votre AMD Radeon sous Windows pour interroger une IA locale sur vos images et documents.**

Le moteur HIP natif intègre une interface de discussion en 10 langues. Aucune installation de Python ou du SDK ROCm n’est nécessaire.

> **Génération de code 290,86 tok/s**　·　**Rédaction 226,71 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

**[Télécharger pour Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7)** · [Notes de version · v0.1.7](release/v1/RELEASE_NOTES.fr.md)

## Premiers pas

1. Installez un pilote AMD compatible et le runtime Microsoft Visual C++ x64. Téléchargez le ZIP et son fichier de contrôle. Vérifiez la somme SHA-256 avant l’extraction.
2. Ouvrez PowerShell dans le dossier extrait. Vérifiez le plan puis confirmez l’installation des bibliothèques.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Placez le GGUF dans `models/`. Qwen4 nécessite les deux parties. Pour les images et les PDF numérisés, ajoutez le fichier `mmproj` correspondant.
4. Double-cliquez sur `start-webui.bat` et choisissez un modèle dans le navigateur. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

## Choix du modèle

Si la mémoire vidéo est limitée, commencez par Qwen3.5-9B. Pour programmer ou poursuivre de longues conversations, essayez Qwen4. Tous les modèles acceptent les images.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Performances mesurées · RX 7900 XTX 24 GiB

**Qwen4-35B-A3B · DFlash 2 Q8_0 · tok/s**<br>
RX 7900 XTX · `ctx=4096` · `T=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| Quantification | Phase 20 | Prose (511) | Japonais (255) | Python (255) | Suites (95) |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210,37 | 192,36 | 264,77 | 266,48 |
| `UD-IQ4_XS` | ON | **226,71** | **207,10** | **290,86** | **286,69** |
| `UD-IQ3_XXS` | OFF | 198,92 | 205,46 | 245,60 | 364,11 |
| `UD-IQ3_XXS` | ON | **214,97** | **222,69** | **286,66** | **411,55** |

Phase 20 ne s’active que si une RX 7900 XTX est détectée. Phase 20 a accéléré les huit tests dans les deux ordres. Si la mémoire épinglée ne peut pas être allouée, les transferts deviennent synchrones. `QWEN4_PHASE20=0` prime sur les réglages individuels.

Le nombre de jetons entre parenthèses exclut le premier jeton généré. Chaque débit est la moyenne de deux essais, hors traitement de la requête.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**Changement de modèle** · v0.1.5 · médiane sur 110 directions · **4,96 s**

Les essais matériels ont porté uniquement sur la RX 7900 XTX. Le traitement des images par FP16 WMMA peut modifier la reconnaissance de texte et les réponses.

Guide complet · [English](README.md) · [日本語](README.ja.md)

## Historique des versions

| Version | Nouveautés |
|---|---|
| **[v0.1.7](release/v1/RELEASE_NOTES.fr.md)** | Génération Qwen4 accélérée avec DFlash 2, cache KV à trois niveaux et appels d’outils avec images dans Inkling |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | Images et documents, cache persistant sur NVMe et chat en 10 langues |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 et formats 4 bits supplémentaires pour Qwen4, meilleure intégration d’Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 et choix entre les modes standard et rapide |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | MTP adaptatif et traitement accéléré des textes longs avec Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | Vérification de la VRAM, guide d’installation et appels de fonctions pour quatre modèles Qwen |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Commandes distinctes pour arrêter la génération, libérer le modèle et fermer le serveur |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Chat local GGUF, routage automatique et API compatible avec OpenAI |
