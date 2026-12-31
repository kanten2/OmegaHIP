[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · **Français** · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Utilisez votre AMD Radeon sous Windows pour interroger une IA locale sur vos images et documents.**

Le moteur HIP natif intègre une interface de discussion en 10 langues. Aucune installation de Python ou du SDK ROCm n’est nécessaire.

> **Traitement des entrées de 32K · Standard 3334 token/s · Rapide 5008 token/s**<br>
> Qwen4-35B-A3B UD-IQ4_XS · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`

**[Télécharger pour Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)** · [Notes de version · v0.1.8](release/v1/RELEASE_NOTES.fr.md)

<!-- github-banner -->
![OmegaHIP v0.1.8 pour Windows et AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-fr.png)
<!-- /github-banner -->

## Premiers pas

1. Installez un pilote AMD compatible et le runtime Microsoft Visual C++ x64. Téléchargez le ZIP et son fichier de contrôle. Vérifiez la somme SHA-256 avant l’extraction.
2. Ouvrez PowerShell dans le dossier extrait. Vérifiez le plan puis confirmez l’installation des bibliothèques.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Placez le GGUF dans `models/`. Qwen4 nécessite les deux parties. Pour les images et les PDF numérisés, ajoutez le fichier `mmproj` correspondant.
4. Double-cliquez sur `start-webui.bat` et choisissez un modèle dans le navigateur. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

<!-- github-banner -->
<details>
<summary>Fonctionnalités et démarrage en quatre étapes</summary>

![Fonctionnalités et démarrage en quatre étapes](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-fr.png)

</details>
<!-- /github-banner -->

## Choix du modèle

Si la mémoire vidéo est limitée, commencez par Qwen3.5-9B. Pour programmer ou poursuivre de longues conversations, essayez Qwen4. Tous les modèles acceptent les images.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Performances mesurées · RX 7900 XTX 24 GiB

<!-- github-banner -->
![Qwen4 génère du Python à 334,2 tok/s. Sur 32K tokens, Qwen4 traite 3 334 ou 5 008 tok/s et Muse 790 ou 1 397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-fr.png)
<!-- /github-banner -->

**Traitement des entrées de 32K · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| Modèle | Standard | Rapide |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Débit d’entrée en token/s, moyenne de deux essais avec la version de test E7 et 32 768 jetons, sans génération spéculative ni réutilisation du cache KV.

Commencez en mode Standard. Pour les longs documents, essayez le mode Rapide dans la barre de saisie. Le changement d’arrondi peut modifier la réponse.

Qwen4 et Muse réutilisent les préfixes communs si le budget de RAM le permet. Les clients compatibles peuvent demander du JSON ou un flux d’événements via `POST /v1/messages`.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**Changement de modèle** · v0.1.5 · médiane sur 110 directions · **4,96 s**

Les essais matériels ont porté uniquement sur la RX 7900 XTX. Le traitement des images par FP16 WMMA peut modifier la reconnaissance de texte et les réponses.

Guide complet · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
<details>
<summary>Noyaux HIP internes et comparaison de 120 931 840 logits FP32 sans écart binaire</summary>

![Noyaux HIP internes et comparaison de 120 931 840 logits FP32 sans écart binaire](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-fr.png)

</details>
<!-- /github-banner -->

## Historique des versions

| Version | Nouveautés |
|---|---|
| **[v0.1.8](release/v1/RELEASE_NOTES.fr.md)** | Entrées longues plus rapides pour Qwen4 et Muse, cache des préfixes communs et API Messages d’Anthropic |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | Génération Qwen4 accélérée avec DFlash 2, cache KV à trois niveaux et appels d’outils avec images dans Inkling |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | Images et documents, cache persistant sur NVMe et chat en 10 langues |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 et formats 4 bits supplémentaires pour Qwen4, meilleure intégration d’Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 et choix entre les modes standard et rapide |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | MTP adaptatif et traitement accéléré des textes longs avec Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | Vérification de la VRAM, guide d’installation et appels de fonctions pour quatre modèles Qwen |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Commandes distinctes pour arrêter la génération, libérer le modèle et fermer le serveur |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Chat local GGUF, routage automatique et API compatible avec OpenAI |
