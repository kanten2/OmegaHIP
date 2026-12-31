# OmegaHIP v0.1.8 for Windows x64

**Entrées longues plus rapides pour Qwen4 et Muse, cache des préfixes communs et API Messages d’Anthropic**

Commencez en mode Standard. Pour les longs documents, essayez le mode Rapide dans la barre de saisie. Le changement d’arrondi peut modifier la réponse.

![OmegaHIP v0.1.8 pour Windows et AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-fr.png)

## Traitement des entrées de 32K

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| Modèle | Standard | Rapide |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Débit d’entrée en token/s, moyenne de deux essais avec la version de test E7 et 32 768 jetons, sans génération spéculative ni réutilisation du cache KV.

[Traitement des entrées de 32K · RX 7900 XTX](../../docs/images/v018-prefill-en.png)

## Nouveautés

- Sur la RX 7900 XTX, Qwen4 utilise Block-32 en mode Standard. Avec le modèle auxiliaire Q4_K_M à cinq couches, DFlash 2 partage les poids lors de la vérification de plusieurs jetons. Muse Glimmer traite plus vite les textes longs en mode Rapide et corrige un problème de stabilité à 32K en mode Standard avec DFlash 2.
- Qwen4 et Muse réutilisent les préfixes communs si le budget de RAM le permet. Les clients compatibles peuvent demander du JSON ou un flux d’événements via `POST /v1/messages`.

![Qwen4 génère du Python à 334,2 tok/s. Sur 32K tokens, Qwen4 traite 3 334 ou 5 008 tok/s et Muse 790 ou 1 397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-fr.png)

## Qualité des réponses

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| Bonnes réponses | Précédent | Standard | Rapide |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

Lors d’un autre test de Qwen4, les trois modes ont retrouvé trois codes dans l’ordre demandé pour 50/50 textes longs. Le code généré par chat a été évalué avec les tests officiels de HumanEval. Les réponses peuvent varier. Pour rétablir l’arrondi précédent, définissez `QWEN4_B32_EXACT=0` avant le démarrage et choisissez Standard.

![Noyaux HIP internes et comparaison de 120 931 840 logits FP32 sans écart binaire](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-fr.png)

## Installation ou mise à jour

1. Téléchargez `omega-hip-v0.1.8-windows-x64.zip` et son fichier `.sha256`, puis vérifiez dans PowerShell (ne continuez que si `True` s’affiche) :

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrayez dans un nouveau dossier et conservez l’ancienne version jusqu’à validation.
3. Conservez vos fichiers GGUF et DLL runtime compatibles (ou lancez `.\omega-hip.exe setup --dry-run` puis `.\omega-hip.exe setup --apply`).
4. Placez les modèles dans `models/`, lancez `.\omega-hip.exe doctor --report` puis ouvrez `start-webui.bat` (port `19488`).

![Fonctionnalités et démarrage en quatre étapes](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-fr.png)
