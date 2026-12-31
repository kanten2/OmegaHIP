[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · **Deutsch** · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Lokale KI für AMD Radeon unter Windows. Stelle Fragen zu Bildern und Dokumenten.**

Die native HIP-Engine bietet einen integrierten Chat in 10 Sprachen. Python und das ROCm SDK sind nicht erforderlich.

> **Verarbeitung von 32K Eingabetokens · Standard 3334 token/s · Schnell 5008 token/s**<br>
> Qwen4-35B-A3B UD-IQ4_XS · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`

**[Für Windows x64 herunterladen](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)** · [Versionshinweise · v0.1.8](release/v1/RELEASE_NOTES.de.md)

<!-- github-banner -->
![OmegaHIP v0.1.8 für Windows und AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-de.png)
<!-- /github-banner -->

## Erste Schritte

1. Installiere einen passenden AMD-Treiber und die Microsoft Visual C++ x64-Laufzeitbibliotheken. Lade das ZIP und die Prüfsummendatei herunter. Prüfe vor dem Entpacken den SHA-256-Wert.
2. Öffne PowerShell im entpackten Ordner. Prüfe den Installationsplan und bestätige die Installation der Bibliotheken.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Lege die GGUF-Datei in `models/` ab. Qwen4 benötigt beide Teile. Für Bilder und gescannte PDFs ist zusätzlich die passende `mmproj`-Datei erforderlich.
4. Starte `start-webui.bat` per Doppelklick und wähle im Browser ein Modell aus. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

<!-- github-banner -->
<details>
<summary>Funktionen und Einrichtung in vier Schritten</summary>

![Funktionen und Einrichtung in vier Schritten](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-de.png)

</details>
<!-- /github-banner -->

## Modellwahl

Bei wenig VRAM empfiehlt sich Qwen3.5-9B. Für Code und lange Gespräche eignet sich Qwen4. Alle Modelle unterstützen Bilder.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Messwerte · RX 7900 XTX 24 GiB

<!-- github-banner -->
![Qwen4 erzeugt Python-Code mit 334,2 tok/s. Bei 32K Eingabetokens erreicht es 3.334 bzw. 5.008 tok/s, Muse 790 bzw. 1.397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-de.png)
<!-- /github-banner -->

**Verarbeitung von 32K Eingabetokens · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| Modell | Standard | Schnell |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Eingabetokens pro Sekunde (token/s), Mittelwert aus zwei Läufen mit dem E7-Testbuild und jeweils 32.768 Tokens. Spekulative Generierung und KV-Wiederverwendung waren deaktiviert.

Beginnen Sie im Standardmodus. Für lange Dokumente können Sie in der Eingabezeile „Schnell“ wählen. Die andere Rundung kann die Antwort verändern.

Qwen4 und Muse verwenden gemeinsame Anfragepräfixe erneut, wenn das RAM-Budget ausreicht. Kompatible Clients erhalten über `POST /v1/messages` JSON oder einen Ereignisstrom.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**Modellwechsel** · v0.1.5 · Median aus 110 Richtungen · **4,96 s**

Bisher nur auf einer RX 7900 XTX getestet. FP16 WMMA kann die Texterkennung und die Antworten auf Bildfragen beeinflussen.

Vollständige Anleitung · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
<details>
<summary>Eigene HIP-Kernel und Prüfung von 120.931.840 FP32-Logits ohne Bitabweichung</summary>

![Eigene HIP-Kernel und Prüfung von 120.931.840 FP32-Logits ohne Bitabweichung](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-de.png)

</details>
<!-- /github-banner -->

## Versionsverlauf

| Version | Neuerungen |
|---|---|
| **[v0.1.8](release/v1/RELEASE_NOTES.de.md)** | Schnellere lange Eingaben für Qwen4 und Muse, gemeinsamer Präfix-Cache und Anthropic Messages API |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | Schnellere Qwen4-Generierung mit DFlash 2, dreistufiger KV-Cache und Werkzeugaufrufe mit Bildern in Inkling |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | Bild- und Dokumenteneingabe, dauerhafter NVMe-Cache und Chat in 10 Sprachen |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 und weitere 4-Bit-Formate für Qwen4, bessere Integration von Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 und zwei Modi für die Eingabeverarbeitung |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Adaptives MTP und schnellere Verarbeitung langer Texte mit Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM-Prüfung, Einrichtungshilfe und Funktionsaufrufe für vier Qwen-Modelle |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Getrennte Steuerung für Generierungsstopp, Modellentladung und Serverstopp |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Lokaler GGUF-Chat, automatische Modellwahl und OpenAI-kompatible API |
