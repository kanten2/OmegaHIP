[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · **Deutsch** · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Lokale KI für AMD Radeon unter Windows. Stelle Fragen zu Bildern und Dokumenten.**

Die native HIP-Engine bietet einen integrierten Chat in 10 Sprachen. Python und das ROCm SDK sind nicht erforderlich.

> **Codegenerierung 276,84 tok/s**　·　**Fließtext 160,10 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

**[Für Windows x64 herunterladen](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6)** · [Versionshinweise · v0.1.6](release/v1/RELEASE_NOTES.de.md)

## Erste Schritte

1. Installiere einen passenden AMD-Treiber und die Microsoft Visual C++ x64-Laufzeitbibliotheken. Lade das ZIP und die Prüfsummendatei herunter. Prüfe vor dem Entpacken den SHA-256-Wert.
2. Öffne PowerShell im entpackten Ordner. Prüfe den Installationsplan und bestätige die Installation der Bibliotheken.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Lege die GGUF-Datei in `models/` ab. Qwen4 benötigt beide Teile. Für Bilder und gescannte PDFs ist zusätzlich die passende `mmproj`-Datei erforderlich.
4. Starte `start-webui.bat` per Doppelklick und wähle im Browser ein Modell aus. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

## Modellwahl

Bei wenig VRAM empfiehlt sich Qwen3.5-9B. Für Code und lange Gespräche eignet sich Qwen4. Alle Modelle unterstützen Bilder.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Messwerte · RX 7900 XTX 24 GiB

**Qwen4-35B-A3B** · UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

| Aufgabe | Ergebnis |
|---|---:|
| Fließtext (511 tokens) | **160,10 tok/s** |
| Codegenerierung (255 tokens) | **276,84 tok/s** |

**Vision Bench 1** · 7 × 250 · **1644 / 1750**<br>
**Modellwechsel** · v0.1.5 · Median aus 110 Richtungen · **4,96 s**

Bisher nur auf einer RX 7900 XTX getestet. FP16 WMMA kann die Texterkennung und die Antworten auf Bildfragen beeinflussen.

Vollständige Anleitung · [English](README.md) · [日本語](README.ja.md)

## Versionsverlauf

| Version | Neuerungen |
|---|---|
| **[v0.1.6](release/v1/RELEASE_NOTES.de.md)** | Bild- und Dokumenteneingabe, dauerhafter NVMe-Cache und Chat in 10 Sprachen |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 und weitere 4-Bit-Formate für Qwen4, bessere Integration von Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 und zwei Modi für die Eingabeverarbeitung |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Adaptives MTP und schnellere Verarbeitung langer Texte mit Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM-Prüfung, Einrichtungshilfe und Funktionsaufrufe für vier Qwen-Modelle |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Getrennte Steuerung für Generierungsstopp, Modellentladung und Serverstopp |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Lokaler GGUF-Chat, automatische Modellwahl und OpenAI-kompatible API |
