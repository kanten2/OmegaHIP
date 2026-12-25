# OmegaHIP v0.1.6 for Windows x64

**Schnelleres DFlash 2 für Qwen4, persistenter NVMe-Cache, Bild- und Dokumenteingabe und Open WebUI.**

Die Hashes stimmen bei den gezeigten Textausgaben überein. FP16 WMMA auf RDNA3 kann OCR und Antworten verändern. `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

Die integrierte Chat-Oberfläche unterstützt 10 Sprachen (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

## Wichtigste Neuerungen

- **Leichtgewichtige Kurzbreiten-HIP-Graphen für DFlash 2 (`active = 2 / 3 / 7`)**: Bei `0 B` zusätzlichem VRAM übertrifft DFlash 2 nun das integrierte MTP auf der RX 7900 XTX (`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`) in allen Aufgaben: Fließtext `gen_512` **160.10 tok/s** (+12.89 %, +5.85 % gegenüber MTP), Code-Generierung `code_256` **276.84 tok/s**, Code-Bearbeitung `code_edit` **251.86 tok/s** und Zahlenfolge `num_96` **457.52 tok/s**, jeweils 100 % SHA-256-identisch zu M1.
- **3-stufiger persistenter NVMe-KV-Cache (GPU → RAM → NVMe SSD)**: Lange Konversationen für Qwen4-35B-A3B und Muse Glimmer 1.5 werden automatisch auf NVMe gespeichert (Standard `OMEGA_KV_CACHE_GIB=8`, `0` deaktiviert). Das Wiederherstellen von 25.203 Tokens (`705.4 MiB .okv`) nach einem vollständigen Server-Neustart dauert **272.5 ms**, wodurch die End-to-End-Zeit von 5.731 s auf **0.416 s (13.76× schneller)** sinkt (SHA-256 identisch).
- **Virtuelle `-Fast`-Aliase & VRAM-Freigabe für Open WebUI**: `/v1/models` veröffentlicht automatisch `<ModelID>-Fast` auf allen WMMA-fähigen RDNA3-GPUs (`gfx1100` / `gfx1101` / `gfx1102`; RDNA4 bleibt geschützt) ohne doppelte GGUF-Dateien (`OMEGA_FAST_ALIASES=0` zum Deaktivieren). `POST /v1/models/unload` gibt VRAM auf `0 B` frei, während der Router weiterläuft. Muse Glimmer 1.5 akzeptiert nun `reasoning_effort: "none"` von Open WebUI ohne HTTP 400.
- **Erweiterte integrierte Web UI**: Einklappbare IndexedDB-Verlaufsseitenleiste (Suche, Wiederherstellen, Löschen, Markdown/JSON-Export & JSON-Import), UTF-8-Text-/Code-Dateianhänge per Schaltfläche oder Drag-and-Drop (bis 2 MB) sowie Kontextlängen-Auswahl pro Modell (`auto / 4K / 16K / 32K / 64K / 128K`).

## Native Vision (alle 7 Modelle), RDNA3-WMMA-ViT und OCR für gescannte PDFs

- **Native Bildeingabe für alle 7 Modellfamilien**: Automatisches `mmproj-*.gguf`-Pairing bei `0 B` dauerhafter Vision-VRAM. Verifiziert auf RX 7900 XTX (250 Fragen × 7 Modelle: **1.644 / 1.750 exakt**; Muse **250/250** in `2.143 ms`, Qwen4 **240/250** in `435 ms`, Inkling 2 Mini `369 ms`).
- **Dokumente & gescannte PDFs**: Lokale Extraktion von PDF / DOCX / XLSX / PPTX (bis 20 MB), automatisches Vision-OCR für gescannte PDFs, gleitende Verlaufs-Seitenleiste und Vision-Badge.
- Nur die folgenden Ollama-Endpunkte werden unterstützt. Download, Erstellung und Löschung von Modellen fehlen.

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  Embeddings wurden mit BGE-small-en-v1.5 F16 auf Englisch geprüft. Weitere Modelle und Sprachen sind ungeprüft. `POST /v1/embeddings` · `--idle-unload` · CORS · `--api-key` · `openwebui/openwebui_omegahip_tool.py`

## Installation oder Aktualisierung

1. Lade `omega-hip-v0.1.6-windows-x64.zip` und die zugehörige `.sha256`-Datei aus demselben Release herunter und führe in PowerShell aus. Fahre nur fort, wenn `True` zurückgegeben wird:

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. In einen neuen Ordner entpacken und die vorherige Version behalten, bis alles funktioniert.
3. Vorhandene GGUF-Dateien und kompatible Runtime-DLLs weiterverwenden (fehlende DLLs per `.\omega-hip.exe setup --dry-run` prüfen und mit `.\omega-hip.exe setup --apply` einrichten).
4. Modelle in `models/` ablegen, `.\omega-hip.exe doctor --report` ausführen und `start-webui.bat` starten (Port `19488`).
