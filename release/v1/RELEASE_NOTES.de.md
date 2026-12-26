# OmegaHIP v0.1.7 for Windows x64

**Bit-exakte Qwen3.6-35B-A3B-Dekodierung bis 183 tok/s (+39,6 %), Beschleunigung für 3 Dense-Modelle, 3-stufiger Pinned+NVMe-KV-Cache für alle 7 Modelle und natives Tool Calling + Vision für Inkling 2 Mini.**

Übereinstimmende Hashes beziehen sich auf die aufgeführten Texttests. Vision nutzt FP16 WMMA auf RDNA3 und kann OCR oder Antworten verändern (`OMEGA_VISION_WMMA=0` zum Zurücksetzen).

Die integrierte Web-UI unterstützt 10 Sprachen (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

![Geschwindigkeitszuwächse bei Qwen4, Qwen3.6 und Muse Glimmer 1.5 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · Generierungsgeschwindigkeit (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| Quantisierung | Phase 20 | Fließtext | Japanisch | Python | Zahlenfolgen |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210,37 | 192,36 | 264,77 | 266,48 |
| `UD-IQ4_XS` | ON | **226,71** | **207,10** | **290,86** | **286,69** |
| `UD-IQ3_XXS` | OFF | 198,92 | 205,46 | 245,60 | 364,11 |
| `UD-IQ3_XXS` | ON | **214,97** | **222,69** | **286,66** | **411,55** |

Phase 20 ist nur auf einer erkannten RX 7900 XTX aktiv. Phase 20 beschleunigte alle acht Tests in beiden Reihenfolgen. Falls kein fixierter Hostspeicher verfügbar ist erfolgen die Übertragungen synchron. `QWEN4_PHASE20=0` hat Vorrang vor den Einzelschaltern.

In allen 32 Läufen stimmten die ersten 12 Hexadezimalstellen des SHA-256-Hashes der Ausgabe mit M1 überein. Im separaten Test mit 11 Eingaben je Quantisierung waren die FP32-Logits aller 248.320 Vokabeleinträge an 934 Positionen bitgenau identisch mit M1.

**ABBA + BAAB** (`F86CF897` → `6222F619`) — Mit aktivierter Phase 20 stieg die gesamte Generierungszeit nach der Korrektur um 0,025 %. Der Durchsatz bei japanischem Text mit IQ4_XS sank um 0,62 %.

## Wichtigste Neuerungen

- **Qwen3.6-35B-A3B bis 183 tok/s (+38,0 % bis +39,6 %, 100 % SHA-256-identisch)**: Koaleszierendes 32-Lane-Wave-per-row-`Q8_0`-GEMV, 128-Bit-`uint4`-LDS und fusionierte MoE-Pfade erreichen **183,03 tok/s** bei `ja_256` und **181,66 tok/s** bei `gen_512` (`-1,103 s`) auf RX 7900 XTX (16/16 ABBA-Läufe identisch, `0 B` Zusatz-VRAM, `QWEN35_MOE_FAST=0`).
- **Bit-exakte Dense-Dekodierung & langes WMMA-Prefill**: Dekodierung `Qwen3.5-9B` **98,9 → 108,0 tok/s (+9,3 %)**, `Qwen3.8-27B` **42,7 → 43,7 tok/s (+2,3 %)**, `Qwen3.5-27B-Q3_K_M` **49,7 → 50,5 tok/s (+1,6 %)** (36/36 SHA-256-identisch); langes WMMA-Prefill (`TILE=128`, 3.982 tok) bis **2.196 tok/s (+75,2 %)** auf 9B, **616 tok/s (+39,6 %)** auf 3.8-27B, **680 tok/s (+51,6 %)** auf Q3_K_M und **1.607 tok/s (+78,2 %)** auf Qwen3.6 (`QWEN35_MOE_GEMM=1`).
- **3-stufiger Pinned + NVMe `.okv`-KV-Cache für alle 7 Modelle**: Bindet alle 4 `qwen35`-Modelle in GPU → Pinned RAM → NVMe SSD ein – inkl. strikter LRU-Budgetkontrolle, sicherer DMA-Fehlerbehandlung und `.okv`-Vorabprüfung.
- **HIP Graphs & 5-ISA-WMMA-Typvertragsprüfung**: Multi-Width-Verify-Graphs für Qwen4 (`active = 2 / 3 / 4`), Muse DFlash-2-Verify-Graph + fusionierte Post-Norm (`MUSE_VERIFY_GRAPH=1`, +1,8 % bis +2,9 %, bis **290,3 tok/s**, 16/16 identisch) und automatische **700/700**-Prüfung (`build_hip_targets.py --verify`).
- **Inkling 2 Mini Tool Calling + Vision & Web-UI-Verbesserungen**: Unterstützt `auto`, `none`, `required` und benannte Funktionen samt Bildanhängen, persistente Web-UI-Einstellungen sowie das Open-WebUI-Tool `v0.1.7`.

## Installation oder Aktualisierung

1. Lade `omega-hip-v0.1.7-windows-x64.zip` und die zugehörige `.sha256`-Datei herunter und prüfe sie in PowerShell (nur bei `True` fortfahren):

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. In einen neuen Ordner entpacken und die vorherige Version bis zum erfolgreichen Test behalten.
3. Vorhandene GGUF-Modelle und Runtime-DLLs weiterverwenden (oder `.\omega-hip.exe setup --dry-run` und danach `.\omega-hip.exe setup --apply` ausführen).
4. Modelle in `models/` ablegen, `.\omega-hip.exe doctor --report` ausführen und `start-webui.bat` öffnen (Port `19488`).
