# OmegaHIP v0.1.5 for Windows x64

**Qwen4-35B-A3B läuft unter Windows auf Radeon-GPUs schneller.** DFlash 2 erreichte **464,5 Token/s** bei Zahlenfolgen und **381,0 Token/s** bei der Codebearbeitung mit Temperatur 0,7. Der Standardmodus verarbeitet Eingaben 55 % schneller und lieferte im Test bitgenau dieselben Werte wie die Referenz. Der Schnellmodus erreichte bis zu **4.682 Token/s**.

Die integrierte Chatoberfläche gibt es derzeit auf Englisch und Japanisch. Die Abbildungen sind auf Englisch.

## Spekulative Dekodierung mit DFlash 2 für Qwen4-35B-A3B

![Geschwindigkeit bei Zahlenfolgen. Ein separater Test mit 128K Kontext erreichte 161,1 Token/s.](../../docs/images/v015-launch-decode-en.png)

Lege das optionale Entwurfsmodell `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` in `models/` neben die Teildateien von Qwen4. Der Router erkennt es automatisch und verwendet DFlash 2 anstelle des integrierten MTP. Das spart Grafikspeicher. Q8_0 ist am schnellsten (411 MiB). Q4_K_M und Q6_K benötigen weniger Speicher (240–340 MiB).

| Aufgabe (`UD-IQ4_XS` + `DFlash2 Q8_0`, RX 7900 XTX) | Ein Token pro Schritt (M1) | Integriertes MTP | DFlash 2 | Prüfung |
|---|---:|---:|---:|---|
| Zahlenfolge (`temp=0`) | 147,7 tok/s | 293,6 tok/s | **464,5 tok/s** | Gleicher SHA-256-Hash der Ausgabe wie bei M1 |
| Code bearbeiten (`temp=0`) | 146,3 tok/s | 275,0 tok/s | **403,9 tok/s** | Gleicher SHA-256-Hash der Ausgabe wie bei M1 |
| Code bearbeiten (`temp=0.7, top_p=0.95`) | 136,5 tok/s | — | **381,0 tok/s** | Exaktes spekulatives Sampling (0-TVD) |
| Code erzeugen (`temp=0.7, top_p=0.95`) | 137,2 tok/s | — | **214,2 tok/s** | Exaktes spekulatives Sampling (0-TVD) |
| Fließtext mit 512 Token (`temp=0.7, top_p=0.95`) | 137,9 tok/s | — | **184,0 tok/s** | Exaktes spekulatives Sampling (0-TVD) |

Ohne separates Entwurfsmodell erreichte das integrierte MTP mit der Suche nach Viererfolgen von Token im Prompt **243,5 Token/s** bei der Codegenerierung. Bei 1.023 fortlaufend generierten Token waren es mit automatisch verlängerten Wiederholungsintervallen **201,7 Token/s**. In einem separaten Test mit 128K Kontext erzeugte `UD-IQ3_XXS` nach einer Eingabe von 118.865 Token **161,1 Token/s**.

## Lange Eingaben ohne externe BLAS-DLLs verarbeiten

![Für 32.768 Token benötigte der Standardmodus 18,50 s und der Schnellmodus 7,17 s.](../../docs/images/v015-launch-prefill-en.png)

| Modus und Quantisierung (RX 7900 XTX 24 GiB) | Eingabe 4K | Eingabe 32K | Hinweise |
|---|---:|---:|---|
| **Standard (Voreinstellung)** · `UD-IQ4_XS` | 1.870,1 tok/s | 1.771,0 tok/s | Gesamtes Vokabular, 1.986.560 FP32-Werte · `max_abs = 0.0` |
| **Standard (Voreinstellung)** · `UD-IQ3_XXS` | 2.089,2 tok/s | 1.917,6 tok/s | Bitgenaue Übereinstimmung |
| **Schnell (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=512`) | 4.303,0 tok/s | 4.195,7 tok/s | 0 B zusätzlicher VRAM · HTTP 32K Needle E2E 6,426 s |
| **Schnell (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=1024`) | 4.682,0 tok/s | 4.572,9 tok/s | Automatisch bei ausreichendem VRAM · 32K Needle E2E 5,784 s |
| **Schnell (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ3_XXS` (`w=1024`) | — | 4.310,1 tok/s | Maximaler VRAM-Bedarf 18,60 GiB |

Mit der Schaltfläche neben **Thinking** im integrierten Chat wählst du den Modus pro Modell. Im 4K-Test stimmten die Werte im Standardmodus bitgenau mit der Referenz überein. Der Schnellmodus verkürzt die Wartezeit, kann aber die Antwort verändern.

## Open WebUI und API für Agenten

![Nach der automatischen Titelerstellung wurden für die nächste Frage 1.663 Token wiederverwendet.](../../docs/images/v015-launch-openwebui-en.png)

- Der **Präfixcache für mehrere Chats** sichert und lädt den KV-Cache, rekurrente Zustände und den KV-Ringpuffer von DFlash 2 im Arbeitsspeicher. Standardmäßig gelten `QWEN4_PREFIX_SLOTS=4` und ein RAM-Budget von 2 GiB. Der zusätzliche VRAM-Bedarf beträgt **0 B**. Nachdem Open WebUI im Hintergrund einen Titel erzeugt hatte, sank die Verarbeitungszeit der Folgefrage von **1.405,6 auf 159,5 ms**. In einem separaten Test erreichte DFlash 2 **362,8 Token/s** mit derselben Antwort wie M1.
- Sampling und reproduzierbarer Startwert — `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `seed`.
- Strukturierte Ausgabe — `response_format` (`json_object`, `json_schema`).
- Qwen4 unterstützt verpflichtende Werkzeugaufrufe, die Vorgabe einer Funktion, mehrteilige OpenAI-Texteingaben und die Einstellung des Denkaufwands (`tool_choice: "required"`, `content`, `reasoning_effort`).
- Statusabfrage des Routers — `GET /health`.
- Qwen4 unterstützt drei weitere 4-Bit-Quantisierungen (`UD-Q4_K_M` / `UD-Q4_K_S` / `UD-IQ4_NL`). Auf Karten mit 24 GiB kann OmegaHIP automatisch auf `batch128` zurückschalten. Schließe unter Windows andere GPU-Anwendungen, wenn du `UD-Q4_K_M` mit 24 GiB verwendest.

## Dauer des Modellwechsels

![Median von 4,96 s über 110 Wechsel zwischen 11 Konfigurationen.](../../docs/images/v015-launch-switch-en.png)

Unter Windows x64 mit einer Radeon RX 7900 XTX (24 GiB) betrug der Median **4,96 s** (Spanne 1,38–9,24 s). Wir haben jedes Paar der 11 Konfigurationen einmal in jeder Richtung getestet, einschließlich verschiedener Entwurfsmodelle für dasselbe Basismodell. Vor den 110 Wechseln wurde jede Konfiguration einmal geladen. Der Dateicache des Betriebssystems blieb erhalten. Wir haben über dieselbe API wie im integrierten Chat vom Beginn des Wechsels bis zur Bereitschaft des Modells gemessen. Erstes Laden, Darstellung der Oberfläche und Antwortgenerierung zählen nicht mit.

## Stabilität und Sicherheit

- Beim Chatwechsel wird der Verlauf von DFlash 2 wiederhergestellt. Die Rückkehr zu einem Prüfpunkt setzt die Position des Entwurfsmodells zurück.
- Vor dem Laden prüft OmegaHIP die Dimensionen und die Ausrichtung der Quantisierungsblöcke aller 81 DFlash-2-Tensoren.
- Die VRAM-Berechnung für `width=1024` und DFlash 2 ist jetzt einheitlich. Die inkompatible Kombination von `QWEN4_REPACK=1` und DFlash 2 wird vor dem GPU-Start abgewiesen.
- Alle 690 vorkompilierten Codeobjekte für 5 ISAs bestanden die Prüfung. Es gab keine WMMA-Befehle auf RDNA4 und keine VGPR-Spills. Die Rust-Modul- und Integrationstests waren erfolgreich. Nach dem Beenden blieben 0 B VRAM belegt.

## Installation oder Update

1. Lade `omega-hip-v0.1.5-windows-x64.zip` und die zugehörige `.sha256`-Datei aus demselben Release herunter. Führe im Downloadordner den folgenden PowerShell-Befehl aus. Fahre nur fort, wenn er `True` zurückgibt.

~~~powershell
$z='omega-hip-v0.1.5-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Entpacke das Archiv in einen neuen Ordner. Behalte die alte Installation, bis die neue funktioniert. Die Anwendung ist nicht signiert. Falls SmartScreen erscheint, prüfe Quelle und Dateinamen, bevor du **Weitere Informationen → Trotzdem ausführen** wählst. Brich bei einer Bedrohungswarnung ab.
3. GGUF-Dateien und Laufzeit-DLLs sind nicht enthalten. Vorhandene kompatible Dateien lassen sich weiterverwenden. Falls DLLs fehlen, prüfe den Plan mit `.\omega-hip.exe setup --dry-run` und führe dann `.\omega-hip.exe setup --apply` aus.
4. Lege die Modelle in `models/` ab. Führe `.\omega-hip.exe doctor --report` aus und öffne `start-webui.bat`. Die lokale Chatseite verwendet Port `19488`.

Auf echter Hardware wurde nur die RX 7900 XTX (24 GiB) getestet. Kleinere VRAM-Kapazitäten wurden simuliert. Andere GPUs werden experimentell unterstützt. RDNA4 arbeitet ohne WMMA.
