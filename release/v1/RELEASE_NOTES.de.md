# OmegaHIP v0.1.8 for Windows x64

**Schnellere lange Eingaben für Qwen4 und Muse, gemeinsamer Präfix-Cache und Anthropic Messages API**

Beginnen Sie im Standardmodus. Für lange Dokumente können Sie in der Eingabezeile „Schnell“ wählen. Die andere Rundung kann die Antwort verändern.

![OmegaHIP v0.1.8 für Windows und AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-de.png)

## Verarbeitung von 32K Eingabetokens

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| Modell | Standard | Schnell |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Eingabetokens pro Sekunde (token/s), Mittelwert aus zwei Läufen mit dem E7-Testbuild und jeweils 32.768 Tokens. Spekulative Generierung und KV-Wiederverwendung waren deaktiviert.

[Verarbeitung von 32K Eingabetokens · RX 7900 XTX](../../docs/images/v018-prefill-en.png)

## Neuerungen

- Auf der RX 7900 XTX nutzt Qwen4 im Standardmodus Block-32. Beim fünfschichtigen Q4_K_M-Entwurfsmodell verwendet DFlash 2 die Gewichte für mehrere Kandidaten gemeinsam. Muse Glimmer verarbeitet lange Eingaben im Schnellmodus zügiger. Ein Stabilitätsproblem bei 32K mit Standard und DFlash 2 wurde behoben.
- Qwen4 und Muse verwenden gemeinsame Anfragepräfixe erneut, wenn das RAM-Budget ausreicht. Kompatible Clients erhalten über `POST /v1/messages` JSON oder einen Ereignisstrom.

![Qwen4 erzeugt Python-Code mit 334,2 tok/s. Bei 32K Eingabetokens erreicht es 3.334 bzw. 5.008 tok/s, Muse 790 bzw. 1.397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-de.png)

## Antwortqualität

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| Richtige Antworten | Bisher | Standard | Schnell |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

In einem separaten Qwen4-Test fanden alle drei Varianten in 50/50 langen Texten drei Codes in der geforderten Reihenfolge. Den im Chat erzeugten Code prüften wir mit den offiziellen HumanEval-Tests. Einzelne Antworten unterscheiden sich. Für die bisherige Rundung setzen Sie vor dem Start `QWEN4_B32_EXACT=0` und wählen Standard.

![Eigene HIP-Kernel und Prüfung von 120.931.840 FP32-Logits ohne Bitabweichung](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-de.png)

## Installation oder Aktualisierung

1. Lade `omega-hip-v0.1.8-windows-x64.zip` und die zugehörige `.sha256`-Datei herunter und prüfe sie in PowerShell (nur bei `True` fortfahren):

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. In einen neuen Ordner entpacken und die vorherige Version bis zum erfolgreichen Test behalten.
3. Vorhandene GGUF-Modelle und Runtime-DLLs weiterverwenden (oder `.\omega-hip.exe setup --dry-run` und danach `.\omega-hip.exe setup --apply` ausführen).
4. Modelle in `models/` ablegen, `.\omega-hip.exe doctor --report` ausführen und `start-webui.bat` öffnen (Port `19488`).

![Funktionen und Einrichtung in vier Schritten](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-de.png)
