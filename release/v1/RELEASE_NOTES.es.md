# OmegaHIP v0.1.9 for Windows x64

**16 arquitecturas · 20 formatos GGML, motor universal StdTransformer Fast+Graph, caché KV en 3 niveles y Prefill rápido 4K–16K**

Se mantienen los kernels HIP dedicados de las cinco familias originales. La compatibilidad depende del tipo y las dimensiones de los tensores. Comprueba cada GGUF antes de cargarlo. El procesamiento rápido puede cambiar el texto generado. `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-es.png)

## Resultados en RX 7900 XTX (StdTransformer Fast + Graph)

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| Modelo (arquitectura) | Generación Fast+Graph | Frente a Compat | Entrada 4K / 16K | Reutilización del prefijo (turno 2) |
|---|---:|---:|---:|---:|
| `Gemma-2-2B-it` (`gemma2`) | **215.0 tok/s** | 5.90× | — | — |
| `Ministral-3-3B` (`mistral3`) | **200.7 tok/s** | 7.12× | — | — |
| `Llama-3.2-3B` (`llama`) | **192.8 tok/s** | 6.57× | **2,474** (4K, 7.18×) / **845 tok/s** (16K, 9.59×, `-150.3 s`) | **7.72×** (`705 → 91 ms`) |
| `gpt-oss-20b-MXFP4` (`gpt-oss`) | **191.7 tok/s** | 5.52× | **918 tok/s** (4K, 4.53×, `-13.2 s`) | **24.14×** (`2,240 → 93 ms`) |
| `Qwen3-4B` (`qwen3`) | **180.0 tok/s** | 7.74× | **1,614 tok/s** (4K, 8.06×, `-14.9 s`) | — |
| `Phi-4-mini` (`phi3`) | **170.3 tok/s** | 6.93× | — | — |
| `DeepSeek-Coder-V2-Lite` (`deepseek2` Legacy MLA) | **147.0 tok/s** | 3.79× | — | — |
| `Qwen3-30B-A3B` (`qwen3moe` `IQ4_XS`) | **130.2 tok/s** | 4.25× | — | — |
| `GLM-4.7-Flash` 30B-A3B (`deepseek2` Absorbed MLA) | **92.7 tok/s** | 4.80× | **743** (4K, 9.94×) / **319 tok/s** (16K, 11.05×, `-467.4 s`) | **20.33×** (`2,790 → 137 ms`) |

![Benchmarks de OmegaHIP v0.1.9 en RX 7900 XTX](../../docs/images/v019-compat-en.png)

## Novedades

- **16 arquitecturas · 20 cuantizaciones GGML (`F32` a `MXFP4`)**: Nuevo motor `StdTransformer` para `llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss` (`MXFP4` + Harmony) y `deepseek2` (Absorbed y Legacy MLA), más respaldo `compat-quant` y diagnóstico `inspect-compat`.
- **8 formatos `sudot4` Fast + HIP Graph**: Decode real de **`92.7–215.0 tok/s`** (`3.79×–7.74×` vs Compat) en 12 modelos GGUF con diferencia `0.0` en Graph.
- **Caché KV en 3 niveles y Prefill rápido 4K–16K**: GPU + RAM priorizada + NVMe `.okv` acelera el turno 2 **`7.72×–24.14×`** tras tareas auxiliares de Open WebUI; atención Wave32 sin barreras + Marlin/FP16 WMMA + MoE agrupado aceleran el Prefill 4K–16K **`4.53×–11.05×`** (`GLM-4.7-Flash` 16K `-467.4 s`).

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-es.png)

## Instalación o actualización

1. Descarga `omega-hip-v0.1.9-windows-x64.zip` y su `.sha256` desde la misma publicación y ejecuta en PowerShell (continúa solo si devuelve `True`):

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrae en una carpeta nueva y conserva la versión anterior hasta verificar.
3. Reutiliza tus GGUF y DLLs compatibles (o ejecuta `.\omega-hip.exe setup --dry-run` y `.\omega-hip.exe setup --apply`).
4. Coloca los modelos en `models/`, ejecuta `.\omega-hip.exe doctor --report` y abre `start-webui.bat` (puerto `19488`).

Solo se ha probado en hardware RX 7900 XTX (24 GiB). Otras GPU RDNA3/RDNA4 son experimentales (WMMA desactivado en RDNA4).

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-es.png)
