# OmegaHIP v0.1.8 for Windows x64

**Entradas largas más rápidas en Qwen4 y Muse, caché de prefijos compartidos y API Messages de Anthropic**

Empieza en modo Estándar. Para documentos largos, prueba el modo Rápido en la barra del chat. El redondeo cambia y puede afectar a la respuesta.

![OmegaHIP v0.1.8 para Windows y AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-es.png)

## Procesamiento de entradas de 32K

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| Modelo | Estándar | Rápido |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Velocidad de entrada en token/s, media de dos ejecuciones de la compilación E7 con 32 768 tokens, sin generación especulativa ni reutilización de KV.

[Procesamiento de entradas de 32K · RX 7900 XTX](../../docs/images/v018-prefill-en.png)

## Novedades

- En la RX 7900 XTX, Qwen4 usa Block-32 en modo Estándar. Con el borrador Q4_K_M de cinco capas, DFlash 2 comparte los pesos al verificar varios tokens. Muse Glimmer procesa antes los textos largos en modo Rápido y corrige un problema de estabilidad con Estándar y DFlash 2 a 32K.
- Qwen4 y Muse reutilizan prefijos comunes si hay suficiente RAM asignada. Los clientes compatibles pueden usar `POST /v1/messages` para recibir JSON o eventos en directo.

![Qwen4 genera código Python a 334,2 tok/s. Con 32K, Qwen4 procesa 3 334 y 5 008 tok/s, y Muse 790 y 1 397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-es.png)

## Calidad de las respuestas

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| Aciertos | Anterior | Estándar | Rápido |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

En otra prueba de Qwen4, los tres modos recuperaron tres códigos en el orden pedido en 50/50 textos largos. Evaluamos el código generado en el chat con las pruebas oficiales de HumanEval. Las respuestas individuales varían. Para recuperar el redondeo anterior, define `QWEN4_B32_EXACT=0` antes de iniciar y selecciona Estándar.

![Kernels HIP propios y 120 931 840 logits FP32 sin diferencias de bits](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-es.png)

## Instalación o actualización

1. Descarga `omega-hip-v0.1.8-windows-x64.zip` y su `.sha256` desde la misma publicación y ejecuta en PowerShell (continúa solo si devuelve `True`):

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrae en una carpeta nueva y conserva la versión anterior hasta comprobar que funciona.
3. Conserva tus archivos GGUF y DLL de runtime compatibles (o ejecuta `.\omega-hip.exe setup --dry-run` y luego `.\omega-hip.exe setup --apply`).
4. Coloca los modelos en `models/`, ejecuta `.\omega-hip.exe doctor --report` y abre `start-webui.bat` (puerto `19488`).

![Funciones y guía de inicio en cuatro pasos](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-es.png)
