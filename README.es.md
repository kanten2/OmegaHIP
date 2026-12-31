[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
**Español** · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Usa tu AMD Radeon en Windows para conversar con una IA local sobre imágenes y documentos.**

El motor HIP nativo incluye un chat en 10 idiomas. No necesitas instalar Python ni el SDK de ROCm.

> **Procesamiento de entradas de 32K · Estándar 3334 token/s · Rápido 5008 token/s**<br>
> Qwen4-35B-A3B UD-IQ4_XS · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`

**[Descargar para Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)** · [Notas de la versión · v0.1.8](release/v1/RELEASE_NOTES.es.md)

<!-- github-banner -->
![OmegaHIP v0.1.8 para Windows y AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-es.png)
<!-- /github-banner -->

## Primeros pasos

1. Instala un controlador AMD compatible y el entorno de ejecución de Microsoft Visual C++ x64. Descarga el ZIP y su archivo de verificación. Comprueba el SHA-256 antes de extraerlo.
2. Abre PowerShell en la carpeta extraída. Revisa el plan y confirma la instalación de las bibliotecas.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Coloca el GGUF en `models/`. Qwen4 requiere las dos partes. Para imágenes y PDF escaneados, añade el `mmproj` correspondiente.
4. Haz doble clic en `start-webui.bat` y elige un modelo en el navegador. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

<!-- github-banner -->
<details>
<summary>Funciones y guía de inicio en cuatro pasos</summary>

![Funciones y guía de inicio en cuatro pasos](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-es.png)

</details>
<!-- /github-banner -->

## Elegir modelo

Empieza con Qwen3.5-9B si tienes poca VRAM. Para programar o mantener conversaciones largas, prueba Qwen4. Todos los modelos admiten imágenes.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Rendimiento medido · RX 7900 XTX 24 GiB

<!-- github-banner -->
![Qwen4 genera código Python a 334,2 tok/s. Con 32K, Qwen4 procesa 3 334 y 5 008 tok/s, y Muse 790 y 1 397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-es.png)
<!-- /github-banner -->

**Procesamiento de entradas de 32K · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| Modelo | Estándar | Rápido |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Velocidad de entrada en token/s, media de dos ejecuciones de la compilación E7 con 32 768 tokens, sin generación especulativa ni reutilización de KV.

Empieza en modo Estándar. Para documentos largos, prueba el modo Rápido en la barra del chat. El redondeo cambia y puede afectar a la respuesta.

Qwen4 y Muse reutilizan prefijos comunes si hay suficiente RAM asignada. Los clientes compatibles pueden usar `POST /v1/messages` para recibir JSON o eventos en directo.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**Cambio de modelo** · v0.1.5 · mediana de 110 direcciones · **4,96 s**

Solo se ha probado en una RX 7900 XTX física. El procesamiento de imágenes con FP16 WMMA puede alterar el OCR y las respuestas.

Guía completa · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
<details>
<summary>Kernels HIP propios y 120 931 840 logits FP32 sin diferencias de bits</summary>

![Kernels HIP propios y 120 931 840 logits FP32 sin diferencias de bits](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-es.png)

</details>
<!-- /github-banner -->

## Historial de versiones

| Versión | Novedades |
|---|---|
| **[v0.1.8](release/v1/RELEASE_NOTES.es.md)** | Entradas largas más rápidas en Qwen4 y Muse, caché de prefijos compartidos y API Messages de Anthropic |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | Generación más rápida en Qwen4 con DFlash 2, caché KV de tres niveles y llamadas a herramientas con imágenes en Inkling |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | Imágenes y documentos, caché persistente en NVMe y chat en 10 idiomas |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 y más formatos de 4 bits para Qwen4, mejoras en Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 y modos de entrada estándar y rápido |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | MTP adaptativo y procesamiento más rápido de textos largos en Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | Comprobación de VRAM, guía de instalación y llamadas a funciones en cuatro modelos Qwen |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Controles separados para detener la generación, descargar el modelo de memoria y apagar el servidor |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Chat local con GGUF, enrutamiento automático y API compatible con OpenAI |
