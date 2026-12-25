[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
**Español** · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Usa tu AMD Radeon en Windows para conversar con una IA local sobre imágenes y documentos.**

El motor HIP nativo incluye un chat en 10 idiomas. No necesitas instalar Python ni el SDK de ROCm.

> **Generación de código 276,84 tok/s**　·　**Redacción 160,10 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

**[Descargar para Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6)** · [Notas de la versión · v0.1.6](release/v1/RELEASE_NOTES.es.md)

## Primeros pasos

1. Instala un controlador AMD compatible y el entorno de ejecución de Microsoft Visual C++ x64. Descarga el ZIP y su archivo de verificación. Comprueba el SHA-256 antes de extraerlo.
2. Abre PowerShell en la carpeta extraída. Revisa el plan y confirma la instalación de las bibliotecas.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Coloca el GGUF en `models/`. Qwen4 requiere las dos partes. Para imágenes y PDF escaneados, añade el `mmproj` correspondiente.
4. Haz doble clic en `start-webui.bat` y elige un modelo en el navegador. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

## Elegir modelo

Empieza con Qwen3.5-9B si tienes poca VRAM. Para programar o mantener conversaciones largas, prueba Qwen4. Todos los modelos admiten imágenes.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Rendimiento medido · RX 7900 XTX 24 GiB

**Qwen4-35B-A3B** · UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

| Tarea | Resultado |
|---|---:|
| Redacción (511 tokens) | **160,10 tok/s** |
| Generación de código (255 tokens) | **276,84 tok/s** |

**Vision Bench 1** · 7 × 250 · **1644 / 1750**<br>
**Cambio de modelo** · v0.1.5 · mediana de 110 direcciones · **4,96 s**

Solo se ha probado en una RX 7900 XTX física. El procesamiento de imágenes con FP16 WMMA puede alterar el OCR y las respuestas.

Guía completa · [English](README.md) · [日本語](README.ja.md)

## Historial de versiones

| Versión | Novedades |
|---|---|
| **[v0.1.6](release/v1/RELEASE_NOTES.es.md)** | Imágenes y documentos, caché persistente en NVMe y chat en 10 idiomas |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 y más formatos de 4 bits para Qwen4, mejoras en Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 y modos de entrada estándar y rápido |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | MTP adaptativo y procesamiento más rápido de textos largos en Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | Comprobación de VRAM, guía de instalación y llamadas a funciones en cuatro modelos Qwen |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Controles separados para detener la generación, descargar el modelo de memoria y apagar el servidor |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Chat local con GGUF, enrutamiento automático y API compatible con OpenAI |
