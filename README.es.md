[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
**Español** · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Usa tu AMD Radeon en Windows para conversar con una IA local sobre imágenes y documentos.**

El motor HIP nativo incluye un chat en 10 idiomas. No necesitas instalar Python ni el SDK de ROCm.

> **Generación de código 290,86 tok/s**　·　**Redacción 226,71 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

**[Descargar para Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7)** · [Notas de la versión · v0.1.7](release/v1/RELEASE_NOTES.es.md)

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

**Qwen4-35B-A3B · DFlash 2 Q8_0 · tok/s**<br>
RX 7900 XTX · `ctx=4096` · `T=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| Cuantización | Phase 20 | Prosa (511) | Japonés (255) | Python (255) | Secuencias (95) |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210,37 | 192,36 | 264,77 | 266,48 |
| `UD-IQ4_XS` | ON | **226,71** | **207,10** | **290,86** | **286,69** |
| `UD-IQ3_XXS` | OFF | 198,92 | 205,46 | 245,60 | 364,11 |
| `UD-IQ3_XXS` | ON | **214,97** | **222,69** | **286,66** | **411,55** |

Phase 20 solo se activa si se detecta una RX 7900 XTX. Phase 20 aceleró las ocho pruebas en ambos órdenes. Si no se puede reservar memoria anclada, las transferencias pasan a ser síncronas. `QWEN4_PHASE20=0` tiene prioridad sobre los ajustes individuales.

Las cifras entre paréntesis excluyen el primer token generado. Cada velocidad es la media de dos ejecuciones, sin incluir el procesamiento de la entrada.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**Cambio de modelo** · v0.1.5 · mediana de 110 direcciones · **4,96 s**

Solo se ha probado en una RX 7900 XTX física. El procesamiento de imágenes con FP16 WMMA puede alterar el OCR y las respuestas.

Guía completa · [English](README.md) · [日本語](README.ja.md)

## Historial de versiones

| Versión | Novedades |
|---|---|
| **[v0.1.7](release/v1/RELEASE_NOTES.es.md)** | Generación más rápida en Qwen4 con DFlash 2, caché KV de tres niveles y llamadas a herramientas con imágenes en Inkling |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | Imágenes y documentos, caché persistente en NVMe y chat en 10 idiomas |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 y más formatos de 4 bits para Qwen4, mejoras en Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 y modos de entrada estándar y rápido |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | MTP adaptativo y procesamiento más rápido de textos largos en Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | Comprobación de VRAM, guía de instalación y llamadas a funciones en cuatro modelos Qwen |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Controles separados para detener la generación, descargar el modelo de memoria y apagar el servidor |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Chat local con GGUF, enrutamiento automático y API compatible con OpenAI |
