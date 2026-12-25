# OmegaHIP v0.1.6 for Windows x64

**DFlash 2 más rápido en Qwen4, caché NVMe persistente, imágenes, documentos y Open WebUI.**

La coincidencia de hashes se limita a las respuestas de texto indicadas. FP16 WMMA en RDNA3 puede cambiar el OCR y las respuestas. `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

La interfaz de chat integrada admite 10 idiomas (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

## Novedades principales

- **Grafos HIP ligeros de ancho corto para DFlash 2 (`active = 2 / 3 / 7`)**: Con `0 B` de VRAM adicional, DFlash 2 supera ahora a MTP integrado en todas las tareas en RX 7900 XTX (`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`): texto general `gen_512` **160.10 tok/s** (+12.89 %, +5.85 % frente a MTP), código `code_256` **276.84 tok/s**, edición `code_edit` **251.86 tok/s** y secuencias `num_96` **457.52 tok/s**, todo con coincidencia SHA-256 100 % frente a M1.
- **Caché KV persistente en NVMe de 3 niveles (GPU → RAM → NVMe SSD)**: Persistencia automática de conversaciones largas para Qwen4-35B-A3B y Muse Glimmer 1.5 (`OMEGA_KV_CACHE_GIB=8` por defecto, `0` para desactivar). Restaurar 25 203 tokens (`705.4 MiB .okv`) tras un reinicio completo tarda **272.5 ms**, reduciendo el tiempo total de 5.731 s a **0.416 s (13.76× más rápido)** con SHA-256 idéntico.
- **Alias virtuales `-Fast` y descarga de VRAM para Open WebUI**: `/v1/models` expone automáticamente `<ModelID>-Fast` en todas las GPU RDNA3 con WMMA (`gfx1100` / `gfx1101` / `gfx1102`; RDNA4 permanece protegido) sin duplicar archivos GGUF (`OMEGA_FAST_ALIASES=0` para desactivar). Se añade `POST /v1/models/unload` para liberar la VRAM a `0 B` manteniendo el router activo, y se corrige Muse Glimmer 1.5 para aceptar `reasoning_effort: "none"` enviado por Open WebUI.
- **Web UI integrada mejorada**: Barra lateral plegable de historial en IndexedDB (búsqueda, restauración, borrado, exportación Markdown/JSON e importación JSON), adjunto de archivos de texto/código UTF-8 mediante botón o arrastrar y soltar (hasta 2 MB) y selector de longitud de contexto por modelo (`auto / 4K / 16K / 32K / 64K / 128K`).

## Visión nativa (los 7 modelos), ViT WMMA RDNA3 y OCR automático para PDF escaneados

- **Entrada de imagen nativa en los 7 modelos**: Emparejamiento automático de `mmproj-*.gguf` con `0 B` de VRAM fija. Verificado en RX 7900 XTX (250 preguntas × 7 modelos: **1,644 / 1,750 exactos**; Muse **250/250** a `2,143 ms`, Qwen4 **240/250** a `435 ms`, Inkling 2 Mini `369 ms`).
- **Documentos y PDF escaneados**: Extracción local de PDF / DOCX / XLSX / PPTX (hasta 20 MB), OCR visual automático para PDF escaneados, barra lateral deslizante de historial e insignia Vision.
- Solo se admiten estos endpoints de Ollama. No se pueden descargar, crear ni eliminar modelos.

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  Los embeddings se probaron con BGE-small-en-v1.5 F16 en inglés. Otros modelos e idiomas están sin verificar. `POST /v1/embeddings` · `--idle-unload` · CORS · `--api-key` · `openwebui/openwebui_omegahip_tool.py`

## Instalación o actualización

1. Descarga `omega-hip-v0.1.6-windows-x64.zip` y su archivo `.sha256` del mismo lanzamiento y ejecuta el siguiente comando en PowerShell. Continúa solo si devuelve `True`:

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrae en una carpeta nueva y conserva la instalación anterior hasta verificar que funciona.
3. Conserva tus archivos GGUF y DLLs compatibles (si faltan DLLs, ejecuta `.\omega-hip.exe setup --dry-run` y luego `.\omega-hip.exe setup --apply`).
4. Coloca los modelos en `models/`, ejecuta `.\omega-hip.exe doctor --report` y abre `start-webui.bat` (puerto `19488`).
