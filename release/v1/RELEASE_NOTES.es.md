# OmegaHIP v0.1.7 for Windows x64

**Decodificación bit-exacta de Qwen3.6-35B-A3B hasta 183 tok/s (+39,6 %), aceleración en 3 modelos densos, caché KV Pinned+NVMe de 3 niveles en los 7 modelos y Tool Calling nativo + Vision en Inkling 2 Mini.**

Los hashes coincidentes se refieren a las pruebas de texto listadas. Vision usa FP16 WMMA en RDNA3 y puede cambiar OCR o respuestas (`OMEGA_VISION_WMMA=0` para revertir).

La interfaz web integrada admite 10 idiomas (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

![Mejoras de velocidad en Qwen4, Qwen3.6 y Muse Glimmer 1.5 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · Velocidad de generación (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| Cuantización | Phase 20 | Prosa | Japonés | Python | Secuencias |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210,37 | 192,36 | 264,77 | 266,48 |
| `UD-IQ4_XS` | ON | **226,71** | **207,10** | **290,86** | **286,69** |
| `UD-IQ3_XXS` | OFF | 198,92 | 205,46 | 245,60 | 364,11 |
| `UD-IQ3_XXS` | ON | **214,97** | **222,69** | **286,66** | **411,55** |

Phase 20 solo se activa si se detecta una RX 7900 XTX. Phase 20 aceleró las ocho pruebas en ambos órdenes. Si no se puede reservar memoria anclada, las transferencias pasan a ser síncronas. `QWEN4_PHASE20=0` tiene prioridad sobre los ajustes individuales.

En las 32 ejecuciones coincidieron los 12 primeros dígitos hexadecimales del SHA-256 de la salida con los de M1. En otra prueba con 11 entradas por cuantización, los logits FP32 de las 248.320 entradas del vocabulario coincidieron bit a bit con M1 en 934 posiciones.

**ABBA + BAAB** (`F86CF897` → `6222F619`) — Con Phase 20 activa en ambas versiones, el tiempo total de generación aumentó un 0,025 % tras la corrección. El rendimiento en japonés con IQ4_XS bajó un 0,62 %.

## Novedades principales

- **Qwen3.6-35B-A3B hasta 183 tok/s (+38,0 % a +39,6 %, 100 % SHA-256 idéntico)**: GEMV `Q8_0` Wave-per-row de 32 carriles coalescentes, LDS `uint4` de 128 bits y rutas MoE fusionadas alcanzan **183,03 tok/s** en `ja_256` y **181,66 tok/s** en `gen_512` (`-1,103 s`) en RX 7900 XTX (16/16 ejecuciones ABBA idénticas, `0 B` VRAM extra, `QWEN35_MOE_FAST=0`).
- **Aceleración bit-exacta de decodificación y prefill WMMA largo en modelos densos**: Decodificación `Qwen3.5-9B` **98,9 → 108,0 tok/s (+9,3 %)**, `Qwen3.8-27B` **42,7 → 43,7 tok/s (+2,3 %)**, `Qwen3.5-27B-Q3_K_M` **49,7 → 50,5 tok/s (+1,6 %)** (36/36 SHA-256 idénticas); prefill WMMA largo (`TILE=128`, 3.982 tok) hasta **2.196 tok/s (+75,2 %)** en 9B, **616 tok/s (+39,6 %)** en 3.8-27B, **680 tok/s (+51,6 %)** en Q3_K_M y **1.607 tok/s (+78,2 %)** en Qwen3.6 (`QWEN35_MOE_GEMM=1`).
- **Caché KV Pinned + NVMe `.okv` de 3 niveles en los 7 modelos**: Unifica los 4 modelos `qwen35` en GPU → RAM fija → NVMe SSD con control estricto de presupuesto LRU, recuperación segura ante errores DMA y validación previa `.okv`.
- **HIP Graphs y validación de contrato WMMA en 5 ISA**: Graphs de verificación multiancho para Qwen4 (`active = 2 / 3 / 4`), Verify Graph DFlash 2 + Post-Norm fusionado para Muse (`MUSE_VERIFY_GRAPH=1`, +1,8 % a +2,9 %, hasta **290,3 tok/s**, 16/16 idénticas) y puerta automática **700/700** (`build_hip_targets.py --verify`).
- **Inkling 2 Mini Tool Calling + Vision y mejoras de interfaz**: Admite `auto`, `none`, `required` y función nombrada junto a imágenes, persistencia de ajustes en la Web UI y herramienta de control Open WebUI `v0.1.7`.

## Instalación o actualización

1. Descarga `omega-hip-v0.1.7-windows-x64.zip` y su `.sha256` desde la misma publicación y ejecuta en PowerShell (continúa solo si devuelve `True`):

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrae en una carpeta nueva y conserva la versión anterior hasta comprobar que funciona.
3. Conserva tus archivos GGUF y DLL de runtime compatibles (o ejecuta `.\omega-hip.exe setup --dry-run` y luego `.\omega-hip.exe setup --apply`).
4. Coloca los modelos en `models/`, ejecuta `.\omega-hip.exe doctor --report` y abre `start-webui.bat` (puerto `19488`).
