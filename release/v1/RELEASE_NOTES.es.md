# OmegaHIP v0.1.5 for Windows x64

**Qwen4-35B-A3B es más rápido en Windows con Radeon.** DFlash 2 alcanzó **464,5 token/s** al generar una secuencia numérica y **381,0 token/s** al editar código con temperatura 0,7. El modo estándar aceleró el procesamiento de entrada un 55 % y coincidió bit a bit con la referencia en las pruebas. El modo rápido llegó a **4.682 token/s**.

El chat integrado está disponible en inglés y japonés. Las imágenes están en inglés.

## Decodificación especulativa con DFlash 2 en Qwen4-35B-A3B

![Velocidad de generación de secuencias numéricas. En otra prueba con contexto de 128K se alcanzaron 161,1 token/s.](../../docs/images/v015-launch-decode-en.png)

Si quieres usar DFlash 2, coloca el modelo auxiliar `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` junto a los fragmentos de Qwen4 en `models/`. El enrutador lo detecta y lo usa en lugar del MTP integrado, lo que reduce el consumo de VRAM. Q8_0 es la opción más rápida (411 MiB). Q4_K_M y Q6_K ocupan menos memoria (240–340 MiB).

| Tarea (`UD-IQ4_XS` + `DFlash2 Q8_0`, RX 7900 XTX) | Un token por paso (M1) | MTP integrado | DFlash 2 | Verificación |
|---|---:|---:|---:|---|
| Secuencia numérica (`temp=0`) | 147,7 tok/s | 293,6 tok/s | **464,5 tok/s** | Mismo SHA-256 de salida que M1 |
| Edición de código (`temp=0`) | 146,3 tok/s | 275,0 tok/s | **403,9 tok/s** | Mismo SHA-256 de salida que M1 |
| Edición de código (`temp=0.7, top_p=0.95`) | 136,5 tok/s | — | **381,0 tok/s** | Muestreo especulativo exacto (0-TVD) |
| Generación de código (`temp=0.7, top_p=0.95`) | 137,2 tok/s | — | **214,2 tok/s** | Muestreo especulativo exacto (0-TVD) |
| Redacción de 512 tokens (`temp=0.7, top_p=0.95`) | 137,9 tok/s | — | **184,0 tok/s** | Muestreo especulativo exacto (0-TVD) |

Sin modelo auxiliar, el MTP integrado con búsqueda de secuencias de cuatro tokens en la entrada alcanzó **243,5 tok/s** al generar código y **201,7 tok/s** al generar 1.023 tokens seguidos con reintentos a intervalos crecientes. En otra prueba con contexto de 128K, `UD-IQ3_XXS` generó **161,1 tok/s** tras leer 118.865 tokens.

## Procesamiento de entradas largas sin DLL externas de BLAS

![Procesar 32.768 tokens llevó 18,50 s en modo estándar y 7,17 s en modo rápido.](../../docs/images/v015-launch-prefill-en.png)

| Modo y cuantización (RX 7900 XTX 24 GiB) | Entrada 4K | Entrada 32K | Notas |
|---|---:|---:|---|
| **Estándar (predeterminado)** · `UD-IQ4_XS` | 1.870,1 tok/s | 1.771,0 tok/s | Vocabulario completo, 1.986.560 valores FP32 · `max_abs = 0.0` |
| **Estándar (predeterminado)** · `UD-IQ3_XXS` | 2.089,2 tok/s | 1.917,6 tok/s | Coincidencia bit a bit |
| **Rápido (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=512`) | 4.303,0 tok/s | 4.195,7 tok/s | 0 B de VRAM adicional · HTTP 32K Needle E2E 6,426 s |
| **Rápido (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=1024`) | 4.682,0 tok/s | 4.572,9 tok/s | Selección automática si hay suficiente VRAM · 32K Needle E2E 5,784 s |
| **Rápido (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ3_XXS` (`w=1024`) | — | 4.310,1 tok/s | Pico de VRAM 18,60 GiB |

Elige el modo de cada modelo con el botón situado junto a **Thinking** en el chat integrado. En la prueba de 4K, el modo estándar coincidió bit a bit con la referencia. El modo rápido reduce la espera, pero puede cambiar la respuesta.

## Compatibilidad con Open WebUI y API para agentes

![Tras la generación automática del título, se reutilizaron 1.663 tokens para procesar la siguiente pregunta.](../../docs/images/v015-launch-openwebui-en.png)

- La **caché de prefijos de varias conversaciones** guarda y restaura en la RAM del sistema la caché KV, los estados recurrentes y el búfer circular KV de DFlash 2. Con `QWEN4_PREFIX_SLOTS=4` por defecto, dispone de 2 GiB de RAM y requiere **0 B de VRAM adicional**. Al retomar una conversación tras la generación de un título en segundo plano en Open WebUI, el procesamiento de entrada pasó de **1.405,6 a 159,5 ms**. En otra prueba, DFlash 2 alcanzó **362,8 tok/s** con la misma respuesta que M1.
- Muestreo y semilla reproducible — `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `seed`.
- Salida estructurada — `response_format` (`json_object`, `json_schema`).
- Qwen4 permite exigir una llamada a herramienta o elegir una función. También admite matrices de texto multiparte de OpenAI y el ajuste del esfuerzo de razonamiento (`tool_choice: "required"`, `content`, `reasoning_effort`).
- Comprobación del estado del enrutador — `GET /health`.
- Qwen4 admite tres cuantizaciones adicionales de 4 bits (`UD-Q4_K_M` / `UD-Q4_K_S` / `UD-IQ4_NL`). En tarjetas de 24 GiB, el motor puede pasar automáticamente a `batch128`. Si usas `UD-Q4_K_M` en Windows con 24 GiB, cierra las demás aplicaciones que usen la GPU.

## Tiempo de cambio de modelo

![Mediana de 4,96 s en 110 cambios entre 11 configuraciones.](../../docs/images/v015-launch-switch-en.png)

En Windows x64 con una Radeon RX 7900 XTX de 24 GiB, la mediana fue de **4,96 s** (entre 1,38 y 9,24 s). Probamos cada par de las 11 configuraciones una vez en cada sentido, incluidos los cambios de modelo auxiliar con el mismo modelo base. En los 110 cambios usamos la API del chat integrado tras cargar cada configuración una vez y conservamos la caché de archivos del sistema. Medimos desde el inicio del cambio hasta que el modelo estuvo listo, sin incluir la carga inicial, el dibujo de la interfaz ni la generación de la respuesta.

## Estabilidad y seguridad

- Al cambiar de conversación se restaura el historial de DFlash 2. Al volver a un punto de control se reinicia la posición del modelo auxiliar.
- Antes de la carga se verifican las dimensiones y la alineación de los bloques de cuantización de los 81 tensores de DFlash 2.
- Se unificó el cálculo de VRAM para `width=1024` y DFlash 2. La combinación incompatible de `QWEN4_REPACK=1` con DFlash 2 se rechaza antes de ejecutar en la GPU.
- Se verificaron los 690 objetos de código precompilados para las 5 ISA, sin instrucciones WMMA en RDNA4 ni desbordamientos de registros VGPR. Las pruebas unitarias y de integración de Rust pasaron y al cerrar quedaron 0 B de VRAM ocupados.

## Instalación o actualización

1. Descarga `omega-hip-v0.1.5-windows-x64.zip` y su archivo `.sha256` de la misma versión. Ejecuta este comando de PowerShell en la carpeta de descarga y continúa solo si devuelve `True`.

~~~powershell
$z='omega-hip-v0.1.5-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extrae el contenido en una carpeta nueva. Conserva la versión anterior hasta comprobar que todo funciona. La aplicación no está firmada. Si aparece SmartScreen, verifica el origen y el nombre del archivo antes de elegir **Más información → Ejecutar de todas formas**. Si se detecta una amenaza, detente.
3. El ZIP no incluye archivos GGUF ni DLL de ejecución. Puedes reutilizar los archivos compatibles que ya tengas. Si faltan DLL, revisa el plan con `.\omega-hip.exe setup --dry-run` y ejecuta `.\omega-hip.exe setup --apply`.
4. Coloca los modelos en `models/`, ejecuta `.\omega-hip.exe doctor --report` y abre `start-webui.bat`. La página local usa el puerto `19488`.

Solo se ha probado en hardware real con una RX 7900 XTX de 24 GiB. Las capacidades de VRAM inferiores se simularon. Otras GPU tienen soporte experimental. RDNA4 funciona sin WMMA.
