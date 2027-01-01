# OmegaHIP v0.1.9 for Windows x64

**16 arquiteturas · 20 formatos GGML, motor universal StdTransformer Fast+Graph, cache KV em 3 camadas e Prefill rápido 4K–16K**

Os kernels HIP dedicados das cinco famílias originais permanecem iguais. A compatibilidade depende do tipo e das dimensões dos tensores. Verifique cada GGUF antes de carregar. O processamento rápido pode alterar o texto gerado. `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-pt-BR.png)

## Destaques na RX 7900 XTX (StdTransformer Fast + Graph)

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| Modelo (arquitetura) | Geração Fast+Graph | Comparado ao Compat | Entrada 4K / 16K | Reutilização do prefixo (turno 2) |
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

![Benchmarks do OmegaHIP v0.1.9 na RX 7900 XTX](../../docs/images/v019-compat-en.png)

## O que mudou

- **16 arquiteturas · 20 quantizações GGML (`F32` a `MXFP4`)**: Novo motor `StdTransformer` para `llama`, `qwen2`, `qwen3`, `qwen3moe`, `gemma2`, `gemma3`, `mistral3`, `qwen2moe`, `phi3`, `gpt-oss` (`MXFP4` + Harmony) e `deepseek2` (Absorbed e Legacy MLA), além de `compat-quant` e `inspect-compat`.
- **8 formatos `sudot4` Fast + HIP Graph**: Decode real de **`92.7–215.0 tok/s`** (`3.79×–7.74×` vs Compat) em 12 modelos GGUF com diferença `0.0` em Graph.
- **Cache KV em 3 camadas e Prefill rápido 4K–16K**: GPU + RAM prioritária + NVMe `.okv` acelera o turno 2 em **`7.72×–24.14×`** após tarefas auxiliares do Open WebUI; atenção Wave32 sem barreiras + Marlin/FP16 WMMA + MoE agrupado aceleram o Prefill 4K–16K em **`4.53×–11.05×`** (`GLM-4.7-Flash` 16K `-467.4 s`).

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-pt-BR.png)

## Instalação ou atualização

1. Baixe `omega-hip-v0.1.9-windows-x64.zip` e seu `.sha256` da mesma release e execute no PowerShell (continue apenas se retornar `True`):

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extraia para uma nova pasta e mantenha a versão anterior até testar.
3. Mantenha GGUFs e DLLs existentes (ou execute `.\omega-hip.exe setup --dry-run` e `.\omega-hip.exe setup --apply`).
4. Coloque os modelos em `models/`, rode `.\omega-hip.exe doctor --report` e abra `start-webui.bat` (porta `19488`).

Apenas a RX 7900 XTX (24 GiB) foi testada em hardware. Outras GPUs RDNA3/RDNA4 são experimentais (WMMA desativado na RDNA4).

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-pt-BR.png)
