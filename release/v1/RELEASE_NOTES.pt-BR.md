# OmegaHIP v0.1.7 for Windows x64

**Decodificação bit-exata do Qwen3.6-35B-A3B até 183 tok/s (+39,6%), aceleração em 3 modelos densos, cache KV Pinned+NVMe de 3 níveis em todos os 7 modelos e Tool Calling nativo + Vision no Inkling 2 Mini.**

Hashes idênticos referem-se aos testes de texto listados. Vision usa FP16 WMMA em RDNA3 e pode alterar OCR ou respostas (`OMEGA_VISION_WMMA=0` para reverter).

A interface web integrada suporta 10 idiomas (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

![Ganhos de velocidade no Qwen4, Qwen3.6 e Muse Glimmer 1.5 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · Velocidade de geração (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| Quantização | Phase 20 | Prosa | Japonês | Python | Sequências |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210,37 | 192,36 | 264,77 | 266,48 |
| `UD-IQ4_XS` | ON | **226,71** | **207,10** | **290,86** | **286,69** |
| `UD-IQ3_XXS` | OFF | 198,92 | 205,46 | 245,60 | 364,11 |
| `UD-IQ3_XXS` | ON | **214,97** | **222,69** | **286,66** | **411,55** |

A Phase 20 só é ativada quando uma RX 7900 XTX é detectada. A Phase 20 acelerou os oito testes nas duas ordens. Se não for possível alocar memória fixada, as transferências passam a ser síncronas. `QWEN4_PHASE20=0` tem prioridade sobre os ajustes individuais.

Nas 32 execuções, os 12 primeiros dígitos hexadecimais do SHA-256 da saída coincidiram com os de M1. Em um teste separado com 11 entradas por quantização, os logits FP32 dos 248.320 itens do vocabulário coincidiram bit a bit com M1 em 934 posições.

**ABBA + BAAB** (`F86CF897` → `6222F619`) — Com a Phase 20 ativa nas duas versões, o tempo total de geração aumentou 0,025% após a correção. A velocidade em japonês com IQ4_XS caiu 0,62%.

## Principais novidades

- **Qwen3.6-35B-A3B até 183 tok/s (+38,0% a +39,6%, 100% SHA-256 idêntico)**: GEMV `Q8_0` Wave-per-row de 32 lanes coalescidas, LDS `uint4` de 128 bits e caminhos MoE fundidos atingem **183,03 tok/s** em `ja_256` e **181,66 tok/s** em `gen_512` (`-1,103 s`) na RX 7900 XTX (16/16 execuções ABBA idênticas, `0 B` VRAM extra, `QWEN35_MOE_FAST=0`).
- **Aceleração bit-exata de decodificação e prefill WMMA longo em modelos densos**: Decodificação `Qwen3.5-9B` **98,9 → 108,0 tok/s (+9,3%)**, `Qwen3.8-27B` **42,7 → 43,7 tok/s (+2,3%)**, `Qwen3.5-27B-Q3_K_M` **49,7 → 50,5 tok/s (+1,6%)** (36/36 SHA-256 idênticas); prefill WMMA longo (`TILE=128`, 3.982 tok) até **2.196 tok/s (+75,2%)** em 9B, **616 tok/s (+39,6%)** em 3.8-27B, **680 tok/s (+51,6%)** em Q3_K_M e **1.607 tok/s (+78,2%)** em Qwen3.6 (`QWEN35_MOE_GEMM=1`).
- **Cache KV Pinned + NVMe `.okv` de 3 níveis nos 7 modelos**: Unifica os 4 modelos `qwen35` em GPU → RAM fixa → NVMe SSD com controle estrito de orçamento LRU, recuperação segura de DMA e pré-validação `.okv`.
- **HIP Graphs e verificação de contrato WMMA em 5 ISAs**: Graphs de verificação multilargura no Qwen4 (`active = 2 / 3 / 4`), Verify Graph DFlash 2 + Post-Norm fundido no Muse (`MUSE_VERIFY_GRAPH=1`, +1,8% a +2,9%, até **290,3 tok/s**, 16/16 idênticas) e verificação automática **700/700** (`build_hip_targets.py --verify`).
- **Inkling 2 Mini Tool Calling + Vision e melhorias de interface**: Suporta `auto`, `none`, `required` e função nomeada com imagens, persistência de configurações na Web UI e ferramenta Open WebUI `v0.1.7`.

## Instalação ou atualização

1. Baixe `omega-hip-v0.1.7-windows-x64.zip` e seu `.sha256` da mesma release e execute no PowerShell (continue apenas se retornar `True`):

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extraia em uma nova pasta e mantenha a instalação anterior até confirmar o funcionamento.
3. Mantenha seus arquivos GGUF e DLLs de runtime compatíveis (ou execute `.\omega-hip.exe setup --dry-run` e depois `.\omega-hip.exe setup --apply`).
4. Coloque os modelos em `models/`, execute `.\omega-hip.exe doctor --report` e abra `start-webui.bat` (porta `19488`).
