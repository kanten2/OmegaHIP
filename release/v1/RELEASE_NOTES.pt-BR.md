# OmegaHIP v0.1.8 for Windows x64

**Entradas longas mais rápidas no Qwen4 e Muse, cache de prefixos compartilhados e API Messages da Anthropic**

Comece pelo modo Padrão. Para documentos longos, experimente o modo Rápido na barra do chat. O arredondamento muda e pode alterar as respostas.

![OmegaHIP v0.1.8 para Windows e AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-pt-BR.png)

## Processamento de entradas de 32K

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| Modelo | Padrão | Rápido |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Velocidade de entrada em token/s, média de duas execuções da versão de teste E7 com 32.768 tokens, sem geração especulativa nem reutilização de KV.

[Processamento de entradas de 32K · RX 7900 XTX](../../docs/images/v018-prefill-en.png)

## Novidades

- Na RX 7900 XTX, o Qwen4 usa Block-32 no modo Padrão. Com o modelo auxiliar Q4_K_M de cinco camadas, o DFlash 2 compartilha pesos na verificação de vários tokens. O Muse Glimmer processa textos longos mais rápido no modo Rápido e corrige um problema de estabilidade no modo Padrão com DFlash 2 em 32K.
- O Qwen4 e o Muse reaproveitam prefixos comuns quando há RAM disponível no orçamento do cache. Clientes compatíveis podem usar `POST /v1/messages` para receber JSON ou eventos em fluxo contínuo.

![O Qwen4 gera código Python a 334,2 tok/s. Com 32K, o Qwen4 processa 3.334 e 5.008 tok/s e o Muse, 790 e 1.397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-pt-BR.png)

## Qualidade das respostas

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| Acertos | Anterior | Padrão | Rápido |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

Em outro teste do Qwen4, os três modos recuperaram três códigos na ordem pedida em 50/50 textos longos. Avaliamos o código gerado no chat com os testes oficiais do HumanEval. As respostas individuais variam. Para usar o arredondamento anterior, defina `QWEN4_B32_EXACT=0` antes de iniciar e selecione Padrão.

![Kernels HIP próprios e 120.931.840 logits FP32 sem diferenças de bits](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-pt-BR.png)

## Instalação ou atualização

1. Baixe `omega-hip-v0.1.8-windows-x64.zip` e seu `.sha256` da mesma release e execute no PowerShell (continue apenas se retornar `True`):

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extraia em uma nova pasta e mantenha a instalação anterior até confirmar o funcionamento.
3. Mantenha seus arquivos GGUF e DLLs de runtime compatíveis (ou execute `.\omega-hip.exe setup --dry-run` e depois `.\omega-hip.exe setup --apply`).
4. Coloque os modelos em `models/`, execute `.\omega-hip.exe doctor --report` e abra `start-webui.bat` (porta `19488`).

![Recursos e primeiros passos em quatro etapas](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-pt-BR.png)
