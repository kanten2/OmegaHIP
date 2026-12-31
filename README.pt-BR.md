[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · **Português (Brasil)** · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Use sua AMD Radeon no Windows para conversar com uma IA local sobre imagens e documentos.**

O mecanismo HIP nativo inclui um chat em 10 idiomas. Não é preciso instalar Python nem o SDK do ROCm.

> **Processamento de entradas de 32K · Padrão 3334 token/s · Rápido 5008 token/s**<br>
> Qwen4-35B-A3B UD-IQ4_XS · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`

**[Baixar para Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)** · [Notas da versão · v0.1.8](release/v1/RELEASE_NOTES.pt-BR.md)

<!-- github-banner -->
![OmegaHIP v0.1.8 para Windows e AMD Radeon](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-pt-BR.png)
<!-- /github-banner -->

## Primeiros passos

1. Instale um driver AMD compatível e o runtime do Microsoft Visual C++ x64. Baixe o ZIP e o arquivo de verificação. Confira o SHA-256 antes de extrair.
2. Abra o PowerShell na pasta extraída, confira o plano e confirme a instalação das bibliotecas.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Coloque o GGUF em `models/`. O Qwen4 precisa das duas partes. Para imagens e PDFs digitalizados, adicione o `mmproj` correspondente.
4. Clique duas vezes em `start-webui.bat` e selecione um modelo no navegador. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

<!-- github-banner -->
<details>
<summary>Recursos e primeiros passos em quatro etapas</summary>

![Recursos e primeiros passos em quatro etapas](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-pt-BR.png)

</details>
<!-- /github-banner -->

## Escolha do modelo

Se tiver pouca VRAM, comece pelo Qwen3.5-9B. Para programação e conversas longas, experimente o Qwen4. Todos os modelos aceitam imagens.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Desempenho medido · RX 7900 XTX 24 GiB

<!-- github-banner -->
![O Qwen4 gera código Python a 334,2 tok/s. Com 32K, o Qwen4 processa 3.334 e 5.008 tok/s e o Muse, 790 e 1.397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-pt-BR.png)
<!-- /github-banner -->

**Processamento de entradas de 32K · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| Modelo | Padrão | Rápido |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

Velocidade de entrada em token/s, média de duas execuções da versão de teste E7 com 32.768 tokens, sem geração especulativa nem reutilização de KV.

Comece pelo modo Padrão. Para documentos longos, experimente o modo Rápido na barra do chat. O arredondamento muda e pode alterar as respostas.

O Qwen4 e o Muse reaproveitam prefixos comuns quando há RAM disponível no orçamento do cache. Clientes compatíveis podem usar `POST /v1/messages` para receber JSON ou eventos em fluxo contínuo.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**Troca de modelo** · v0.1.5 · mediana de 110 direções · **4,96 s**

Os testes em hardware foram feitos apenas na RX 7900 XTX. O processamento de imagens com FP16 WMMA pode alterar o OCR e as respostas.

Guia completo · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
<details>
<summary>Kernels HIP próprios e 120.931.840 logits FP32 sem diferenças de bits</summary>

![Kernels HIP próprios e 120.931.840 logits FP32 sem diferenças de bits](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-pt-BR.png)

</details>
<!-- /github-banner -->

## Histórico de versões

| Versão | Novidades |
|---|---|
| **[v0.1.8](release/v1/RELEASE_NOTES.pt-BR.md)** | Entradas longas mais rápidas no Qwen4 e Muse, cache de prefixos compartilhados e API Messages da Anthropic |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | Geração mais rápida no Qwen4 com DFlash 2, cache KV de três níveis e chamadas de ferramentas com imagens no Inkling |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | Imagens e documentos, cache persistente em NVMe e chat em 10 idiomas |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 e mais formatos de 4 bits para Qwen4, melhorias no Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 e modos de entrada padrão e rápido |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | MTP adaptativo e processamento mais rápido de textos longos no Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | Verificação de VRAM, guia de instalação e chamadas de função em quatro modelos Qwen |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Controles separados para parar a geração, liberar o modelo e encerrar o servidor |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Chat local com GGUF, roteamento automático e API compatível com OpenAI |
