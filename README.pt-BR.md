[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · [한국어](README.ko.md)<br>
[Español](README.es.md) · **Português (Brasil)** · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Use sua AMD Radeon no Windows para conversar com uma IA local sobre imagens e documentos.**

O mecanismo HIP nativo inclui um chat em 10 idiomas. Não é preciso instalar Python nem o SDK do ROCm.

> **Geração de código 276,84 tok/s**　·　**Redação 160,10 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

**[Baixar para Windows x64](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6)** · [Notas da versão · v0.1.6](release/v1/RELEASE_NOTES.pt-BR.md)

## Primeiros passos

1. Instale um driver AMD compatível e o runtime do Microsoft Visual C++ x64. Baixe o ZIP e o arquivo de verificação. Confira o SHA-256 antes de extrair.
2. Abra o PowerShell na pasta extraída, confira o plano e confirme a instalação das bibliotecas.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. Coloque o GGUF em `models/`. O Qwen4 precisa das duas partes. Para imagens e PDFs digitalizados, adicione o `mmproj` correspondente.
4. Clique duas vezes em `start-webui.bat` e selecione um modelo no navegador. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

## Escolha do modelo

Se tiver pouca VRAM, comece pelo Qwen3.5-9B. Para programação e conversas longas, experimente o Qwen4. Todos os modelos aceitam imagens.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## Desempenho medido · RX 7900 XTX 24 GiB

**Qwen4-35B-A3B** · UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

| Tarefa | Resultado |
|---|---:|
| Redação (511 tokens) | **160,10 tok/s** |
| Geração de código (255 tokens) | **276,84 tok/s** |

**Vision Bench 1** · 7 × 250 · **1644 / 1750**<br>
**Troca de modelo** · v0.1.5 · mediana de 110 direções · **4,96 s**

Os testes em hardware foram feitos apenas na RX 7900 XTX. O processamento de imagens com FP16 WMMA pode alterar o OCR e as respostas.

Guia completo · [English](README.md) · [日本語](README.ja.md)

## Histórico de versões

| Versão | Novidades |
|---|---|
| **[v0.1.6](release/v1/RELEASE_NOTES.pt-BR.md)** | Imagens e documentos, cache persistente em NVMe e chat em 10 idiomas |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | DFlash 2 e mais formatos de 4 bits para Qwen4, melhorias no Open WebUI |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 e modos de entrada padrão e rápido |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | MTP adaptativo e processamento mais rápido de textos longos no Qwen4 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | Verificação de VRAM, guia de instalação e chamadas de função em quatro modelos Qwen |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | Controles separados para parar a geração, liberar o modelo e encerrar o servidor |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | Chat local com GGUF, roteamento automático e API compatível com OpenAI |
