# OmegaHIP v0.1.6 for Windows x64

**DFlash 2 mais rápido no Qwen4, cache NVMe persistente, imagens, documentos e integração com Open WebUI.**

Os hashes coincidem nas respostas de texto indicadas. FP16 WMMA em RDNA3 pode mudar o OCR e as respostas. `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

A interface de chat integrada oferece suporte a 10 idiomas (English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

## Principais novidades

- **Grafos HIP leves de largura curta para DFlash 2 (`active = 2 / 3 / 7`)**: Com `0 B` de VRAM extra, o DFlash 2 supera o MTP integrado em todas as tarefas na RX 7900 XTX (`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`): texto geral `gen_512` **160.10 tok/s** (+12.89%, +5.85% vs MTP), código `code_256` **276.84 tok/s**, edição `code_edit` **251.86 tok/s** e sequência `num_96` **457.52 tok/s**, todos com SHA-256 100% idêntico ao M1.
- **Cache KV persistente em NVMe de 3 camadas (GPU → RAM → NVMe SSD)**: Persistência automática de conversas longas para Qwen4-35B-A3B e Muse Glimmer 1.5 (padrão `OMEGA_KV_CACHE_GIB=8`, `0` desativa). Restaurar 25.203 tokens (`705.4 MiB .okv`) após reinício completo leva **272.5 ms**, reduzindo o E2E de 5.731 s para **0.416 s (13.76× mais rápido)** com SHA-256 idêntico.
- **Aliases `-Fast` automáticos e liberação de VRAM para Open WebUI**: `/v1/models` expõe automaticamente `<ModelID>-Fast` em todas as GPUs RDNA3 com WMMA (`gfx1100` / `gfx1101` / `gfx1102`; RDNA4 permanece protegido) sem duplicar arquivos GGUF (`OMEGA_FAST_ALIASES=0` para desativar). Adicionado `POST /v1/models/unload` para liberar VRAM para `0 B` mantendo o roteador ativo, e corrigido o Muse Glimmer 1.5 para aceitar `reasoning_effort: "none"` enviado pelo Open WebUI.
- **Web UI integrada aprimorada**: Barra lateral recolhível com histórico em IndexedDB (busca, restauração, exclusão, exportação Markdown/JSON e importação JSON), anexo de arquivos UTF-8 de texto/código por botão ou arrastar e soltar (até 2 MB) e seletor de contexto por modelo (`auto / 4K / 16K / 32K / 64K / 128K`).

## Visão nativa (todos os 7 modelos), ViT WMMA RDNA3 e OCR automático de PDF digitalizado

- **Entrada de imagem nativa nos 7 modelos**: Pareamento automático de `mmproj-*.gguf` com `0 B` de VRAM permanente. Validado na RX 7900 XTX (250 questões × 7 modelos: **1.644 / 1.750 exatos**; Muse **250/250** em `2.143 ms`, Qwen4 **240/250** em `435 ms`, Inkling 2 Mini `369 ms`).
- **Documentos e PDF digitalizado**: Extração local de PDF / DOCX / XLSX / PPTX (até 20 MB), OCR visual automático para PDFs digitalizados, barra lateral deslizante de histórico e selo Vision.
- Somente os endpoints Ollama abaixo estão disponíveis. Não há suporte a baixar, criar ou excluir modelos.

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  Embeddings testados com BGE-small-en-v1.5 F16 em inglês. Outros modelos e idiomas ainda não foram verificados. `POST /v1/embeddings` · `--idle-unload` · CORS · `--api-key` · `openwebui/openwebui_omegahip_tool.py`

## Instalação ou atualização

1. Baixe `omega-hip-v0.1.6-windows-x64.zip` e seu arquivo `.sha256` do mesmo release e execute no PowerShell. Prossiga apenas se retornar `True`:

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extraia em uma nova pasta e mantenha a versão anterior até confirmar o funcionamento.
3. Mantenha seus arquivos GGUF e DLLs compatíveis (se faltarem DLLs, execute `.\omega-hip.exe setup --dry-run` e depois `.\omega-hip.exe setup --apply`).
4. Coloque os modelos em `models/`, execute `.\omega-hip.exe doctor --report` e abra `start-webui.bat` (porta `19488`).
