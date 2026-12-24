# OmegaHIP v0.1.5 for Windows x64

**O Qwen4-35B-A3B ficou mais rápido no Windows com Radeon.** O DFlash 2 atingiu **464,5 token/s** ao gerar uma sequência numérica e **381,0 token/s** ao editar código com temperatura 0,7. O modo padrão aumentou a velocidade de processamento da entrada em 55% e manteve resultados idênticos à referência bit a bit nos testes. O modo rápido chegou a **4.682 token/s**.

O chat integrado está disponível em inglês e japonês. As imagens estão em inglês.

## Decodificação especulativa com DFlash 2 no Qwen4-35B-A3B

![Velocidade de geração de sequências numéricas. Um teste separado com contexto de 128K atingiu 161,1 token/s.](../../docs/images/v015-launch-decode-en.png)

Para usar o DFlash 2, coloque o modelo auxiliar `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` na mesma pasta que as partes do Qwen4 em `models/`. O roteador faz a associação automaticamente e substitui o MTP integrado, reduzindo o uso de VRAM. O Q8_0 é a opção mais rápida (411 MiB). Q4_K_M e Q6_K economizam mais memória (240–340 MiB).

| Tarefa (`UD-IQ4_XS` + `DFlash2 Q8_0`, RX 7900 XTX) | Um token por vez (M1) | MTP integrado | DFlash 2 | Verificação |
|---|---:|---:|---:|---|
| Sequência numérica (`temp=0`) | 147,7 tok/s | 293,6 tok/s | **464,5 tok/s** | SHA-256 da saída igual ao do M1 |
| Edição de código (`temp=0`) | 146,4 tok/s | 275,0 tok/s | **403,9 tok/s** | SHA-256 da saída igual ao do M1 |
| Edição de código (`temp=0.7, top_p=0.95`) | 136,5 tok/s | — | **381,0 tok/s** | Amostragem especulativa exata (0-TVD) |
| Geração de código (`temp=0.7, top_p=0.95`) | 137,2 tok/s | — | **214,2 tok/s** | Amostragem especulativa exata (0-TVD) |
| Texto de 512 tokens (`temp=0.7, top_p=0.95`) | 137,9 tok/s | — | **184,0 tok/s** | Amostragem especulativa exata (0-TVD) |

Sem modelo auxiliar, o MTP integrado com busca de sequências de quatro tokens na entrada atingiu **243,5 tok/s** na geração de código e **201,7 tok/s** na geração contínua de 1.023 tokens com novas tentativas em intervalos crescentes. Em outro teste com contexto de 128K, o `UD-IQ3_XXS` gerou **161,1 tok/s** após ler 118.865 tokens.

## Processamento de entradas longas sem DLLs externas de BLAS

![Processar 32.768 tokens levou 18,50 s no modo padrão e 7,17 s no modo rápido.](../../docs/images/v015-launch-prefill-en.png)

| Modo e quantização (RX 7900 XTX 24 GiB) | Entrada 4K | Entrada 32K | Observações |
|---|---:|---:|---|
| **Padrão** · `UD-IQ4_XS` | 1.870,1 tok/s | 1.771,0 tok/s | Vocabulário completo, 1.986.560 valores FP32 · `max_abs = 0.0` |
| **Padrão** · `UD-IQ3_XXS` | 2.089,2 tok/s | 1.917,6 tok/s | Resultado idêntico bit a bit |
| **Rápido (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=512`) | 4.303,0 tok/s | 4.195,7 tok/s | 0 B de VRAM adicional · HTTP 32K Needle E2E 6,426 s |
| **Rápido (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=1024`) | 4.682,0 tok/s | 4.572,9 tok/s | Seleção automática quando há VRAM suficiente · 32K Needle E2E 5,784 s |
| **Rápido (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ3_XXS` (`w=1024`) | — | 4.310,1 tok/s | Pico de VRAM 18,60 GiB |

Use o botão ao lado de **Thinking** no chat integrado para escolher o modo de cada modelo. O modo padrão reproduziu a referência bit a bit no teste de 4K. O modo rápido reduz a espera, mas pode alterar a resposta.

## Compatibilidade com Open WebUI e API para agentes

![Após a geração automática do título, o sistema reutilizou 1.663 tokens para processar a próxima pergunta.](../../docs/images/v015-launch-openwebui-en.png)

- O **cache de prefixos de várias conversas** salva e restaura o cache KV, os estados recorrentes e o buffer circular KV do DFlash 2 na RAM do sistema. A configuração padrão `QWEN4_PREFIX_SLOTS=4` reserva um orçamento de 2 GiB de RAM e usa **0 B de VRAM adicional**. Ao retomar uma conversa depois que o Open WebUI gerou o título em segundo plano, o tempo de processamento da entrada caiu de **1.405,6 para 159,5 ms**. Em outro teste, o DFlash 2 atingiu **362,8 tok/s** com a mesma resposta do M1.
- Amostragem e semente para resultados reproduzíveis — `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `seed`.
- Saída estruturada — `response_format` (`json_object`, `json_schema`).
- O Qwen4 permite exigir o uso de ferramentas ou indicar uma função específica. Também aceita listas de partes de texto da OpenAI e ajustes do esforço de raciocínio (`tool_choice: "required"`, `content`, `reasoning_effort`).
- Verificação do estado do roteador — `GET /health`.
- O Qwen4 passou a aceitar mais três quantizações de 4 bits (`UD-Q4_K_M` / `UD-Q4_K_S` / `UD-IQ4_NL`). Em placas de 24 GiB, o sistema pode mudar automaticamente para `batch128`. Ao usar `UD-Q4_K_M` no Windows com 24 GiB, feche outros aplicativos que usam a GPU.

## Tempo de troca de modelo

![Mediana de 4,96 s em 110 trocas entre 11 configurações.](../../docs/images/v015-launch-switch-en.png)

No Windows x64 com uma Radeon RX 7900 XTX de 24 GiB, a mediana foi de **4,96 s** (de 1,38 a 9,24 s). Testamos cada par das 11 configurações uma vez em cada sentido, inclusive trocas de modelo auxiliar com o mesmo modelo base. Nas 110 trocas, usamos a API do chat integrado após carregar cada configuração uma vez, mantendo o cache de arquivos do sistema. Medimos do início da troca até o modelo ficar pronto, sem contar a carga inicial, a renderização da interface ou a geração da resposta.

## Estabilidade e segurança

- A troca de conversa restaura o histórico do DFlash 2. Voltar a um ponto de controle reinicia a posição do modelo auxiliar.
- Antes do carregamento, o sistema verifica as dimensões e o alinhamento dos blocos de quantização dos 81 tensores do DFlash 2.
- O cálculo da VRAM para `width=1024` e DFlash 2 foi unificado. O sistema bloqueia a combinação incompatível de `QWEN4_REPACK=1` com DFlash 2 antes da execução na GPU.
- Os 690 objetos de código pré-compilados para as 5 ISAs passaram na verificação, sem instruções WMMA em RDNA4 nem spills de VGPR. Os testes unitários e de integração em Rust passaram. Após o encerramento, o uso residual de VRAM foi de 0 B.

## Instalação ou atualização

1. Baixe `omega-hip-v0.1.5-windows-x64.zip` e o arquivo `.sha256` da mesma versão. Na pasta de download, execute o comando do PowerShell abaixo. Só prossiga se o resultado for `True`.

~~~powershell
$z='omega-hip-v0.1.5-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. Extraia o conteúdo em uma pasta nova. Mantenha a instalação anterior até confirmar que a nova funciona. O aplicativo não tem assinatura digital. Se o SmartScreen aparecer, confira a origem e o nome do arquivo antes de selecionar **Mais informações → Executar assim mesmo**. Pare se houver um alerta de ameaça.
3. O ZIP não inclui arquivos GGUF nem DLLs de execução. Reutilize os arquivos compatíveis que já tiver. Se faltarem DLLs, confira o plano com `.\omega-hip.exe setup --dry-run` e execute `.\omega-hip.exe setup --apply`.
4. Coloque os modelos em `models/`, execute `.\omega-hip.exe doctor --report` e abra `start-webui.bat`. A página local usa a porta `19488`.

Os testes com hardware real foram feitos apenas na RX 7900 XTX de 24 GiB. Capacidades menores de VRAM foram simuladas. O suporte a outras GPUs é experimental. RDNA4 funciona sem WMMA.
