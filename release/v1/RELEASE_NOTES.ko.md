# OmegaHIP v0.1.9 for Windows x64

**16개 아키텍처 · 20종 GGML 양자화, 범용 StdTransformer 고속 엔진, 3계층 KV 프리픽스 캐시 및 4K–16K 고속 Prefill**

기존 5개 계열의 전용 HIP 커널은 변경되지 않았습니다. 호환 여부는 텐서 형식과 모양에 따라 다릅니다. 로드 전에 각 GGUF를 확인하세요. 빠른 입력 처리로 생성 결과가 달라질 수 있습니다. `omega-hip.exe inspect-compat <model.gguf>`

![OmegaHIP v0.1.9](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-01-hero-ko.png)

## RX 7900 XTX 실측 하이라이트 (StdTransformer Fast + Graph)

RX 7900 XTX 24 GiB · T = 0 · ABBA · Phase 6-B / 7-A / 7-B / 8-A / 8-B

| 모델(아키텍처) | 생성 속도 Fast+Graph | 호환 경로 대비 | 4K / 16K 입력 처리 | 두 번째 턴 재사용 |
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

![OmegaHIP v0.1.9 RX 7900 XTX 벤치마크](../../docs/images/v019-compat-en.png)

## 주요 변경 사항

- **16개 아키텍처 · 20종 GGML 양자화(`F32`~`MXFP4`)**: `llama`/`qwen2`/`qwen3`/`qwen3moe`/`gemma2`/`gemma3`/`mistral3`/`qwen2moe`/`phi3`/`gpt-oss`(`MXFP4`+Harmony)/`deepseek2`(Absorbed & Legacy MLA)를 범용 `StdTransformer`로 통합하고 `inspect-compat` CLI를 추가했습니다.
- **8종 `sudot4` 고속 커널 + Dense/MoE/MLA HIP Graph**: 12개 실제 GGUF 모델에서 **`92.7–215.0 tok/s`**(Compat 대비 **`3.79×–7.74×`**) 및 Graph 차이 `0.0`을 달성했습니다.
- **3계층 멀티슬롯 KV 프리픽스 캐시 & 4K–16K 고속 Prefill**: GPU + 우선 퇴거 Host RAM + NVMe `.okv`로 Open WebUI 보조 요청 이후 2턴 Prefill **`7.72×–24.14×`** 가속, 0-배리어 Wave32 Attention + Marlin/FP16 WMMA + 그룹 MoE로 4K–16K Prefill **`4.53×–11.05×`**(`GLM-4.7-Flash` 16K `-467.4초`) 단축.

![OmegaHIP v0.1.9 engine and verification](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-03-engine-ko.png)

## 설치 및 업그레이드

1. 같은 릴리스에서 `omega-hip-v0.1.9-windows-x64.zip`과 `.sha256` 파일을 내려받아 아래 PowerShell 명령이 `True`를 반환할 때만 진행하세요.

~~~powershell
$z='omega-hip-v0.1.9-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 새 폴더에 압축을 풀고 확인 전까지 이전 버전을 유지하세요.
3. 기존 GGUF와 호환 DLL을 그대로 사용하거나 `.\omega-hip.exe setup --dry-run` 후 `.\omega-hip.exe setup --apply`를 실행하세요.
4. `models/`에 GGUF를 넣고 `.\omega-hip.exe doctor --report` 확인 후 `start-webui.bat`(포트 `19488`)을 실행하세요.

하드웨어 실측은 RX 7900 XTX(24 GiB) 기준이며, 기타 RDNA3/RDNA4 GPU는 실험적 지원(RDNA4 WMMA 비활성)입니다.

![OmegaHIP v0.1.9 quickstart](https://github.com/kanten2/OmegaHIP/raw/refs/tags/v0.1.9/docs/images/v019-promo-04-start-ko.png)
