# OmegaHIP v0.1.5 for Windows x64

**Windows에서 Radeon으로 Qwen4-35B-A3B를 더 빠르게 실행할 수 있습니다.** DFlash 2는 수열 생성에서 **464.5 token/s**, 온도 0.7의 코드 편집에서 **381.0 token/s**를 기록했습니다. 표준 모드는 입력 처리 속도가 55% 향상됐으며 기준값과 비트 단위로 일치했습니다. 고속 모드의 입력 처리 속도는 최대 **4,682 token/s**입니다.

내장 채팅 화면은 현재 영어와 일본어를 지원합니다. 아래 이미지는 영어판입니다.

## Qwen4-35B-A3B의 DFlash 2 추측 디코딩

![수열 생성 속도 비교. 별도의 128K 컨텍스트 테스트에서는 161.1 token/s를 기록했습니다.](../../docs/images/v015-launch-decode-en.png)

선택 사항인 초안 모델 `Qwen4-35B-A3B-DFlash2-Q8_0.gguf` 파일을 `models/` 안의 Qwen4 분할 파일과 같은 폴더에 넣으세요. 라우터가 자동으로 연결해 내장 MTP 대신 DFlash 2를 사용하며 전용 VRAM 사용량도 줄어듭니다. Q8_0은 가장 빠르고(411 MiB), Q4_K_M과 Q6_K는 VRAM을 더 적게 사용합니다(240~340 MiB).

| 작업 (`UD-IQ4_XS` + `DFlash2 Q8_0`, RX 7900 XTX) | 단일 토큰 생성 (M1) | 내장 MTP | DFlash 2 | 검증 |
|---|---:|---:|---:|---|
| 수열 생성 (`temp=0`) | 147.7 tok/s | 293.6 tok/s | **464.5 tok/s** | 출력 SHA-256이 M1과 일치 |
| 코드 편집 (`temp=0`) | 146.4 tok/s | 275.0 tok/s | **403.9 tok/s** | 출력 SHA-256이 M1과 일치 |
| 코드 편집 (`temp=0.7, top_p=0.95`) | 136.5 tok/s | — | **381.0 tok/s** | 정확한 추측 샘플링 (0-TVD) |
| 코드 생성 (`temp=0.7, top_p=0.95`) | 137.2 tok/s | — | **214.2 tok/s** | 정확한 추측 샘플링 (0-TVD) |
| 일반 글 512토큰 생성 (`temp=0.7, top_p=0.95`) | 137.9 tok/s | — | **184.0 tok/s** | 정확한 추측 샘플링 (0-TVD) |

초안 파일 없이 내장 MTP와 4-gram 프롬프트 조회를 사용하면 코드 생성에서 **243.5 tok/s**, 재시도 간격을 자동 조절하며 1,023토큰을 연속 생성할 때 **201.7 tok/s**를 기록합니다. 별도의 128K 컨텍스트 테스트에서는 `UD-IQ3_XXS` 모델에 118,865토큰을 입력한 뒤 **161.1 tok/s**로 생성했습니다.

## 긴 입력 처리 속도 개선 (외부 BLAS DLL 불필요)

![32,768토큰을 처리하는 데 표준 모드는 18.50초, 고속 모드는 7.17초가 걸렸습니다.](../../docs/images/v015-launch-prefill-en.png)

| 모드 및 양자화 (RX 7900 XTX 24 GiB) | 입력 처리 4K | 입력 처리 32K | 비고 |
|---|---:|---:|---|
| **표준(기본값)** · `UD-IQ4_XS` | 1,870.1 tok/s | 1,771.0 tok/s | 전체 어휘 FP32 값 1,986,560개 · `max_abs = 0.0` |
| **표준(기본값)** · `UD-IQ3_XXS` | 2,089.2 tok/s | 1,917.6 tok/s | 비트 단위 일치 |
| **고속 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=512`) | 4,303.0 tok/s | 4,195.7 tok/s | 추가 VRAM 0 B · HTTP 32K Needle E2E 6.426 s |
| **고속 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ4_XS` (`w=1024`) | 4,682.0 tok/s | 4,572.9 tok/s | VRAM이 충분하면 자동 선택 · 32K Needle E2E 5.784 s |
| **고속 (`QWEN4_PREFILL_FAST_WMMA=1`)** · `UD-IQ3_XXS` (`w=1024`) | — | 4,310.1 tok/s | 최대 VRAM 18.60 GiB |

내장 채팅의 **Thinking** 옆 버튼으로 모델별 모드를 바꿀 수 있습니다. 4K 테스트에서 표준 모드는 기준 출력과 비트 단위로 일치했습니다. 고속 모드는 대기 시간을 줄이지만 답변이 달라질 수 있습니다.

## Open WebUI 및 에이전트 API 호환성

![자동 제목 생성 후 1,663토큰을 재사용해 후속 질문을 더 빠르게 처리했습니다.](../../docs/images/v015-launch-openwebui-en.png)

- **여러 대화의 접두사 캐시**가 KV 캐시, 순환 상태, DFlash 2의 KV 링 버퍼를 시스템 RAM에 저장하고 복원합니다. 기본값은 `QWEN4_PREFIX_SLOTS=4`, RAM 예산은 2 GiB이며 추가 VRAM은 **0 B**입니다. Open WebUI가 백그라운드에서 제목을 생성한 뒤 대화를 재개했을 때 입력 처리 시간이 **1,405.6 ms에서 159.5 ms로** 줄었습니다. 별도 DFlash 2 테스트에서는 M1과 같은 답변을 **362.8 tok/s**로 생성했습니다.
- 샘플링 옵션과 재현 가능한 시드 — `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repeat_penalty`, `seed`.
- 구조화된 출력 — `response_format` (`json_object`, `json_schema`).
- Qwen4 도구 호출 필수 설정 및 함수 지정, OpenAI 다중 텍스트 배열과 추론 강도 설정 (`tool_choice: "required"`, `content`, `reasoning_effort`).
- 라우터 상태 확인 — `GET /health`.
- Qwen4의 4비트 양자화 형식 `UD-Q4_K_M` / `UD-Q4_K_S` / `UD-IQ4_NL` 지원을 추가했습니다. 24 GiB 카드에서 필요하면 `batch128` 설정으로 자동 전환합니다. Windows에서 24 GiB 카드로 `UD-Q4_K_M` 모델을 사용할 때는 다른 GPU 앱을 닫으세요.

## 모델 전환 시간

![11개 구성, 110개 전환 방향의 중앙값은 4.96초입니다.](../../docs/images/v015-launch-switch-en.png)

Windows x64와 Radeon RX 7900 XTX(24 GiB)에서 전환 시간의 중앙값은 **4.96초**였습니다(1.38~9.24초). 동일한 기본 모델에서 초안 모델만 바꾸는 경우를 포함해 11개 구성의 모든 조합을 양방향으로 한 번씩 총 110회 측정했습니다. 각 구성을 한 번씩 로드하고 OS 파일 캐시를 유지한 상태에서 내장 UI와 같은 API를 사용했습니다. 라우터가 전환을 시작해 모델이 준비될 때까지의 시간이며 최초 로드, 화면 렌더링, 답변 생성은 제외했습니다.

## 안정성 및 안전성

- 대화 전환 시 DFlash 2 기록을 복원하고 체크포인트로 돌아가면 초안 위치를 초기화합니다.
- 로드 전에 DFlash 2 텐서 81개의 형상과 양자화 블록 정렬을 검사합니다.
- `width=1024` 및 DFlash 2의 VRAM 예산 계산을 통일하고 GPU 실행 전에 `QWEN4_REPACK=1` 설정과 DFlash 2의 동시 사용을 차단합니다.
- 5개 ISA의 사전 컴파일 코드 객체 690개가 모두 검사를 통과했습니다. RDNA4 WMMA 명령과 VGPR 스필은 각각 0건입니다. Rust 단위 및 통합 테스트를 통과했으며 종료 후 남은 VRAM 사용량은 0 B입니다.

## 설치 및 업데이트

1. 같은 릴리스에서 `omega-hip-v0.1.5-windows-x64.zip` 파일과 `.sha256` 파일을 받으세요. 다운로드 폴더에서 아래 PowerShell 명령을 실행하고 결과가 `True`인 경우에만 계속하세요.

~~~powershell
$z='omega-hip-v0.1.5-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 새 폴더에 압축을 풀고 정상 동작을 확인할 때까지 이전 버전을 보관하세요. 서명되지 않은 앱이므로 SmartScreen이 표시될 수 있습니다. 출처와 파일 이름을 확인한 후 **추가 정보 → 실행**을 선택하세요. 위협이 감지되면 중단하세요.
3. ZIP에는 GGUF 및 런타임 DLL이 없습니다. 기존 호환 파일을 재사용하세요. DLL이 부족하면 `.\omega-hip.exe setup --dry-run` 명령으로 계획을 확인한 뒤 `.\omega-hip.exe setup --apply` 명령을 실행하세요.
4. `models/` 폴더에 모델을 넣고 `.\omega-hip.exe doctor --report` 명령을 실행한 뒤 `start-webui.bat` 파일을 여세요. 로컬 채팅 페이지는 `19488` 포트를 사용합니다.

실물 하드웨어 테스트는 RX 7900 XTX(24 GiB)에서만 진행했습니다. 저용량 VRAM 환경은 소프트웨어로 모의 시험했습니다. 다른 GPU 지원은 실험 단계이며 RDNA4에서는 WMMA를 사용하지 않습니다.
