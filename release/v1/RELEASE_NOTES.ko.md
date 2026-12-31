# OmegaHIP v0.1.8 for Windows x64

**Qwen4와 Muse의 긴 입력 처리 가속, 공통 접두사 캐시 및 Anthropic Messages API 지원**

먼저 표준 모드를 사용하세요. 긴 문서를 읽을 때는 채팅 입력란에서 고속 모드를 선택할 수 있습니다. 고속 모드는 반올림 방식이 달라 답변이 바뀔 수 있습니다.

![Windows 및 AMD Radeon용 OmegaHIP v0.1.8](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-ko.png)

## 32K 입력 처리

RX 7900 XTX 24 GiB · T = 0 · E7 `78194915` · llama-benchy · ctx 33792 · Qwen4 thinking off / Muse low

| 모델 | 표준 | 고속 |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

E7 측정 빌드에서 32,768토큰을 입력해 두 번 측정한 평균 입력 속도입니다. 단위는 token/s이며 투기적 생성과 KV 재사용을 껐습니다.

[32K 입력 처리 · RX 7900 XTX](../../docs/images/v018-prefill-en.png)

## 주요 변경 사항

- RX 7900 XTX에서 Qwen4 표준 모드는 Block-32를 사용합니다. 5층 Q4_K_M 초안 모델을 쓰면 DFlash 2가 여러 후보 토큰을 검증할 때 가중치를 공유합니다. Muse Glimmer는 고속 모드의 긴 입력 처리가 빨라졌고 표준 모드에서 DFlash 2와 함께 32K 입력을 처리할 때의 안정성 문제를 해결했습니다.
- RAM 예산이 허용되면 Qwen4와 Muse는 여러 요청의 공통 앞부분에 대한 계산 결과를 재사용합니다. 호환 클라이언트는 `POST /v1/messages`로 JSON 응답 또는 스트리밍을 이용할 수 있습니다.

![Qwen4 Python 생성 속도 334.2 tok/s. 32K 입력의 표준 및 고속 모드에서 Qwen4는 3,334 및 5,008 tok/s, Muse는 790 및 1,397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-ko.png)

## 응답 품질 평가

Qwen4-35B-A3B UD-IQ4_XS · E7 `78194915` · T = 0 · ctx 33792 · thinking / MTP / DFlash 2 OFF

| 정답 수 | 기존 방식 | 표준 | 고속 |
|---|---:|---:|---:|
| HumanEval | 156/164 | 151/164 | 154/164 |
| GSM8K | 481/500 | 479/500 | 481/500 |
| JCommonsenseQA | 456/500 | 452/500 | 451/500 |
| 32K Multi-Needle | 50/50 | 50/50 | 50/50 |

별도 Qwen4 평가에서 기존 반올림 순서와 표준 및 고속 모드를 비교했습니다. 긴 글에 숨긴 번호 세 개를 지정한 순서로 찾는 과제는 세 방식 모두 50/50문항을 맞혔습니다. 채팅으로 생성한 코드는 HumanEval 공식 테스트로 채점했습니다. 방식에 따라 답변이 달라집니다. 기존 반올림 순서를 쓰려면 시작 전에 `QWEN4_B32_EXACT=0`을 설정하고 표준 모드를 선택하세요.

![자체 HIP 커널과 FP32 로짓 120,931,840개 비트 일치 검증](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-ko.png)

## 설치 및 업그레이드

1. 같은 릴리스에서 `omega-hip-v0.1.8-windows-x64.zip`과 `.sha256` 파일을 내려받아 아래 PowerShell 명령이 `True`를 반환할 때만 진행하세요.

~~~powershell
$z='omega-hip-v0.1.8-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 새 폴더에 압축을 풀고 확인 전까지 이전 버전을 유지하세요. 서명되지 않은 실행 파일이므로 SmartScreen이 표시되면 출처와 파일명을 확인한 뒤 **추가 정보 → 실행**을 선택하세요.
3. 기존 GGUF 모델과 호환 런타임 DLL을 유지하거나 `.\omega-hip.exe setup --dry-run` 후 `.\omega-hip.exe setup --apply`로 구성하세요.
4. `models/`에 모델을 넣고 `.\omega-hip.exe doctor --report`를 실행한 뒤 `start-webui.bat`을 여세요(기본 포트 `19488`).

![기능과 4단계 설치 안내](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-ko.png)
