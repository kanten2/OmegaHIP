# OmegaHIP v0.1.7 for Windows x64

**Qwen3.6-35B-A3B 비트 일치 디코드 최대 183 tok/s(+39.6%), Dense 3개 모델 디코드 가속, 전체 7개 모델 3계층 Pinned+NVMe KV 캐시 통합, Inkling 2 Mini 네이티브 Tool Calling + Vision 동시 지원.**

해시 일치는 기재된 텍스트 생성 테스트 결과에 한합니다. RDNA3 비전 처리는 FP16 WMMA를 사용하므로 OCR이나 답변이 달라질 수 있습니다(`OMEGA_VISION_WMMA=0`으로 이전 경로 복귀).

내장 채팅 UI는 10개 언어를 지원합니다(English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia)).

![Qwen4, Qwen3.6 및 Muse Glimmer 1.5의 속도 향상 (RX 7900 XTX)](../../docs/images/v017-3models-en.png)

## Qwen4-35B-A3B · DFlash 2 · 생성 속도 (tok/s)

RX 7900 XTX · Q8_0 draft · `ctx=4096` · `temperature=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| 양자화 | Phase 20 | 일반 문장 | 일본어 | Python | 수열 |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

Phase 20은 RX 7900 XTX로 확인된 경우에만 활성화됩니다. 두 실행 순서 모두 8개 과제 전부에서 속도가 향상됐습니다. 고정 메모리 할당에 실패하면 동기 전송으로 전환합니다. `QWEN4_PHASE20=0`은 개별 설정보다 우선합니다.

32회 모두 출력의 SHA-256 앞 12자리가 일반 생성(M1)과 일치했습니다. 별도 검증에서 양자화별 11개 과제, 총 934개 위치의 전체 어휘 248,320개에 대한 FP32 로짓이 M1과 비트 단위로 일치했습니다.

**ABBA + BAAB** (`F86CF897` → `6222F619`) — 두 버전 모두 Phase 20을 켜고 비교한 결과 수정 후 총 생성 시간은 0.025% 늘었고 IQ4_XS 일본어 생성 속도는 0.62% 낮아졌습니다.

## 주요 변경 사항

- **Qwen3.6-35B-A3B 디코드 최대 183 tok/s(+38.0%~+39.6%, SHA-256 100% 일치)**: 32레인 연속 결합 로드 Wave-per-row `Q8_0` GEMV, 128-bit `uint4` LDS 전송, MoE 융합 커널로 RX 7900 XTX 동일 바이너리 ABBA 측정에서 `ja_256` **183.03 tok/s**, `gen_512` **181.66 tok/s(-1.103 s)** 달성(16/16회 SHA-256 일치, 추가 VRAM 0 B, `QWEN35_MOE_FAST=0` 복귀).
- **Dense 3개 모델 비트 일치 디코드 및 장문 WMMA Prefill 가속**: 디코드 `Qwen3.5-9B` **98.9 → 108.0 tok/s(+9.3%)**, `Qwen3.8-27B` **42.7 → 43.7 tok/s(+2.3%)**, `Qwen3.5-27B-Q3_K_M` **49.7 → 50.5 tok/s(+1.6%)**(36/36회 SHA-256 일치). 3,982토큰 장문 WMMA Prefill(기본 `TILE=128`)은 `9B` **2,196 tok/s(+75.2%)**, `3.8-27B` **616 tok/s(+39.6%)**, `27B-Q3_K_M` **680 tok/s(+51.6%)**, `Qwen3.6` 선택 `QWEN35_MOE_GEMM=1` **1,607 tok/s(+78.2%)** 달성.
- **전체 7개 모델 3계층 Pinned + NVMe `.okv` KV 캐시 통합**: `qwen35` 계열 4개 모델에도 GPU → Host Pinned RAM → NVMe SSD 계층 캐시를 적용하고, LRU 고정 메모리 예산 관리, 전송 오류 복구 동기화, `.okv` 사전 검증을 강화했습니다.
- **HIP Graph 확장 및 5 ISA WMMA 타입 계약 검증**: Qwen4 다중 폭 검증 Graph(`active = 2 / 3 / 4`), Muse DFlash 2 검증 Graph 및 융합 Post-Norm(`MUSE_VERIFY_GRAPH=1` 기본 활성, +1.8%~+2.9%, 최대 **290.3 tok/s**, 16/16회 SHA-256 일치), `build_hip_targets.py --verify` 700/700 자동 검증을 포함합니다.
- **Inkling 2 Mini Tool Calling + Vision 및 UI 개선**: `auto`/`none`/`required`/지정 함수 호출과 이미지 동시 처리를 지원하며, 내장 Web UI 설정 저장·동적 버전 표시 및 Open WebUI 관리 도구 `v0.1.7`을 제공합니다.

## 설치 및 업그레이드

1. 같은 릴리스에서 `omega-hip-v0.1.7-windows-x64.zip`과 `.sha256` 파일을 내려받아 아래 PowerShell 명령이 `True`를 반환할 때만 진행하세요.

~~~powershell
$z='omega-hip-v0.1.7-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 새 폴더에 압축을 풀고 확인 전까지 이전 버전을 유지하세요. 서명되지 않은 실행 파일이므로 SmartScreen이 표시되면 출처와 파일명을 확인한 뒤 **추가 정보 → 실행**을 선택하세요.
3. 기존 GGUF 모델과 호환 런타임 DLL을 유지하거나 `.\omega-hip.exe setup --dry-run` 후 `.\omega-hip.exe setup --apply`로 구성하세요.
4. `models/`에 모델을 넣고 `.\omega-hip.exe doctor --report`를 실행한 뒤 `start-webui.bat`을 여세요(기본 포트 `19488`).
