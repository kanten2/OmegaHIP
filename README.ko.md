[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · **한국어**<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Windows에서 AMD Radeon으로 로컬 AI를 실행하고 이미지와 문서에 관해 질문하세요.**

네이티브 HIP 엔진과 10개 언어를 지원하는 채팅 화면이 포함됩니다. Python이나 ROCm SDK를 설치할 필요가 없습니다.

> **코드 생성 290.86 tok/s**　·　**일반 문장 생성 226.71 tok/s**<br>
> RX 7900 XTX · Qwen4-35B-A3B UD-IQ4_XS · DFlash 2 Q8_0 · T = 0

**[Windows x64 다운로드](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7)** · [릴리스 노트 · v0.1.7](release/v1/RELEASE_NOTES.ko.md)

## 시작하기

1. 호환되는 AMD 드라이버와 Microsoft Visual C++ x64 런타임을 설치하세요. ZIP과 체크섬 파일을 내려받고 SHA-256을 확인한 후 압축을 푸세요.
2. 압축을 푼 폴더에서 PowerShell을 열어 설치 계획을 확인한 뒤 런타임을 설치하세요.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. GGUF를 `models/`에 넣으세요. Qwen4는 두 조각이 모두 필요합니다. 이미지와 스캔한 PDF에는 모델에 맞는 `mmproj`도 필요합니다.
4. `start-webui.bat`를 두 번 클릭하고 브라우저에서 모델을 선택하세요. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

## 모델 선택

VRAM이 적다면 Qwen3.5-9B부터 시작하세요. 코드 작성과 긴 대화에는 Qwen4를 권합니다. 다른 모델도 이미지를 지원합니다.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## 성능 측정 · RX 7900 XTX 24 GiB

**Qwen4-35B-A3B · DFlash 2 Q8_0 · tok/s**<br>
RX 7900 XTX · `ctx=4096` · `T=0` · ABBA (OFF → ON → ON → OFF) · `6222F619`

| 양자화 | Phase 20 | 일반 문장 (511) | 일본어 (255) | Python (255) | 수열 (95) |
|---|---|---:|---:|---:|---:|
| `UD-IQ4_XS` | OFF | 210.37 | 192.36 | 264.77 | 266.48 |
| `UD-IQ4_XS` | ON | **226.71** | **207.10** | **290.86** | **286.69** |
| `UD-IQ3_XXS` | OFF | 198.92 | 205.46 | 245.60 | 364.11 |
| `UD-IQ3_XXS` | ON | **214.97** | **222.69** | **286.66** | **411.55** |

Phase 20은 RX 7900 XTX로 확인된 경우에만 활성화됩니다. 두 실행 순서 모두 8개 과제 전부에서 속도가 향상됐습니다. 고정 메모리 할당에 실패하면 동기 전송으로 전환합니다. `QWEN4_PHASE20=0`은 개별 설정보다 우선합니다.

괄호 안은 첫 출력 토큰을 제외한 토큰 수입니다. 생성 속도는 입력 처리 시간을 제외한 두 번의 실행 평균입니다.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**모델 전환** · v0.1.5 · 110개 방향 중앙값 · **4.96 s**

실제 하드웨어 테스트는 RX 7900 XTX에서만 진행했습니다. FP16 WMMA 이미지 처리는 OCR과 답변에 영향을 줄 수 있습니다.

전체 가이드 · [English](README.md) · [日本語](README.ja.md)

## 버전별 변경 사항

| 버전 | 주요 기능 |
|---|---|
| **[v0.1.7](release/v1/RELEASE_NOTES.ko.md)** | Qwen4 DFlash 2 생성 속도 개선, 3단계 KV 캐시 및 Inkling 이미지와 도구 호출 동시 사용 지원 |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | 이미지·문서 입력, NVMe 캐시 복원 및 10개 언어 채팅 화면 |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 DFlash 2, 4비트 양자화 형식 추가 및 Open WebUI 연동 개선 |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 지원 및 표준·고속 입력 모드 선택 |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Qwen4 적응형 MTP 및 긴 입력 처리 가속 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM 확인, 설치 안내 및 Qwen 모델 4종의 함수 호출 |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | 생성 중지, 모델 해제 및 서버 종료를 별도 제어 |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | 로컬 GGUF 채팅, 자동 라우팅 및 OpenAI 호환 API |
