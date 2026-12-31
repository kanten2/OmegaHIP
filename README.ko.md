[English](README.md) · [日本語](README.ja.md) · [简体中文](README.zh-Hans.md) · [繁體中文](README.zh-Hant.md) · **한국어**<br>
[Español](README.es.md) · [Português (Brasil)](README.pt-BR.md) · [Deutsch](README.de.md) · [Français](README.fr.md) · [English (Australia)](README.en-AU.md)

# OmegaHIP

**Windows에서 AMD Radeon으로 로컬 AI를 실행하고 이미지와 문서에 관해 질문하세요.**

네이티브 HIP 엔진과 10개 언어를 지원하는 채팅 화면이 포함됩니다. Python이나 ROCm SDK를 설치할 필요가 없습니다.

> **32K 입력 처리 · 표준 3334 token/s · 고속 5008 token/s**<br>
> Qwen4-35B-A3B UD-IQ4_XS · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`

**[Windows x64 다운로드](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.8)** · [릴리스 노트 · v0.1.8](release/v1/RELEASE_NOTES.ko.md)

<!-- github-banner -->
![Windows 및 AMD Radeon용 OmegaHIP v0.1.8](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-01-hero-ko.png)
<!-- /github-banner -->

## 시작하기

1. 호환되는 AMD 드라이버와 Microsoft Visual C++ x64 런타임을 설치하세요. ZIP과 체크섬 파일을 내려받고 SHA-256을 확인한 후 압축을 푸세요.
2. 압축을 푼 폴더에서 PowerShell을 열어 설치 계획을 확인한 뒤 런타임을 설치하세요.
   - `.\omega-hip.exe setup --dry-run`
   - `.\omega-hip.exe setup --apply`
3. GGUF를 `models/`에 넣으세요. Qwen4는 두 조각이 모두 필요합니다. 이미지와 스캔한 PDF에는 모델에 맞는 `mmproj`도 필요합니다.
4. `start-webui.bat`를 두 번 클릭하고 브라우저에서 모델을 선택하세요. [http://127.0.0.1:19488/](http://127.0.0.1:19488/)

<!-- github-banner -->
<details>
<summary>기능과 4단계 설치 안내</summary>

![기능과 4단계 설치 안내](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-04-start-ko.png)

</details>
<!-- /github-banner -->

## 모델 선택

VRAM이 적다면 Qwen3.5-9B부터 시작하세요. 코드 작성과 긴 대화에는 Qwen4를 권합니다. 다른 모델도 이미지를 지원합니다.

Qwen3.5-9B · Qwen3.5-27B · Qwen3.6-35B-A3B · Qwen3.8-27B · Qwen4-35B-A3B · Muse Glimmer 1.5 30B · Inkling 2 Mini

## 성능 측정 · RX 7900 XTX 24 GiB

<!-- github-banner -->
![Qwen4 Python 생성 속도 334.2 tok/s. 32K 입력의 표준 및 고속 모드에서 Qwen4는 3,334 및 5,008 tok/s, Muse는 790 및 1,397 tok/s.](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-02-speed-ko.png)
<!-- /github-banner -->

**32K 입력 처리 · RX 7900 XTX 24 GiB · T = 0 · E7 `78194915`**

| 모델 | 표준 | 고속 |
|---|---:|---:|
| Qwen4-35B-A3B UD-IQ4_XS | 3334 | **5008** |
| Muse Glimmer 1.5 30B INT4-Q4_K | 790 | **1397** |

E7 측정 빌드에서 32,768토큰을 입력해 두 번 측정한 평균 입력 속도입니다. 단위는 token/s이며 투기적 생성과 KV 재사용을 껐습니다.

먼저 표준 모드를 사용하세요. 긴 문서를 읽을 때는 채팅 입력란에서 고속 모드를 선택할 수 있습니다. 고속 모드는 반올림 방식이 달라 답변이 바뀔 수 있습니다.

RAM 예산이 허용되면 Qwen4와 Muse는 여러 요청의 공통 앞부분에 대한 계산 결과를 재사용합니다. 호환 클라이언트는 `POST /v1/messages`로 JSON 응답 또는 스트리밍을 이용할 수 있습니다.

**Vision Bench 1 (v0.1.6)** · 7 × 250 · **1644 / 1750**<br>
**모델 전환** · v0.1.5 · 110개 방향 중앙값 · **4.96 s**

실제 하드웨어 테스트는 RX 7900 XTX에서만 진행했습니다. FP16 WMMA 이미지 처리는 OCR과 답변에 영향을 줄 수 있습니다.

전체 가이드 · [English](README.md) · [日本語](README.ja.md)

<!-- github-banner -->
<details>
<summary>자체 HIP 커널과 FP32 로짓 120,931,840개 비트 일치 검증</summary>

![자체 HIP 커널과 FP32 로짓 120,931,840개 비트 일치 검증](https://github.com/kanten2/OmegaHIP/raw/79a32553a127d8413480d002c3351b244be069c7/docs/images/v018-promo-03-engine-ko.png)

</details>
<!-- /github-banner -->

## 버전별 변경 사항

| 버전 | 주요 기능 |
|---|---|
| **[v0.1.8](release/v1/RELEASE_NOTES.ko.md)** | Qwen4와 Muse의 긴 입력 처리 가속, 공통 접두사 캐시 및 Anthropic Messages API 지원 |
| [v0.1.7](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.7) | Qwen4 DFlash 2 생성 속도 개선, 3단계 KV 캐시 및 Inkling 이미지와 도구 호출 동시 사용 지원 |
| [v0.1.6](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.6) | 이미지·문서 입력, NVMe 캐시 복원 및 10개 언어 채팅 화면 |
| [v0.1.5](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.5)<br>2026-12-24 | Qwen4 DFlash 2, 4비트 양자화 형식 추가 및 Open WebUI 연동 개선 |
| [v0.1.4](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.4)<br>2026-12-22 | Muse Glimmer 1.5 지원 및 표준·고속 입력 모드 선택 |
| [v0.1.3](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.3)<br>2026-12-21 | Qwen4 적응형 MTP 및 긴 입력 처리 가속 |
| [v0.1.2](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.2)<br>2026-12-18 | VRAM 확인, 설치 안내 및 Qwen 모델 4종의 함수 호출 |
| [v0.1.1](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.1)<br>2026-12-16 | 생성 중지, 모델 해제 및 서버 종료를 별도 제어 |
| [v0.1.0](https://github.com/kanten2/OmegaHIP/releases/tag/v0.1.0)<br>2026-12-15 | 로컬 GGUF 채팅, 자동 라우팅 및 OpenAI 호환 API |
