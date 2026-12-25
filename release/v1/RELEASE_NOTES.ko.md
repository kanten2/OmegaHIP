# OmegaHIP v0.1.6 for Windows x64

**Qwen4 DFlash 2 가속, NVMe 대화 캐시, 이미지 및 문서 입력과 Open WebUI 연동을 추가했습니다.**

해시 일치는 명시된 텍스트 출력에 한정됩니다. RDNA3의 FP16 WMMA로 인해 OCR 결과나 답변이 달라질 수 있습니다. `OMEGA_VISION_WMMA=0` · Vision Bench 1 (RX 7900 XTX, Phase 12-E, SHA-256 `B15EB005…A199`)

내장 채팅 UI는 10개 언어(English, 日本語, 简体中文, 繁體中文, 한국어, Español, Português (Brasil), Deutsch, Français, English (Australia))를 지원합니다.

## 주요 변경 사항

- **DFlash 2 단폭 경량 HIP Graph (`active = 2 / 3 / 7`)**: 추가 VRAM 0 B로 RX 7900 XTX (`UD-IQ4_XS` + `DFlash2 Q8_0`, `temp=0`) 전 과제에서 내장 MTP를 추월했습니다. 일반 문장 `gen_512` **160.10 tok/s**(+12.89%, MTP 대비 +5.85%), 코드 생성 `code_256` **276.84 tok/s**, 코드 편집 `code_edit` **251.86 tok/s**, 수열 `num_96` **457.52 tok/s** (전부 M1과 SHA-256 100% 일치).
- **3계층 NVMe 영구 KV 캐시 (GPU → Host RAM → NVMe SSD)**: Qwen4-35B-A3B 및 Muse Glimmer 1.5의 장문 대화 캐시를 NVMe에 자동 저장합니다(기본 `OMEGA_KV_CACHE_GIB=8`, `0`으로 비활성화). 서버 완전 재시작 후 25,203 토큰(705.4 MiB `.okv`) 복원에 **272.5 ms**, E2E 응답 시간 **5.731 s → 0.416 s (13.76× 가속)**, SHA-256 완전 일치.
- **Open WebUI 가상 `-Fast` 별칭 및 VRAM 해제 API**: WMMA 지원 RDNA3 GPU(`gfx1100` / `gfx1101` / `gfx1102`, RDNA4는 안전 차단 유지)의 `/v1/models`에 `<모델ID>-Fast`를 자동 노출합니다(GGUF 중복 저장 0 B, `OMEGA_FAST_ALIASES=0`으로 비활성화). 라우터를 유지한 채 VRAM을 0 B로 해제하는 `POST /v1/models/unload`를 추가했으며, Muse Glimmer 1.5가 Open WebUI의 `reasoning_effort: "none"` 요청에서 HTTP 400을 반환하던 문제를 수정했습니다.
- **내장 Web UI 강화**: IndexedDB 접이식 대화 기록 사이드바(검색·복원·삭제·Markdown/JSON 내보내기·가져오기), UTF-8 텍스트/코드 파일 버튼 및 드래그 앤 드롭 첨부(최대 2 MB), 모델별 컨텍스트 길이 선택(`auto / 4K / 16K / 32K / 64K / 128K`).

## 전 7개 모델 네이티브 비전(Vision), RDNA3 WMMA ViT 및 스캔 PDF 자동 OCR

- **전 7개 모델 네이티브 이미지 입력**: `mmproj-*.gguf` 자동 페어링, 상주 비전 VRAM **0 B**; RX 7900 XTX 250문항 × 7모델 실측 **1,644 / 1,750 정답**(Muse **250/250** 평균 `2,143 ms`, Qwen4 **240/250** `435 ms`, Inkling 2 Mini `369 ms`).
- **문서 및 스캔 PDF**: 내장 Web UI에서 PDF / Word / Excel / PowerPoint(최대 20 MB) 로컬 추출 및 스캔 PDF 이미지 자동 비전 OCR, 좌측 슬라이드 대화 기록 사이드바 및 비전 배지 추가.
- 다음 Ollama API만 지원합니다. 모델 다운로드, 생성 및 삭제는 지원하지 않습니다.

  GET `/api/version`, `/api/tags`, `/api/ps` · POST `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`

  임베딩은 BGE-small-en-v1.5 F16 영어 과제로 확인했습니다. 다른 모델 및 언어는 미검증입니다. `POST /v1/embeddings` · `--idle-unload` · CORS · `--api-key` · `openwebui/openwebui_omegahip_tool.py`

## 설치 및 업데이트

1. 동일 릴리스에서 `omega-hip-v0.1.6-windows-x64.zip`과 `.sha256` 파일을 내려받아 아래 PowerShell 명령이 `True`를 반환할 때만 진행하세요.

~~~powershell
$z='omega-hip-v0.1.6-windows-x64.zip'; (Get-Content -Raw -LiteralPath "$z.sha256" -ErrorAction Stop).Trim() -eq ((Get-FileHash -LiteralPath $z -Algorithm SHA256 -ErrorAction Stop).Hash + '  ' + $z)
~~~

2. 새 폴더에 압축을 풀고 정상 동작 확인 전까지 이전 버전을 유지하세요. 서명되지 않은 실행 파일이므로 SmartScreen이 표시되면 출처와 파일명을 확인한 뒤 **추가 정보 → 실행**을 선택하세요.
3. GGUF 모델과 호환 런타임 DLL은 별도로 필요합니다(누락 시 `.\omega-hip.exe setup --dry-run` 확인 후 `.\omega-hip.exe setup --apply` 실행).
4. `models/`에 모델을 배치하고 `.\omega-hip.exe doctor --report` 확인 후 `start-webui.bat`를 실행하세요(기본 포트 `19488`).
