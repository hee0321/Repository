---
name: dialogue-short-dubbing
description: >-
  대사가 있는 숏츠·단편을 영어·일본어 등 다른 언어로 더빙해서 YouTube 오디오 트랙(언어 > 더빙)용 파일을 만들 때 사용. "더빙해
  줘", "영어 더빙", "다국어 오디오 트랙" 요청에 적용. 노래(MV)는 대상 아님.
---
# 대사 숏츠 다국어 더빙 (Chatterbox Multilingual, 무료·CPU 가능)

자세한 설명·근거: `/workspace/dubbing/GUIDE_ko.md`. 스크립트: `/workspace/dubbing/scripts/`.

## 원칙
- 노래·MV 보컬은 더빙하지 않는다. 대사(말)만.
- 목소리 샘플은 **권리가 있는 목소리만**: 사용자 본인, 허락받은 사람, Chatterbox 기본 목소리. 유료 TTS 성우 목소리(예: Typecast)를 다른 AI로 복제해서 공개하지 않는다. 필요하면 그 TTS에서 외국어 대사를 직접 만든다.
- 번역문은 사용자에게 보여 주고 확인받는다. 결제 없음. YouTube 업로드·자동 더빙 삭제는 사용자 승인 후에만.
- 모든 시간은 한국 시간으로 보고.

## 환경
```bash
cd /workspace/dubbing && source .venv/bin/activate && export HF_HOME=/var/tmp/hf
```
venv가 없으면: `uv venv -p 3.11 .venv` → CPU torch 2.6.0 (`--index-url https://download.pytorch.org/whl/cpu`) → `chatterbox-tts faster-whisper "setuptools<81"` → (v3) `uv pip install --no-deps git+https://github.com/resemble-ai/chatterbox.git`.
`setuptools`가 없거나 81 이상이면 `'NoneType' object is not callable` 오류가 난다.

## 순서
1. **원본 정리**: 최종 영상 길이(초)를 ffprobe로 잰다. 대사만 있는 VO 스템과 음악·효과음 베드를 따로 확보(프로젝트 믹스 스크립트에서 다시 뽑기). 없으면 `demucs --two-stems=vocals`로 `no_vocals`를 베드로.
2. **대본 JSON**: 프로젝트 대사표가 있으면 그것으로 `segments.json`을 만든다(`id,start,end,speaker,ko`). 없으면 `scripts/transcribe.py`로 받아쓰고 사람이 고친다(Whisper는 조사·인칭을 틀리고 줄을 합친다).
3. **번역**: 줄마다 `en`, `ja` 칸. 원래 줄 길이 안에 들어가게 짧게, 인물 말투 유지. 한 단어 줄은 2~3단어로 늘리는 것을 검토. 일본어 한자 읽기가 불안하면 `ja_tts`에 가나 표기.
4. **인물 샘플**: 인물별 5~10초 깨끗한 대사 WAV(전화·무전 필터 넣기 전). 효과는 더빙 후 같은 ffmpeg 체인으로 다시 입힌다.
5. **생성**: `python scripts/dub.py segments.json --lang en --refs 인물=샘플.wav ... --duration <초> --bed bed.wav --out work/dub_en.wav --t3 v3`
   - 줄마다 다시 받아쓰기 → 일치율 0.85 미만이면 seed 바꿔 최대 4회 재생성 → 시작 시간에 배치 → 자리가 모자라면 최대 1.25배 속도.
   - 감정 크게: `--exaggeration 0.7 --cfg 0.3`. 한국어 억양이 묻으면 `--cfg 0`~`0.3`.
6. **검수**: `*_report.json`에서 `needs_review`, `speed>1.15`, `overflow>0` 줄을 다시 만든다(번역 줄이기·표기 바꾸기). `scripts/qc_asr.py`로 전체 재받아쓰기. 마지막은 사람이 듣고 목소리·억양·연기 확인을 요청한다.
7. **포장**: `scripts/package.sh short.mp4 work/pkg en=work/dub_en.wav ja=work/dub_ja.wav` → 영상과 길이가 같은 48kHz WAV(업로드용) + 미리보기 mp4.
8. **업로드 안내(승인 후)**: YouTube 스튜디오 > 언어 > 영상 > 언어 추가 > 더빙 '추가' > 파일 > 게시. 채널 '고급 기능' 필요. 그 언어에 자동 더빙이 있으면 먼저 삭제해야 한다. 더빙 트랙의 음악·효과음은 원본과 같아야 한다(다르면 저작권 감지로 삭제될 수 있음). 영어 자막 SRT도 함께 유지.

## 알려진 문제
- v2 모델은 짧은 줄 뒤에 말을 덧붙이거나 엉뚱한 문장("I'll see you next time. Bye.")을 만든다 → 5단계 검수 루프 필수. v3가 이를 줄였다고 공식 README에 적혀 있다.
- 같은 seed라도 실행마다 결과가 달라질 수 있다 → 마음에 든 결과 파일은 바로 보관.
- CPU에서 한 줄 약 7~16초. 숏츠 1편(10~20줄) 언어당 수 분. 긴 영상은 Kaggle GPU.
- 박스 `/workspace` 디스크가 부족하면 모델은 `/var/tmp/hf`.
