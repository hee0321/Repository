---
name: 참고 영상 연출 기법 추출 → Grok 스타일 블록
description: >-
  참고할 애니·영화·MV 영상(유튜브 링크, 화면 녹화, 캡처)을 보고 연출 기법을 뽑아 Grok Imagine용 스타일 고정 문구·기법
  목록·구간별 추천·테스트 이미지/영상 프롬프트로 바꿀 때 사용. "이 영상 분위기로", "이 연출 기법 뽑아서 그록에 쓰게", "이 감성으로
  뮤비" 같은 요청에 쓴다.
---
# 참고 영상 연출 기법 추출 → Grok 스타일 블록

목표: 참고 영상의 **화면 특징**만 뽑아, Grok 마스터 프롬프트 뒤에 붙이는 스타일 블록과 바로 테스트할 프롬프트를 만든다. 작품명·감독명·캐릭터·특정 장면은 쓰지 않는다.

## 1. 장면 수집
1. 유튜브 링크면 브라우저로 열어 일정 간격(약 15~30초)마다 8~12장면을 캡처하거나, 영상 파일이면 ffmpeg로 같은 간격의 프레임을 뽑는다. 화면 녹화가 오면 그 안의 장면을 쓴다.
2. 정지 화면만 있으면 카메라 움직임·편집 리듬·소리는 알 수 없다고 명시한다. 가능하면 영상 분석 도구로 움직임과 컷 길이를 따로 확인한다.

## 2. 기법 표 만들기
장면마다 `기법 | 화면에서 본 것 | 영어 프롬프트 키워드` 표를 쓴다. 자주 나오는 기법 예시:
- ① 빛이 주인공: backlight, sunbeams, lens flare, god rays, prismatic light leaks
- ② 역광 클로즈업: backlit extreme close-up, warm rim light on hair, shallow depth of field
- ③ 일상 소품 인서트: extreme close-up insert of an everyday object in a sunbeam
- ④ 반짝임과 빛망울: sparkling glints, glowing bokeh circles
- ⑤ 따뜻한 빛과 차가운 빛 한 화면: warm lamp versus cool blue light
- ⑥ 앞쪽 사물로 깊이: out-of-focus foreground objects framing the subject
- ⑦ 인물은 작게, 장소는 아주 자세히: small figure in a hyper-detailed real place
- ⑧ 극단적 앵글: floor-level low angle, looking straight up, aerial extreme wide with glowing cloud rims
- ⑨ 반사로 보기: reflection in a puddle, ground-level camera
- ⑩ 하늘과 구름: towering clouds with glowing golden rims, starry deep blue night
앞서 분석한 영상과 겹치는 기법은 합친다.

## 3. 스타일 블록 작성
아래 틀로 쓴다.
```
【참고 스타일 추가】 앞의 규칙은 그대로 지키고, 지금부터 만드는 모든 샷에 아래 스타일과 기법을 적용한다.
1. 스타일 고정 문구: (영어 한 문장. 그림체 + 배경 밀도 + 빛 + 색 대비)
2. 기법: 샷마다 1~2개를 고르고, 샷 개요표에 '기법' 칸을 만들어 번호를 적는다. (번호 목록, 한국어 설명 + 영어 키워드)
3. 구간별 추천: 인트로·브리지 / 벌스 / 프리코러스 / 후렴 / 엔딩 에 맞는 기법 번호
4. 주의: 참고 작품의 제목, 감독, 캐릭터, 특정 장면·소품을 쓰거나 재현하지 않는다. 인물은 성인으로 한다.
이 메시지에는 "스타일을 적용할게요."라고만 답한다.
```
스타일 고정 문구 예: `Hand-painted anime look, hyper-detailed real-world backgrounds, luminous soft light with lens flares, sparkling glints and prismatic light leaks, warm gold against cool blue and lavender tones.`

## 4. 테스트 프롬프트 3~4세트
기법 조합마다 이미지 1개 + 영상 1개를 쓴다.
- 이미지: [샷 크기·앵글] + [피사체] + [빛·배경 디테일] + 스타일 고정 문구(글자 그대로) + 비율(16:9 등).
- 영상(이미지→영상): 이미지를 다시 묘사하지 않고 **카메라 움직임 1개 + 동작 1개**만, 카메라 문장을 맨 앞에. 끝에 `Sound: ... only.`
- 예: `Very slow push-in. She slowly lifts her eyes toward the light as loose strands of hair stir. Sound: soft room tone only.`

## 5. 작성 규칙 (Grok)
- 부정어(no, not, don't, without, avoid)를 쓰지 않는다. Grok은 네거티브를 무시하고 단어가 화면에 나올 수 있다. 예: `Static locked-off shot. The camera remains still.`, `Clean frame with blank, unbranded surfaces.`
- dolly in은 줌으로 바뀌기 쉬우니 공간 이동이 필요하면 "the camera moves closer and the background shifts behind the subject"처럼 풀어 쓴다. 민무늬 벽 앞 달리는 전경 물체를 둔다.
- 전문 은어(snorricam, hitchcock zoom 등)는 기계적 설명으로 바꾼다.
- 15초 클립이라도 움직임은 천천히 하나만. 6초 넘는 움직임은 드리프트가 쌓인다.

## 6. 결과 전달
기법 표, 스타일 블록(복사용 코드 블록), 테스트 프롬프트를 전달하고, 원하면 노션에 정리한다. 정지 화면만으로 알 수 없던 부분(카메라 움직임, 편집 리듬, 소리)은 따로 적는다.
