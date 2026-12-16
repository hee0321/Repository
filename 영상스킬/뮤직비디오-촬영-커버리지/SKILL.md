---
name: 뮤직비디오 촬영 커버리지
description: >-
  뮤직비디오의 샷 리스트·이미지/영상 프롬프트·생성·검수 전에 사용. 실제 뮤직비디오처럼 장소가 읽히는
  커버리지(와이드·미디엄·클로즈·인서트)와 실내·차량 카메라 위치를 맞추고, 짧은 컷이 다른 장소처럼 보이지 않게 할 때.
---
# 뮤직비디오 촬영 커버리지

샷 리스트·키프레임·영상 프롬프트를 쓰거나 실사 컷을 생성·검수할 때, film-camera-direction의 다섯 카메라 필드와 함께 이 스킬을 읽는다. 거리에 차량이 지나가는 실사 외부 컷은 거리 차량 동선 스킬도 함께 적용한다. 샷 크기·앵글·이동·렌즈·구성 자체는 film-camera-direction을 따른다.

기준은 실제 뮤직비디오 커버리지·지하철·버스 실내 촬영 분석과, 영화·티저의 차량 실내 컷 관습이다. 예시는 설계 규칙이며, 특정 곡의 완성 증거가 아니다.

## 1. 커버리지를 먼저 잡는다

노래 구간마다 장소가 바뀌면, 가까운 인물 클로즈부터 시작하지 않고 아래 순서로 커버리지를 잡는다.

- 와이드(혹은 풀): 공간·장소·인물의 위치를 먼저 보여 준다.
- 미디엄: 몸짓과 표정을 함께. 좌석·서 있는 위치와 장소 단서가 같이 읽힌다.
- 클로즈: 감정·시선·작은 선택. 그래도 이전 컷과 같은 장소임이 남아 있어야 한다.
- 인서트·디테일: 손·소품·창 같은 단서. 편집 리듬용이지만, 이 한 장면만 봐도 장소를 알 수 있어야 한다.

이웃 컷만 연달아 쓰거나, 모든 컷에 카메라 이동을 넣지 않는다. 가사 단어를 그대로 연기하기보다, 장소와 행동의 연속을 우선한다.

## 2. 짧은 컷에도 장소 단서를 남긴다

클로즈·인서트로 들어갈 때 장소를 알리는 고유 단서가 프레임 밖으로 날아가면, 건물·타워·다른 차량처럼 보일 수 있다. 이전 승인 스틸·이웃 컷과 같은 장소임을 유지한다.

필수로 남길 단서 예:

- 버스: 고무 가스켓 창틀, 가로대, 노란 기둥, 파란 비닐 시트, 회색 플라스틱 내장판
- 자동차: 핸들·대시보드·시트벨트·필러 등 차종에 맞는 부품. 승객 창가면 옆창으로 두고, 버스·기차 창틀과 구분한다
- 편의점·가게: 선반·냉장고 구조·카운터 등 그 공간만의 배치
- 집: 문틀·창·가구 배치처럼 그 집 구조

창만 남고 틀이 두꺼운 건물 창처럼 보이면, 그 컷은 계획한 장소가 아니다. 인서트에서도 창틀·시트·기둥 중 하나 이상은 프레임 가장자리에 남긴다.

## 3. 카메라 위치는 인물의 자리와 같게

인물이 있는 자리(창가 승객, 운전석, 통로, 카운터 한쪽 등)에 맞게 카메라를 둔다. 자리와 안 맞는 시점으로 쓰면 다른 장면이 된다.

- 차량·버스·기차의 창가 승객: 통로 쪽에서 옆모습 또는 약간의 3/4로 창 쪽 얼굴을 본다. 창은 인물 옆에 있는 옆창이고, 밖은 길 높이에서 스치는 거리다. 전면 유리로 차가 바로 들어오는 시점은 운전석이나 전면 유리 컷이다. 운전석 컷은 그 인물이 직접 모는 장면에만 쓴다.
- 창의 화면 좌우: 이전 컷에서 창이 왼쪽이면 다음 컷에서도 왼쪽을 유지한다. 좌우 반전으로 맞추지 않는다.
- 180도 축·시선 방향·의상·소품의 해부학적 좌우는 이웃 컷과 같게 고정한다.

## 4. 프롬프트에 반드시 넣는 말

이미지·영상 프롬프트에 장소 이름만 쓰지 말고, 실제 보이는 단서와 카메라 위치를 적는다. 승인된 스틸이 있으면 그 구도·좌우·배경을 기준으로 쓰고, 계획문만 보고 영상 프롬프트를 확정하지 않는다.

- Keep enough of the location in frame that this shot still reads as the same place as the previous coverage, even if this is a closer shot.
- Include at least one distinctive set cue of this location (name the actual cues: for example a yellow bus pole and blue vinyl seats, not just "bus interior").
- Place the camera where this character actually sits or stands. Do not use a driver, windshield, or counter-side angle unless that is the planned seat.
- Keep the same window, door, and screen-direction sides as the approved stills. Do not mirror to fix laterality.
- Background through a side window is an oblique passing street at the correct height, not a head-on vehicle rushing at the lens, and not a high tower or office view.

## 5. 생성 후 검수

시작·중간·마지막 프레임을 반드시 보고, 연속 재생만으로 보았다고 하지 않는다.

1. 이 컷만 봐도 계획한 장소로 읽히는가. 건물·타워·다른 차량·다른 가게처럼 보이지는 않는가.
2. 카메라 위치가 인물의 자리와 맞는가. 창가 승객 장면이 운전석·전면 유리처럼 보이지 않는가.
3. 이웃 승인 컷과 창·문·소품·시선의 화면 좌우가 같은가.
4. 밖 배경 높이와 동선이 그 장소에 맞는가. 옆창 밖으로 차가 카메라를 정면으로 받아 오지 않는가.
5. 읽힐 수 있는 간판·로고·문자가 있는가.

머리 잘림·카메라가 뒤로 물러나는 현상은 촬영 방식 차이로 보고, 장소가 달라지거나 자리가 어긋나는 것은 그렇게 넘기지 않는다. 관찰만 간단히 보고, 사용 여부는 사용자에게 맡긴다. 새 생성 승인 없이 자동으로 다시 만들지 않는다.

## 출처

YouTube 분석·촬영 영상: [Shooting a Music Video on a Subway Train | Cinematography Breakdown](https://www.youtube.com/watch?v=xL1kZCWJM_I), [Music Video Cinematography & Lighting Breakdown: In the Morning](https://www.youtube.com/watch?v=eqT-knne0Zg), [GFRIEND Crossroads M/V subway behind the scenes](https://www.youtube.com/watch?v=EYcE47uDil0). 커버리지·차량 실내 컷 참고: 뮤직비디오 커버리지 강의(와이드–디테일), No Film School 자동차 6가지 기본 컷, 차량 실내 프로필 촬영·버스 창가 옆모습 키 조명. 사용자 카메라 가이드와 거리 차량 동선 스킬과 붙여 쓴다.
