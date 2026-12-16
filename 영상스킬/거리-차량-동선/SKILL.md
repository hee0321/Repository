---
name: 거리 차량 동선
description: >-
  버스·자동차 등 도로 위 차량이 나오는 실사 컷을 계획·프롬프트·생성·검수할 때 사용한다. 카메라가 인도에 있는 지나가는 샷, 또는 생성
  결과에서 차량이 연석·인도로 올라오거나 카메라 쪽으로 붙는 경우에 특히 적용한다.
---
# 거리 차량 동선

거리에 버스·자동차 등 차량이 나오는 실사 컷을 계획·프롬프트·생성·검수할 때, film-camera-direction과 함께 이 스킬을 읽는다. 영화 티저·예고편에서 버스가 지나가는 장면을 기준으로 한다.

## 영화 티저에서 보이는 규칙

- 카메라는 인도(또는 인도 근처)에 둘 수 있다. 차량은 항상 차도(아스팔트) 위 자기 차선에만 있다.
- 인도는 전경·리딩 라인·보행 공간이지, 차량이 달리는 표면이 아니다. 차량과 인도 사이에는 연석(커브) 간격이 보여야 한다.
- 바퀴는 차도를 벗어나지 않고, 차량은 연석과 병행하게 지나간다. 카메라 쪽으로 흘러가거나 인도 타일 위로 올라오지 않는다.
- 정류장에 붙는 장면만 연석에 가까이 댄다. 그때도 바퀴는 차도 위에 남고, 차체가 인도 포장석 위로 올라오지는 않는다.
- 끝 상태가 화면 밖으로 완전히 나가는 것이면, 컷이 끝나기 전에 차량 전부가 프레임 밖으로 나가야 한다. 뒷부분만 남은 채는 계획대로 빈 도로가 아니다.

## 프롬프트에 반드시 넣는 말

영상 프롬프트(보통 영문) 동작·끝 상태에 아래를 명시한다. 차선을 지정하는 말만으로는 부족하다.

- The vehicle stays entirely in its travel lane on the asphalt roadway. Wheels never leave the road surface.
- Do not mount the curb or sidewalk. The sidewalk in the foreground stays empty and is only a walking surface.
- Keep a clear gap between the tires and the curb. The vehicle travels parallel to the curb and does not drift toward the camera.
- If the vehicle is planned to exit, it must fully leave the frame before the end, leaving the road empty.

카메라가 인도에 있으면 이 문장도 덧붙인다: The camera is on the sidewalk; the vehicle must not be attracted toward the lens.

## 생성 후 검수

중간 프레임(차량이 카메라에 가장 가까운 순간)과 마지막 프레임을 반드시 기준으로 본다. 연속 재생 없이 보았다고 하지 않는다.

1. 바퀴가 아스팔트 위에 있는가, 연석이나 인도 타일 위로 올라왔는가.
2. 차체가 차선을 벗어나거나 카메라 쪽으로 흘렀는가.
3. 빈 도로로 끝나기로 계획됐다면, 마지막 프레임에 차량 전부가 화면 밖으로 나갔는가.
4. 계획에 사람이 없는 컷이면, 가까워졌을 때 운전석·승객 실루엣이 들어왔는가.
5. 읽힐 수 있는 로고·행선판·번호판·광고 글자가 있는가.

머리 잘림·카메라가 뒤로 물러나는 것처럼 촬영 방식 차이로 보고 넘기지 않는다. 차량이 인도로 올라오는 것은 동선 오류이다. 관찰만 간단히 보고, 사용 여부는 사용자에게 맡긴다. 새 생성 승인 없이 자동으로 다시 만들지 않는다.
