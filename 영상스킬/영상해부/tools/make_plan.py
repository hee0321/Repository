#!/usr/bin/env python3
"""3단계: 배운 구조만 옮겨 빈 오리지널 계획 템플릿을 만든다. 이야기·인물·문구·음악은 비워 둔다."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json, save_json  # noqa: E402


GUIDE = {
    "hook": "첫 몇 초를 얼굴이 아니라 장소·빛·소품으로 읽히게 할 것인지, 내 이야기에 맞게 정해요. 원본의 장소나 대사는 쓰지 않아요.",
    "structure": "원본의 시간 비율(훅·전개·절정·여운·엔딩)만 참고해요. 원본의 컷 속도를 그대로 복제하지 않아요. 내 곡의 길이·감정 호흡에 맞춰 샷 길이를 정해요.",
    "visual": "빛으로 시간을 보여 주기, 배경을 인물보다 촘촘하게 그리기처럼 '방법'만 가져와요. 원본의 색 조합·고유 디자인은 가져오지 않아요.",
    "camera": "한 공간을 같은 방향에서 와이드·미디엄·클로즈·인서트로 나누는 커버리지를 내 장소에 적용해요.",
    "sound": "컷을 박에 붙일지, 이야기 순서에 붙일지는 측정 결과를 보고 내 곡에 맞게 정해요. 원곡은 쓰지 않아요.",
    "packaging": "제목과 썸네일의 '역할 분담'(제목은 검색어, 썸네일은 감정 주장 등)만 배우고, 문구는 새로 써요.",
}


def make_plan(report: dict, duration: float | None = None) -> dict:
    src_dur = float(((report.get("meta") or {}).get("media") or {}).get("duration") or 0)
    dur = float(duration) if duration else (180.0 if src_dur >= 180 else max(60.0, src_dur))
    blocks = (report.get("skeleton") or {}).get("blocks") or []
    total_w = sum(b.get("weight") or 0 for b in blocks) or src_dur or 1
    acts = []
    t = 0.0
    for b in blocks:
        frac = (b.get("weight") or 0) / total_w
        length = frac * dur
        acts.append({
            "name": "",
            "source_role": b.get("role"),
            "source_block": b.get("name"),
            "t0": round(t, 2),
            "t1": round(t + length, 2),
            "purpose": "",
            "shots": [],
        })
        t += length
    if acts:
        acts[-1]["t1"] = round(dur, 2)

    scenes = (report.get("measurements") or {}).get("scenes") or {}
    median = scenes.get("median")
    n_src = scenes.get("n_scenes")
    # 원본 속도를 그대로 권하지 않고, 비율만 참고해 슬롯 수를 어림
    note_pacing = (
        f"원본은 샷 {n_src}개, 중앙값 {median:.2f}초였어요. "
        "그 속도를 그대로 쓰지 말고, 내 곡과 장소가 붙는 호흡으로 샷 수를 정해요."
        if median else "원본 샷 길이를 그대로 복제하지 않아요."
    )

    names = (report.get("meta") or {}).get("source_names") or []
    not_taken = [
        "원본의 이야기와 결말",
        "원본의 인물·이름·관계",
        "원본의 대사·독백·내레이션 문장",
        "원본의 고유 장소·소품 디자인",
        "원본의 음악·효과음·보이스",
        "원본의 제목·썸네일 문구·채널 이름",
    ]
    for n in names:
        if n not in not_taken:
            not_taken.append(f"이름·문구로 쓰지 말 것: {n}")

    learned = {}
    for key, guide in GUIDE.items():
        learned[key] = guide

    return {
        "schema": "rv/plan@1",
        "source_id": ((report.get("meta") or {}).get("target") or {}).get("id"),
        "source_duration": src_dur,
        "working_title": "",
        "who": "",
        "premise": "",
        "characters": [],
        "learned": learned,
        "plan": {
            "duration_sec": round(dur, 2),
            "pacing_note": note_pacing,
            "story": "",
            "wording": "",
            "music": "",
            "acts": acts,
            "coverage_rule": "한 공간을 같은 카메라 방향에서 와이드, 미디엄, 클로즈, 인서트로 나눠 찍어요. 짧은 컷이 다른 장소처럼 보이지 않게 해요.",
            "light_rule": "시간 흐름은 장소가 바뀌지 않아도 빛·날씨·실내 조명 변화로 보여 줘요.",
            "hook_rule": "첫 프레임에서 장소가 읽히게 하고, 얼굴 클로즈만으로 시작하지 않는 선택지를 먼저 검토해요.",
        },
        "not_taken": not_taken,
        "fill_guide": "이야기·인물·대사·곡 이름은 전부 새로 써요. learned 칸에는 원본 문장을 붙여 넣지 말고, 내 말로 바꾼 기법만 적어요.",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="배운 구조로 빈 오리지널 계획 템플릿을 만들어요.")
    ap.add_argument("report", help="report.json")
    ap.add_argument("--out", default="", help="my-plan.json 경로")
    ap.add_argument("--duration", type=float, default=0, help="내 영상 길이(초). 기본 180 또는 원본보다 짧으면 원본")
    args = ap.parse_args(argv)
    report = load_json(Path(args.report))
    if not report:
        print("report.json 을 읽지 못했어요.", file=sys.stderr)
        return 1
    plan = make_plan(report, args.duration or None)
    dest = Path(args.out) if args.out else Path(args.report).resolve().parent / "my-plan.json"
    save_json(dest, plan)
    print(f"내 버전 계획 템플릿: {dest}")
    print("이야기·인물·문구·음악을 채운 뒤 overlap 검사로 원본과 겹치지 않는지 확인해요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
