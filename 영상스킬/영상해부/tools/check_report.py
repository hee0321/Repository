#!/usr/bin/env python3
"""report.json 이 rv/report@1 규칙을 지키는지 검사한다."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json  # noqa: E402

SECTIONS = ("hook", "structure", "visual", "camera", "sound", "packaging")
STATUSES = {"observed", "inferred", "unknown"}


def check(report: dict, dissect_only: bool = True) -> list[str]:
    errs = []
    if report.get("schema") != "rv/report@1":
        errs.append("schema 는 rv/report@1 이어야 해요.")
    meta = report.get("meta") or {}
    target = meta.get("target") or {}
    for k in ("id", "name", "kind", "url", "relation"):
        if not target.get(k):
            errs.append(f"meta.target.{k} 가 비어 있어요.")
    if not meta.get("analyzed_at"):
        errs.append("meta.analyzed_at 이 없어요.")
    if not meta.get("one_line"):
        errs.append("meta.one_line 이 없어요.")
    ev = report.get("evidence") or []
    ids = set()
    for e in ev:
        i = e.get("id")
        if not i or not str(i).startswith("E"):
            errs.append(f"근거 id 가 이상해요: {i}")
        if i in ids:
            errs.append(f"근거 id 가 중복돼요: {i}")
        ids.add(i)
        if (e.get("ref") or "").startswith("/"):
            errs.append(f"{i} 의 ref 에 절대 경로를 쓰지 마세요.")
    sections = report.get("sections") or {}
    for s in SECTIONS:
        if s not in sections:
            errs.append(f"sections.{s} 가 없어요.")
            continue
        claims = sections[s].get("claims") or []
        if not claims:
            errs.append(f"sections.{s}.claims 가 비어 있어요.")
        for i, c in enumerate(claims):
            if not (c.get("text") or "").strip():
                errs.append(f"{s}.claims[{i}] 텍스트가 비어 있어요.")
            st = c.get("status")
            if st not in STATUSES:
                errs.append(f"{s}.claims[{i}] status 가 이상해요: {st}")
            evs = c.get("evidence") or []
            if st in {"observed", "inferred"} and not evs:
                errs.append(f"{s}.claims[{i}] 관찰/추정인데 근거가 없어요.")
            for x in evs:
                if x not in ids:
                    errs.append(f"{s}.claims[{i}] 근거 {x} 가 evidence 목록에 없어요.")
    sk = report.get("skeleton") or {}
    if not (sk.get("blocks") or []):
        errs.append("skeleton.blocks 가 비어 있어요.")
    else:
        for b in sk["blocks"]:
            for k in ("name", "role", "t0", "t1", "weight"):
                if k not in b:
                    errs.append(f"skeleton 블록에 {k} 가 없어요.")
    if not (report.get("unknowns") or []):
        errs.append("unknowns 가 비어 있어요. 모르는 것이 0개면 의심하고 다시 봐요.")
    mv = report.get("my_version")
    if not dissect_only:
        if not mv:
            errs.append("내 버전 칸이 비어 있어요. 해부만 했으면 --dissect-only 를 붙여 주세요.")
        else:
            for k in ("working_title", "premise", "not_taken"):
                if not mv.get(k):
                    errs.append(f"my_version.{k} 가 비어 있어요.")
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--dissect-only", action="store_true")
    args = ap.parse_args(argv)
    report = load_json(Path(args.report))
    if not report:
        print("report.json 을 읽지 못했어요.")
        return 1
    errs = check(report, dissect_only=args.dissect_only)
    if errs:
        print(f"오류 {len(errs)}개:")
        for e in errs:
            print(f"- {e}")
        return 1
    print("검사 통과. 오류 0개예요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
