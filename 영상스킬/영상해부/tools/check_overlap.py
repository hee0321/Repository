#!/usr/bin/env python3
"""4단계 겹침 검사: 내 계획 글이 원본 제목·설명·자막과 너무 비슷한지 본다."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import flatten_text, load_json, squash, words  # noqa: E402


def load_source(dir_or_files, extra_texts=None, extra_names=None):
    texts, names = [], []
    path = Path(dir_or_files) if dir_or_files else None
    if path and path.is_dir():
        st = path / "source_text.txt"
        if st.exists():
            texts += st.read_text(encoding="utf-8", errors="replace").splitlines()
        sn = load_json(path / "source_names.json") or {}
        names += sn.get("names") or []
        if sn.get("channel"):
            names.append(sn["channel"])
        if sn.get("title"):
            texts.append(sn["title"])
        tr = path / "transcript_ko.txt"
        if tr.exists() and not st.exists():
            for row in tr.read_text(encoding="utf-8", errors="replace").splitlines():
                parts = row.split("\t", 2)
                texts.append(parts[-1] if parts else row)
        report = path / "report.json"
        if report.exists():
            r = load_json(report) or {}
            pack = (r.get("sections") or {}).get("packaging") or {}
            texts.append(pack.get("title") or "")
            texts.append(pack.get("description") or "")
            texts += pack.get("tags") or []
            names += (r.get("meta") or {}).get("source_names") or []
    elif path and path.is_file():
        texts += path.read_text(encoding="utf-8", errors="replace").splitlines()
    for t in extra_texts or []:
        p = Path(t)
        if p.exists():
            texts += p.read_text(encoding="utf-8", errors="replace").splitlines()
        else:
            texts.append(t)
    names += extra_names or []
    texts = [str(t).strip() for t in texts if str(t).strip()]
    # 이름 정리
    clean, seen = [], set()
    for n in names:
        n = str(n).strip().lstrip("@")
        sq = squash(n)
        if len(sq) < 3 or sq in seen:
            continue
        seen.add(sq)
        clean.append(n)
    return texts, clean


def grams(text, n):
    w = words(text)
    return [" ".join(w[i:i + n]) for i in range(0, len(w) - n + 1)]


def check_overlap(plan_obj, source_texts, source_names, n=5, allow=None):
    fails, warns, notes = [], [], []
    allow_sq = [squash(a) for a in (allow or []) if squash(a)]

    def allowed(phrase):
        sq = squash(phrase)
        return any(a in sq or sq in a for a in allow_sq)

    plan_texts = flatten_text(plan_obj)
    # learned / not_taken / fill_guide / pacing_note / source_* 는 원본을 인용할 수 있으므로
    # 겹침 검사에서 제외하거나 약하게 본다. 이야기·제목·인물·문구·음악을 주로 본다.
    skip_keys = {"learned", "not_taken", "fill_guide", "pacing_note", "source_block", "source_role", "source_id", "schema"}
    focused = plan_obj
    if isinstance(plan_obj, dict):
        focused = {k: v for k, v in plan_obj.items() if k not in skip_keys}
        # plan 안쪽은 전부 포함
    plan_texts = flatten_text(focused)

    src_grams = {}
    short_lines = {}
    long_sq = []
    for line in source_texts:
        w = words(line)
        for g in grams(line, n):
            src_grams.setdefault(g, line)
        if 3 <= len(w) < n and len(squash(line)) >= 8:
            short_lines.setdefault(" ".join(w), line)
        sq = squash(line)
        if len(sq) >= 12:
            long_sq.append((sq, line))

    seen_fail = set()
    for text in plan_texts:
        if allowed(text):
            continue
        for g in grams(text, n):
            if g in src_grams and g not in seen_fail:
                seen_fail.add(g)
                fails.append({
                    "rule": "ngram",
                    "msg": f"원본과 {n}낱말 이상이 연달아 같아요: 「{g}」",
                    "mine": text,
                    "source": src_grams[g],
                })
        w = words(text)
        key = " ".join(w)
        if 3 <= len(w) < n and key in short_lines:
            warns.append({
                "rule": "short-line",
                "msg": f"원본의 짧은 줄과 통째로 같아요: 「{key}」",
                "mine": text,
                "source": short_lines[key],
            })
        sq = squash(text)
        if len(sq) >= 12:
            for ssq, sline in long_sq:
                if sq == ssq or (len(sq) >= 16 and (sq in ssq or ssq in sq)):
                    fails.append({
                        "rule": "line-copy",
                        "msg": "원본 문장과 거의 같은 줄이 있어요.",
                        "mine": text,
                        "source": sline,
                    })
                    break

    # 인물 이름
    plan_chars = []
    if isinstance(plan_obj, dict):
        for c in plan_obj.get("characters") or []:
            if isinstance(c, str):
                plan_chars.append(c)
            elif isinstance(c, dict) and c.get("name"):
                plan_chars.append(c["name"])
        if plan_obj.get("working_title"):
            plan_chars.append(plan_obj["working_title"])

    name_sq = []
    for name in source_names:
        sq = squash(name)
        if len(sq) < 3:
            notes.append(f"이름 「{name}」은 너무 짧아 보지 않았어요.")
            continue
        name_sq.append((name, sq))

    blob = squash(" ".join(plan_texts))
    for name, sq in name_sq:
        if sq in blob:
            fails.append({
                "rule": "name",
                "msg": f"원본 이름·제목·채널명이 내 계획에 들어 있어요: 「{name}」",
                "mine": name,
                "source": name,
            })

    # 전제(premise) 단어 겹침
    premise = ""
    if isinstance(plan_obj, dict):
        premise = " ".join(flatten_text(plan_obj.get("premise")) + flatten_text(plan_obj.get("plan", {}).get("story") if isinstance(plan_obj.get("plan"), dict) else ""))
    if premise:
        pw = set(words(premise))
        # 너무 흔한 한 글자·기능어는 제외
        stop = {"그", "이", "저", "수", "것", "등", "및", "또", "더", "한", "하는", "있는", "없는", "그리고", "그래서", "하지만", "에서", "으로", "하다", "되다", "같다", "있다", "없다", "사람", "이야기", "영상", "장면"}
        pw = {w for w in pw if len(w) >= 2 and w not in stop}
        best = 0
        best_line = ""
        for line in source_texts:
            sw = {w for w in words(line) if len(w) >= 2 and w not in stop}
            if not pw or not sw:
                continue
            j = len(pw & sw) / len(pw | sw)
            if j > best:
                best, best_line = j, line
        if best >= 0.5 and len(pw) >= 4:
            fails.append({
                "rule": "premise",
                "msg": f"전제·이야기가 원본 한 줄과 단어가 많이 겹쳐요 (Jaccard {best:.2f}).",
                "mine": premise,
                "source": best_line,
            })
        elif best >= 0.35 and len(pw) >= 4:
            warns.append({
                "rule": "premise",
                "msg": f"전제·이야기가 원본과 꽤 닮아 보여요 (Jaccard {best:.2f}). 사람이 한 번 더 봐요.",
                "mine": premise,
                "source": best_line,
            })

    # 중복 정리
    def uniq(items):
        seen, out = set(), []
        for it in items:
            k = (it["rule"], it["msg"], it.get("mine", "")[:80])
            if k in seen:
                continue
            seen.add(k)
            out.append(it)
        return out

    return {"fails": uniq(fails), "warns": uniq(warns), "notes": notes}


def main(argv=None):
    ap = argparse.ArgumentParser(description="내 계획이 원본 글·이름과 겹치는지 봐요.")
    ap.add_argument("plan", help="my-plan.json 또는 계획 텍스트")
    ap.add_argument("--source", required=True, help="1–2단계 작업 폴더, 또는 source_text.txt")
    ap.add_argument("--text", action="append", default=[], help="원본 글 파일 또는 문장(여러 번)")
    ap.add_argument("--name", action="append", default=[], help="원본 이름·작품명(여러 번)")
    ap.add_argument("--words", type=int, default=5, help="몇 낱말이 연달아 같으면 실패로 볼지")
    ap.add_argument("--allow", action="append", default=[], help="겹쳐도 되는 문구")
    ap.add_argument("--json-out", default="", help="결과를 JSON 으로 저장")
    args = ap.parse_args(argv)

    p = Path(args.plan)
    if not p.exists():
        print(f"계획 파일을 찾지 못했어요: {p}", file=sys.stderr)
        return 2
    if p.suffix.lower() == ".json":
        plan = load_json(p)
    else:
        plan = {"plan": {"story": p.read_text(encoding="utf-8", errors="replace")}}

    texts, names = load_source(args.source, extra_texts=args.text, extra_names=args.name)
    if not texts and not names:
        print("원본 글을 읽지 못했어요. --source 에 작업 폴더를 주세요.", file=sys.stderr)
        return 2
    result = check_overlap(plan, texts, names, n=args.words, allow=args.allow)
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"겹침 검사: 실패 {len(result['fails'])}개, 경고 {len(result['warns'])}개")
    for it in result["fails"]:
        print(f"[실패] {it['msg']}")
    for it in result["warns"]:
        print(f"[경고] {it['msg']}")
    for n in result["notes"]:
        print(f"[참고] {n}")
    if result["fails"]:
        print("원본과 겹치는 줄을 내 말로 바꾼 뒤 다시 검사해 주세요.")
        return 1
    print("글·이름 겹침은 통과했어요. 색·구도의 닮음은 해부 화면에서 사람이 봐요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
