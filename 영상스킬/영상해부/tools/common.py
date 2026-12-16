#!/usr/bin/env python3
"""reversevideo 공통 유틸. 숫자는 측정값만, 시간대는 Asia/Seoul."""
from __future__ import annotations

import json
import re
import shutil
from datetime import datetime, timezone, timedelta
from pathlib import Path
from urllib.parse import parse_qs, urlparse

KST = timezone(timedelta(hours=9))
VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
WORD_RE = re.compile(r"[a-z0-9]+(?:['’][a-z]+)?|[가-힣]+|[ぁ-ゟァ-ヿ一-鿿]+", re.I)


def now_kst() -> datetime:
    return datetime.now(KST)


def today_kst() -> str:
    return now_kst().strftime("%Y-%m-%d")


def to_kst(ts) -> datetime | None:
    if ts is None or ts == "":
        return None
    if isinstance(ts, (int, float)):
        return datetime.fromtimestamp(float(ts), tz=timezone.utc).astimezone(KST)
    s = str(ts).strip()
    if re.fullmatch(r"\d{8}", s):
        dt = datetime.strptime(s, "%Y%m%d").replace(tzinfo=timezone.utc)
        return dt.astimezone(KST)
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(KST)
    except ValueError:
        return None


def fmt_kst(dt: datetime | None, with_clock: bool = True) -> str:
    if not dt:
        return ""
    if with_clock:
        return dt.strftime("%Y-%m-%d %H:%M:%S") + " (한국 시간)"
    return dt.strftime("%Y-%m-%d") + " (한국 시간)"


def parse_video_id(src: str) -> str:
    s = (src or "").strip()
    if VIDEO_ID_RE.fullmatch(s):
        return s
    if "://" not in s and VIDEO_ID_RE.fullmatch(s.split("/")[-1].split("?")[0]):
        return s.split("/")[-1].split("?")[0]
    u = urlparse(s)
    host = (u.netloc or "").lower().replace("www.", "")
    if host == "youtu.be":
        vid = u.path.strip("/").split("/")[0]
        if VIDEO_ID_RE.fullmatch(vid):
            return vid
    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = parse_qs(u.query)
        if "v" in qs and VIDEO_ID_RE.fullmatch(qs["v"][0]):
            return qs["v"][0]
        parts = [p for p in u.path.split("/") if p]
        if parts and parts[0] in {"shorts", "embed", "live", "v"} and len(parts) > 1:
            vid = parts[1]
            if VIDEO_ID_RE.fullmatch(vid):
                return vid
    raise ValueError(f"유튜브 주소나 영상 아이디를 읽지 못했어요: {src}")


def watch_url(video_id: str) -> str:
    return f"https://www.youtube.com/watch?v={video_id}"


def load_json(path: Path, default=None):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, data, *, indent=2):
    path.parent.mkdir(parents=True, exist_ok=True)
    path = Path(path)
    if path.is_symlink():
        path.unlink()
    path.write_text(json.dumps(data, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")


def run_ok(code: int) -> bool:
    return code == 0


def which(name: str) -> str | None:
    return shutil.which(name)


def fps_from(rate: str | None, default: float = 0.0) -> float:
    if not rate or rate in {"0/0", "N/A"}:
        return default
    if "/" in str(rate):
        a, b = str(rate).split("/", 1)
        try:
            return float(a) / float(b) if float(b) else default
        except ValueError:
            return default
    try:
        return float(rate)
    except ValueError:
        return default


def hms(seconds: float, ms: bool = False) -> str:
    if seconds is None:
        return ""
    sign = "-" if seconds < 0 else ""
    s = abs(float(seconds))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s % 60
    if h:
        core = f"{h}:{m:02d}:"
    else:
        core = f"{m}:"
    if ms:
        return f"{sign}{core}{sec:06.3f}"
    return f"{sign}{core}{int(sec):02d}"


def words(text: str) -> list[str]:
    return [m.group(0).lower() for m in WORD_RE.finditer(str(text or ""))]


def squash(text: str) -> str:
    return "".join(words(text))


def claim(text: str, status: str, evidence: list[str], note: str = "") -> dict:
    out = {"text": text, "status": status, "evidence": list(evidence)}
    if note:
        out["note"] = note
    return out


def flatten_text(obj, acc: list[str] | None = None) -> list[str]:
    acc = acc if acc is not None else []
    if obj is None:
        return acc
    if isinstance(obj, str):
        t = obj.strip()
        if t:
            acc.append(t)
        return acc
    if isinstance(obj, (int, float, bool)):
        return acc
    if isinstance(obj, list):
        for x in obj:
            flatten_text(x, acc)
        return acc
    if isinstance(obj, dict):
        for v in obj.values():
            flatten_text(v, acc)
        return acc
    return acc


def parse_vtt(text: str) -> list[dict]:
    cues = []
    lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    i = 0
    time_re = re.compile(
        r"(\d{1,2}:)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)\s*-->\s*(\d{1,2}:)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)"
    )

    def to_s(h, m, s):
        hh = int(h[:-1]) if h else 0
        return hh * 3600 + int(m) * 60 + float(s)

    while i < len(lines):
        line = lines[i].strip()
        m = time_re.search(line)
        if not m:
            i += 1
            continue
        start = to_s(m.group(1), m.group(2), m.group(3))
        end = to_s(m.group(4), m.group(5), m.group(6))
        i += 1
        buf = []
        # 큐는 빈 줄에서 끝난다. 공백만 있는 줄은 롤링 캡션의 빈 윗줄일 수 있어 건너뛴다.
        while i < len(lines) and lines[i] != "" and not time_re.search(lines[i]):
            raw_line = lines[i]
            t = re.sub(r"<[^>]+>", "", raw_line)
            t = t.replace("&nbsp;", " ").replace("&amp;", "&").replace("&gt;", ">").replace("&lt;", "<")
            t = re.sub(r"\s+", " ", t).strip()
            if t and t != "WEBVTT":
                buf.append(t)
            i += 1
        # 유튜브 자동 자막은 한 큐에 이전 줄+새 줄이 함께 온다. 새 줄만 남긴다.
        cleaned = []
        for row in buf:
            row = re.sub(r"<\d{2}:\d{2}:\d{2}(?:\.\d+)?><c>", " ", row)
            row = re.sub(r"</c>", "", row)
            row = re.sub(r"<[^>]+>", "", row)
            row = re.sub(r"&gt;", ">", row).replace("&lt;", "<").replace("&amp;", "&").replace("&nbsp;", " ")
            row = re.sub(r"\s+", " ", row).strip()
            if row:
                cleaned.append(row)
        if not cleaned:
            continue
        text_line = cleaned[-1]  # 롤링 캡션의 마지막(새) 줄
        if cues and cues[-1]["text"] == text_line:
            cues[-1]["end"] = max(cues[-1]["end"], end)
        else:
            cues.append({"start": start, "end": end, "text": text_line})
    return cues


def write_transcript(cues: list[dict], path: Path) -> None:
    lines = []
    prev = None
    for c in cues:
        if prev == c["text"]:
            continue
        lines.append(f"{c['start']:.3f}\t{c['end']:.3f}\t{c['text']}")
        prev = c["text"]
    text = "\n".join(lines) + ("\n" if lines else "")
    if path.is_symlink():
        path.unlink()
    path.write_text(text, encoding="utf-8")


def link_or_copy(src: Path, dst: Path, *, directory: bool = False) -> str:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        return "exists"
    src = src.resolve()
    if not src.exists():
        return "missing"
    try:
        dst.symlink_to(src, target_is_directory=directory or src.is_dir())
        return "symlink"
    except OSError:
        if src.is_dir():
            shutil.copytree(src, dst, dirs_exist_ok=True)
            return "copytree"
        try:
            os_link = getattr(__import__("os"), "link")
            os_link(src, dst)
            return "hardlink"
        except OSError:
            shutil.copy2(src, dst)
            return "copy"


GENERIC_TAG_STOP = {
    "애니", "추천", "리뷰", "결말", "포함", "몰아보기", "일본", "감성", "정점",
    "로맨스", "드라마", "만화", "극장판", "애니메이션", "시간순삭", "맛집",
    "리뷰맛집", "애니리뷰", "애니추천", "애니몰아보기", "애니결말포함",
    "결말포함", "결말포함애니", "일본애니", "일본애니메이션", "감성애니",
    "로맨스애니", "애니로맨스", "드라마애니", "애니드라마", "shorts",
    "short", "official", "mv", "music", "video", "lyrics", "audio",
    "4k", "hd", "mv", "공식", "뮤직비디오", "가사", "노래", "음악",
}


def source_names(meta: dict, tags: list[str] | None = None) -> list[str]:
    names = []
    for k in ("channel", "uploader", "uploader_id", "channel_id"):
        v = (meta.get(k) or "").strip()
        if v:
            names.append(v.lstrip("@"))
    title = meta.get("title") or ""
    for chunk in re.split(r"[/｜|·•…\[\]【】()（）]+", title):
        chunk = re.sub(r"[🔥⭐✨❤️♣♪🎵🎬]+", "", chunk).strip(" .,-_")
        if len(squash(chunk)) >= 4 and chunk not in GENERIC_TAG_STOP:
            names.append(chunk)
    for t in tags or meta.get("tags") or []:
        t = str(t).strip()
        if not t or t.lower() in {s.lower() for s in GENERIC_TAG_STOP}:
            continue
        # 장르 한 단어는 건너뛰고, 작품명처럼 보이는 것만
        w = words(t)
        if len(squash(t)) >= 5 or (len(w) >= 2 and t not in GENERIC_TAG_STOP):
            if not all(x in GENERIC_TAG_STOP for x in w):
                names.append(t)
    # 중복 제거, 짧은 것 제외
    out, seen = [], set()
    for n in names:
        sq = squash(n)
        if len(sq) < 3 or sq in seen:
            continue
        seen.add(sq)
        out.append(n)
    return out


def write_detached(path: Path, data: bytes | str, encoding: str = "utf-8"):
    """심볼릭 링크를 끊고 작업 폴더에만 쓴다. 원본 재사용 파일을 덮어쓰지 않기 위함."""
    path = Path(path)
    if path.is_symlink() or path.exists():
        if path.is_symlink():
            path.unlink()
        elif path.is_file() and path.stat().st_nlink > 1:
            path.unlink()
    if isinstance(data, bytes):
        path.write_bytes(data)
    else:
        path.write_text(data, encoding=encoding)
