#!/usr/bin/env python3
"""1단계 읽기: 공개 영상을 받고 메타·자막·컷·프레임·오디오를 측정한다."""
from __future__ import annotations

import argparse
import csv
import math
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    fps_from,
    hms,
    link_or_copy,
    load_json,
    parse_video_id,
    parse_vtt,
    save_json,
    today_kst,
    watch_url,
    which,
    write_transcript,
)

REUSE_FILES = [
    "video.mp4",
    "video.info.json",
    "video.webp",
    "video.jpg",
    "thumbnail.jpg",
    "thumbnail.webp",
    "audio.wav",
    "scenes.csv",
    "scenes.json",
    "tone.json",
    "audio_analysis.json",
    "contact.jpg",
    "contact_labeled.jpg",
    "ffprobe.json",
    "transcript_ko.txt",
]


def run(cmd, cwd=None, timeout=None, check=False, capture=True):
    kw = dict(cwd=cwd, timeout=timeout)
    if capture:
        kw.update(stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    p = subprocess.run(cmd, **kw)
    if check and p.returncode != 0:
        err = (p.stderr or "")[-2000:] if capture else ""
        raise RuntimeError(f"명령이 실패했어요 ({p.returncode}): {' '.join(cmd)}\n{err}")
    return p


def ytdlp() -> str:
    p = which("yt-dlp")
    if not p:
        raise RuntimeError("yt-dlp 가 없어요. 설치한 뒤 다시 실행해 주세요.")
    return p


def reuse_from(src: Path, out: Path) -> dict:
    reused = {}
    if not src.exists():
        return reused
    writable = {
        "audio_analysis.json", "transcript_ko.txt", "scenes.json", "scenes.csv",
        "tone.json", "ffprobe.json",
    }
    for name in REUSE_FILES:
        s = src / name
        if s.exists():
            if name in writable:
                import shutil
                (out / name).parent.mkdir(parents=True, exist_ok=True)
                if (out / name).exists() or (out / name).is_symlink():
                    pass
                else:
                    shutil.copy2(s, out / name)
                reused[name] = "copy"
            else:
                reused[name] = link_or_copy(s, out / name)
    for dname in ("frames", "hook_frames"):
        s = src / dname
        if s.is_dir():
            dest = out / dname
            dest.mkdir(exist_ok=True)
            n = 0
            for f in s.iterdir():
                if f.is_file():
                    link_or_copy(f, dest / f.name)
                    n += 1
            reused[dname] = f"files:{n}"
    # 자막: 여러 이름
    for p in src.glob("*.vtt"):
        reused[p.name] = link_or_copy(p, out / p.name)
    for p in src.glob("contact_part*.jpg"):
        reused[p.name] = link_or_copy(p, out / p.name)
    for extra in ("subs.ko.vtt", "video.ko.vtt", "video.ko-orig.vtt"):
        s = src / extra
        if s.exists() and extra not in reused:
            reused[extra] = link_or_copy(s, out / extra)
    return reused


def download_video(url: str, out: Path, force: bool = False) -> None:
    dest = out / "video.mp4"
    info = out / "video.info.json"
    if dest.exists() and info.exists() and not force:
        return
    cmd = [
        ytdlp(),
        "-f", "bv*[height<=720]+ba/b[height<=720]",
        "--merge-output-format", "mp4",
        "-o", str(out / "video.%(ext)s"),
        "--write-info-json",
        "--write-thumbnail",
        "--no-playlist",
        url,
    ]
    p = run(cmd, timeout=600)
    if p.returncode != 0:
        raise RuntimeError(f"영상을 받지 못했어요.\n{(p.stderr or p.stdout or '')[-2500:]}")
    # yt-dlp 가 video.info.json 대신 video.mp4.info.json / video.*.info.json 을 쓸 수 있음
    if not info.exists():
        cands = list(out.glob("*.info.json"))
        if cands:
            cands[0].rename(info)


def download_subs(url: str, out: Path) -> dict:
    # 여러 언어를 한 번에 받으면 429 가 나므로 한국어만.
    existing = list(out.glob("*.vtt"))
    if existing:
        return {"skipped": True, "files": [p.name for p in existing]}
    cmd = [
        ytdlp(),
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs", "ko.*",
        "--no-playlist",
        "-o", str(out / "video"),
        url,
    ]
    p = run(cmd, timeout=180)
    files = [p.name for p in out.glob("*.vtt")]
    return {
        "ok": p.returncode == 0,
        "files": files,
        "error": None if p.returncode == 0 else (p.stderr or "")[-1500:],
    }


def ffprobe(out: Path) -> dict:
    dest = out / "ffprobe.json"
    if dest.exists():
        return load_json(dest)
    video = out / "video.mp4"
    p = run(
        ["ffprobe", "-v", "error", "-show_format", "-show_streams", "-of", "json", str(video)],
        check=True,
        timeout=60,
    )
    data = __import__("json").loads(p.stdout)
    save_json(dest, data)
    return data


def extract_audio(out: Path, force: bool = False) -> Path:
    wav = out / "audio.wav"
    if wav.exists() and not force:
        return wav
    run(
        [
            "ffmpeg", "-y", "-i", str(out / "video.mp4"),
            "-vn", "-ac", "1", "-ar", "22050", "-c:a", "pcm_s16le", str(wav),
        ],
        check=True,
        timeout=180,
    )
    return wav


def ensure_thumbnail(out: Path) -> str | None:
    jpg = out / "thumbnail.jpg"
    if jpg.exists():
        return "thumbnail.jpg"
    for name in ("video.webp", "video.jpg", "video.png", "thumbnail.webp"):
        src = out / name
        if src.exists():
            try:
                from PIL import Image
                im = Image.open(src).convert("RGB")
                im.save(jpg, quality=90)
                return "thumbnail.jpg"
            except Exception:
                run(["ffmpeg", "-y", "-i", str(src), str(jpg)], timeout=30)
                if jpg.exists():
                    return "thumbnail.jpg"
    return None


def transcribe_subs(out: Path) -> dict:
    vtts = sorted(out.glob("*.vtt"), key=lambda p: (0 if "ko" in p.name else 1, len(p.name)))
    kind = "none"
    files = [p.name for p in vtts]
    manual = [p for p in vtts if "auto" not in p.name.lower() and "orig" not in p.name]
    # yt-dlp 자동 자막은 보통 ko.vtt / ko-orig 또는 "자동" 표시가 파일명에 없을 수 있음.
    # info.json 의 subtitles vs automatic_captions 로 구분한다.
    info = load_json(out / "video.info.json", {}) or {}
    has_manual = bool(info.get("subtitles"))
    has_auto = bool(info.get("automatic_captions"))
    if has_manual and vtts:
        kind = "manual"
    elif has_auto and vtts:
        kind = "auto"
    elif vtts:
        kind = "unknown-file-present"
    cues = []
    if vtts:
        text = vtts[0].read_text(encoding="utf-8", errors="replace")
        cues = parse_vtt(text)
        write_transcript(cues, out / "transcript_ko.txt")
    return {
        "kind": kind,
        "files": files,
        "manual_declared": has_manual,
        "auto_declared": has_auto,
        "cue_count": len(cues),
        "preferred": vtts[0].name if vtts else None,
    }


def detect_scenes(out: Path, force: bool = False) -> dict:
    if (out / "scenes.json").exists() and (out / "scenes.csv").exists() and not force:
        return load_json(out / "scenes.json")
    video = str(out / "video.mp4")
    probe = load_json(out / "ffprobe.json") or ffprobe(out)
    vstream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    fps = fps_from(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate"), 24.0)
    duration = float(probe.get("format", {}).get("duration") or vstream.get("duration") or 0)

    scenes = []
    detector = "unknown"
    try:
        from scenedetect import SceneManager, open_video
        from scenedetect.detectors import AdaptiveDetector

        vid = open_video(video)
        sm = SceneManager()
        sm.add_detector(AdaptiveDetector())
        sm.detect_scenes(vid, show_progress=False)
        raw = sm.get_scene_list()
        for i, (a, b) in enumerate(raw, 1):
            start = float(a.get_seconds())
            end = float(b.get_seconds())
            sf = int(a.get_frames())
            ef = int(b.get_frames())
            scenes.append({
                "n": i,
                "start": start,
                "end": end,
                "dur": end - start,
                "start_frame": sf + 1,
                "end_frame": ef,
                "len_frames": max(0, ef - sf),
                "mid": (start + end) / 2.0,
            })
        detector = "PySceneDetect adaptive (default)"
    except Exception as e:
        # ffmpeg scene 0.3 폴백
        p = run(
            [
                "ffmpeg", "-i", video,
                "-filter:v", "select=gt(scene\\,0.3),showinfo",
                "-vsync", "vfr", "-f", "null", "-",
            ],
            timeout=600,
        )
        times = [0.0]
        for line in (p.stderr or "").splitlines():
            m = re.search(r"pts_time:(\d+(?:\.\d+)?)", line)
            if m:
                times.append(float(m.group(1)))
        times = sorted(set(times))
        if times[-1] < duration - 0.05:
            times.append(duration)
        for i in range(len(times) - 1):
            start, end = times[i], times[i + 1]
            scenes.append({
                "n": i + 1,
                "start": start,
                "end": end,
                "dur": end - start,
                "start_frame": int(round(start * fps)) + 1,
                "end_frame": int(round(end * fps)),
                "len_frames": max(0, int(round(end * fps)) - int(round(start * fps))),
                "mid": (start + end) / 2.0,
            })
        detector = f"ffmpeg select=gt(scene,0.3) (PySceneDetect 폴백: {e})"

    if not scenes:
        scenes = [{
            "n": 1, "start": 0.0, "end": duration, "dur": duration,
            "start_frame": 1, "end_frame": int(round(duration * fps)),
            "len_frames": int(round(duration * fps)), "mid": duration / 2.0,
        }]
        detector += " / 컷을 하나도 못 찾아 전체 한 샷으로 두었어요"

    durs = [s["dur"] for s in scenes]
    def pct(p):
        xs = sorted(durs)
        if not xs:
            return 0
        k = (len(xs) - 1) * p / 100.0
        f = math.floor(k)
        c = math.ceil(k)
        if f == c:
            return xs[int(k)]
        return xs[f] * (c - k) + xs[c] * (k - f)

    def bin_pacing(width):
        bins = []
        t = 0.0
        while t < duration - 1e-6:
            t1 = min(t + width, duration)
            in_bin = [s for s in scenes if s["start"] < t1 and s["end"] > t]
            # 이 칸에서 시작된 컷 수
            started = [s for s in scenes if t <= s["start"] < t1]
            n_cuts = len(started)
            n_shots = len(in_bin)
            mean = statistics.mean([s["dur"] for s in in_bin]) if in_bin else 0
            bins.append([round(t, 3), round(t1, 3), n_cuts, n_shots, mean])
            t += width
        return bins

    summary = {
        "detector": detector,
        "n_scenes": len(scenes),
        "duration": duration,
        "mean": statistics.mean(durs),
        "median": statistics.median(durs),
        "stdev": statistics.pstdev(durs) if len(durs) > 1 else 0.0,
        "min": min(durs),
        "max": max(durs),
        "p10": pct(10),
        "p25": pct(25),
        "p75": pct(75),
        "p90": pct(90),
        "p95": pct(95),
        "lt1": sum(1 for d in durs if d < 1),
        "lt15": sum(1 for d in durs if d < 1.5),
        "lt2": sum(1 for d in durs if d < 2),
        "gt4": sum(1 for d in durs if d > 4),
        "gt6": sum(1 for d in durs if d > 6),
        "pacing_15s": bin_pacing(15),
        "pacing_30s": bin_pacing(30),
        "longest": sorted(scenes, key=lambda s: -s["dur"])[:12],
        "shortest": sorted(scenes, key=lambda s: s["dur"])[:8],
        "limit_note": "어두운 장면은 컷이 덜 잡힐 수 있어요. 페이드는 한 컷으로 붙거나 따로 잡힐 수 있어요.",
    }
    save_json(out / "scenes.json", summary)
    with (out / "scenes.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["n", "start", "end", "dur", "start_frame", "end_frame", "len_frames", "mid"])
        w.writeheader()
        for s in scenes:
            w.writerow(s)
    # 샷 목록은 scenes_shots.json 에 따로 (리포트가 너무 커지지 않게)
    save_json(out / "scenes_shots.json", scenes)
    return summary


def load_shots(out: Path) -> list[dict]:
    p = out / "scenes_shots.json"
    if p.exists():
        return load_json(p)
    rows = []
    with (out / "scenes.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append({
                "n": int(row["n"]),
                "start": float(row["start"]),
                "end": float(row["end"]),
                "dur": float(row["dur"]),
                "start_frame": int(float(row["start_frame"])),
                "end_frame": int(float(row["end_frame"])),
                "len_frames": int(float(row["len_frames"])),
                "mid": float(row["mid"]),
            })
    save_json(out / "scenes_shots.json", rows)
    return rows


def extract_frames(out: Path, shots: list[dict], force: bool = False) -> list[str]:
    frames = out / "frames"
    frames.mkdir(exist_ok=True)
    video = out / "video.mp4"
    paths = []
    for s in shots:
        name = f"s{s['n']:03d}_{s['mid']:.1f}.jpg"
        dest = frames / name
        # 이미 다른 이름 규칙(s001_0001.1.jpg)으로 있으면 재사용
        if not dest.exists() and not force:
            alt = list(frames.glob(f"s{s['n']:03d}_*.jpg"))
            if alt:
                paths.append(alt[0].name)
                continue
        if dest.exists() and not force:
            paths.append(name)
            continue
        run(
            [
                "ffmpeg", "-y", "-ss", f"{s['mid']:.3f}", "-i", str(video),
                "-frames:v", "1", "-q:v", "3", str(dest),
            ],
            timeout=30,
        )
        if dest.exists():
            paths.append(name)
    return paths


def extract_hook_frames(out: Path, force: bool = False) -> list[str]:
    hook = out / "hook_frames"
    hook.mkdir(exist_ok=True)
    video = out / "video.mp4"
    names = []
    for t in (0.0, 1.0, 2.0, 3.0):
        name = f"hook_{t:.1f}s.jpg"
        dest = hook / name
        if dest.exists() and not force:
            names.append(name)
            continue
        run(
            ["ffmpeg", "-y", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", "-q:v", "3", str(dest)],
            timeout=30,
        )
        if dest.exists():
            names.append(name)
    # 첫 3초 클립은 용량만 쓰고 생성은 하지 않음 (사용량·시간 절약). 필요하면 에이전트가 따로.
    return names


def rec709_luma(r, g, b) -> float:
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def measure_tone(out: Path, shots: list[dict], frame_names: list[str], force: bool = False) -> dict:
    dest = out / "tone.json"
    if dest.exists() and not force:
        return load_json(dest)
    from PIL import Image
    items = []
    frames = out / "frames"
    for s, fname in zip(shots, frame_names):
        fp = frames / fname
        if not fp.exists():
            continue
        im = Image.open(fp).convert("RGB")
        # 빠르게: 축소 후 평균
        small = im.resize((160, max(1, int(160 * im.height / im.width))), Image.BILINEAR)
        pixels = list(small.getdata())
        n = len(pixels)
        r = sum(p[0] for p in pixels) / n
        g = sum(p[1] for p in pixels) / n
        b = sum(p[2] for p in pixels) / n
        luma = rec709_luma(r, g, b)
        mx, mn = max(r, g, b), min(r, g, b)
        sat = 0.0 if mx < 1e-6 else (mx - mn) / mx
        items.append({
            "n": s["n"],
            "mid": round(s["mid"], 3),
            "luma": round(luma, 2),
            "R": round(r, 2),
            "G": round(g, 2),
            "B": round(b, 2),
            "rb_diff": round(r - b, 2),
            "sat": round(sat, 4),
            "file": fname,
        })
    def avg(key, default=0):
        return statistics.mean([x[key] for x in items]) if items else default

    data = {
        "mean_luma": avg("luma"),
        "median_luma": statistics.median([x["luma"] for x in items]) if items else 0,
        "min_luma": min((x["luma"] for x in items), default=0),
        "max_luma": max((x["luma"] for x in items), default=0),
        "mean_R": avg("R"),
        "mean_G": avg("G"),
        "mean_B": avg("B"),
        "mean_rb_diff": avg("rb_diff"),
        "mean_sat": avg("sat"),
        "shots": items,
    }
    save_json(dest, data)
    return data


def contact_sheet(out: Path, frame_names: list[str], shots: list[dict], force: bool = False) -> str | None:
    dest = out / "contact.jpg"
    labeled = out / "contact_labeled.jpg"
    if dest.exists() and labeled.exists() and not force:
        preview = out / "contact_preview.jpg"
        if not preview.exists():
            try:
                from PIL import Image
                im = Image.open(labeled if labeled.exists() else dest)
                max_w = 1400
                if im.width > max_w:
                    im = im.resize((max_w, int(im.height * max_w / im.width)), Image.BILINEAR)
                im.convert("RGB").save(preview, quality=70, optimize=True)
            except Exception:
                pass
        return "contact.jpg"
    from PIL import Image, ImageDraw, ImageFont
    frames = out / "frames"
    paths = [frames / n for n in frame_names if (frames / n).exists()]
    if not paths:
        return None
    cols = 14 if len(paths) > 40 else (8 if len(paths) > 12 else max(1, min(6, len(paths))))
    thumb_w = 160
    # 비율은 첫 장 기준
    with Image.open(paths[0]) as im0:
        tw, th = thumb_w, int(thumb_w * im0.height / im0.width)
    pad, label_h = 2, 16
    rows = math.ceil(len(paths) / cols)
    W = cols * (thumb_w + pad) + pad
    H = rows * (th + pad + label_h) + pad
    sheet = Image.new("RGB", (W, H), (16, 16, 18))
    lab = sheet.copy()
    draw = ImageDraw.Draw(lab)
    font = None
    for fp in (
        "/usr/share/fonts/truetype/sand-box/google/Gothic A1/GothicA1-Medium.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    ):
        try:
            font = ImageFont.truetype(fp, 11)
            break
        except Exception:
            continue
    if font is None:
        font = ImageFont.load_default()
    for i, p in enumerate(paths):
        r, c = divmod(i, cols)
        x = pad + c * (thumb_w + pad)
        y = pad + r * (th + pad + label_h)
        with Image.open(p) as im:
            im = im.convert("RGB").resize((thumb_w, th), Image.BILINEAR)
            sheet.paste(im, (x, y))
            lab.paste(im, (x, y))
        n = shots[i]["n"] if i < len(shots) else i + 1
        t = hms(shots[i]["start"]) if i < len(shots) else ""
        draw.rectangle([x, y + th, x + thumb_w, y + th + label_h], fill=(8, 8, 10))
        draw.text((x + 3, y + th + 1), f"{n}  {t}", fill=(230, 230, 230), font=font)
    if not dest.exists() or force:
        sheet.save(dest, quality=82, optimize=True)
    if not labeled.exists() or force:
        lab.save(labeled, quality=82, optimize=True)
    # 미리보기(뷰어 임베드용)
    preview = out / "contact_preview.jpg"
    max_w = 1400
    if sheet.width > max_w:
        ratio = max_w / sheet.width
        sheet.resize((max_w, int(sheet.height * ratio)), Image.BILINEAR).save(preview, quality=70, optimize=True)
    else:
        sheet.save(preview, quality=70, optimize=True)
    return "contact.jpg"


def _random_alignment(cuts, duration, n_beats, tol, trials=200):
    import random
    if duration <= 0 or not cuts:
        return 0.0
    # 박이 고르다고 가정한 기댓값이 아니라, 실제 박 개수와 같은 밀도
    rng = random.Random(42)
    dens = n_beats / duration
    # 이론값: 한 컷이  toler 안에 박을 만날 확률 ≈ 1 - exp(-2*tol*dens) 에 가깝지만
    # 기존 분석과 맞추려고 무작위 컷으로 시뮬한다. 박은 균등 배치.
    beats = [i / dens for i in range(n_beats)] if dens else []
    fracs = []
    n = len(cuts)
    for _ in range(trials):
        fake = [rng.random() * duration for _ in range(n)]
        hit = 0
        j0 = 0
        sb = beats
        for c in sorted(fake):
            # 선형 탐색 가속
            while j0 < len(sb) and sb[j0] < c - tol:
                j0 += 1
            j = j0
            ok = False
            while j < len(sb) and sb[j] <= c + tol:
                ok = True
                break
            if ok:
                hit += 1
        fracs.append(hit / n if n else 0)
    return statistics.mean(fracs) if fracs else 0.0


def analyze_audio(out: Path, shots: list[dict], force: bool = False) -> dict:
    dest = out / "audio_analysis.json"
    existing = load_json(dest) if dest.exists() else None
    wav = extract_audio(out, force=False)
    need_librosa = force or not existing or "global_bpm" not in (existing or {})
    data = dict(existing or {})

    if need_librosa:
        import librosa
        import numpy as np

        y, sr = librosa.load(str(wav), sr=22050, mono=True)
        duration = float(librosa.get_duration(y=y, sr=sr))
        tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
        # librosa 0.10+ 는 tempo 가 배열일 수 있음
        if hasattr(tempo, "__len__") and not isinstance(tempo, (float, int, str)):
            tempo = float(tempo[0]) if len(tempo) else 0.0
        else:
            tempo = float(tempo)
        beat_times = librosa.frames_to_time(beat_frames, sr=sr).tolist()
        ibi = [beat_times[i] - beat_times[i - 1] for i in range(1, len(beat_times))]
        # 15초 에너지
        hop = int(sr * 15)
        energy = []
        local_bpm = []
        t = 0.0
        while t < duration - 1e-6:
            t1 = min(t + 15.0, duration)
            a, b = int(t * sr), max(int(t1 * sr), int(t * sr) + 1)
            seg = y[a:b]
            amp = float(np.mean(np.abs(seg))) if len(seg) else 0.0
            # 이 칸의 박
            beats_bin = [bt for bt in beat_times if t <= bt < t1]
            n_b = len(beats_bin)
            bpm = (n_b / (t1 - t) * 60.0) if t1 > t else 0.0
            energy.append({"t0": t, "t1": t1, "amp": amp, "bpm": bpm, "n_beats": n_b})
            local_bpm.append({"t0": t, "t1": t1, "bpm": bpm, "amp": amp, "n_beats": n_b})
            t += 15.0
        cuts = [s["start"] for s in shots if s["start"] > 0.01]
        alignment = {}
        for tol in (0.05, 0.08, 0.10, 0.12, 0.15):
            hit = 0
            bt = beat_times
            j0 = 0
            for c in cuts:
                while j0 < len(bt) and bt[j0] < c - tol:
                    j0 += 1
                ok = False
                j = j0
                while j < len(bt) and bt[j] <= c + tol:
                    ok = True
                    break
                if ok:
                    hit += 1
            frac = hit / len(cuts) if cuts else 0.0
            rand = _random_alignment(cuts, duration, len(beat_times), tol)
            alignment[str(tol)] = {
                "count": hit,
                "frac": frac,
                "n_cuts": len(cuts),
                "random_frac": rand,
            }
        data.update({
            "sr": sr,
            "duration": duration,
            "global_bpm": tempo,
            "n_beats": len(beat_times),
            "median_ibi": statistics.median(ibi) if ibi else 0,
            "local_bpm_15s": local_bpm,
            "alignment": alignment,
            "beats": beat_times,
            "energy_15s": energy,
            "bpm_note": "대사·효과음이 섞인 트랙의 BPM은 추정치예요. 칸마다 값이 크게 흔들리면 음악 템포로 보기 어려워요.",
        })

    # 라우드니스는 항상 보강
    if force or "loudness" not in data:
        p = run(
            [
                "ffmpeg", "-nostats", "-i", str(wav),
                "-filter_complex", "ebur128=peak=true",
                "-f", "null", "-",
            ],
            timeout=180,
        )
        log = (p.stderr or "") + (p.stdout or "")
        loud = {}
        # 요약 블록의 마지막 Integrated 값을 쓴다
        integ = re.findall(r"I:\s+(-?\d+(?:\.\d+)?)\s+LUFS", log)
        lra = re.findall(r"LRA:\s+(-?\d+(?:\.\d+)?)\s+LU", log)
        peak = re.findall(r"Peak:\s+(-?\d+(?:\.\d+)?)\s+dBFS", log)
        thresh = re.findall(r"Threshold:\s+(-?\d+(?:\.\d+)?)\s+LUFS", log)
        if integ:
            loud["integrated_lufs"] = float(integ[-1])
        if lra:
            loud["lra"] = float(lra[-1])
        if peak:
            loud["true_peak_dbfs"] = float(peak[-1])
        if thresh:
            loud["threshold_lufs"] = float(thresh[-1])
        loud["raw_tail"] = "\n".join(log.strip().splitlines()[-20:])
        data["loudness"] = loud

    # 기존 파일에 random_frac 이 없으면 계산만 덧붙인다
    if data.get("alignment") and shots:
        duration = float(data.get("duration") or 0)
        n_beats = int(data.get("n_beats") or 0)
        cuts = [s["start"] for s in shots if s["start"] > 0.01]
        for k, v in list(data["alignment"].items()):
            if "random_frac" not in v:
                try:
                    tol = float(k)
                except ValueError:
                    continue
                v["random_frac"] = _random_alignment(cuts, duration, n_beats, tol)
    save_json(dest, data)
    return data


def build_manifest(out: Path, video_id: str, extra: dict) -> dict:
    info = load_json(out / "video.info.json", {}) or {}
    probe = load_json(out / "ffprobe.json", {}) or {}
    vstream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    astream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "audio"), {})
    manifest = {
        "video_id": video_id,
        "url": info.get("webpage_url") or watch_url(video_id),
        "read_at": today_kst(),
        "files": sorted(p.name for p in out.iterdir() if p.is_file()),
        "dirs": sorted(p.name for p in out.iterdir() if p.is_dir()),
        "media": {
            "width": vstream.get("width"),
            "height": vstream.get("height"),
            "fps": fps_from(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate")),
            "duration": float(probe.get("format", {}).get("duration") or info.get("duration") or 0),
            "vcodec": vstream.get("codec_name"),
            "acodec": astream.get("codec_name"),
            "sample_rate": int(astream["sample_rate"]) if astream.get("sample_rate") else None,
            "channels": astream.get("channels"),
            "size_bytes": int(probe.get("format", {}).get("size") or 0),
        },
        **extra,
    }
    save_json(out / "read_manifest.json", manifest)
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(description="reversevideo 1단계: 영상을 읽고 측정해요.")
    ap.add_argument("source", help="유튜브 주소 또는 영상 아이디")
    ap.add_argument("--out", required=True, help="작업 폴더")
    ap.add_argument("--from", dest="from_dir", default="", help="이미 받아 둔 폴더(재사용)")
    ap.add_argument("--force", action="store_true", help="측정 파일을 다시 만들어요")
    args = ap.parse_args(argv)

    video_id = parse_video_id(args.source)
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    url = watch_url(video_id)

    reused = {}
    if args.from_dir:
        reused = reuse_from(Path(args.from_dir), out)
        print(f"기존 파일을 재사용했어요: {len(reused)}개 ({args.from_dir})")

    print("1) 영상·메타데이터를 확인해요…")
    if not (out / "video.mp4").exists() or not (out / "video.info.json").exists():
        download_video(url, out, force=args.force)
    else:
        print("   video.mp4 / info.json 이 있어 받기를 건너뛰었어요.")

    print("2) 한국어 자막을 받아요…")
    sub = download_subs(url, out)
    if sub.get("skipped"):
        print(f"   자막 파일이 이미 있어요: {sub.get('files')}")
    elif not sub.get("ok"):
        print("   자막을 받지 못했어요. 영상만으로 진행해요.")
        if sub.get("error"):
            print(sub["error"][-400:])

    print("3) ffprobe·썸네일·자막 정리를 해요…")
    ffprobe(out)
    thumb = ensure_thumbnail(out)
    subs_meta = transcribe_subs(out)

    print("4) 컷을 나누어요…")
    scenes = detect_scenes(out, force=args.force)
    shots = load_shots(out)
    print(f"   샷 {scenes.get('n_scenes')}개, 중앙값 {scenes.get('median'):.2f}초 ({scenes.get('detector')})")

    print("5) 샷 가운데 프레임과 훅 프레임을 뽑아요…")
    frame_names = extract_frames(out, shots, force=args.force)
    hook = extract_hook_frames(out, force=args.force)

    print("6) 밝기와 콘택트 시트를 만들어요…")
    tone = measure_tone(out, shots, frame_names, force=args.force)
    contact = contact_sheet(out, frame_names, shots, force=args.force)

    print("7) BPM·라우드니스를 재요…")
    audio = analyze_audio(out, shots, force=args.force)

    extra = {
        "reused": reused,
        "subtitles": subs_meta,
        "thumbnail": thumb,
        "hook_frames": hook,
        "contact": contact,
        "n_frames": len(frame_names),
        "n_shots": len(shots),
        "audio_bpm": audio.get("global_bpm"),
        "loudness": audio.get("loudness"),
    }
    manifest = build_manifest(out, video_id, extra)
    print(f"읽기 끝. 작업 폴더: {out}")
    print(f"샷 {manifest['n_shots']} / 길이 {manifest['media']['duration']:.1f}초 / 자막 {subs_meta['kind']}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"읽기에 실패했어요: {e}", file=sys.stderr)
        sys.exit(1)
