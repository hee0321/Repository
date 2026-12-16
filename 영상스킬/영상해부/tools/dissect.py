#!/usr/bin/env python3
"""2단계 해부: 측정값으로 6칸 report.json 초안을 채운다. 추정은 추정이라고 표시한다."""
from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    claim,
    fmt_kst,
    fps_from,
    hms,
    load_json,
    save_json,
    source_names,
    to_kst,
    today_kst,
    watch_url,
)


def ev(*ids):
    return list(ids)


def pct(xs, p):
    if not xs:
        return 0
    xs = sorted(xs)
    k = (len(xs) - 1) * p / 100.0
    import math
    f, c = math.floor(k), math.ceil(k)
    if f == c:
        return xs[int(k)]
    return xs[f] * (c - k) + xs[c] * (k - f)


def tone_bins(shots, width=30):
    if not shots:
        return []
    duration = max(s.get("mid", 0) for s in shots) + 1
    # 더 정확히는 원본 duration을 밖에서 넘긴다
    return shots  # placeholder, replaced below


def bin_tone(tone_shots, duration, width=30):
    bins = []
    t = 0.0
    while t < duration - 1e-6:
        t1 = min(t + width, duration)
        xs = [s for s in tone_shots if t <= s.get("mid", 0) < t1]
        if xs:
            bins.append({
                "t0": round(t, 3),
                "t1": round(t1, 3),
                "n": len(xs),
                "mean_luma": round(statistics.mean(s["luma"] for s in xs), 2),
                "mean_rb": round(statistics.mean(s["rb_diff"] for s in xs), 2),
                "mean_sat": round(statistics.mean(s.get("sat", 0) for s in xs), 4),
            })
        else:
            bins.append({"t0": round(t, 3), "t1": round(t1, 3), "n": 0,
                         "mean_luma": None, "mean_rb": None, "mean_sat": None})
        t += width
    return bins


def auto_skeleton(duration, scenes, tone_shots, heatmap, energy):
    """이야기 이름은 붙이지 않고, 훅·전개·절정·엔딩만 시간으로 가른다."""
    blocks = []
    # 훅: 첫 8초 또는 첫 3샷 중 긴 쪽, 최대 15초
    hook_end = min(15.0, max(8.0, 0))
    if scenes:
        third = scenes[min(2, len(scenes) - 1)]["end"]
        hook_end = min(15.0, max(8.0, third))
    # 엔딩: 마지막 긴 샷이 4초 넘으면 그 시작, 아니면 마지막 12초
    end_start = max(0.0, duration - 12.0)
    longest = max(scenes, key=lambda s: s["dur"], default=None) if scenes else None
    if longest and longest["dur"] >= 4 and longest["start"] >= duration * 0.8:
        end_start = longest["start"]

    # 절정 후보: 히트맵 최고, 없으면 에너지 최고
    climax_t = None
    climax_w = 20.0
    if heatmap:
        best = max(heatmap, key=lambda h: h.get("value") or 0)
        climax_t = (best.get("start_time", 0) + best.get("end_time", 0)) / 2.0
        climax_w = max(15.0, (best.get("end_time", 0) - best.get("start_time", 0)) * 3)
    elif energy:
        best = max(energy, key=lambda e: e.get("amp") or 0)
        climax_t = (best["t0"] + best["t1"]) / 2.0

    # 어두운 페이드(루마 < 8)는 구간 경계 후보
    fades = [s["mid"] for s in tone_shots if s.get("luma", 99) < 8]
    # 루마가 크게 바뀌는 30초 칸 경계
    tb = bin_tone(tone_shots, duration, 30)
    jumps = []
    for a, b in zip(tb, tb[1:]):
        if a["mean_luma"] is None or b["mean_luma"] is None:
            continue
        if abs(b["mean_luma"] - a["mean_luma"]) >= 25:
            jumps.append(b["t0"])

    cuts = [hook_end]
    for t in fades + jumps:
        if hook_end + 12 < t < end_start - 10:
            cuts.append(t)
    if climax_t and hook_end + 8 < climax_t < end_start:
        cuts.append(max(hook_end, climax_t - climax_w / 2))
        cuts.append(min(end_start, climax_t + climax_w / 2))
    cuts.append(end_start)
    cuts.append(duration)
    # 병합: 가까운 경계(10초 이내)를 합치고 시간 순
    cuts = sorted(set([round(c, 3) for c in cuts if 0 < c <= duration]))
    merged = [hook_end]
    for c in cuts:
        if c - merged[-1] >= 12 or abs(c - duration) < 0.2 or abs(c - end_start) < 0.2:
            merged.append(c)
    # unique monotone
    bounds = [0.0]
    for c in merged:
        if c - bounds[-1] >= 6:
            bounds.append(c)
    if bounds[-1] < duration - 0.5:
        bounds.append(duration)
    elif bounds[-1] < duration:
        bounds[-1] = duration

    def role_for(t0, t1, i, n):
        mid = (t0 + t1) / 2
        if i == 0:
            return "hook", "훅"
        if i == n - 1:
            return "ending", "엔딩"
        if climax_t is not None and t0 - 1 <= climax_t <= t1 + 1:
            return "climax", "절정"
        if i == n - 2 and n >= 4:
            return "release", "여운"
        return "develop", f"전개 {i}"

    n = len(bounds) - 1
    used_climax = False
    for i in range(n):
        t0, t1 = bounds[i], bounds[i + 1]
        role, name = role_for(t0, t1, i, n)
        if role == "climax":
            if used_climax:
                role, name = "develop", f"전개 {i}"
            else:
                used_climax = True
        blocks.append({
            "name": name,
            "role": role,
            "t0": round(t0, 3),
            "t1": round(t1, 3),
            "weight": round(t1 - t0, 3),
            "kind": "time-block",
            "status": "inferred",
        })
    # 절정이 없으면 히트맵/에너지 최고가 들어간 전개 블록을 절정으로
    if not used_climax and climax_t is not None:
        for b in blocks:
            if b["role"] == "develop" and b["t0"] <= climax_t <= b["t1"]:
                b["role"] = "climax"
                b["name"] = "절정"
                break
    return {
        "note": "시간 축만으로 가른 뼈대예요. 이야기 제목은 붙이지 않았어요. 에이전트가 콘택트 시트를 본 뒤 구간 이름을 내 말로 다듬어요.",
        "evidence": ["E2", "E3", "E6"],
        "blocks": blocks,
    }


def heatmap_peaks(heatmap, n=8):
    if not heatmap:
        return []
    ranked = sorted(heatmap, key=lambda h: -(h.get("value") or 0))
    out = []
    for h in ranked[:n]:
        out.append({
            "t0": h.get("start_time"),
            "t1": h.get("end_time"),
            "value": h.get("value"),
        })
    return out


def light_word(luma: float) -> str:
    if luma is None:
        return "알 수 없음"
    if luma < 40:
        return "매우 어두운"
    if luma < 80:
        return "어두운"
    if luma < 120:
        return "중간"
    if luma < 180:
        return "밝은"
    return "매우 밝은"


def temp_word(rb: float) -> str:
    if rb is None:
        return "알 수 없음"
    if rb <= -12:
        return "차가운 청록 기조"
    if rb < -4:
        return "조금 차가운 기조"
    if rb <= 4:
        return "중립에 가까운 기조"
    if rb < 12:
        return "조금 따뜻한 기조"
    return "따뜻한 기조"


def build_report(out: Path, analyst: str = "reversevideo") -> dict:
    info = load_json(out / "video.info.json", {}) or {}
    probe = load_json(out / "ffprobe.json", {}) or {}
    scenes = load_json(out / "scenes.json", {}) or {}
    shots = load_json(out / "scenes_shots.json", []) or []
    tone = load_json(out / "tone.json", {}) or {}
    audio = load_json(out / "audio_analysis.json", {}) or {}
    manifest = load_json(out / "read_manifest.json", {}) or {}
    video_id = manifest.get("video_id") or info.get("id") or out.name
    vstream = next((s for s in probe.get("streams", []) if s.get("codec_type") == "video"), {})
    duration = float(scenes.get("duration") or probe.get("format", {}).get("duration") or info.get("duration") or 0)
    fps = fps_from(vstream.get("avg_frame_rate") or vstream.get("r_frame_rate"))
    upload = to_kst(info.get("timestamp") or info.get("upload_date"))
    heatmap = info.get("heatmap") or []
    tags = info.get("tags") or []
    views = info.get("view_count")
    subs = info.get("channel_follower_count")
    likes = info.get("like_count")
    comments = info.get("comment_count")
    tone_shots = tone.get("shots") or []
    energy = audio.get("energy_15s") or audio.get("local_bpm_15s") or []
    loud = audio.get("loudness") or {}
    sub = (manifest.get("subtitles") or {})
    ratio = None
    if views is not None and subs:
        ratio = views / subs

    evidence = [
        {"id": "E1", "type": "file", "ref": "video.info.json", "note": "yt-dlp 메타데이터", "seen_at": today_kst()},
        {"id": "E2", "type": "file", "ref": "scenes.json", "note": "컷·페이싱 측정", "seen_at": today_kst()},
        {"id": "E3", "type": "file", "ref": "tone.json", "note": "샷 중간 프레임 밝기·색", "seen_at": today_kst()},
        {"id": "E4", "type": "file", "ref": "audio_analysis.json", "note": "BPM·에너지·라우드니스", "seen_at": today_kst()},
        {"id": "E5", "type": "file", "ref": "thumbnail.jpg", "note": "유튜브 썸네일", "seen_at": today_kst()},
        {"id": "E6", "type": "file", "ref": "contact_labeled.jpg", "note": "샷 콘택트 시트", "seen_at": today_kst()},
        {"id": "E7", "type": "file", "ref": "hook_frames", "note": "첫 3초 프레임", "seen_at": today_kst()},
        {"id": "E8", "type": "url", "ref": info.get("webpage_url") or watch_url(video_id), "note": "원본 주소", "seen_at": today_kst()},
        {"id": "E9", "type": "file", "ref": "transcript_ko.txt" if (out / "transcript_ko.txt").exists() else "read_manifest.json", "note": "자막·전사", "seen_at": today_kst()},
        {"id": "E10", "type": "file", "ref": "ffprobe.json", "note": "해상도·코덱·fps", "seen_at": today_kst()},
    ]

    # 훅 측정
    first = shots[0] if shots else None
    first3 = [s for s in tone_shots if s.get("mid", 99) <= 3.2]
    first3_luma = statistics.mean(s["luma"] for s in first3) if first3 else None
    hm_open = None
    if heatmap:
        early = [h for h in heatmap if (h.get("end_time") or 0) <= 30]
        hm_open = early[0] if early else heatmap[0]

    hook_claims = []
    if first:
        hook_claims.append(claim(
            f"첫 샷은 {first['start']:.2f}–{first['end']:.2f}초, 길이 {first['dur']:.2f}초예요. 전체 중앙값 {scenes.get('median', 0):.2f}초와 견주면 "
            + ("더 길어요." if first["dur"] > (scenes.get("median") or 0) else "비슷하거나 짧아요."),
            "observed", ev("E2"),
        ))
    if first3_luma is not None:
        hook_claims.append(claim(
            f"첫 3초 안 프레임의 평균 밝기는 {first3_luma:.1f}(0–255 루마)로, 영상 전체 평균 {tone.get('mean_luma', 0):.1f}보다 "
            + ("어두워요." if first3_luma < tone.get("mean_luma", 0) else "밝아요."),
            "observed", ev("E3", "E7"),
        ))
    if hm_open:
        hook_claims.append(claim(
            f"초반 히트맵(다시 보기) 첫 구간은 {hms(hm_open.get('start_time', 0))}–{hms(hm_open.get('end_time', 0))}, 값 {hm_open.get('value'):.2f}예요.",
            "observed", ev("E1"),
        ))
    hook_claims.append(claim(
        "첫 3초의 피사체(얼굴·장소·타이틀·글자)와 훅 공식은 숫자만으로는 알 수 없어요. hook_frames/ 와 썸네일을 직접 보고 적어야 해요.",
        "unknown", ev("E7", "E5"),
    ))

    # 구조
    n = scenes.get("n_scenes") or len(shots)
    struct_claims = [
        claim(
            f"컷 감지기: {scenes.get('detector', '?')}. 샷 {n}개, 평균 {scenes.get('mean', 0):.2f}초, 중앙값 {scenes.get('median', 0):.2f}초, 표준편차 {scenes.get('stdev', 0):.2f}초예요. 최소 {scenes.get('min', 0):.2f}초, 최대 {scenes.get('max', 0):.2f}초.",
            "observed", ev("E2"),
        ),
        claim(
            f"1초 미만 {scenes.get('lt1', 0)}샷, 2초 미만 {scenes.get('lt2', 0)}샷({(scenes.get('lt2', 0)/n*100) if n else 0:.0f}%), 4초 초과 {scenes.get('gt4', 0)}샷, 6초 초과 {scenes.get('gt6', 0)}샷이에요.",
            "observed", ev("E2"),
        ),
    ]
    if scenes.get("limit_note"):
        struct_claims.append(claim(scenes["limit_note"], "inferred", ev("E2")))
    longest = (scenes.get("longest") or [None])[0]
    if longest:
        struct_claims.append(claim(
            f"가장 긴 샷은 {hms(longest['start'])}–{hms(longest['end'])}의 {longest['dur']:.2f}초(샷 {longest['n']})예요.",
            "observed", ev("E2"),
        ))
    bins30 = scenes.get("pacing_30s") or []
    if bins30:
        rates = [(b[2] / max(1e-6, b[1] - b[0])) for b in bins30 if len(b) >= 3]
        # 마지막처럼 30초보다 짧은 칸(엔딩 카드)은 전편 속도 비교에서 뺀다
        full = [b for b in bins30 if len(b) >= 5 and b[4] and (b[1] - b[0]) >= 25]
        means = [b[4] for b in (full or [b for b in bins30 if len(b) >= 5 and b[4]])]
        if means:
            spread = max(means) - min(means)
            struct_claims.append(claim(
                f"30초 칸(짧은 마지막 칸은 제외)의 평균 샷 길이는 {min(means):.2f}–{max(means):.2f}초로, 칸 사이 차이가 {spread:.2f}초예요. "
                + ("전 편이 비슷한 속도로 잘린 편이에요." if spread < 0.9 else "구간에 따라 속도가 꽤 달라요."),
                "observed", ev("E2"),
            ))
        if rates:
            fast = max(bins30, key=lambda b: b[2])
            struct_claims.append(claim(
                f"30초 칸 가운데 컷이 가장 많은 구간은 {hms(fast[0])}–{hms(fast[1])}, 시작 컷 {fast[2]}개예요.",
                "observed", ev("E2"),
            ))

    # 시각
    visual_claims = []
    if tone:
        visual_claims.append(claim(
            f"샷 중간 프레임 기준 평균 루마 {tone.get('mean_luma', 0):.1f}, 중앙값 {tone.get('median_luma', 0):.1f}, 최소 {tone.get('min_luma', 0):.1f}, 최대 {tone.get('max_luma', 0):.1f}예요. 전체는 {light_word(tone.get('mean_luma'))} 편이에요.",
            "observed", ev("E3"),
        ))
        visual_claims.append(claim(
            f"평균 RGB는 R {tone.get('mean_R', 0):.1f}, G {tone.get('mean_G', 0):.1f}, B {tone.get('mean_B', 0):.1f}. R−B 평균 {tone.get('mean_rb_diff', 0):.1f}로 {temp_word(tone.get('mean_rb_diff'))}예요. 평균 채도 지표 {tone.get('mean_sat', 0):.2f}.",
            "observed", ev("E3"),
        ))
    tb = bin_tone(tone_shots, duration, 30)
    if tb:
        valid = [b for b in tb if b["mean_luma"] is not None]
        if valid:
            bright = max(valid, key=lambda b: b["mean_luma"])
            dark = min(valid, key=lambda b: b["mean_luma"])
            visual_claims.append(claim(
                f"30초 칸에서 가장 밝은 구간은 {hms(bright['t0'])}–{hms(bright['t1'])}(루마 {bright['mean_luma']}), 가장 어두운 구간은 {hms(dark['t0'])}–{hms(dark['t1'])}(루마 {dark['mean_luma']})예요.",
                "observed", ev("E3"),
            ))
            jumps = []
            for a, b in zip(valid, valid[1:]):
                if abs(b["mean_luma"] - a["mean_luma"]) >= 20:
                    jumps.append(f"{hms(b['t0'])} 근처 {a['mean_luma']:.0f}→{b['mean_luma']:.0f}")
            if jumps:
                visual_claims.append(claim(
                    "밝기가 크게 바뀌는 지점: " + ", ".join(jumps) + "예요.",
                    "observed", ev("E3"),
                ))
    visual_claims.append(claim(
        "화풍(실사·애니·3D), 배경과 인물의 밀도, 물·유리·입자 같은 질감은 콘택트 시트를 직접 보기 전에는 단정하지 않아요.",
        "unknown", ev("E6"),
    ))

    # 카메라
    camera_claims = [
        claim(
            f"화면은 {vstream.get('width')}×{vstream.get('height')}, 화면비 "
            + (f"{(vstream.get('width') or 0)/(vstream.get('height') or 1):.2f}" if vstream.get("height") else "?")
            + f", {fps:.3f} fps, 코덱 {vstream.get('codec_name') or '?'}예요.",
            "observed", ev("E10"),
        ),
        claim(
            f"자동 컷 감지로 샷 {n}개를 나눴어요. 전환이 하드컷인지 페이드인지는 중간 프레임만으로 전부 단정할 수 없어요. 루마 8 미만인 샷은 {sum(1 for s in tone_shots if s.get('luma', 99) < 8)}개예요(검정 페이드 후보).",
            "observed", ev("E2", "E3"),
        ),
        claim(
            "샷 크기(와이드·미디엄·클로즈·인서트)와 카메라 움직임, 한 공간을 같은 방향에서 나눠 찍었는지는 콘택트 시트와 필요하면 짧은 구간을 본 뒤에만 적어요.",
            "unknown", ev("E6"),
        ),
    ]

    # 사운드
    bpm = audio.get("global_bpm")
    local = audio.get("local_bpm_15s") or []
    sound_claims = []
    if bpm:
        bpms = [x.get("bpm") or 0 for x in local if x.get("bpm")]
        spread = (max(bpms) - min(bpms)) if bpms else 0
        sound_claims.append(claim(
            f"전 편 추정 BPM은 {float(bpm):.1f}, 박 {audio.get('n_beats', 0)}개, 박 간격 중앙값 {float(audio.get('median_ibi') or 0):.2f}초예요."
            + (f" 15초 칸 BPM은 {min(bpms):.0f}–{max(bpms):.0f}로 흔들림이 {spread:.0f}예요." if bpms else ""),
            "inferred" if spread > 40 else "observed",
            ev("E4"),
            note=audio.get("bpm_note") or "대사·효과음이 섞이면 BPM은 추정치예요.",
        ))
    align = audio.get("alignment") or {}
    if align:
        parts = []
        story_like = 0
        beat_like = 0
        for k in ("0.05", "0.08", "0.1", "0.10", "0.12"):
            if k not in align:
                continue
            a = align[k]
            rf = a.get("random_frac")
            parts.append(
                f"오차 {k}초일 때 컷이 박 근처인 비율 {a.get('frac', 0)*100:.1f}%"
                + (f"(무작위 {rf*100:.1f}%)" if rf is not None else "")
            )
            if rf is not None:
                if a["frac"] + 0.03 < rf:
                    story_like += 1
                elif a["frac"] > rf + 0.05:
                    beat_like += 1
        if parts:
            verdict = "컷이 박에 붙는 비율이 무작위와 비슷하거나 낮아, 음악 박자보다 이야기·말 순서에 맞춰 잘랐을 가능성이 있어요."
            st = "inferred"
            if beat_like >= 2 and story_like == 0:
                verdict = "컷이 박에 붙는 비율이 무작위보다 높아, 음악 박자에 맞춰 잘랐을 가능성이 있어요."
            sound_claims.append(claim(" ".join(parts) + " " + verdict, st, ev("E4", "E2")))
    if loud:
        bits = []
        if "integrated_lufs" in loud:
            bits.append(f"통합 라우드니스 {loud['integrated_lufs']:.1f} LUFS")
        if "lra" in loud:
            bits.append(f"LRA {loud['lra']:.1f} LU")
        if "true_peak_dbfs" in loud:
            bits.append(f"트루 피크 {loud['true_peak_dbfs']:.1f} dBFS")
        if bits:
            sound_claims.append(claim("오디오 " + ", ".join(bits) + "예요.", "observed", ev("E4")))
    if energy:
        hi = max(energy, key=lambda e: e.get("amp") or 0)
        lo = min(energy, key=lambda e: e.get("amp") if e.get("amp") is not None else 9)
        sound_claims.append(claim(
            f"15초 칸 평균 진폭이 가장 큰 구간은 {hms(hi['t0'])}–{hms(hi['t1'])}({hi.get('amp'):.3f}), 가장 작은 구간은 {hms(lo['t0'])}–{hms(lo['t1'])}({lo.get('amp'):.3f})예요.",
            "observed", ev("E4"),
        ))
    sound_claims.append(claim(
        "장르, 보컬 유무, 원곡 크레딧, 가사·대사 주제는 자동 측정만으로는 단정하지 않아요. 설명란과 전사를 읽고, 필요하면 소리를 들어 본 뒤에 적어요.",
        "unknown", ev("E1", "E9"),
    ))

    # 패키징
    pack_claims = [
        claim(f"제목: {info.get('title') or '(없음)'}", "observed", ev("E1")),
        claim(
            f"채널 {info.get('channel') or info.get('uploader') or '?'} ({info.get('uploader_id') or ''}), 구독자 {subs if subs is not None else '모름'}명.",
            "observed" if (info.get("channel") or subs is not None) else "unknown",
            ev("E1"),
        ),
        claim(
            f"길이 {hms(duration)} ({duration:.3f}초). 업로드 {fmt_kst(upload) or (info.get('upload_date') or '모름')}. 카테고리 {', '.join(info.get('categories') or []) or '없음'}.",
            "observed", ev("E1", "E10"),
        ),
    ]
    perf = f"조회수 {views:,}회" if isinstance(views, int) else "조회수 모름"
    if likes is None:
        perf += ", 좋아요는 공개되지 않았거나 메타에 없어요"
    else:
        perf += f", 좋아요 {likes:,}"
    if comments is not None:
        perf += f", 댓글 {comments:,}"
    if ratio is not None:
        perf += f", 조회/구독 비 {ratio:.1f}배"
    pack_claims.append(claim(perf + "예요.", "observed" if views is not None else "unknown", ev("E1")))
    if tags:
        pack_claims.append(claim(f"태그 {len(tags)}개: {', '.join(tags[:40])}" + ("…" if len(tags) > 40 else "") + ".", "observed", ev("E1")))
    desc = (info.get("description") or "").strip()
    if desc:
        pack_claims.append(claim("설명란이 있어요. 전문은 video.info.json 과 해부 화면에 두었어요.", "observed", ev("E1")))
    else:
        pack_claims.append(claim("설명란이 비어 있어요.", "observed", ev("E1")))
    if info.get("chapters"):
        pack_claims.append(claim(f"챕터 {len(info['chapters'])}개가 있어요.", "observed", ev("E1")))
    else:
        pack_claims.append(claim("챕터는 없어요.", "observed", ev("E1")))
    peaks = heatmap_peaks(heatmap, 6)
    if peaks:
        pack_claims.append(claim(
            "히트맵에서 다시 보기가 높은 구간: "
            + ", ".join(f"{hms(p['t0'])}–{hms(p['t1'])}({p['value']:.2f})" for p in peaks)
            + "예요.",
            "observed", ev("E1"),
        ))
    pack_claims.append(claim(
        "썸네일의 글자·색·구도 훅은 파일을 직접 보기 전에는 적지 않아요.",
        "unknown", ev("E5"),
    ))
    pack_claims.append(claim(
        f"자막 트랙: {sub.get('kind', '모름')}. 자동 자막 선언 {bool(sub.get('auto_declared'))}, 수동 자막 선언 {bool(sub.get('manual_declared'))}, 큐 {sub.get('cue_count', 0)}개.",
        "observed", ev("E9"),
    ))

    unknowns = [
        {"question": "첫 3초 훅의 피사체와 글자 공식은 무엇인가?", "why": "자동 측정은 밝기와 샷 길이만 재요.", "next": "hook_frames/ 와 썸네일을 직접 보고 적어요."},
        {"question": "샷 크기·카메라 움직임·커버리지 패턴은 어떻게 되어 있는가?", "why": "중간 프레임만 뽑았고 분류 모델은 쓰지 않아요.", "next": "contact_labeled.jpg 를 구간별로 보고 와이드·미디엄·클로즈·인서트를 세어요."},
        {"question": "화면 안 자막은 구운 자막인가, 유튜브 자막인가?", "why": "파일 자막과 화면 글자는 별개예요.", "next": "훅·중간·엔딩 프레임에서 글자 위치를 확인해요."},
        {"question": "원곡·효과음·보이스의 크레딧과 장르는 무엇인가?", "why": "설명란에 없을 수 있고 BPM만으로는 장르를 단정할 수 없어요.", "next": "설명란·카드·소리를 확인하되, 없는 크레딧은 지어내지 않아요."},
    ]
    if likes is None:
        unknowns.append({"question": "좋아요 수는 얼마인가?", "why": "info.json 에 like_count 가 없어요.", "next": "공개되지 않았다면 모름으로 남겨 둬요."})

    skeleton = auto_skeleton(duration, shots, tone_shots, heatmap, energy)

    one_line = (
        f"{info.get('channel') or '채널 미상'}의 「{info.get('title') or video_id}」 "
        f"({hms(duration)}, 샷 {n}개·중앙값 {scenes.get('median', 0):.2f}초)"
    )
    if views is not None and subs:
        one_line += f", 조회 {views:,} / 구독 {subs:,} (약 {ratio:.1f}배)"

    names = source_names({
        "title": info.get("title"),
        "channel": info.get("channel"),
        "uploader": info.get("uploader"),
        "uploader_id": info.get("uploader_id"),
    }, tags)

    report = {
        "schema": "rv/report@1",
        "meta": {
            "target": {
                "id": video_id,
                "name": info.get("title") or video_id,
                "kind": "youtube-video",
                "url": info.get("webpage_url") or watch_url(video_id),
                "channel": info.get("channel") or info.get("uploader") or "",
                "channel_id": info.get("channel_id") or "",
                "uploader_id": info.get("uploader_id") or "",
                "relation": "third-party",
            },
            "analyzed_at": today_kst(),
            "analyst": analyst,
            "scope": "공개된 영상 파일과 메타데이터, 자막, 자동 컷·프레임·오디오 측정까지. 로그인·비공개 자료는 보지 않음. 화풍·카메라·훅의 내용 설명은 아직 사람이 프레임을 보기 전일 수 있음.",
            "method": [
                "yt-dlp", "ffprobe",
                scenes.get("detector") or "scene-detect",
                "librosa-beat", "ffmpeg-ebur128",
                "mid-frame-luma",
            ],
            "one_line": one_line,
            "media": {
                "width": vstream.get("width"),
                "height": vstream.get("height"),
                "fps": fps,
                "duration": duration,
                "vcodec": vstream.get("codec_name"),
                "acodec": next((s.get("codec_name") for s in probe.get("streams", []) if s.get("codec_type") == "audio"), None),
                "video_file": "video.mp4",
                "subtitle_kind": sub.get("kind") or "none",
            },
            "performance": {
                "view_count": views,
                "like_count": likes,
                "comment_count": comments,
                "subscribers": subs,
                "views_per_sub": ratio,
                "uploaded_kst": fmt_kst(upload),
            },
            "source_names": names,
        },
        "evidence": evidence,
        "measurements": {
            "scenes": {k: scenes[k] for k in scenes if k not in {"pacing_15s", "pacing_30s", "longest", "shortest"} or True},
            "tone_summary": {k: tone[k] for k in tone if k != "shots"},
            "tone_curve": [{"t": s.get("mid"), "luma": s.get("luma"), "rb": s.get("rb_diff"), "sat": s.get("sat"), "n": s.get("n")} for s in tone_shots],
            "tone_bins_30s": tb,
            "audio": {
                "global_bpm": audio.get("global_bpm"),
                "n_beats": audio.get("n_beats"),
                "median_ibi": audio.get("median_ibi"),
                "alignment": audio.get("alignment"),
                "loudness": {k: v for k, v in loud.items() if k != "raw_tail"},
                "energy_15s": energy,
                "local_bpm_15s": [{"t0": x.get("t0"), "t1": x.get("t1"), "bpm": x.get("bpm")} for x in local],
            },
            "heatmap": heatmap,
            "heatmap_peaks": peaks,
        },
        "skeleton": skeleton,
        "sections": {
            "hook": {
                "first_seconds": 3,
                "first_shot": first,
                "claims": hook_claims,
            },
            "structure": {
                "claims": struct_claims,
            },
            "visual": {
                "claims": visual_claims,
            },
            "camera": {
                "claims": camera_claims,
            },
            "sound": {
                "claims": sound_claims,
            },
            "packaging": {
                "title": info.get("title") or "",
                "description": desc,
                "tags": tags,
                "thumbnail": "thumbnail.jpg" if (out / "thumbnail.jpg").exists() else None,
                "claims": pack_claims,
            },
        },
        "unknowns": unknowns,
        "my_version": None,
    }
    # measurements.scenes 가 너무 커지지 않게 pacing 은 유지 (뷰어에 필요)
    return report


def write_source_bundle(out: Path, report: dict) -> None:
    info_title = report["meta"]["target"]["name"]
    desc = report["sections"]["packaging"].get("description") or ""
    tags = report["sections"]["packaging"].get("tags") or []
    lines = [info_title, desc, *tags]
    trans = out / "transcript_ko.txt"
    if trans.exists():
        for row in trans.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = row.split("\t", 2)
            lines.append(parts[-1] if parts else row)
    (out / "source_text.txt").write_text("\n".join(l for l in lines if str(l).strip()) + "\n", encoding="utf-8")
    save_json(out / "source_names.json", {
        "names": report["meta"].get("source_names") or [],
        "channel": report["meta"]["target"].get("channel"),
        "title": info_title,
        "url": report["meta"]["target"].get("url"),
    })


def write_markdown(out: Path, report: dict) -> None:
    m = report["meta"]
    t = m["target"]
    lines = [
        f"# 영상 해부: 「{t['name']}」",
        "",
        f"- 원본: {t['url']}",
        f"- 분석일: {m['analyzed_at']} (한국 시간)",
        f"- 한 줄: {m.get('one_line')}",
        "",
        "> 구조·화풍·기법만 배워요. 이야기, 인물, 고유 디자인, 대사·문구, 음악은 베끼지 않아요.",
        "",
    ]
    labels = {
        "hook": "1. 훅",
        "structure": "2. 구조와 페이싱",
        "visual": "3. 화풍과 빛",
        "camera": "4. 카메라와 커버리지",
        "sound": "5. 소리·음악·편집 동기",
        "packaging": "6. 패키징(제목·썸네일·태그·성과)",
    }
    for key, title in labels.items():
        sec = report["sections"][key]
        lines.append(f"## {title}")
        lines.append("")
        for c in sec.get("claims") or []:
            st = {"observed": "관찰", "inferred": "추정", "unknown": "모름"}.get(c.get("status"), c.get("status"))
            evs = ", ".join(c.get("evidence") or [])
            lines.append(f"- **[{st}]** {c['text']}" + (f" ({evs})" if evs else ""))
        lines.append("")
    lines += ["## 모르는 것", ""]
    for u in report.get("unknowns") or []:
        lines.append(f"- {u['question']} — {u.get('why','')} / 다음: {u.get('next','')}")
    lines += ["", "## 근거 파일", ""]
    for e in report.get("evidence") or []:
        lines.append(f"- {e['id']}: {e['ref']} — {e.get('note','')}")
    lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description="reversevideo 2단계: 6칸 해부 초안을 만들어요.")
    ap.add_argument("--dir", required=True, help="1단계 작업 폴더")
    ap.add_argument("--out", default="", help="report.json 경로(기본은 작업 폴더)")
    ap.add_argument("--analyst", default="reversevideo")
    args = ap.parse_args(argv)
    out = Path(args.dir).resolve()
    report = build_report(out, analyst=args.analyst)
    dest = Path(args.out).resolve() if args.out else out / "report.json"
    save_json(dest, report)
    write_source_bundle(out, report)
    write_markdown(out, report)
    n_claims = sum(len(report["sections"][k].get("claims") or []) for k in report["sections"])
    print(f"해부 초안: {dest}")
    print(f"칸 6개, 주장 {n_claims}개, 모르는 것 {len(report.get('unknowns') or [])}개")
    print("화풍·훅 피사체·커버리지는 아직 모름으로 두었어요. 콘택트 시트와 훅 프레임을 보고 채워 주세요.")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        print(f"해부에 실패했어요: {e}", file=sys.stderr)
        sys.exit(1)
