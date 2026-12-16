#!/usr/bin/env python3
"""report.json 과 측정 파일을 한 장의 report.html 로 만든다. 인터넷 없이 열린다."""
from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_json  # noqa: E402

TEMPLATE = Path(__file__).resolve().parent.parent / "viewer" / "template.html"
MAX_EMBED = 900_000


def data_uri(path: Path) -> str | None:
    if not path.exists() or not path.is_file():
        return None
    if path.stat().st_size > MAX_EMBED:
        return None
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def safe_json(obj) -> str:
    return json.dumps(obj, ensure_ascii=False).replace("<", "\\u003c").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def collect_assets(out: Path) -> dict:
    assets = {}
    for key, name in (
        ("thumbnail", "thumbnail.jpg"),
        ("contact_preview", "contact_preview.jpg"),
        ("contact", "contact.jpg"),
        ("contact_labeled", "contact_labeled.jpg"),
    ):
        p = out / name
        uri = data_uri(p)
        if uri:
            assets[key] = uri
        elif p.exists():
            assets[key] = name  # 같은 폴더 상대 경로
    hooks = []
    hf = out / "hook_frames"
    if hf.is_dir():
        for p in sorted(hf.glob("*.jpg"))[:6]:
            uri = data_uri(p) or f"hook_frames/{p.name}"
            hooks.append({"name": p.name, "src": uri})
    assets["hooks"] = hooks
    return assets


def build(report_path: Path, out_html: Path | None, plan_path: Path | None, overlap_path: Path | None):
    report_path = report_path.resolve()
    work = report_path.parent
    report = load_json(report_path)
    if not report:
        raise RuntimeError("report.json 을 읽지 못했어요.")
    plan = load_json(plan_path) if plan_path and Path(plan_path).exists() else None
    overlap = load_json(overlap_path) if overlap_path and Path(overlap_path).exists() else None
    assets = collect_assets(work)
    data = {"report": report, "plan": plan, "overlap": overlap, "assets": assets}
    tpl = TEMPLATE.read_text(encoding="utf-8")
    html = tpl.replace("/*__RV_DATA__*/", "window.__RV__ = " + safe_json(data) + ";")
    dest = out_html.resolve() if out_html else work / "report.html"
    dest.write_text(html, encoding="utf-8")
    return dest


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("report")
    ap.add_argument("--out", default="")
    ap.add_argument("--plan", default="")
    ap.add_argument("--overlap", default="")
    args = ap.parse_args(argv)
    dest = build(
        Path(args.report),
        Path(args.out) if args.out else None,
        Path(args.plan) if args.plan else None,
        Path(args.overlap) if args.overlap else None,
    )
    print(f"해부 화면: {dest}")
    print("브라우저로 이 파일을 열면 돼요.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
