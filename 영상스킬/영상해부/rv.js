#!/usr/bin/env node
// reversevideo CLI.
//   node rv.js <youtube-url> [--out DIR] [--from DIR] [--force] [--duration 180]
//   node rv.js plan <report.json> [--out my-plan.json] [--duration 180]
//   node rv.js overlap <my-plan.json> --source <작업폴더>
//   node rv.js view <report.json> [--plan my-plan.json] [--overlap overlap.json]
//   node rv.js check <report.json> [--dissect-only]
"use strict";

const { spawnSync } = require("node:child_process");
const fs = require("node:fs");
const path = require("node:path");

const HERE = __dirname;
const TOOLS = path.join(HERE, "tools");
const PY = process.env.REVERSEVIDEO_PYTHON || "python3";

function py(script, args, opts = {}) {
  const cmd = [path.join(TOOLS, script), ...args];
  const r = spawnSync(PY, cmd, {
    stdio: "inherit",
    cwd: opts.cwd || process.cwd(),
    env: process.env,
  });
  if (r.error) {
    console.error(`실행하지 못했어요: ${r.error.message}`);
    process.exit(1);
  }
  return r.status ?? 1;
}

function usage(code = 2) {
  console.log(`사용:
  node rv.js <유튜브주소> [--out 폴더] [--from 기존폴더] [--force] [--duration 초]
      1–2단계(읽기·해부)를 자동으로 하고 report.json 과 report.html 을 만들어요.
      --from 이 있으면 이미 받아 둔 영상·컷·프레임을 재사용해요.

  node rv.js plan <report.json> [--out my-plan.json] [--duration 초]
      3단계: 배운 구조만 담은 빈 오리지널 계획 템플릿을 만들어요.

  node rv.js overlap <my-plan.json> --source <작업폴더> [--words 5]
      4단계: 내 계획이 원본 제목·설명·자막·이름과 겹치는지 봐요.

  node rv.js view <report.json> [--plan my-plan.json] [--overlap overlap.json] [--out report.html]
      해부 화면 HTML 을 다시 만들어요.

  node rv.js check <report.json> [--dissect-only]
      report.json 규칙을 검사해요.`);
  process.exit(code);
}

function videoId(src) {
  const s = String(src || "").trim();
  if (/^[A-Za-z0-9_-]{11}$/.test(s)) return s;
  let m = s.match(/youtu\.be\/([A-Za-z0-9_-]{11})/);
  if (m) return m[1];
  m = s.match(/[?&]v=([A-Za-z0-9_-]{11})/);
  if (m) return m[1];
  m = s.match(/\/(shorts|embed|live|v)\/([A-Za-z0-9_-]{11})/);
  if (m) return m[2];
  return null;
}

function parseArgs(argv) {
  const o = { _: [] };
  for (let i = 0; i < argv.length; i++) {
    const a = argv[i];
    if (a === "--help" || a === "-h") o.help = true;
    else if (a === "--force") o.force = true;
    else if (a === "--dissect-only") o.dissectOnly = true;
    else if (a.startsWith("--") && a.includes("=")) {
      const [k, ...rest] = a.slice(2).split("=");
      o[k] = rest.join("=");
    } else if (a.startsWith("--")) {
      const k = a.slice(2);
      const nxt = argv[i + 1];
      if (!nxt || nxt.startsWith("--")) o[k] = true;
      else { o[k] = nxt; i++; }
    } else o._.push(a);
  }
  return o;
}

function cmdRead(o) {
  const src = o._[0];
  const id = videoId(src);
  if (!id) {
    console.error("유튜브 주소나 11자리 영상 아이디를 주세요.");
    usage(2);
  }
  const out = path.resolve(o.out || path.join(HERE, "work", id));
  fs.mkdirSync(out, { recursive: true });
  const readArgs = [src, "--out", out];
  if (o.from) readArgs.push("--from", path.resolve(o.from));
  if (o.force) readArgs.push("--force");
  console.log(`작업 폴더: ${out}`);
  const a = py("read.py", readArgs);
  if (a !== 0) process.exit(a);
  const b = py("dissect.py", ["--dir", out]);
  if (b !== 0) process.exit(b);
  const c = py("check_report.py", [path.join(out, "report.json"), "--dissect-only"]);
  if (c !== 0) process.exit(c);
  const d = py("build_view.py", [path.join(out, "report.json"), "--out", path.join(out, "report.html")]);
  if (d !== 0) process.exit(d);
  // 빈 계획 템플릿도 함께 둠 (이야기 비움)
  const planArgs = [path.join(out, "report.json"), "--out", path.join(out, "my-plan.json")];
  if (o.duration) planArgs.push("--duration", String(o.duration));
  py("make_plan.py", planArgs);
  py("build_view.py", [
    path.join(out, "report.json"),
    "--plan", path.join(out, "my-plan.json"),
    "--out", path.join(out, "report.html"),
  ]);
  console.log("");
  console.log("1–2단계가 끝났어요.");
  console.log(`  리포트: ${path.join(out, "report.json")}`);
  console.log(`  화면:   ${path.join(out, "report.html")}`);
  console.log(`  계획:   ${path.join(out, "my-plan.json")} (이야기·인물은 비어 있어요)`);
  console.log("콘택트 시트와 훅 프레임을 직접 보고 hook/visual/camera 칸의 '모름'을 채운 뒤,");
  console.log("내 버전 계획을 쓰고  node rv.js overlap my-plan.json --source <폴더>  로 검사해요.");
}

function main() {
  const argv = process.argv.slice(2);
  if (!argv.length) usage(2);
  const sub = argv[0];
  if (sub === "plan") {
    const o = parseArgs(argv.slice(1));
    if (o.help || !o._[0]) usage(o.help ? 0 : 2);
    const args = [o._[0]];
    if (o.out) args.push("--out", o.out);
    if (o.duration) args.push("--duration", String(o.duration));
    process.exit(py("make_plan.py", args));
  }
  if (sub === "overlap") {
    const o = parseArgs(argv.slice(1));
    if (o.help || !o._[0] || !o.source) usage(o.help ? 0 : 2);
    const args = [o._[0], "--source", o.source];
    if (o.words) args.push("--words", String(o.words));
    if (o.allow) args.push("--allow", o.allow);
    if (o["json-out"] || o.jsonOut) args.push("--json-out", o["json-out"] || o.jsonOut);
    const code = py("check_overlap.py", args);
    process.exit(code);
  }
  if (sub === "view") {
    const o = parseArgs(argv.slice(1));
    if (o.help || !o._[0]) usage(o.help ? 0 : 2);
    const args = [o._[0]];
    if (o.out) args.push("--out", o.out);
    if (o.plan) args.push("--plan", o.plan);
    if (o.overlap) args.push("--overlap", o.overlap);
    process.exit(py("build_view.py", args));
  }
  if (sub === "check") {
    const o = parseArgs(argv.slice(1));
    if (o.help || !o._[0]) usage(o.help ? 0 : 2);
    const args = [o._[0]];
    if (o.dissectOnly || o["dissect-only"]) args.push("--dissect-only");
    process.exit(py("check_report.py", args));
  }
  if (sub === "-h" || sub === "--help" || sub === "help") usage(0);
  // 주소가 첫 인자
  const o = parseArgs(argv);
  if (o.help) usage(0);
  cmdRead(o);
}

main();
