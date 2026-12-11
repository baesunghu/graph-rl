"""Read-only access to what the proof runs write under games/results/. Never starts or stops a run.

  runs/<name>/      start.txt, progress.jsonl (book_prove.py --progress), cache.jsonl, certs/,
                    proof.txt (final certificate), run_*.log
  certified/        final certificates, each with <name>.json {"start": "..."}; checked here with
                    the C verifier (cached by file mtime)
  tests.json        verifier test results (ground truth, fuzzing)
  guide_compare_11x11.jsonl, proof_horizon_11x11.jsonl
"""
import glob
import hashlib
import json
import os
import subprocess
import time

from django.conf import settings

RES = str(settings.RESULTS_DIR)
GAMES = str(settings.GAMES_DIR)
ENV = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""))
_verify_cache = {}
_sha_cache = {}


def read_jsonl(path):
    rows = []
    if not os.path.exists(path):
        return rows
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass   # the line being written right now
    return rows


def sha256(path):
    key = (path, os.path.getmtime(path))
    if key not in _sha_cache:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 20), b""):
                h.update(block)
        _sha_cache[key] = h.hexdigest()
    return _sha_cache[key]


def verify_c(path, start):
    """C verifier verdict for a certificate (cached until the file changes)"""
    key = (path, os.path.getmtime(path), start)
    if key not in _verify_cache:
        out = subprocess.run([os.path.join(GAMES, "verify_proof.exe"), path, "--game", "11,11,5", "--start", start],
                             capture_output=True, text=True, env=ENV, timeout=600).stdout.strip()
        _verify_cache[key] = out
    return _verify_cache[key]


def _read(path, default=""):
    return open(path, encoding="utf-8").read().strip() if os.path.exists(path) else default


def run_info(d):
    start = _read(os.path.join(d, "start.txt"))
    prog = read_jsonl(os.path.join(d, "progress.jsonl"))
    cache = read_jsonl(os.path.join(d, "cache.jsonl"))
    by_ply = {}
    for r in cache:
        e = by_ply.setdefault(len(r["moves"]), {"win": 0, "nowin": 0})
        e[r["status"]] = e.get(r["status"], 0) + 1
    logs = sorted(glob.glob(os.path.join(d, "run_*.log")))
    tail = []
    if logs:
        with open(logs[-1], encoding="utf-8", errors="replace") as f:
            tail = [l.rstrip() for l in f.readlines()[-60:] if "warn" not in l.lower()][-30:]
    last = prog[-1] if prog else None
    live = False
    if last:
        try:
            live = time.time() - time.mktime(time.strptime(last["wall"], "%Y-%m-%d %H:%M:%S")) < 90
        except (KeyError, ValueError):
            pass
    proof = os.path.join(d, "proof.txt")
    final = None
    if os.path.exists(proof):
        final = {"sha256": sha256(proof), "lines": sum(1 for _ in open(proof)), "verify_c": verify_c(proof, start)}
    return {"name": os.path.basename(d), "start": start, "start_ply": len(start.split()) if start else 0,
            "live": live, "progress": prog, "cache_by_ply": by_ply, "cache_total": len(cache),
            "certs_rejected": len(glob.glob(os.path.join(d, "certs", "*.rejected"))),
            "log_tail": tail, "final": final}


def certified():
    out = []
    for p in sorted(glob.glob(os.path.join(RES, "certified", "*.txt"))):
        meta = p[:-4] + ".json"
        info = json.load(open(meta, encoding="utf-8")) if os.path.exists(meta) else {}
        start = info.get("start", "")
        out.append({"file": os.path.basename(p), "sha256": sha256(p), "lines": sum(1 for _ in open(p)),
                    "start": start, "note": info.get("note", ""),
                    "verify_c": verify_c(p, start) if start else "(start position not recorded)"})
    return out


def guide_compare():
    rows = read_jsonl(os.path.join(RES, "guide_compare_11x11.jsonl"))
    summary = {}
    for r in rows:
        for name, x in r["res"].items():
            e = summary.setdefault(f"h-{r['offset']}", {}).setdefault(name, {"tried": 0, "proven": 0, "sec": 0.0})
            e["tried"] += 1
            if x["result"] == "win":
                e["proven"] += 1
                e["sec"] += x["sec"]
    return {"rows": rows, "summary": summary}


def overview():
    runs = [run_info(d) for d in sorted(glob.glob(os.path.join(RES, "runs", "*"))) if os.path.isdir(d)]
    tests_path = os.path.join(RES, "tests.json")
    tests = json.load(open(tests_path, encoding="utf-8")) if os.path.exists(tests_path) else {}
    horizon = [{k: h.get(k) for k in ("time", "checkpoint", "rapfi_nodes", "ai", "opening", "plies", "horizon", "moves_left")}
               for h in read_jsonl(os.path.join(RES, "proof_horizon_11x11.jsonl"))]
    return {"now": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": runs, "certified": certified(),
            "tests": tests, "guide": guide_compare(), "horizon": horizon}
