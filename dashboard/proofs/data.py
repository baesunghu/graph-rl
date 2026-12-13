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


def stitch(prog):
    """A run directory can hold several attempts (the ladder retries, or a restart); each starts
    its clock and counters from zero. Put them on one axis: when t goes back, the new attempt's
    time and cumulative counters are shifted by where the previous attempt ended. Each row keeps
    its attempt number; the first row of every later attempt is marked."""
    out, base, attempt, prev = [], {}, 1, None
    keys = ("t", "certs", "solver_nodes", "probes", "db_hits", "solver_pin_hits")
    for r in prog:
        if prev is not None and r.get("t", 0) < prev.get("t", 0):
            attempt += 1
            for k in keys:
                base[k] = base.get(k, 0) + (prev.get(k) or 0)
        r = dict(r)
        r["raw_t"] = r.get("t", 0)
        r["own_solver_nodes"], r["own_certs"] = r.get("solver_nodes"), r.get("certs")   # this attempt alone
        for k in keys:
            if r.get(k) is not None:
                r[k] = r[k] + base.get(k, 0)
        r["attempt"] = attempt
        r["new_attempt"] = attempt > 1 and (prev is None or prev.get("attempt") != attempt)
        out.append(r)
        prev = dict(r)                       # prev keeps the attempt's own (un-shifted) values
        for k in keys:
            if prev.get(k) is not None:
                prev[k] = prev[k] - base.get(k, 0)
    return out


def attempts(prog):
    """one summary per attempt of a stitched progress list, with the attempt's own counters.
    solver_nodes counts df-pn visits (a position searched again is counted again); "distinct" is
    the solver's estimate of different positions searched, cumulative over the whole run
    directory (newer solvers only, None before)."""
    out = {}
    for r in prog:
        a = out.setdefault(r["attempt"], {"attempt": r["attempt"], "first": r, "last": r})
        a["last"] = r
    res = []
    for a in out.values():
        f, l = a["first"], a["last"]
        res.append({"attempt": a["attempt"], "start": f.get("wall"), "end": l.get("wall"),
                    "sec": l.get("raw_t", 0), "visits": l.get("own_solver_nodes"), "certs": l.get("own_certs"),
                    "distinct": l.get("distinct")})
    return res


def run_info(d):
    start = _read(os.path.join(d, "start.txt"))
    prog = stitch(read_jsonl(os.path.join(d, "progress.jsonl")))
    cache = read_jsonl(os.path.join(d, "cache.jsonl"))
    by_ply = {}
    for r in cache:
        e = by_ply.setdefault(len(r["moves"]), {"win": 0, "nowin": 0})
        e[r["status"]] = e.get(r["status"], 0) + 1
    logs = sorted(glob.glob(os.path.join(d, "run_*.log")))
    tail, guide = [], None
    if logs:
        with open(logs[-1], encoding="utf-8", errors="replace") as f:
            for line in f.readlines()[:5]:
                if line.startswith("guide net:"):
                    guide = os.path.basename(line.split(":", 1)[1].strip()).replace(".pth", "")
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
            "live": live, "guide": guide, "note": _read(os.path.join(d, "note.txt")), "progress": prog, "attempts": attempts(prog),
            "cache_by_ply": by_ply, "cache_total": len(cache),
            # every rejection renames its file to *.rejected (one file per event, over all attempts);
            # *.rejected.resolved.json / <name>.resolved.json = the same position proved again later and
            # verified by both checkers
            "certs_rejected": len(rej := glob.glob(os.path.join(d, "certs", "*.rejected"))),
            "certs_resolved": sum(1 for p in rej if os.path.exists(p[:-len(".rejected")] + ".resolved.json")),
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


def hwanghon():
    """황혼 version history (games/hwanghon.py writes hwanghon.jsonl)"""
    import sys
    if GAMES not in sys.path:
        sys.path.insert(0, GAMES)
    import importlib, hwanghon as h
    importlib.reload(h)
    rows = []
    for r in h.history_rows():
        ev = r.get("eval") or {}
        rows.append({"version": r["version"], "trained": r["trained"], "init": r["init"], "samples": (r.get("data") or {}).get("samples"),
                     "steps": r["steps"], "sec": r["sec"], "vs": ev.get("vs_jeongo"), "vg": ev.get("vs_guide"), "vc": ev.get("vs_champion"),
                     "champion_at": (ev.get("champion") or "").replace(".pth", ""), "j": ev.get("heldout_jeongo"),
                     "h": ev.get("heldout_hwanghon"), "g": ev.get("heldout_guide"),
                     "guide_at": (ev.get("guide") or "").replace(".pth", ""), "result": r.get("result")})
    return {"rows": rows, "guide": os.path.basename(h.current_guide()).replace(".pth", ""),
            "champion": os.path.basename(h.current_champion()).replace(".pth", "")}


def overview():
    runs = [run_info(d) for d in sorted(glob.glob(os.path.join(RES, "runs", "*"))) if os.path.isdir(d)]
    tests_path = os.path.join(RES, "tests.json")
    tests = json.load(open(tests_path, encoding="utf-8")) if os.path.exists(tests_path) else {}
    horizon = [{k: h.get(k) for k in ("time", "checkpoint", "rapfi_nodes", "ai", "opening", "plies", "horizon", "moves_left")}
               for h in read_jsonl(os.path.join(RES, "proof_horizon_11x11.jsonl"))]
    ladder = read_jsonl(os.path.join(RES, "ladder.jsonl"))
    # ladder.jsonl has no distinct-position count; take it from the step's run directory
    # (cumulative over that step's attempts) and show it on the step's latest row
    latest = {}
    for i, r in enumerate(ladder):
        latest[r.get("ply")] = i
    for run in runs:
        if run["name"].startswith("ply") and run["name"][3:].isdigit():
            i = latest.get(int(run["name"][3:]))
            last = run["progress"][-1] if run["progress"] else {}
            if i is not None and last.get("distinct") is not None:
                ladder[i]["distinct"] = last["distinct"]
    return {"now": time.strftime("%Y-%m-%d %H:%M:%S"), "runs": runs, "certified": certified(),
            "tests": tests, "guide": guide_compare(), "hwanghon": hwanghon(), "horizon": horizon, "ladder": ladder}
