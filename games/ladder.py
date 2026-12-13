"""Walk the proof back along one game: 14, 12, 10, ... stones, automatically.

For each step (black to move, an even number of stones from the game record):
  1. book_prove.py runs from that position (shared proven DB, pinned solver, threat filter);
  2. on success its certificate (already checked by both verifiers) is checked once more,
     archived in results/certified/ with its SHA-256, and added to the proven DB, so the
     next, shorter step can reuse it;
  3. on failure within --minutes, the step is retried once with twice the time; if it fails
     again the ladder stops and says so.
Each step's solver nodes and wall time go to results/ladder.jsonl, which gives the measured
growth factor f between consecutive steps.

Usage: python games/ladder.py [--game results/runs/game_20261025_065742.txt] [--from 14] [--to 0]
                              [--minutes 360] [--solver games/mnk_serve5.exe]
"""
import argparse, hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
ENV = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""))


def verify_both(path, start):
    outs = []
    for cmd in ([os.path.join(HERE, "verify_proof.exe"), path], [sys.executable, "-I", os.path.join(HERE, "verify_proof.py"), path]):
        outs.append(subprocess.run(cmd + ["--game", "11,11,5", "--start", start], capture_output=True, text=True, env=ENV).stdout.strip())
    return all(o.startswith("VERIFIED") for o in outs), outs


def last_progress(run):
    p = os.path.join(run, "progress.jsonl")
    if not os.path.exists(p):
        return {}
    lines = [l for l in open(p, encoding="utf-8") if l.strip()]
    return json.loads(lines[-1]) if lines else {}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", default=os.path.join(RES, "runs", "game_20261025_065742.txt"))
    ap.add_argument("--from", dest="start", type=int, default=14)
    ap.add_argument("--to", type=int, default=0)
    ap.add_argument("--minutes", type=float, default=3600)
    ap.add_argument("--solver", default=os.path.join(HERE, "mnk_serve5.exe"))
    a = ap.parse_args()
    game = open(a.game).read().split()
    tag = os.path.basename(a.game).replace("game_", "game").replace(".txt", "")
    log = os.path.join(RES, "ladder.jsonl")
    sys.path.insert(0, HERE)
    os.environ["PATH"] = ENV["PATH"]
    import book_prove as bp

    for ply in range(a.start, a.to - 1, -2):
        start = " ".join(game[:ply])
        cert_name = f"ply{ply:02d}_{tag}"
        if os.path.exists(os.path.join(RES, "certified", cert_name + ".txt")):
            print(f"ply {ply}: already certified, skipping", flush=True)
            continue
        run = os.path.join(RES, "runs", f"ply{ply:02d}")
        os.makedirs(run, exist_ok=True)
        open(os.path.join(run, "start.txt"), "w").write(start + "\n")
        proven = False
        for attempt, minutes in enumerate((a.minutes, 2 * a.minutes)):
            t0 = time.time()
            n_logs = len([f for f in os.listdir(run) if f.startswith("run_")])
            with open(os.path.join(run, f"run_{n_logs + 1:03d}.log"), "w") as lf:
                rc = subprocess.run([sys.executable, "-u", os.path.join(HERE, "book_prove.py"), "--minutes", str(minutes),
                                     "--probe", "5", "--cert-sec", "20", "--tt", "25", "--start", start,
                                     "--cache", os.path.join(run, "cache.jsonl"), "--certdir", os.path.join(run, "certs"),
                                     "--out", os.path.join(run, "proof.txt"), "--progress", os.path.join(run, "progress.jsonl"),
                                     "--report-sec", "15", "--search-sims", "16", "--threat-first", "1",
                                     "--k-first", "1", "--widen-pn", "10"], stdout=lf, stderr=subprocess.STDOUT,
                                    env=dict(ENV, MNK_SERVE=a.solver)).returncode
            prog = last_progress(run)
            proof = os.path.join(run, "proof.txt")
            ok, outs = (verify_both(proof, start) if prog.get("status") == "win" and os.path.exists(proof) else (False, []))
            row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "ply": ply, "attempt": attempt + 1, "minutes": minutes,
                   "elapsed_s": round(time.time() - t0), "rc": rc, "status": prog.get("status"), "verified": ok,
                   "solver_nodes": prog.get("solver_nodes"), "new_certs": prog.get("certs"), "db_hits": prog.get("db_hits"),
                   "solver_pin_hits": prog.get("solver_pin_hits"), "pn": prog.get("pn"), "dn": prog.get("dn")}
            if ok:
                dst = os.path.join(RES, "certified", cert_name + ".txt")
                with open(proof, "rb") as fi, open(dst, "wb") as fo:
                    data = fi.read(); fo.write(data)
                row["sha256"] = hashlib.sha256(data).hexdigest()
                json.dump({"start": start, "note": f"{tag} {ply}수째, 흑 차례. ladder.py 자동 진행 ({round(time.time() - t0)}초)"},
                          open(os.path.join(RES, "certified", cert_name + ".json"), "w", encoding="utf-8"), ensure_ascii=False)
                db = bp.ProvenDB(os.path.join(RES, "proven"))
                db.add([tuple(map(int, t.split(","))) for t in start.split()], dst)
                open(os.path.join(run, "note.txt"), "w", encoding="utf-8").write(
                    f"{ply}수째 흑 승 증명 완료 (ladder.py, {round(time.time() - t0)}초). SHA-256 {row['sha256']}\n")
                proven = True
            with open(log, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            if proven:
                break
        if not proven:
            open(os.path.join(run, "note.txt"), "w", encoding="utf-8").write(
                f"{ply}수째: {a.minutes:.0f}분 + {2 * a.minutes:.0f}분 안에 증명하지 못해 자동 진행을 멈춤.\n")
            print(f"ply {ply}: not proven within the time limits; ladder stops", flush=True)
            break


if __name__ == "__main__":
    main()
