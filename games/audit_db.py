"""Re-check every certificate in the proof DB (games/results/proven) and every final certified proof
with BOTH independent verifiers (C and Python), from the position each one claims to prove.

When a certificate enters the DB it has already passed the C verifier, and every reuse transforms it
and passes the C verifier again; this audit adds the Python verifier on every entry and re-runs C,
so no entry rests on one checker or on the code version that produced it.

Output: games/results/db_audit.json (summary, and every failure with both verifiers' messages).
Runs below normal priority so the proof runs come first.

Usage: python games/audit_db.py [--workers 3]
"""
import argparse, ctypes, glob, json, os, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
sys.path.insert(0, HERE)


def below_normal():
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def check(job):
    import book_prove as bp
    name, path, moves = job
    ok, outs = bp.verify(path, [tuple(m) for m in moves], python_too=True)
    return name, ok, outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    below_normal()
    jobs = []
    for l in open(os.path.join(RES, "proven", "index.jsonl"), encoding="utf-8"):
        try:
            d = json.loads(l)
        except json.JSONDecodeError:
            continue
        jobs.append((d["id"], os.path.join(RES, "proven", d["cert"]), d["moves"]))
    for p in sorted(glob.glob(os.path.join(RES, "certified", "*.txt"))):
        meta = p[:-4] + ".json"
        if os.path.exists(meta):
            start = json.load(open(meta, encoding="utf-8"))["start"]
            jobs.append(("certified/" + os.path.basename(p), p, [list(map(int, x.split(","))) for x in start.split()]))
    t0, done, fails = time.time(), 0, []
    out = os.path.join(RES, "db_audit.json")

    def save(final):
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": final, "checked": done, "total": len(jobs),
                   "passed_both": done - len(fails), "failed": fails, "sec": round(time.time() - t0)},
                  open(out + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        os.replace(out + ".tmp", out)

    with Pool(a.workers, initializer=below_normal) as pool:
        for name, ok, outs in pool.imap_unordered(check, jobs, chunksize=8):
            done += 1
            if not ok:
                fails.append({"id": name, "verifiers": outs})
                print(f"FAILED {name}: {outs}", flush=True)
            if done % 500 == 0:
                save(False)
                print(f"{done}/{len(jobs)} checked, {len(fails)} failed, {time.time() - t0:.0f}s", flush=True)
    save(True)
    print(f"done: {done} certificates, both verifiers passed {done - len(fails)}, failed {len(fails)}, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
