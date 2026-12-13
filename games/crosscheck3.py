"""Three-way cross-check of the certificate verifiers.

  C       games/verify_proof.exe        (written with the solver, 2026-12)
  Python  games/verify_proof.py         (written with the solver, 2026-12)
  Java    ../cleanroom_verifier/CleanVerifier  (clean room: written from SPEC.md only, by an
          agent that never saw the other two or the solver)

Corpora:
  db       every certificate in the proof DB and every final certified proof: all three must
           say VERIFIED
  mutated  random mutations of DB certificates (deleted / duplicated / altered records, changed
           coordinates, counts, ids, header): the three verdicts must agree
Any disagreement is written out in full. Runs below normal priority.

Usage: python games/crosscheck3.py [--mutants 2000] [--workers 3] [--skip-db]
"""
import argparse, ctypes, glob, json, os, random, subprocess, sys, tempfile, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
CLEAN = os.path.join(os.path.dirname(os.path.dirname(HERE)), "cleanroom_verifier")
ENV = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""))
MUT_DIR = os.path.join(RES, "crosscheck_mutants")


def below_normal():
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def run_all(path, start, game="11,11,5"):
    """verdicts (True = VERIFIED) and first output lines of the three verifiers"""
    args = [path, "--game", game] + (["--start", start] if start else [])
    outs = {}
    for name, cmd in (("c", [os.path.join(HERE, "verify_proof.exe")]),
                      ("py", [sys.executable, "-I", os.path.join(HERE, "verify_proof.py")]),
                      ("java", ["java", "-cp", CLEAN, "CleanVerifier"])):
        try:
            p = subprocess.run(cmd + args, capture_output=True, text=True, env=ENV, timeout=3600)
            line = (p.stdout.strip().split("\n") or [""])[0]
        except subprocess.TimeoutExpired:
            line = "TIMEOUT"
        outs[name] = line
    verdict = {k: v.startswith("VERIFIED") for k, v in outs.items()}
    return verdict, outs


def job(j):
    kind, name, path, start = j
    v, outs = run_all(path, start)
    return kind, name, v, outs


def mutate(lines, rnd):
    """one random change to a certificate's records (header kept unless the mutation targets it)"""
    L = list(lines)
    i = rnd.randrange(1, len(L)) if len(L) > 1 else 0
    t = L[i].split()
    op = rnd.choice(["delete", "duplicate", "coord", "count", "id_reuse", "type", "header", "swap", "truncate"])
    if op == "delete":
        del L[i]
    elif op == "duplicate":
        L.insert(i, L[i])
    elif op == "coord" and len(t) >= 3:
        j = rnd.choice([k for k in range(len(t)) if k >= len(t) - 2])
        t[j] = str(max(0, min(10, int(t[j]) + rnd.choice((-1, 1))))); L[i] = " ".join(t)
    elif op == "count" and t[0] in ("W", "X", "V") and len(t) >= 3:
        t[2] = str(max(0, int(t[2]) + rnd.choice((-1, 1)))); L[i] = " ".join(t)
    elif op == "id_reuse" and t[0] in ("B", "W", "X", "V", "R"):
        ids = [x.split()[1] for x in L[1:] if x.split()[0] in ("B", "W", "X", "V")]
        t[1] = rnd.choice(ids); L[i] = " ".join(t)
    elif op == "type" and t[0] in ("W", "X", "B", "V"):
        t[0] = {"W": "X", "X": "W", "B": "V", "V": "B"}[t[0]]; L[i] = " ".join(t)
    elif op == "header":
        L[0] = rnd.choice(["H 11 11 4", "H 11 11 6", "H 10 11 5", "H 11 11 5 extra"])
    elif op == "swap" and i + 1 < len(L):
        L[i], L[i + 1] = L[i + 1], L[i]
    elif op == "truncate":
        L = L[:i]
    return L, op


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mutants", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-db", action="store_true")
    a = ap.parse_args()
    below_normal()
    index = []
    for l in open(os.path.join(RES, "proven", "index.jsonl"), encoding="utf-8"):
        try:
            d = json.loads(l)
        except json.JSONDecodeError:
            continue
        index.append((d["id"], os.path.join(RES, "proven", d["cert"]), " ".join(f"{r},{c}" for r, c in d["moves"])))
    jobs = []
    if not a.skip_db:
        jobs += [("db", i, p, s) for i, p, s in index]
        for p in sorted(glob.glob(os.path.join(RES, "certified", "*.txt"))):
            meta = p[:-4] + ".json"
            if os.path.exists(meta):
                jobs.append(("db", "certified/" + os.path.basename(p), p, json.load(open(meta, encoding="utf-8"))["start"]))
    os.makedirs(MUT_DIR, exist_ok=True)
    rnd = random.Random(20261211)
    small = [x for x in index if os.path.getsize(x[1]) < 200_000]
    ops = {}
    for k in range(a.mutants):
        i, p, s = rnd.choice(small)
        lines = [l for l in open(p).read().split("\n") if l.strip()]
        new, op = mutate(lines, rnd)
        ops[op] = ops.get(op, 0) + 1
        q = os.path.join(MUT_DIR, f"m{k:05d}_{op}.txt")
        open(q, "w").write("\n".join(new) + "\n")
        jobs.append(("mutated", f"m{k:05d}_{op} of {i[:12]}", q, s))
    t0 = time.time(); tally = {}; disagree = []
    out = os.path.join(RES, "crosscheck3.json")

    def save(done):
        json.dump({"time": time.strftime("%Y-%m-%d %H:%M:%S"), "finished": done, "tally": tally, "mutation_ops": ops,
                   "disagreements": disagree, "sec": round(time.time() - t0)},
                  open(out + ".tmp", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        os.replace(out + ".tmp", out)

    n = 0
    with Pool(a.workers, initializer=below_normal) as pool:
        for kind, name, v, outs in pool.imap_unordered(job, jobs, chunksize=4):
            n += 1
            agree = len(set(v.values())) == 1
            key = f"{kind}:{'agree_verified' if agree and v['c'] else 'agree_rejected' if agree else 'DISAGREE'}"
            tally[key] = tally.get(key, 0) + 1
            if not agree or (kind == "db" and not all(v.values())):
                disagree.append({"kind": kind, "name": name, "verdicts": v, "outputs": outs})
                print("CHECK", kind, name, outs, flush=True)
            if n % 500 == 0:
                save(False); print(f"{n}/{len(jobs)} {tally} {time.time() - t0:.0f}s", flush=True)
    save(True)
    print(f"done {n} jobs: {tally}", flush=True)


if __name__ == "__main__":
    main()
