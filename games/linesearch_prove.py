"""Prover track for the line search: repeatedly take the highest-eval black-to-move position from
results/linesearch/tree.jsonl (white replies = Rapfi best) that is deep enough, run book_prove on it,
and verify any proof with BOTH verifiers. Only a doubly-verified certificate counts as a win.
Appends to results/linesearch/proved.jsonl."""
import json, os, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
TREE = os.path.join(HERE, "results/linesearch/tree.jsonl")
OUT = os.path.join(HERE, "results/linesearch/proved.jsonl")
MIN_STONES = int(sys.argv[1]) if len(sys.argv) > 1 else 18
MINUTES = sys.argv[2] if len(sys.argv) > 2 else "12"
env = dict(os.environ, MNK_SERVE=os.path.join(HERE, "mnk_serve8.exe"))

def tried():
    if not os.path.exists(OUT): return set()
    return {json.loads(l)["pos"] for l in open(OUT, encoding="utf-8")}

def pick():
    T = tried(); best = None
    for l in open(TREE, encoding="utf-8"):
        r = json.loads(l)
        if r["type"] != "child" or r.get("why", "").startswith("trunk"): continue
        n = len(r["pos"].split())
        if n < MIN_STONES or r["pos"] in T: continue
        if best is None or r["eval"] > best["eval"]: best = r
    return best

while True:
    c = pick()
    if c is None: time.sleep(60); continue
    n = len(c["pos"].split()); tag = f"s{n}_" + __import__("hashlib").md5(c["pos"].encode()).hexdigest()[:8]
    D = os.path.join(HERE, "results/linesearch/prove", tag)
    os.makedirs(os.path.join(D, "db", "certs"), exist_ok=True); os.makedirs(os.path.join(D, "certs"), exist_ok=True)
    t = time.time()
    cmd = [sys.executable, "-u", "book_prove.py", "--minutes", MINUTES, "--probe", "5", "--cert-sec", "20", "--tt", "25",
           "--start", c["pos"], "--db", f"{D}/db", "--cache", f"{D}/cache.jsonl", "--certdir", f"{D}/certs",
           "--out", f"{D}/proof.txt", "--progress", f"{D}/progress.jsonl", "--report-sec", "30",
           "--search-sims", "16", "--threat-first", "1", "--k-first", "1", "--widen-pn", "10", "--rapfi-nodes", "100000"]
    import re
    for attempt in range(6):  # extend promising runs: same DB dir, so proven sub-positions carry over
        with open(f"{D}/run.log", "a") as lf: subprocess.run(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT, env=env)
        if os.path.exists(f"{D}/proof.txt") and os.path.getsize(f"{D}/proof.txt") > 0: break
        pns = re.findall(r"root pn=(\d+)", open(f"{D}/run.log").read())
        if not pns or int(pns[-1]) > 300: break
        print(f"extend {n} stones pn={pns[-1]} attempt {attempt + 2}", flush=True)
    res = {"pos": c["pos"], "stones": n, "eval": c["eval"], "dir": D, "sec": round(time.time() - t)}
    proof = f"{D}/proof.txt"
    if os.path.exists(proof) and os.path.getsize(proof) > 0:
        v1 = subprocess.run([os.path.join(HERE, "verify_proof.exe"), proof, "--game", "11,11,5", "--start", c["pos"]],
                            cwd=HERE, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout[:200]
        v2 = subprocess.run([sys.executable, "-I", "verify_proof.py", proof, "--game", "11,11,5", "--start", c["pos"]],
                            cwd=HERE, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout[:200]
        res.update(v_c=v1.strip(), v_py=v2.strip(), win=v1.startswith("VERIFIED") and v2.startswith("VERIFIED"))
    else:
        res["win"] = False
    open(OUT, "a", encoding="utf-8").write(json.dumps(res) + "\n")
    print(("PROVED " if res["win"] else "open   ") + f"{n} stones eval {c['eval']} {res['sec']}s {c['pos']}", flush=True)
