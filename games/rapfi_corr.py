"""Does Rapfi's deep search track proof difficulty? Sample black-to-move positions from the ply-12
probe log, labelled by our solver: 'easy' = proven win inside a 5 s probe after real search
(>= 1000 solver nodes), 'hard' = still unknown after the probe (pn kept). Rapfi then evaluates each
at several node limits; we record eval, depth, best move. Output: results/rapfi_corr.jsonl
Usage: python games/rapfi_corr.py [--n 25] [--levels 1000000,10000000,200000000] [--threads 4]"""
import argparse, json, os, random, re, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
D = r"C:\Users\My PC\Desktop\final\engines\rapfi"
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=25); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--levels", default="1000000,10000000,200000000")
ap.add_argument("--plies", default="16,18,20,22")
a = ap.parse_args()
plies = set(map(int, a.plies.split(",")))
easy, hard, seen = [], [], set()
for l in open(os.path.join(HERE, "results", "runs", "ply12", "probes.jsonl")):
    d = json.loads(l); n = len(d["moves"])
    if n not in plies: continue
    k = str(d["moves"])
    if k in seen: continue
    seen.add(k)
    if d["result"] == "win" and d["nodes"] >= 1000: easy.append(d)
    elif d["result"] == "unknown": hard.append(d)
rnd = random.Random(7)
sample = [("easy", d) for d in rnd.sample(easy, min(a.n, len(easy)))] + [("hard", d) for d in rnd.sample(hard, min(a.n, len(hard)))]
rnd.shuffle(sample)
print(f"pool easy {len(easy)} hard {len(hard)}; sample {len(sample)}", flush=True)

def engine():
    p = subprocess.Popen([os.path.join(D, "pbrain-rapfi-windows-avx2.exe")], cwd=D, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True, bufsize=1)
    return p
def ask(_, moves, nodes):
    p = engine()   # a fresh engine per position: re-sending START to a running engine hung it
    s = lambda x: (p.stdin.write(x + "\n"), p.stdin.flush())
    s("START 11")
    while p.stdout.readline().strip() != "OK": pass
    for c in ("INFO rule 0", "INFO timeout_turn 3600000", "INFO timeout_match 1000000000", "INFO max_memory 0",
              f"INFO thread_num {a.threads}", f"INFO max_node {nodes}"): s(c)
    me = len(moves) % 2; s("BOARD")
    for i, (r, c) in enumerate(moves): s(f"{c},{r},{1 if i % 2 == me else 2}")
    s("DONE"); t = time.time(); ev = dep = None; raw = ""
    while True:
        l = p.stdout.readline().strip()
        if l.startswith("MESSAGE"):
            m = re.search(r"Eval (\S+)", l); d = re.search(r"Depth (\d+)", l)
            if m: ev, raw = m.group(1), l
            if d: dep = int(d.group(1))
            continue
        if "," in l and not l.startswith(("OK", "ERROR", "DEBUG")): break
    s("END")
    try: p.wait(timeout=5)
    except Exception: p.kill()
    x, y = map(int, l.split(","))
    return {"eval": ev, "depth": dep, "move": [y, x], "sec": round(time.time() - t, 1)}
out = open(os.path.join(HERE, "results", "rapfi_corr.jsonl"), "a", encoding="utf-8")
p = None
for lv in map(int, a.levels.split(",")):
    for i, (lab, d) in enumerate(sample):
        r = ask(p, d["moves"], lv)
        rec = {"level": lv, "label": lab, "ply": len(d["moves"]), "solver_nodes": d["nodes"], "pn": d["pn"], "moves": d["moves"], **r}
        out.write(json.dumps(rec) + "\n"); out.flush()
        print(lv, i, lab, len(d["moves"]), r, flush=True)
