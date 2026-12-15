"""Rapfi at 100k vs 10M nodes (1 thread, as inside book_prove) on black-to-move positions from the
ply-12 probe log: same best move? eval? time? Output: results/rapfi_nodes_cmp.jsonl"""
import json, os, random, re, subprocess, time
HERE = os.path.dirname(os.path.abspath(__file__))
D = r"C:\Users\My PC\Desktop\final\engines\rapfi"
pool, seen = [], set()
for l in open(os.path.join(HERE, "results", "runs", "ply12", "probes.jsonl")):
    d = json.loads(l); n = len(d["moves"])
    if n % 2 or n < 14 or n > 24 or str(d["moves"]) in seen: continue
    seen.add(str(d["moves"])); pool.append(d)
S = random.Random(3).sample(pool, 40)
def ask(moves, nodes):
    p = subprocess.Popen([os.path.join(D, "pbrain-rapfi-windows-avx2.exe")], cwd=D, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    s = lambda x: (p.stdin.write(x + "\n"), p.stdin.flush())
    s("START 11")
    while p.stdout.readline().strip() != "OK": pass
    for c in ("INFO rule 0", "INFO timeout_turn 600000", "INFO timeout_match 1000000000", "INFO max_memory 0", "INFO thread_num 1", f"INFO max_node {nodes}"): s(c)
    s("BOARD")
    for i, (r, c) in enumerate(moves): s(f"{c},{r},{1 if i % 2 == 0 else 2}")
    s("DONE"); t = time.time(); ev = dep = None
    while True:
        l = p.stdout.readline().strip()
        if l.startswith("MESSAGE"):
            m = re.search(r"Eval (\S+)", l); d = re.search(r"Depth (\d+)", l)
            if m: ev = m.group(1)
            if d: dep = int(d.group(1))
            continue
        if "," in l and not l.startswith(("OK", "ERROR", "DEBUG")): break
    s("END"); p.wait(timeout=5)
    x, y = map(int, l.split(",")); return {"move": [y, x], "eval": ev, "depth": dep, "sec": round(time.time() - t, 2)}
out = open(os.path.join(HERE, "results", "rapfi_nodes_cmp.jsonl"), "w")
for i, d in enumerate(S):
    a, b = ask(d["moves"], 100000), ask(d["moves"], 10000000)
    rec = {"i": i, "ply": len(d["moves"]), "probe": d["result"], "n100k": a, "n10M": b, "same": a["move"] == b["move"]}
    out.write(json.dumps(rec) + "\n"); out.flush(); print(json.dumps(rec), flush=True)
