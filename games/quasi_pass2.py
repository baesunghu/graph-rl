"""Pass 2 of the quasi map: re-check, at a larger Rapfi budget, every white reply that pass 1 left
uncovered (excluding the reply actually played in the game, which the ladder follows), for the given
white plies. Black to move after the reply; covered iff Rapfi sees +M for black."""
import argparse, json
from rapfi_multipv import ask
from quasi_map import ev

ap = argparse.ArgumentParser()
ap.add_argument("--game", default="results/runs/game_rapfi_B500M_W200M_20261214_224418.txt")
ap.add_argument("--report", default="results/quasi500/report1.jsonl")
ap.add_argument("--plies", default="4-28"); ap.add_argument("--nodes", type=int, default=50_000_000)
ap.add_argument("--threads", type=int, default=8); ap.add_argument("--out", default="results/quasi500/pass2.jsonl")
a = ap.parse_args()
G = open(a.game).read().split(); lo, hi = map(int, a.plies.split("-"))
done = set()
try:
    for l in open(a.out): done.add(json.loads(l)["moves"])
except FileNotFoundError: pass
for l in open(a.report):
    d = json.loads(l); t = d["target_ply"]
    if not lo <= t <= hi: continue
    for o in d["open"]:
        mv = o["moves"].split()
        if mv[-1] == G[t - 1] or o["moves"] in done: continue
        r = ask([tuple(map(int, x.split(","))) for x in mv], a.nodes, 1, a.threads)
        import re
        m = re.search(r"Eval (\S+)", r["summary"] or ""); e = m.group(1) if m else None
        rec = {"ply": t, "reply": mv[-1], "moves": o["moves"], "eval": e, "covered": ev(e) is not None and ev(e) >= 10**6,
               "best": r["best"], "sec": r["sec"]}
        open(a.out, "a").write(json.dumps(rec) + "\n")
        print(f"W{t:2d} reply {mv[-1]:6s} black eval {e:>6s}  {'COVERED' if rec['covered'] else 'open'}  ({r['sec']}s)", flush=True)
print("ALLDONE", flush=True)
