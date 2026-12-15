"""Branch-point scan for the quasi map: at a black-to-move prefix of the ladder game, list Rapfi's top
black candidates and, for each, quick-check EVERY white reply (black +M at --quick-nodes => covered).
Fewer uncovered white replies = a sharper continuation of the ladder. Rapfi judgements only, not proofs."""
import argparse, json, os, time
from quasi_map import QMap, ev, five_any

ap = argparse.ArgumentParser()
ap.add_argument("--line", default="results/runs/game_rapfi_B500M_W200M_20261214_224418.txt")
ap.add_argument("--plies", default="29", help="black plies (1-based, odd) to scan")
ap.add_argument("--k", type=int, default=8); ap.add_argument("--nodes", type=int, default=20_000_000)
ap.add_argument("--quick-nodes", type=int, default=1_000_000); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--cache", default="results/quasi500/cache_branch.jsonl"); ap.add_argument("--out", default="results/quasi500/branch.jsonl")
a = ap.parse_args(); a.extra = 0; a.exhaustive = 1
G = [tuple(map(int, x.split(","))) for x in open(a.line).read().split()]
Q = QMap(a)
done = set()
if os.path.exists(a.out): done = {(json.loads(l)["ply"], tuple(json.loads(l)["move"])) for l in open(a.out)}
for p in map(int, a.plies.split(",")):
    pos = G[:p - 1]
    top, cands = Q.rapfi(pos, a.k)
    cl = [m for m, _ in cands[:a.k]]
    if G[p - 1] not in cl: cl.append(G[p - 1])
    print(f"===== black ply {p}: eval {top}, game move {G[p-1]}, candidates {[(list(m), e) for m, e in cands[:a.k]]}", flush=True)
    for m in cl:
        if (p, m) in done: continue
        t0 = time.time(); m2 = pos + [m]
        wt, _ = Q.rapfi(m2, 1)
        occ = set(m2); live = []
        if not (ev(wt) is not None and ev(wt) <= -10**6):
            for r in [(r, c) for r in range(11) for c in range(11) if (r, c) not in occ]:
                if five_any(m2 + [r]) == 1: live.append((r, "five")); continue
                t2, _ = Q.rapfi(m2 + [r], 1, a.quick_nodes)
                if not (ev(t2) is not None and ev(t2) >= 10**6): live.append((r, t2))
        live.sort(key=lambda t: ev(t[1]) if ev(t[1]) is not None else -10**7)
        rec = {"ply": p, "move": list(m), "game": m == G[p - 1], "white_eval": wt, "uncovered": len(live),
               "live": [[list(r), e] for r, e in live], "sec": round(time.time() - t0)}
        open(a.out, "a").write(json.dumps(rec) + "\n")
        print(f"B{p} {list(m)}{' (game)' if rec['game'] else ''}: white eval {wt}, uncovered {len(live)}  {rec['live'][:8]}  ({rec['sec']}s)", flush=True)
print("ALLDONE", flush=True)
