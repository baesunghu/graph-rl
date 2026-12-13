"""Which guide picks black moves that are easier to PROVE: 정오 (11x11 model) or Rapfi?

For the 12 black wins of the proof-horizon run, take black-to-move positions at ply h (the
earliest ply the solver proved in 60 s) and h-2 (harder). Candidates: 정오's top-3 policy moves
and Rapfi's best move. For each distinct candidate, the position after it (white to move) is
given to a FRESH solver process for --sec seconds: proven or not, and how long.

Usage: python games/guide_compare.py [--sec 30] [--offsets 0,2] [--rapfi-nodes 100000]
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import book_prove as bp   # Model, Rapfi, Solver

LOG = r"C:\Users\My PC\Desktop\final\11x11_v2\model\rapfi_match_log.jsonl"
HORIZON = os.path.join(HERE, "results", "proof_horizon_11x11.jsonl")
JEONGO = r"C:\Users\My PC\Desktop\final\11x11_v2\v3\model\v3_ep530.pth"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=30)
    ap.add_argument("--offsets", default="0,2")
    ap.add_argument("--rapfi-nodes", type=int, default=100000)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "guide_compare_11x11.jsonl"))
    ap.add_argument("--model", default=JEONGO, help="policy checkpoint for the 정오 candidates")
    ap.add_argument("--no-rapfi", action="store_true")
    a = ap.parse_args()
    games = {json.loads(l)["time"]: json.loads(l) for l in open(LOG, encoding="utf-8")}
    hz = [json.loads(l) for l in open(HORIZON, encoding="utf-8")]
    model = bp.Model(a.model)
    rapfi = None if a.no_rapfi else bp.Rapfi(a.rapfi_nodes)
    tmp = os.path.join(HERE, "results", "_guide_tmp.txt")
    summary = {}
    for h in hz:
        if h["horizon"] is None:
            continue
        mv = [(r, c) for _, r, c in games[h["time"]]["moves"]]
        for off in (int(x) for x in a.offsets.split(",")):
            ply = h["horizon"] - off
            if ply < 0 or ply % 2:
                continue
            pos = mv[:ply]
            p, _ = model.policy(pos)
            top = [(int(i) // bp.N, int(i) % bp.N) for i in sorted(range(len(p)), key=lambda i: -p[i])[:3]]
            rb = rapfi.best(pos) if rapfi else None
            cands = {}
            for name, m in [("jeongo1", top[0]), ("jeongo2", top[1]), ("jeongo3", top[2])] + ([("rapfi", rb)] if rb else []):
                cands.setdefault(m, []).append(name)
            res = {}
            for m, names in cands.items():
                s = bp.Solver(22, 20, tmp)
                t0 = time.time()
                out, pn, dn, nodes = s.query(pos + [m], a.sec)
                dt = time.time() - t0
                s.p.stdin.close(); s.p.wait(timeout=10)
                for nm in names:
                    res[nm] = {"move": m, "result": out, "sec": round(dt, 1), "pn": pn, "dn": dn}
            game_move = mv[ply] if ply < len(mv) else None
            row = {"game": h["time"], "ply": ply, "offset": off, "game_move": game_move, "res": res}
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            line = " ".join(f"{nm}={r['move'][0]},{r['move'][1]}:{r['result'][0]}{r['sec']:.0f}s" for nm, r in res.items())
            print(f"{h['time']} ply {ply} (h-{off}) game_move={game_move} | {line}", flush=True)
            for nm, r in res.items():
                d = summary.setdefault((off, nm), [0, 0, 0.0])
                d[0] += 1; d[1] += r["result"] == "win"; d[2] += r["sec"] if r["result"] == "win" else 0
    if rapfi:
        rapfi.close()
    print("\nguide      offset  proven / tried   mean seconds when proven")
    for (off, nm), (n, w, t) in sorted(summary.items()):
        print(f"{nm:9s}  h-{off}     {w:3d} / {n:3d}        {t / w if w else float('nan'):.1f}")


if __name__ == "__main__":
    main()
