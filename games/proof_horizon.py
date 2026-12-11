"""Proof horizon: how far before the end of a black win can the df-pn solver prove the win?

Takes black (X) wins from the 11x11 Rapfi match log, walks each game backwards from the final
position, and asks the solver (mnk_serve.exe, SERVE=1) "does black win from here?" with a time
limit. The earliest ply that is still proven is the game's horizon; the walk stops after
--misses consecutive failures.

Usage: python games/proof_horizon.py [--games 8] [--sec 30] [--misses 2] [--par 2] [--out ...]
"""
import argparse, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
LOG = r"C:\Users\My PC\Desktop\final\11x11_v2\model\rapfi_match_log.jsonl"
SOLVER = os.path.join(HERE, "mnk_serve.exe")


def black_wins(n):
    games = []
    for l in open(LOG, encoding="utf-8"):
        g = json.loads(l)
        x_won = (g["result"] == "ai_win" and g["ai"] == "X") or (g["result"] == "rapfi_win" and g["ai"] == "O")
        if x_won and g["moves"][0][0] == "X":
            games.append(g)
    # strongest opposition first (Rapfi node budget), then most recent; prefer distinct openings
    games.sort(key=lambda g: (-(g.get("rapfi_nodes") or 0), g["time"]), reverse=False)
    games.sort(key=lambda g: (g.get("rapfi_nodes") or 0, g["time"]), reverse=True)
    pick, seen = [], set()
    for g in games:
        k = (tuple(g["opening"]), g["ai"])
        if k in seen:
            continue
        seen.add(k); pick.append(g)
        if len(pick) == n:
            break
    return pick


def run_game(g, a):
    env = dict(os.environ, SERVE="1", VCF=str(a.vcf))
    env["PATH"] = r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", "")
    p = subprocess.Popen([SOLVER, "11", "11", "5", str(a.tt)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                         text=True, bufsize=1, env=env)
    assert p.stdout.readline().strip() == "READY"
    mv = [(r, c) for _, r, c in g["moves"]]
    end = len(mv) - 1           # position before black's winning stone (black to move, has five next)
    rows, misses, horizon = [], 0, None
    ply = end
    while ply >= 0 and misses < a.misses:
        q = f"{a.sec} " + " ".join(f"{r},{c}" for r, c in mv[:ply]) + "\n"
        p.stdin.write(q); p.stdin.flush()
        f = p.stdout.readline().split()
        res = f[1] if f and f[0] == "RESULT" else "crash"
        rows.append({"ply": ply, "to_move": "X" if ply % 2 == 0 else "O", "res": res,
                     "pn": f[2] if len(f) > 2 else None, "dn": f[3] if len(f) > 3 else None,
                     "nodes": f[4] if len(f) > 4 else None, "sec": f[5] if len(f) > 5 else None})
        if res == "win":
            horizon, misses = ply, 0
        else:
            misses += 1
        if res == "crash":
            break
        ply -= 1
    p.stdin.close(); p.wait(timeout=10)
    return {"time": g["time"], "checkpoint": g["checkpoint"], "rapfi_nodes": g.get("rapfi_nodes"), "ai": g["ai"],
            "opening": g["opening"], "plies": len(mv), "horizon": horizon,
            "moves_left": None if horizon is None else len(mv) - horizon, "rows": rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=8)
    ap.add_argument("--sec", type=float, default=30)
    ap.add_argument("--misses", type=int, default=2)
    ap.add_argument("--par", type=int, default=2)
    ap.add_argument("--tt", type=int, default=24)
    ap.add_argument("--vcf", type=int, default=20)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "proof_horizon_11x11.jsonl"))
    a = ap.parse_args()
    games = black_wins(a.games)
    print(f"{len(games)} black wins selected; {a.sec}s per query, stop after {a.misses} misses", flush=True)
    with ThreadPoolExecutor(a.par) as ex:
        for r in ex.map(lambda g: run_game(g, a), games):
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(r) + "\n")
            trail = " ".join(f"{x['ply']}{x['res'][0]}" for x in r["rows"])
            print(f"{r['time']} {r['checkpoint']} rapfi_nodes={r['rapfi_nodes']} AI={r['ai']} opening={r['opening']} "
                  f"plies={r['plies']} horizon={r['horizon']} (black wins proven {r['moves_left']} plies before the end) "
                  f"| {trail}", flush=True)


if __name__ == "__main__":
    main()
