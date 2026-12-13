"""Which black openings lead to positions that are provable early?

Black opens at the centre (5,5). For a few white second moves (up to symmetry) and a few black
third-move candidates (정오's top moves + Rapfi's best), Rapfi plays both sides to the end.
If black wins, the game is walked backwards from the end and the df-pn solver (threat-space
build) is asked "black wins?" with a time limit; the earliest proven ply is the horizon.
A smaller horizon (fewer stones) means a shorter way to a checkable proof.

Usage: python games/opening_study.py [--sec 10] [--rapfi-nodes 100000] [--max-plies 70]
"""
import argparse, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import book_prove as bp

JEONGO = r"C:\Users\My PC\Desktop\final\11x11_v2\v3\model\v3_ep530.pth"
WHITE = [(5, 6), (6, 6), (5, 7)]          # adjacent, diagonal, one-gap (every other reply is a symmetric copy or farther)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sec", type=float, default=10)
    ap.add_argument("--rapfi-nodes", type=int, default=100000)
    ap.add_argument("--max-plies", type=int, default=70)
    ap.add_argument("--k", type=int, default=2, help="정오 top-k third moves (plus Rapfi's)")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "opening_study_11x11.jsonl"))
    a = ap.parse_args()
    os.environ.setdefault("MNK_SERVE", os.path.join(HERE, "mnk_serve2.exe"))
    model = bp.Model(JEONGO)
    rapfi = bp.Rapfi(a.rapfi_nodes)
    tmp = os.path.join(HERE, "results", "_opening_tmp.txt")
    for w in WHITE:
        start = [(5, 5), w]
        p, v = model.policy(start)
        top = [(int(i) // bp.N, int(i) % bp.N) for i in sorted(range(len(p)), key=lambda i: -p[i])[:a.k]]
        cands = list(dict.fromkeys(top + [rapfi.best(start)]))
        for b3 in cands:
            moves = start + [b3]
            t0 = time.time()
            while len(moves) < a.max_plies and not bp.won(moves):
                moves.append(rapfi.best(moves))
            winner = ("black" if len(moves) % 2 == 1 else "white") if bp.won(moves) else "none"
            row = {"white2": w, "black3": b3, "winner": winner, "plies": len(moves),
                   "jeongo_value_after_b3": round(model.policy(moves[:3])[1], 3), "moves": moves}
            if winner == "black":
                s = bp.Solver(22, 20, tmp)
                horizon, misses, ply = None, 0, len(moves) - 1
                while ply >= 3 and misses < 2:
                    res, *_ = s.query(moves[:ply], a.sec)
                    if res == "win":
                        horizon, misses = ply, 0
                    else:
                        misses += 1
                    ply -= 1
                s.p.stdin.close(); s.p.wait(timeout=10)
                row["horizon"] = horizon
            row["sec"] = round(time.time() - t0)
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"white {w} black {b3}: {winner} in {len(moves)} plies, horizon {row.get('horizon')}, "
                  f"정오 value {row['jeongo_value_after_b3']} ({row['sec']}s)", flush=True)
    rapfi.close()


if __name__ == "__main__":
    main()
