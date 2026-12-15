"""Search for a BLACK-WINNING line against Rapfi's best white play (11x11 freestyle).

Tree: black nodes branch over Rapfi's top-k multi-PV candidates; white nodes take Rapfi's single best
reply (at a larger node budget). Best-first on black's eval (+ a small depth bonus) until some node
shows a forced win for black (+M at a black node, or -M for white after a black candidate).
Found lines are then played out Rapfi-vs-Rapfi (white at --confirm-white nodes) to a five.

Seeds: every black-to-move prefix of --trunk games (default: the B500M/W200M game), from --seed-from.
Everything is appended to --out (jsonl); resumable: positions already expanded are skipped.
"""
import argparse, heapq, json, os, re, time
from rapfi_multipv import ask

def ev(e):
    if e is None: return None
    e = e.strip()
    if "M" in e: return -100000 if e.startswith("-") else 100000
    try: return int(e)
    except ValueError: return None

def summ_eval(s):
    m = re.search(r"Eval (\S+)", s or ""); return m.group(1) if m else None

def five(moves):
    me = moves[-1]; side = (len(moves) - 1) % 2
    st = {tuple(m) for i, m in enumerate(moves) if i % 2 == side}
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        c = 1
        for s in (1, -1):
            r, q = me[0] + s * dr, me[1] + s * dc
            while (r, q) in st: c += 1; r += s * dr; q += s * dc
        if c >= 5: return True
    return False

def key(moves): return " ".join(f"{r},{c}" for r, c in moves)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trunk", nargs="+", default=["results/runs/game_rapfi_B500M_W200M_20261214_224418.txt"])
    ap.add_argument("--seed-from", type=int, default=3, help="first black ply (1-based, odd) to seed")
    ap.add_argument("--seed-to", type=int, default=45)
    ap.add_argument("--bnodes", type=int, default=20_000_000); ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--wnodes", type=int, default=50_000_000)
    ap.add_argument("--confirm-black", type=int, default=100_000_000); ap.add_argument("--confirm-white", type=int, default=200_000_000)
    ap.add_argument("--threads", type=int, default=8); ap.add_argument("--depth-bonus", type=float, default=1.5)
    ap.add_argument("--max-hours", type=float, default=24); ap.add_argument("--stop-after", type=int, default=1)
    ap.add_argument("--out", default="results/linesearch/tree.jsonl")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    log = lambda rec: open(a.out, "a", encoding="utf-8").write(json.dumps(rec) + "\n")
    done, heap, seen = set(), [], set()
    if os.path.exists(a.out):  # resume
        for l in open(a.out, encoding="utf-8"):
            r = json.loads(l)
            if r["type"] == "expand": done.add(r["pos"])
            if r["type"] == "child" and r["pos"] not in seen:
                seen.add(r["pos"]); heapq.heappush(heap, (-r["score"], r["pos"]))
    def push(moves, e, why):
        k = key(moves)
        if k in seen or k in done: return
        seen.add(k); sc = e + a.depth_bonus * len(moves)
        heapq.heappush(heap, (-sc, k)); log({"type": "child", "pos": k, "eval": e, "score": sc, "why": why})
    for t in a.trunk:
        G = [tuple(map(int, x.split(","))) for x in open(t).read().split()]
        for ply in range(a.seed_from, min(a.seed_to, len(G)) + 1, 2):
            push(G[:ply - 1], 200 - (1 + a.depth_bonus) * (ply - 1), f"trunk {os.path.basename(t)} ply {ply}")
    t0, found = time.time(), []
    def win(moves, how):
        print("FOUND", how, key(moves), flush=True); log({"type": "found", "pos": key(moves), "how": how})
        found.append(list(moves))
    while heap and time.time() - t0 < a.max_hours * 3600 and len(found) < a.stop_after:
        negsc, k = heapq.heappop(heap)
        if k in done: continue
        moves = [tuple(map(int, x.split(","))) for x in k.split()] if k else []
        try: r = ask(moves, a.bnodes, a.k, a.threads)
        except Exception as e:
            log({"type": "error", "pos": k, "err": str(e)}); continue
        done.add(k)
        cands, seen_mv = [], set()
        for c in r["cands"]:
            mv = tuple(c["move"])
            if mv in seen_mv or mv in moves: continue
            seen_mv.add(mv); cands.append((mv, c["eval"]))
        if tuple(r["best"]) not in seen_mv: cands.insert(0, (tuple(r["best"]), summ_eval(r["summary"])))
        rec = {"type": "expand", "pos": k, "ply": len(moves) + 1, "cands": [[list(m), e] for m, e in cands],
               "summary": r["summary"], "sec": r["sec"], "children": []}
        best_e = ev(summ_eval(r["summary"]))
        if best_e is not None and best_e >= 100000:
            log(rec); win(moves + [tuple(r["best"])], "black node +M"); continue
        for mv, e in cands[:a.k]:
            m2 = moves + [mv]
            if five(m2): win(m2, "five"); break
            try: w = ask(m2, a.wnodes, 1, a.threads)
            except Exception as ex:
                rec["children"].append({"move": list(mv), "err": str(ex)}); continue
            we = ev(summ_eval(w["summary"])); bl = -we if we is not None else ev(e)
            wm = tuple(w["best"])
            rec["children"].append({"move": list(mv), "cand_eval": e, "white": list(wm), "white_eval": summ_eval(w["summary"]), "black_eval": bl, "sec": w["sec"]})
            if bl is not None and bl >= 100000: win(m2, "white sees -M"); break
            m3 = m2 + [wm]
            if five(m3): continue
            push(m3, bl if bl is not None else 0, f"from {k[-20:]} via {mv}")
        log(rec)
        print(f"[{(time.time()-t0)/60:6.1f}m] ply {len(moves)+1} best {r['best']} eval {summ_eval(r['summary'])} kids",
              [(c["move"], c.get("black_eval")) for c in rec["children"]], "frontier", len(heap), flush=True)
    # confirm: play each found line out Rapfi vs Rapfi
    for m in found:
        moves = list(m)
        print("CONFIRM from", key(moves), flush=True)
        while len(moves) < 121 and not five(moves):
            me = len(moves) % 2
            r = ask(moves, a.confirm_black if me == 0 else a.confirm_white, 1, a.threads)
            moves.append(tuple(r["best"]))
            print(" ", len(moves), "BW"[me], r["best"], summ_eval(r["summary"]), flush=True)
        res = ("black" if len(moves) % 2 == 1 else "white") + " five" if five(moves) else "draw"
        log({"type": "confirm", "start": key(m), "game": key(moves), "result": res})
        print("CONFIRMED", res, key(moves), flush=True)
    print("ALLDONE", flush=True)

if __name__ == "__main__":
    main()
