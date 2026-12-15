"""Black-mistake scan for a Rapfi game: for each black decision in a ply range, run Rapfi multi-PV
(YXNBEST k) on the position before that move and record every candidate's eval + PV, so we can see
whether black had a stronger (or forced-win) alternative to the move actually played.
Fresh engine per position; an engine that dies is recorded as an error instead of hanging.
Usage: python rapfi_multipv.py --game results/runs/game_x.txt --plies 19-61 --nodes 100000000 --k 5"""
import argparse, json, os, re, subprocess, threading, queue, time
D = r"C:\Users\My PC\Desktop\final\engines\rapfi"
N = int(os.environ.get("RAPFI_N", "11"))   # board size
COLS = "ABCDEFGHIJK"

def sq(tok):  # "D2" -> (r, c) with r = number-1, c = letter index
    return (int(tok[1:]) - 1, COLS.index(tok[0]))

IDLE = 300

def ask(moves, nodes, k, threads):
    p = subprocess.Popen([os.path.join(D, "pbrain-rapfi-windows-avx2.exe")], cwd=D, stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    q = queue.Queue()
    threading.Thread(target=lambda: ([q.put(l.rstrip()) for l in p.stdout], q.put(None)), daemon=True).start()
    send = lambda x: (p.stdin.write(x + "\n"), p.stdin.flush())
    def until(pred, tmo, idle=IDLE):
        t0 = tl = time.time()
        while time.time() - t0 < tmo:
            try: l = q.get(timeout=5)
            except queue.Empty:
                if time.time() - tl > idle:      # engine silent too long (seen: hung at 0 CPU) -> give up
                    p.kill(); raise RuntimeError("idle")
                continue
            tl = time.time()
            if l is None: raise RuntimeError("engine died")
            yield l
            if pred(l): return
        raise RuntimeError("timeout")
    send(f"START {N}")
    for l in until(lambda l: l == "OK", 30): pass
    for c in ("INFO rule 0", f"INFO thread_num {threads}", f"INFO max_node {nodes}", "INFO timeout_turn 100000000",
              "INFO timeout_match 1000000000", "INFO max_memory 0"):
        send(c)
    me = len(moves) % 2
    send("YXBOARD")
    for i, (r, c) in enumerate(moves): send(f"{c},{r},{1 if i % 2 == me else 2}")
    send("DONE")
    t = time.time(); send(f"YXNBEST {k}")
    pvs, last_depth, final = {}, "", None
    for l in until(lambda l: re.fullmatch(r"\d+,\d+", l) is not None, 6 * 3600):
        m = re.match(r"MESSAGE \((\d+)\) (\S+) \| (\S+) \| (.*)", l)
        if m:
            pvs[int(m.group(1))] = {"eval": m.group(2), "depth": m.group(3), "pv": m.group(4).split()}
        elif "Speed" in l: last_depth = l
        elif re.fullmatch(r"\d+,\d+", l): final = l
    try: send("END")
    except Exception: pass
    try: p.wait(5)
    except Exception: p.kill()
    x, y = map(int, final.split(","))
    cands = [dict(v, move=list(sq(v["pv"][0]))) for _, v in sorted(pvs.items())]
    return {"best": [y, x], "cands": cands, "summary": last_depth[8:], "sec": round(time.time() - t, 1)}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True); ap.add_argument("--plies", default="19-61")
    ap.add_argument("--nodes", type=int, default=100_000_000); ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--side", default="B", help="B, W or BW")
    ap.add_argument("--out", default="results/blunder_scan.jsonl")
    a = ap.parse_args()
    G = [tuple(map(int, x.split(","))) for x in open(a.game).read().split()]
    lo, hi = map(int, a.plies.split("-"))
    for ply in range(lo, hi + 1):  # ply is 1-based: the move G[ply-1] is decided on the position G[:ply-1]
        side = "B" if ply % 2 == 1 else "W"
        if side not in a.side: continue
        rec = {"ply": ply, "side": side, "played": list(G[ply - 1]), "nodes": a.nodes, "k": a.k}
        try: rec.update(ask(G[:ply - 1], a.nodes, a.k, a.threads))
        except Exception as e: rec["error"] = str(e)
        with open(a.out, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")
        c = rec.get("cands", [])
        print(ply, side, "played", rec["played"], "best", rec.get("best"), [(x["move"], x["eval"]) for x in c], rec.get("sec"), rec.get("error", ""), flush=True)
    print("ALLDONE", flush=True)

if __name__ == "__main__":
    main()
