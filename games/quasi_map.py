"""Quasi-proof map ("준증명 지도") for 11x11 freestyle: an AND/OR search whose leaves are Rapfi mate
verdicts instead of certificates.

  white node (white to move): QUASI if Rapfi says white is mated (-M). Otherwise list white's replies
      with multi-PV (k grows 8 -> 16 -> 32) until the worst listed reply is already -M (Rapfi orders
      replies best-first, so every unlisted reply is at least as bad for white). Each listed non-mate
      reply becomes a black node that must be QUASI. If even 32 replies are not enough -> OPEN_WIDE.
  black node (black to move): QUASI if Rapfi sees +M. Otherwise try Rapfi's top-k candidates
      (best first); QUASI as soon as one candidate's white node is QUASI. None -> OPEN.
  Depth limit: a node deeper than --extra plies below its target is OPEN_DEEP (not searched).

Everything is a Rapfi judgement, NOT a proof: QUASI = "Rapfi finds a forced win for black". Results
(with every open leaf and its eval) are cached in --cache (jsonl) by transposition key, so runs resume
and later targets reuse earlier work. Targets: white-to-move prefixes of --line (old ladder game).
"""
import argparse, json, os, sys, time
from rapfi_multipv import ask

def ev(e):
    if e is None: return None
    e = str(e).strip()
    if "M" in e: return -10**6 if e.startswith("-") else 10**6
    try: return int(e)
    except ValueError: return None

def tkey(moves):  # transposition key: black stones | white stones
    b = sorted(moves[0::2]); w = sorted(moves[1::2])
    return " ".join(f"{r},{c}" for r, c in b) + "|" + " ".join(f"{r},{c}" for r, c in w)

def five_any(moves):
    for side in (0, 1):
        st = set(map(tuple, moves[side::2]))
        for (r, c) in st:
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                if all((r + i * dr, c + i * dc) in st for i in range(5)): return side
    return None

class QMap:
    def __init__(self, a):
        self.a = a; self.cache = {}; self.calls = 0; self.t0 = time.time()
        if os.path.exists(a.cache):
            for l in open(a.cache, encoding="utf-8"):
                r = json.loads(l); self.cache[r["key"]] = r
        self.open = []   # (depth, kind, moves, eval)

    def save(self, rec):
        self.cache[rec["key"]] = rec
        with open(self.a.cache, "a", encoding="utf-8") as f: f.write(json.dumps(rec) + "\n")

    def rapfi(self, moves, k, nodes=None):
        import re
        self.calls += 1
        try:
            r = ask(moves, nodes or self.a.nodes, k, self.a.threads)
        except Exception as ex:              # engine hang/death: record and treat as unknown (= not covered)
            with open(os.path.join(os.path.dirname(self.a.cache) or ".", "engine_fail.jsonl"), "a") as f:
                f.write(json.dumps({"moves": [list(m) for m in moves], "err": str(ex)}) + "\n")
            print(f"  ! engine {ex} at {len(moves)} stones", flush=True)
            return None, []
        cands, seen = [], set()
        occ = set(map(tuple, moves))
        for c in r["cands"]:
            m = tuple(c["move"])
            if m in seen or m in occ: continue
            seen.add(m); cands.append((m, c["eval"]))
        cands.sort(key=lambda t: -(ev(t[1]) if ev(t[1]) is not None else -10**7))   # PV lines come from mixed depths
        mm = re.search(r"Eval (\S+)", r["summary"] or ""); top = mm.group(1) if mm else None
        best = tuple(r["best"])
        if top is None and best not in occ and five_any(list(moves) + [best]) == len(moves) % 2:
            top = "+M1"   # Rapfi answers an immediate five instantly, without an eval line
        if best not in seen and best not in occ: cands.insert(0, (best, top))
        return top, cands

    def log(self, depth, msg):
        print(f"[{(time.time()-self.t0)/60:6.1f}m calls {self.calls:5d}] {'  ' * depth}{msg}", flush=True)

    def white(self, moves, depth):
        """QUASI iff every legal white reply leads to a QUASI black node (no ordering assumptions)."""
        k = tkey(moves)
        if k in self.cache and self.cache[k]["status"] != "OPEN_DEEP": return self.cache[k]["status"]
        if five_any(moves) == 0: return "QUASI"
        if depth > self.a.extra:
            self.open.append((depth, "deep", list(moves), None)); return "OPEN_DEEP"
        top, _ = self.rapfi(moves, 1)
        if ev(top) is not None and ev(top) <= -10**6:   # Rapfi: white's best reply is mated
            self.save({"key": k, "moves": [list(m) for m in moves], "side": "W", "status": "QUASI", "eval": top})
            self.log(depth, f"W ply {len(moves)+1}: Rapfi {top} -> QUASI"); return "QUASI"
        occ = set(map(tuple, moves))
        legal = [(r, c) for r in range(11) for c in range(11) if (r, c) not in occ]
        live = []
        for m in legal:                                  # cheap check of EVERY reply
            m2 = moves + [m]
            if five_any(m2) == 1: live.append((m, "white five")); continue
            kk = tkey(m2)
            if kk in self.cache and self.cache[kk]["status"] == "QUASI": continue
            t2, _ = self.rapfi(m2, 1, self.a.quick_nodes)
            if ev(t2) is not None and ev(t2) >= 10**6:
                self.save({"key": kk, "moves": [list(x) for x in m2], "side": "B", "status": "QUASI", "eval": t2, "quick": True})
                continue
            live.append((m, t2))
        live.sort(key=lambda t: (ev(t[1]) if ev(t[1]) is not None else -10**7))   # hardest (lowest black eval) first
        self.log(depth, f"W ply {len(moves)+1}: eval {top}, {len(legal)} replies, {len(live)} not quick-mated: {[(list(m), e) for m, e in live][:12]}")
        status, detail = "QUASI", []
        for m, e in live:
            s = "LOST" if e == "white five" else self.black(moves + [m], depth + 1)
            detail.append([list(m), e, s])
            if s != "QUASI":
                status = "OPEN_DEEP" if s == "OPEN_DEEP" and status in ("QUASI", "OPEN_DEEP") else "OPEN"
                if not self.a.exhaustive: break           # one open reply already makes this node open
        self.save({"key": k, "moves": [list(m) for m in moves], "side": "W", "status": status, "eval": top, "replies": detail})
        return status

    def black(self, moves, depth):
        k = tkey(moves)
        if k in self.cache and self.cache[k]["status"] != "OPEN_DEEP": return self.cache[k]["status"]
        if five_any(moves) == 1: return "LOST"
        if depth > self.a.extra:
            self.open.append((depth, "deep", list(moves), None)); return "OPEN_DEEP"
        top, cands = self.rapfi(moves, self.a.k)
        if ev(top) is not None and ev(top) >= 10**6:
            self.save({"key": k, "moves": [list(m) for m in moves], "side": "B", "status": "QUASI", "eval": top})
            self.log(depth, f"B ply {len(moves)+1}: Rapfi {top} -> QUASI"); return "QUASI"
        self.log(depth, f"B ply {len(moves)+1}: eval {top}, trying {[(list(m), e) for m, e in cands[:self.a.k]]}")
        tried = []
        for m, e in cands[:self.a.k]:
            s = self.white(moves + [m], depth + 1); tried.append([list(m), e, s])
            if s == "QUASI":
                self.save({"key": k, "moves": [list(x) for x in moves], "side": "B", "status": "QUASI", "eval": top, "via": list(m), "tried": tried})
                return "QUASI"
        st = "OPEN_DEEP" if any(t[2] == "OPEN_DEEP" for t in tried) else "OPEN"
        self.save({"key": k, "moves": [list(x) for x in moves], "side": "B", "status": st, "eval": top, "tried": tried})
        self.open.append((depth, "black", list(moves), top))
        return st

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--line", default="results/runs/game_20261025_065742.txt")
    ap.add_argument("--targets", default="10,8,6,4,2", help="white plies (1-based) to map, in order")
    ap.add_argument("--nodes", type=int, default=50_000_000); ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--k", type=int, default=3, help="black candidates tried per black node")
    ap.add_argument("--quick-nodes", type=int, default=5_000_000, help="Rapfi budget for the per-reply mate check")
    ap.add_argument("--exhaustive", type=int, default=1, help="1: keep mapping a white node's other replies after one is open")
    ap.add_argument("--extra", type=int, default=4, help="max plies below a target before OPEN_DEEP")
    ap.add_argument("--cache", default="results/quasi/cache.jsonl"); ap.add_argument("--report", default="results/quasi/report.jsonl")
    ap.add_argument("--positions", default=None, help="jsonl of black-to-move positions {moves:'r,c ...'} to map instead of --targets")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.cache), exist_ok=True)
    G = [tuple(map(int, x.split(","))) for x in open(a.line).read().split()]
    Q = QMap(a)
    if a.positions:
        done = set()
        if os.path.exists(a.report):
            done = {json.loads(l).get("moves") for l in open(a.report, encoding="utf-8")}
        for l in open(a.positions, encoding="utf-8"):
            d = json.loads(l)
            if d.get("covered") or d["moves"] in done: continue
            pos = [tuple(map(int, x.split(","))) for x in d["moves"].split()]
            Q.open = []; t0 = time.time()
            print(f"===== position: white ply {d.get('ply')} reply {d.get('reply')} (black eval {d.get('eval')}) =====", flush=True)
            s = Q.black(pos, 0)
            rep = {"moves": d["moves"], "ply": d.get("ply"), "reply": d.get("reply"), "eval0": d.get("eval"), "status": s,
                   "sec": round(time.time() - t0), "calls": Q.calls,
                   "open": [{"depth": dd, "kind": kd, "moves": " ".join(f"{r},{c}" for r, c in m), "eval": e} for dd, kd, m, e in Q.open]}
            with open(a.report, "a", encoding="utf-8") as f: f.write(json.dumps(rep) + "\n")
            print(f"===== W{d.get('ply')} {d.get('reply')}: {s}  ({rep['sec']}s) =====", flush=True)
        print("ALLDONE", flush=True); return
    for t in map(int, a.targets.split(",")):
        Q.open = []; t0 = time.time()
        pos = [tuple(m) for m in G[:t - 1]]       # white to move at ply t
        print(f"===== target: white ply {t} ({len(pos)} stones) =====", flush=True)
        s = Q.white(pos, 0)
        rep = {"target_ply": t, "status": s, "sec": round(time.time() - t0), "calls": Q.calls,
               "open": [{"depth": d, "kind": kd, "moves": " ".join(f"{r},{c}" for r, c in m), "eval": e} for d, kd, m, e in Q.open]}
        with open(a.report, "a", encoding="utf-8") as f: f.write(json.dumps(rep) + "\n")
        print(f"===== white ply {t}: {s}  open leaves {len(Q.open)}  ({rep['sec']}s) =====", flush=True)
    print("ALLDONE", flush=True)

if __name__ == "__main__":
    main()
