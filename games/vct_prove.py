"""VCT prover ("위협 공간 탐색") for 11x11 freestyle, black to move: black plays only THREATS, white only
the replies that actually refute the threat. Output is a certificate in the verify_proof format, so
nothing here has to be trusted: verify_proof.exe / verify_proof.py check every claim.

  black node:  five now -> "B id r c";  a VCF (fours only) -> "V id n" + F lines;  otherwise a
               threat move m: after m, if white passed, black would win by a VCF S.
  white node:  "X id k n" with the shared sequence S. Every white move w is either
               (a) answered by an immediate black five, or (b) S replayed after w still wins
               (the verifier's own rule), or (c) listed ("M r c") and proven recursively.
               The listed set R is computed with exactly the verifier's rules, so it contains the
               real defences and white's counter-fours and nothing else.
Search: AND/OR depth-first with iterative deepening on the number of black threat moves, failure
memo keyed by (board, depth), candidate threats ordered by |R| (fewest white defences first).
"""
import argparse, json, sys, time

N, K = 11, 5
CELLS = N * N
WIN = []                                   # all 5-cell windows
for r in range(N):
    for c in range(N):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cs = [(r + i * dr, c + i * dc) for i in range(K)]
            if all(0 <= a < N and 0 <= b < N for a, b in cs):
                WIN.append(tuple(a * N + b for a, b in cs))
WOF = [[] for _ in range(CELLS)]
for wi, w in enumerate(WIN):
    for x in w: WOF[x].append(wi)


def five_at(b, x, p):
    """does p's stone at x lie on 5 in a row (overlines count, freestyle)?"""
    for wi in WOF[x]:
        if all(b[y] == p for y in WIN[wi]): return True
    return False


def completing(b, p):
    """empty cells where p would make five."""
    out = set()
    for w in WIN:
        e = None; cnt = 0
        for y in w:
            v = b[y]
            if v == p: cnt += 1
            elif v == 0:
                if e is not None: cnt = -9; break
                e = y
            else: cnt = -9; break
        if cnt == 4 and e is not None: out.add(e)
    return out


def forcing_wins(b, seq):
    """verify_proof.forcing_wins, black (1) to move. Board restored."""
    placed = []
    try:
        for i, x in enumerate(seq):
            if b[x] != 0: return False
            b[x] = 1; placed.append(x)
            if five_at(b, x, 1): return i == len(seq) - 1
            if completing(b, 2): return False
            cells = completing(b, 1)
            if len(cells) >= 2: return i == len(seq) - 1
            if not cells or i == len(seq) - 1: return False
            g = next(iter(cells)); b[g] = 2; placed.append(g)
            if five_at(b, g, 2): return False
        return False
    finally:
        for x in placed: b[x] = 0


def four_moves(b, p):
    """empty cells that give p a four (a window with 3 p + 2 empty, no opponent)."""
    out = set()
    for w in WIN:
        cnt = 0; es = []
        for y in w:
            v = b[y]
            if v == p: cnt += 1
            elif v == 0: es.append(y)
            else: cnt = -9; break
        if cnt == 3 and len(es) == 2: out.update(es)
    return out


def threat_moves(b, p):
    """empty cells in a window with >= 2 p stones and no opponent stone (threes and fours)."""
    out = set()
    for w in WIN:
        cnt = 0; es = []
        for y in w:
            v = b[y]
            if v == p: cnt += 1
            elif v == 0: es.append(y)
            else: cnt = -9; break
        if cnt >= 2: out.update(es)
    return out


class VCT:
    def __init__(self, vcf_depth=12, max_r=10, node_limit=2_000_000):
        self.vcf_depth, self.max_r, self.node_limit = vcf_depth, max_r, node_limit
        self.vfail = {}; self.fail = {}; self.nodes = 0

    def key(self, b): return bytes(b)

    def vcf(self, b, depth):
        """black to move: list of black cells (verify_proof forcing sequence) or None."""
        c1 = completing(b, 1)
        if c1: return [next(iter(c1))]
        if depth <= 0: return None
        k = self.key(b)
        if self.vfail.get(k, -1) >= depth: return None
        c2 = completing(b, 2)
        if len(c2) >= 2: self.vfail[k] = 99; return None
        cands = c2 if c2 else four_moves(b, 1)
        for m in cands:
            b[m] = 1
            ok = None
            if not completing(b, 2):
                cells = completing(b, 1)
                if len(cells) >= 2: ok = [m]
                elif len(cells) == 1:
                    g = next(iter(cells)); b[g] = 2
                    if not five_at(b, g, 2):
                        r = self.vcf(b, depth - 1)
                        if r: ok = [m] + r
                    b[g] = 0
            b[m] = 0
            if ok: return ok
        self.vfail[k] = depth
        return None

    def refuters(self, b, seq):
        """white to move after a black threat: the white moves the certificate must list."""
        R = []
        for x in range(CELLS):
            if b[x]: continue
            b[x] = 2
            if five_at(b, x, 2): b[x] = 0; return None          # white wins: threat invalid
            if not completing(b, 1) and not forcing_wins(b, seq): R.append(x)
            b[x] = 0
        return R

    def prove(self, b, d):
        """black to move. Returns a proof tree or None."""
        self.nodes += 1
        if self.nodes > self.node_limit: raise TimeoutError
        c1 = completing(b, 1)
        if c1: return ("five", next(iter(c1)))
        s = self.vcf(b, self.vcf_depth)
        if s: return ("vcf", s)
        if d <= 0: return None
        k = self.key(b)
        if self.fail.get(k, -1) >= d: return None
        c2 = completing(b, 2)
        if len(c2) >= 2: self.fail[k] = 99; return None
        cands = c2 if c2 else threat_moves(b, 1)
        scored = []
        for m in cands:
            b[m] = 1
            if not completing(b, 2):
                seq = self.vcf(b, self.vcf_depth)
                if seq:
                    R = self.refuters(b, seq)
                    if R is not None and len(R) <= self.max_r: scored.append((len(R), m, seq, R))
            b[m] = 0
        scored.sort(key=lambda t: t[0])
        for _, m, seq, R in scored:
            b[m] = 1; subs = []
            for w in R:
                b[w] = 2
                t = self.prove(b, d - 1)
                b[w] = 0
                if t is None: break
                subs.append((w, t))
            b[m] = 0
            if len(subs) == len(R): return ("threat", m, seq, subs)
        self.fail[k] = d
        return None


def emit(tree):
    lines = ["H 11 11 5"]; nid = [0]
    def nxt():
        nid[0] += 1; return nid[0]
    def rc(x): return f"{x // N} {x % N}"
    def black(t):
        if t[0] == "five": lines.append(f"B {nxt()} {rc(t[1])}")
        elif t[0] == "vcf":
            lines.append(f"V {nxt()} {len(t[1])}"); lines.extend(f"F {rc(x)}" for x in t[1])
        else:
            _, m, seq, subs = t
            lines.append(f"B {nxt()} {rc(m)}")
            lines.append(f"X {nxt()} {len(subs)} {len(seq)}"); lines.extend(f"F {rc(x)}" for x in seq)
            for w, st in subs:
                lines.append(f"M {rc(w)}"); black(st)
    black(tree)
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="moves r,c in play order; black to move")
    ap.add_argument("--max-depth", type=int, default=12, help="max black threat moves (iterative deepening)")
    ap.add_argument("--vcf-depth", type=int, default=12)
    ap.add_argument("--max-r", type=int, default=10, help="skip threats with more white defences than this")
    ap.add_argument("--node-limit", type=int, default=2_000_000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    mv = [tuple(map(int, x.split(","))) for x in a.start.split()]
    if len(mv) % 2: sys.exit("black must be to move")
    b = bytearray(CELLS)
    for i, (r, c) in enumerate(mv): b[r * N + c] = 1 if i % 2 == 0 else 2
    S = VCT(a.vcf_depth, a.max_r, a.node_limit); t0 = time.time(); tree = None
    try:
        for d in range(0, a.max_depth + 1):
            tree = S.prove(b, d)
            print(f"depth {d}: {'PROVED' if tree else 'no'}  nodes {S.nodes}  {time.time() - t0:.1f}s", flush=True)
            if tree: break
    except TimeoutError:
        print(f"node limit {a.node_limit} reached  ({time.time() - t0:.1f}s)", flush=True)
    if tree and a.out:
        open(a.out, "w").write(emit(tree)); print("certificate ->", a.out)
    print(json.dumps({"proved": tree is not None, "nodes": S.nodes, "sec": round(time.time() - t0, 1)}))


if __name__ == "__main__":
    main()
