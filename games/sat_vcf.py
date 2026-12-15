"""VCF as SAT ("숫자 넣기 조합 찾기"): black to move; find black cells b1..bL and white blocks
w1..w(L-1) such that every w_t completes a black line of the board after b_t (so it is the block),
and after b_L some line is all black. White's choices vanish (each block is forced), so the
alternating game becomes a pure existence question = SAT.

The encoding leaves out the side conditions (white must have no four of its own, exactly one
black completing cell before the last step, the block must not make white five). Each SAT model is
therefore replayed with verify_proof's forcing_wins rule; a model that fails is cut off by a
blocking clause on its black moves and the solver is asked again (counterexample-guided).
A sequence returned here is exactly what a "V" record needs; the verifiers re-check it anyway.

usage: python sat_vcf.py "r,c r,c ..." [max_len]
"""
import sys, time
from itertools import count
from pysat.solvers import Cadical153
from pysat.card import CardEnc, EncType
from pysat.formula import IDPool
from vct_prove import WIN, WOF, N, CELLS, forcing_wins, completing


def sat_vcf(b, L, budget_models=2000):
    """b: bytearray board (black to move). Returns list of black cells or None, plus stats."""
    alive = [wi for wi, w in enumerate(WIN) if not any(b[y] == 2 for y in w)]
    rel = sorted({y for wi in alive for y in WIN[wi] if b[y] == 0})
    if not rel: return None, {}
    pool = IDPool(); V = {}
    def var(*k):
        if k not in V: V[k] = pool.id(k)
        return V[k]
    cl = []
    for t in range(1, L + 1):
        bs = [var('b', t, c) for c in rel]
        cl += CardEnc.equals(lits=bs, bound=1, vpool=pool, encoding=EncType.seqcounter).clauses
        if t < L:
            ws = [var('w', t, c) for c in rel]
            cl += CardEnc.equals(lits=ws, bound=1, vpool=pool, encoding=EncType.seqcounter).clauses
    for c in rel:                                   # each cell used at most once over all steps
        uses = [var('b', t, c) for t in range(1, L + 1)] + [var('w', t, c) for t in range(1, L)]
        for i in range(len(uses)):
            for j in range(i + 1, len(uses)): cl.append([-uses[i], -uses[j]])
    def black_by(x, t):                             # literal list: x is black at time t (after b_t)
        if b[x] == 1: return None                   # always true
        if b[x] == 2: return []                     # never
        return [var('b', s, x) for s in range(1, t + 1)]
    def need_black(f, x, t):
        lits = black_by(x, t)
        if lits is None: return
        cl.append([-f] + lits)
    def no_white_before(f, x, t):                   # x not taken by white in steps < t (initial white excluded by 'alive')
        for s in range(1, t):
            cl.append([-f, -var('w', s, x)])
    for t in range(1, L):                           # w_t must complete some black line after b_t
        for c in rel:
            opts = []
            for wi in WOF[c]:
                if wi not in alive_set: continue
                f = var('f', t, wi, c); opts.append(f)
                for x in WIN[wi]:
                    if x == c: continue
                    need_black(f, x, t); no_white_before(f, x, t + 1)
            cl.append([-var('w', t, c)] + opts)
    goals = []
    for wi in alive:                                # after b_L a line is all black
        g = var('g', wi); goals.append(g)
        for x in WIN[wi]:
            need_black(g, x, L); no_white_before(g, x, L)
    cl.append(goals)
    S = Cadical153(bootstrap_with=cl); models = 0
    try:
        while S.solve():
            models += 1
            M = set(l for l in S.get_model() if l > 0)
            seq = [next(c for c in rel if V[('b', t, c)] in M) for t in range(1, L + 1)]
            # the replay may already win before step L (double four): trim to the winning prefix
            for k in range(1, L + 1):
                if forcing_wins(b, seq[:k]): return seq[:k], {'models': models, 'vars': len(V), 'clauses': len(cl)}
            S.add_clause([-V[('b', t, seq[t - 1])] for t in range(1, L + 1)])
            if models >= budget_models: break
    finally:
        S.delete()
    return None, {'models': models, 'vars': len(V), 'clauses': len(cl)}


alive_set = set()

def main():
    global alive_set
    mv = [tuple(map(int, x.split(','))) for x in sys.argv[1].split()]
    Lmax = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    b = bytearray(CELLS)
    for i, (r, c) in enumerate(mv): b[r * N + c] = 1 if i % 2 == 0 else 2
    alive_set = {wi for wi, w in enumerate(WIN) if not any(b[y] == 2 for y in w)}
    t0 = time.time()
    for L in range(1, Lmax + 1):
        seq, st = sat_vcf(b, L)
        print(f"L={L}: {'FOUND ' + ' '.join(f'{x // N},{x % N}' for x in seq) if seq else 'none'}  {st}  {time.time() - t0:.1f}s", flush=True)
        if seq: break


if __name__ == '__main__':
    main()
