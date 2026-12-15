"""Graded quasi map ("등급 지도") over the 500M ladder line, from cached Rapfi results only.
Grades of a white reply (black to move after it):  A = verified certificate (none yet on this line),
B = Rapfi +M (quick 1M check or 50M recheck),  C = Rapfi eval >= T (no mate seen; strongest available budget),
D = eval < T (black ahead but below the C bar) -> work list.  A white node's grade = its worst reply."""
import json, sys
from quasi_map import tkey, ev
T = int(sys.argv[1]) if len(sys.argv) > 1 else 100
G = [tuple(map(int, x.split(','))) for x in open('results/runs/game_rapfi_B500M_W200M_20261214_224418.txt').read().split()]
C1 = {json.loads(l)['key']: json.loads(l) for l in open('results/quasi500/cache1.jsonl')}
P2 = {json.loads(l)['moves']: json.loads(l) for l in open('results/quasi500/pass2.jsonl')}
import os
AV = set()                                  # doubly-verified certificates (B -> A)
if os.path.exists('results/quasi500/A.jsonl'):
    for l in open('results/quasi500/A.jsonl'):
        r = json.loads(l)
        if r.get('win'): AV.add(r['moves'])
LIFT = {}                                   # 200M rechecks (C->B lift); a +M there upgrades to B
if os.path.exists('results/quasi500/lift.jsonl'):
    for l in open('results/quasi500/lift.jsonl'): r = json.loads(l); LIFT[r['moves']] = r
fmt = lambda mv: ' '.join(f'{r},{c}' for r, c in mv)
rows, D, Cl = [], [], []
for t in range(2, 30, 2):
    pos = G[:t - 1]; rec = C1[tkey(pos)]
    live = {tuple(m): e for m, e, s in rec['replies']}
    n_legal = 121 - len(pos); cnt = {'A': 0, 'B': 0, 'C': 0, 'D': 0}
    for m, e in live.items():
        if m == G[t - 1]: continue
        mv = fmt(pos + [m]); p = P2.get(mv); src = '1M'
        if p: e, src = p['eval'], '50M'
        if mv in LIFT and LIFT[mv]['eval'] is not None: e, src = LIFT[mv]['eval'], '200M'
        if mv in AV: g = 'A'
        elif ev(e) is not None and ev(e) >= 10**6: g = 'B'
        elif ev(e) is not None and ev(e) >= T: g = 'C'; Cl.append({'ply': t, 'reply': f'{m[0]},{m[1]}', 'eval': e, 'src': src, 'moves': mv})
        else: g = 'D'; D.append({'ply': t, 'reply': f'{m[0]},{m[1]}', 'eval': e, 'src': src, 'moves': mv})
        cnt[g] += 1
    qm = [f'{r},{c}' for r in range(11) for c in range(11) if (r, c) not in set(pos) and (r, c) != G[t - 1] and (r, c) not in live]
    for m in qm:                                                        # quick-mated replies: B, or A if certified
        if fmt(pos + [tuple(map(int, m.split(',')))]) in AV: cnt['A'] += 1
        else: cnt['B'] += 1
    rows.append({'ply': t, 'legal': n_legal, **cnt, 'grade': 'D' if cnt['D'] else 'C' if cnt['C'] else 'B' if cnt['B'] else 'A'})
D.sort(key=lambda d: (ev(d['eval']) if ev(d['eval']) is not None else -1))
json.dump({'T': T, 'rows': rows}, open('results/quasi500/graded_map.json', 'w'), indent=1)
open('results/quasi500/C_list.jsonl', 'w').write(''.join(json.dumps(d) + '\n' for d in Cl))
open('results/quasi500/D_list.jsonl', 'w').write(''.join(json.dumps(d) + '\n' for d in D))
tot = {k: sum(r[k] for r in rows) for k in 'ABCD'}
for r in rows: print(f"W{r['ply']:2d} legal {r['legal']:3d}  A {r['A']:3d}  B {r['B']:3d}  C {r['C']:3d}  D {r['D']:3d}  -> {r['grade']}")
print('total', tot, ' D list', len(D))
