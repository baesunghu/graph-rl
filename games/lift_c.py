"""C->B lift: re-check every C-grade reply (black to move) once at a big Rapfi budget; +M => B.
Order: plies 4-28 first (highest eval first: likeliest to show a mate), then ply 2. Appends lift.jsonl (resumable)."""
import json, os, re, sys
from rapfi_multipv import ask
from quasi_map import ev
NODES = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000_000
TH = int(sys.argv[2]) if len(sys.argv) > 2 else 4
OUT = 'results/quasi500/lift.jsonl'
done = {json.loads(l)['moves'] for l in open(OUT)} if os.path.exists(OUT) else set()
L = [json.loads(l) for l in open('results/quasi500/C_list.jsonl')]
L.sort(key=lambda d: (d['ply'] == 2, -(ev(d['eval']) or 0)))
for d in L:
    if d['moves'] in done: continue
    mv = [tuple(map(int, x.split(','))) for x in d['moves'].split()]
    try: r = ask(mv, NODES, 1, TH)
    except Exception as ex: print(f"W{d['ply']} {d['reply']} fail {ex}", flush=True); continue
    m = re.search(r"Eval (\S+)", r['summary'] or ''); e = m.group(1) if m else None
    rec = {'ply': d['ply'], 'reply': d['reply'], 'moves': d['moves'], 'eval_before': d['eval'], 'eval': e, 'nodes': NODES,
           'best': r['best'], 'sec': r['sec'], 'B': ev(e) is not None and ev(e) >= 10**6}
    open(OUT, 'a').write(json.dumps(rec) + '\n')
    print(f"W{d['ply']:2d} {d['reply']:5s} {d['eval']:>5s} -> {e}{'  => B' if rec['B'] else ''}  ({r['sec']}s)", flush=True)
print('ALLDONE', flush=True)
