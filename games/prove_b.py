"""B -> A: turn Rapfi-mate (B) positions of the graded map into verified certificates.
For each B position (black to move), run book_prove from it and accept ONLY if BOTH verifiers
(verify_proof.exe and verify_proof.py) print VERIFIED for that start. Shortest Rapfi mates first.
Appends results/quasi500/A.jsonl {moves, ply, reply, mate, win, v_c, v_py, sec}. Resumable."""
import hashlib, json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else 'results/quasi500/B_list.jsonl'
MIN = sys.argv[2] if len(sys.argv) > 2 else '3'
WORKERS = sys.argv[3] if len(sys.argv) > 3 else '2'
OUT = os.path.join(HERE, os.environ.get('A_OUT', 'results/quasi500/A.jsonl'))
env = dict(os.environ, MNK_SERVE=os.path.join(HERE, 'mnk_serve8.exe'))
done = {json.loads(l)['moves'] for l in open(OUT)} if os.path.exists(OUT) else set()
for l in open(os.path.join(HERE, SRC)):
    d = json.loads(l)
    if d['moves'] in done: continue
    D = os.path.join(HERE, 'results/quasi500/prove', f"p{d['ply']}_" + hashlib.md5(d['moves'].encode()).hexdigest()[:10])
    os.makedirs(os.path.join(D, 'db', 'certs'), exist_ok=True); os.makedirs(os.path.join(D, 'certs'), exist_ok=True)
    t = time.time(); proof = os.path.join(D, 'proof.txt')
    cmd = [sys.executable, '-u', 'book_prove.py', '--minutes', MIN, '--probe', '5', '--cert-sec', '20', '--tt', '23',
           '--start', d['moves'], '--db', os.path.join(HERE, 'results/quasi500/db_shared'), '--cache', f'{D}/cache.jsonl', '--certdir', f'{D}/certs',
           '--out', proof, '--progress', f'{D}/progress.jsonl', '--report-sec', '30', '--workers', WORKERS,
           '--threat-first', '1', '--k-first', '1', '--widen-pn', '10', '--rapfi-nodes', '100000']
    with open(f'{D}/run.log', 'a') as lf: subprocess.run(cmd, cwd=HERE, stdout=lf, stderr=subprocess.STDOUT, env=env)
    res = {'ply': d['ply'], 'reply': d['reply'], 'mate': d.get('mate'), 'moves': d['moves'], 'dir': D, 'sec': round(time.time() - t), 'win': False}
    if os.path.exists(proof) and os.path.getsize(proof) > 0:
        v1 = subprocess.run([os.path.join(HERE, 'verify_proof.exe'), proof, '--game', '11,11,5', '--start', d['moves']],
                            cwd=HERE, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()[:200]
        v2 = subprocess.run([sys.executable, '-I', 'verify_proof.py', proof, '--game', '11,11,5', '--start', d['moves']],
                            cwd=HERE, capture_output=True, text=True, stdin=subprocess.DEVNULL).stdout.strip()[:200]
        res.update(v_c=v1, v_py=v2, win=v1.startswith('VERIFIED') and v2.startswith('VERIFIED'))
    open(OUT, 'a').write(json.dumps(res) + '\n')
    print(f"W{d['ply']:2d} {d['reply']:5s} M{d.get('mate')}: {'A (verified)' if res['win'] else 'not proved'}  {res['sec']}s", flush=True)
print('ALLDONE', flush=True)
