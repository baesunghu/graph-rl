"""Run the C++ VCT prover (PNS mode) on graded-map positions; accept only doubly-verified certificates.
usage: python vct_batch.py LIST.jsonl OUT.jsonl [seconds] [max_r]"""
import json, os, subprocess, sys, time, hashlib
HERE = os.path.dirname(os.path.abspath(__file__))
src, out = sys.argv[1], sys.argv[2]
sec = sys.argv[3] if len(sys.argv) > 3 else '120'; mr = sys.argv[4] if len(sys.argv) > 4 else '30'
done = {json.loads(l)['moves'] for l in open(out)} if os.path.exists(out) else set()
os.makedirs(os.path.join(HERE, 'results/vct/certs'), exist_ok=True)
env = dict(os.environ, VCT_PNS='1')
for l in open(src):
    d = json.loads(l)
    if d['moves'] in done or len(d['moves'].split()) % 2: continue
    cert = os.path.join(HERE, 'results/vct/certs', hashlib.md5(d['moves'].encode()).hexdigest()[:12] + '.txt')
    t = time.time()
    r = subprocess.run([os.path.join(HERE, 'vct.exe'), d['moves'], cert, '30', '16', mr, '20000000', sec],
                       capture_output=True, text=True, env=env, cwd=HERE)
    res = {'ply': d.get('ply'), 'reply': d.get('reply'), 'eval': d.get('eval'), 'moves': d['moves'], 'sec': round(time.time() - t, 1),
           'log': r.stdout.strip().splitlines()[-1:] , 'win': False}
    if r.returncode == 0 and os.path.exists(cert):
        v1 = subprocess.run([os.path.join(HERE, 'verify_proof.exe'), cert, '--game', '11,11,5', '--start', d['moves']], capture_output=True, text=True).stdout.strip()
        v2 = subprocess.run([sys.executable, '-I', 'verify_proof.py', cert, '--game', '11,11,5', '--start', d['moves']], capture_output=True, text=True, cwd=HERE).stdout.strip()
        res.update(cert=cert, v_c=v1[:160], v_py=v2[:160], win=v1.startswith('VERIFIED') and v2.startswith('VERIFIED'))
    open(out, 'a').write(json.dumps(res) + '\n')
    print(f"W{d.get('ply')} {d.get('reply')} ({d.get('eval')}): {'A (VCT, verified)' if res['win'] else 'no'}  {res['sec']}s", flush=True)
print('ALLDONE', flush=True)
