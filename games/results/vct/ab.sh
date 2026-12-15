cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
export MNK_SERVE="$PWD/mnk_serve8.exe"
python - <<'PY'
import json, subprocess, sys, time, os, shutil
H=json.load(open('results/vct/hard.json'))
for d in H:
    for mode, extra in (('vct', ['--vct-sec','3']), ('base', [])):
        D=f"results/vct/ab/{d['ply']}_{d['reply'].replace(',','_')}_{mode}"
        shutil.rmtree(D, ignore_errors=True); os.makedirs(D+'/db/certs'); os.makedirs(D+'/certs')
        cmd=[sys.executable,'-u','book_prove.py','--minutes','10','--probe','5','--cert-sec','20','--tt','23','--start',d['moves'],
             '--db',D+'/db','--cache',D+'/cache.jsonl','--certdir',D+'/certs','--out',D+'/proof.txt','--progress',D+'/progress.jsonl',
             '--report-sec','30','--workers','2','--threat-first','1','--k-first','1','--widen-pn','10','--rapfi-nodes','100000']+extra
        t=time.time(); subprocess.run(cmd, stdout=open(D+'/run.log','w'), stderr=subprocess.STDOUT)
        ok=os.path.exists(D+'/proof.txt') and os.path.getsize(D+'/proof.txt')>0
        v=''
        if ok:
            v=subprocess.run(['./verify_proof.exe',D+'/proof.txt','--game','11,11,5','--start',d['moves']],capture_output=True,text=True).stdout[:90]
        print(d['ply'],d['reply'],d['eval'],mode,'PROVED' if ok else 'open',round(time.time()-t),'s',v,flush=True)
PY
echo ALLDONE
