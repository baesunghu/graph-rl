# Rapfi node budget inside book_prove: 100k (current) vs 1M vs 10M, fresh DB per run
cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH" MNK_SERVE="$PWD/mnk_serve8.exe"
S=results/rapfi_ab
ST16="5,5 5,6 3,5 4,4 4,6 4,5 5,7 2,4 6,4 3,7 3,4 7,5 6,3 4,3 6,5 6,6"; ST14="5,5 5,6 3,5 4,4 4,6 4,5 5,7 2,4 6,4 3,7 3,4 7,5 6,3 4,3"
run() { name=$1; ST=$2; MIN=$3; RN=$4; D="$S/$name"; rm -rf "$D"; mkdir -p "$D/db/certs" "$D/certs"
  python -u book_prove.py --minutes $MIN --probe 5 --cert-sec 20 --tt 25 --start "$ST" --db "$D/db" \
    --cache "$D/cache.jsonl" --certdir "$D/certs" --out "$D/proof.txt" --progress "$D/progress.jsonl" --report-sec 15 \
    --search-sims 16 --threat-first 1 --k-first 1 --widen-pn 10 --rapfi-nodes $RN > "$D/run.log" 2>&1
  python - "$D" "$name" <<'P'
import json, sys
D, name = sys.argv[1:]
L = [json.loads(l) for l in open(D + "/progress.jsonl") if l.strip()]; x = L[-1]
print(name, f"t={x['t']:.0f}", x["status"], "probes", x["probes"], "rapfi", x["rapfi"], "needed_b", x["needed"]["b"], "certs", x["certs"], "pv", x["pv"][:6], flush=True)
P
  if [ -s "$D/proof.txt" ]; then ./verify_proof.exe "$D/proof.txt" --game 11,11,5 --start "$ST" | head -c 120; echo; python -I verify_proof.py "$D/proof.txt" --game 11,11,5 --start "$ST" | head -c 120; echo; fi
}
for rep in 1 2; do
  for RN in 100000 1000000 10000000; do run "16_${RN}_r$rep" "$ST16" 3 $RN; done
  for RN in 100000 1000000 10000000; do run "14_${RN}_r$rep" "$ST14" 8 $RN; done
done
echo ALLDONE
