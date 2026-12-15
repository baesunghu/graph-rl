# After A/B2 finishes: try to PROVE black wins from game positions (black to move), latest first.
cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH" MNK_SERVE="$PWD/mnk_serve8.exe"
until grep -q ALLDONE results/rapfi_ab2/summary.log 2>/dev/null; do sleep 60; done; date
G=$(cat results/runs/game_rapfi_B500M_W200M_20261214_224418.txt)
for n in 44 40 36 32 28 24; do
  ST=$(echo $G | cut -d' ' -f1-$n); D=results/blunder/prove_$n; rm -rf "$D"; mkdir -p "$D/db/certs" "$D/certs"
  python -u book_prove.py --minutes 20 --probe 5 --cert-sec 20 --tt 25 --start "$ST" --db "$D/db" \
    --cache "$D/cache.jsonl" --certdir "$D/certs" --out "$D/proof.txt" --progress "$D/progress.jsonl" --report-sec 30 \
    --search-sims 16 --threat-first 1 --k-first 1 --widen-pn 10 --rapfi-nodes 100000 > "$D/run.log" 2>&1
  echo "== $n stones: $(grep -E '^RESULT' $D/run.log | tail -1) $(tail -c 300 $D/progress.jsonl | grep -o '"status": "[a-z]*"' | tail -1)"
  if [ -s "$D/proof.txt" ]; then ./verify_proof.exe "$D/proof.txt" --game 11,11,5 --start "$ST" | head -c 150; echo; python -I verify_proof.py "$D/proof.txt" --game 11,11,5 --start "$ST" | head -c 150; echo; fi
done
echo ALLDONE
