# Backward ladder along the single open line of the 24-stone proof; all rungs share the 24-stone DB.
cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH" MNK_SERVE="$PWD/mnk_serve8.exe"
P=results/linesearch/prove/s24_12a2a2a7
L="5,5 4,4 3,6 4,6 4,7 5,7 5,8 6,9 6,5 3,5 6,8 2,4 1,3 2,6 5,3 2,5 2,3 1,5 4,2 4,8 3,7 7,5 6,6 5,4 6,4 6,7 4,3 3,3 6,3 6,2 2,0 3,1 7,3 8,3"
rung() { n=$1; MIN=$2; ST=$(echo $L | cut -d' ' -f1-$n); D=results/linesearch/ladder24/r$n; mkdir -p "$D/certs"
  if [ $n = 24 ]; then D=$P; fi
  python -u book_prove.py --minutes $MIN --probe 5 --cert-sec 20 --tt 25 --start "$ST" --db "$P/db" \
    --cache "$D/cache.jsonl" --certdir "$D/certs" --out "$D/proof.txt" --progress "$D/progress.jsonl" --report-sec 30 \
    --search-sims 16 --threat-first 1 --k-first 1 --widen-pn 10 --rapfi-nodes 100000 >> "$D/run.log" 2>&1
  echo "== rung $n: $(grep -E '^RESULT' $D/run.log | tail -1) $(grep 'root pn' $D/run.log | tail -1 | cut -c1-60)"
  if [ -s "$D/proof.txt" ]; then ./verify_proof.exe "$D/proof.txt" --game 11,11,5 --start "$ST" | head -c 100; echo; python -I verify_proof.py "$D/proof.txt" --game 11,11,5 --start "$ST" | head -c 100; echo; fi
}
date; rung 34 40; rung 32 20; rung 30 20; rung 28 20; rung 26 20; rung 24 60; date; echo ALLDONE
