cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
for m in 8 9; do
  t=7200; [ $m -eq 9 ] && t=14400
  echo "=== weak ($m,6,5) timeout ${t}s ==="
  s=$(date +%s); out=$(timeout $t ./mnk_solve_s.exe $m 6 5 25 1 2>&1); rc=$?; e=$(date +%s)
  if [ $rc -eq 124 ]; then echo "($m,6,5) TIMEOUT after ${t}s"; else echo "$out | wall $((e-s))s"; fi
done
echo ALLDONE
