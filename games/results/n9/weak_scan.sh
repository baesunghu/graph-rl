cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
G=$(cat results/runs/n9_game_rapfimax10M_20261215_214729.txt)
fails=0
for s in 66 62 58 54 50 46 42 40 38 36 34 32 30 28 26 24 22 20 18 16 14 12 10 8 6 4 2 0; do
  P=$(echo $G | cut -d' ' -f1-$s); [ $s -eq 0 ] && P=""
  t0=$(date +%s.%N)
  out=$(START="$P" timeout 600 ./mnk_solve_s.exe 9 9 5 25 1 2>&1)
  rc=$?; t1=$(date +%s.%N)
  if [ $rc -eq 124 ]; then echo "stones=$s TIMEOUT(600s)"; fails=$((fails+1)); else echo "stones=$s $(echo "$out" | tr '\n' ' ') wall=$(echo "$t1 - $t0" | bc)s"; fails=0; fi
  [ $fails -ge 2 ] && break
done
echo ALLDONE
