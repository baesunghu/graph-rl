cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
s=$(date +%s); out=$(ES=2 timeout 7200 ./mnk_solve_es5.exe 7 7 5 25 1 2>&1); rc=$?
echo "rc=$rc wall=$(( $(date +%s) - s ))s $out"
