# one first move of weak (9,6,5): rows 9 (M), cols 6 (N); result per move
cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
mv="$1"; s=$(date +%s)
out=$(ES=2 START="$mv" ./mnk_solve_es3.exe 9 6 5 25 1 2>&1 | tr '\n' ' ')
echo "first=$mv | $out | wall $(( $(date +%s) - s ))s" >> results/n965/results.txt
echo "first=$mv done $(( $(date +%s) - s ))s"
