cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
python -u quasi_branch.py --line results/quasi500/spine_line.txt --plies 31 --k 10 --nodes 20000000 --quick-nodes 1000000 --threads 4 --cache results/quasi500/cache_branch31.jsonl --out results/quasi500/branch31.jsonl
