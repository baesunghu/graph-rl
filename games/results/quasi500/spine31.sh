cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
python -u quasi_map.py --positions results/quasi500/spine31.jsonl --nodes 20000000 --quick-nodes 1000000 --k 3 --extra 2 --threads 4 --cache results/quasi500/cache_spine.jsonl --report results/quasi500/spine31_report.jsonl
