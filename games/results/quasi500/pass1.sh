cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
python -u quasi_map.py --line results/runs/game_rapfi_B500M_W200M_20261214_224418.txt --targets 2,4,6,8,10,12,14,16,18,20,22,24,26,28,30,32,34,36,38,40 --nodes 5000000 --quick-nodes 1000000 --extra 0 --cache results/quasi500/cache1.jsonl --report results/quasi500/report1.jsonl
