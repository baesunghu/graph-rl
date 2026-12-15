cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
python -u rapfi_multipv.py --game results/runs/game_rapfi_B500M_W200M_20261214_224418.txt --plies 19-61 --nodes 100000000 --k 5 --threads 4 --side B --out results/blunder/scan100M.jsonl
