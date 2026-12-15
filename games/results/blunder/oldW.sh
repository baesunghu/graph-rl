cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
python -u rapfi_multipv.py --game results/runs/game_20261025_065742.txt --plies 2-14 --nodes 100000000 --k 4 --threads 8 --side W --out results/blunder/oldW.jsonl
