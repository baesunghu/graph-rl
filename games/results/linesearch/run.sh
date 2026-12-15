cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
python -u rapfi_line_search.py --bnodes 20000000 --k 4 --wnodes 50000000 --depth-bonus 0.5 --seed-from 3 --seed-to 45 --threads 4 --max-hours 24 --stop-after 3 --out results/linesearch/tree.jsonl
