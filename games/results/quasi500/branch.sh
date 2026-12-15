cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
python -u quasi_branch.py --plies 29,27,25 --k 8 --nodes 20000000 --quick-nodes 1000000 --threads 4
