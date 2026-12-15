cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export PATH="/c/msys64/mingw64/bin:$PATH"
python -u vct_batch.py results/quasi500/D_work.jsonl results/vct/vctD.jsonl 180 30
python -u vct_batch.py results/quasi500/C_list.jsonl results/vct/vctC.jsonl 120 30
