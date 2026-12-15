cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
export RAPFI_N=9
for n in 10000000 50000000 200000000; do
  echo "=== both sides $n nodes ==="
  python -u rapfi_game.py --threads 8 --nodes $n
done
echo "=== B500M W200M ==="
python -u rapfi_game.py --threads 8 --nodes 200000000 --nodes-black 500000000 --nodes-white 200000000
echo ALLDONE
