cd "/c/Users/My PC/Desktop/graph-rl/graph-rl/games"
# 15 first moves up to the board's 4 symmetries (rows 0..4 of 9, cols 0..2 of 6), centre-most first
printf '%s\n' 4,2 4,1 3,2 3,1 4,0 3,0 2,2 2,1 2,0 1,2 1,1 1,0 0,2 0,1 0,0 | xargs -P 8 -I{} bash results/n965/one.sh {}
echo ALLDONE
