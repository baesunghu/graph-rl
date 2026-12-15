"""Rapfi vs Rapfi on 11x11 freestyle with a long think per move; writes the game in r,c form
(the same format as results/runs/game_*.txt) plus a log of Rapfi's eval/speed per move.
Usage: python games/rapfi_game.py [--sec 60] [--threads 4] [--start "5,5 ..."]"""
import argparse, os, subprocess, time
D = r"C:\Users\My PC\Desktop\final\engines\rapfi"
HERE = os.path.dirname(os.path.abspath(__file__))
N = int(os.environ.get("RAPFI_N", "11"))   # board size (RAPFI_N=9 for 9x9)

def five(moves):
    me = moves[len(moves) - 1]; side = (len(moves) - 1) % 2
    st = {m for i, m in enumerate(moves) if i % 2 == side}
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        c = 1
        for s in (1, -1):
            r, q = me[0] + s * dr, me[1] + s * dc
            while (r, q) in st: c += 1; r += s * dr; q += s * dc
        if c >= 5: return True
    return False

ap = argparse.ArgumentParser()
ap.add_argument("--sec", type=int, default=60); ap.add_argument("--threads", type=int, default=4)
ap.add_argument("--start", default="")
ap.add_argument("--nodes", type=int, default=0, help="node limit per move (0 = time limit only)")
ap.add_argument("--nodes-black", type=int, default=0); ap.add_argument("--nodes-white", type=int, default=0)
a = ap.parse_args()
p = subprocess.Popen([os.path.join(D, "pbrain-rapfi-windows-avx2.exe")], cwd=D, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True, bufsize=1)
send = lambda x: (p.stdin.write(x + "\n"), p.stdin.flush())
send(f"START {N}")
while p.stdout.readline().strip() != "OK": pass
for c in ("INFO rule 0", f"INFO timeout_turn {a.sec * 1000}", "INFO timeout_match 1000000000", "INFO max_memory 0", f"INFO thread_num {a.threads}") + ((f"INFO max_node {a.nodes}",) if a.nodes else ()):
    send(c)
moves = [tuple(map(int, x.split(","))) for x in a.start.split()]
tag = time.strftime("%Y%m%d_%H%M%S")
out = os.path.join(HERE, "results", "runs", ("" if N == 11 else f"n{N}_") + (f"game_rapfi_B{a.nodes_black // 1000000}M_W{a.nodes_white // 1000000}M_{tag}.txt" if a.nodes_black else f"game_rapfimax{a.nodes // 1000000 or a.sec}{'M' if a.nodes else 's'}_{tag}.txt")); logf = open(out.replace(".txt", ".log"), "w", encoding="utf-8")
print("writing", out, flush=True)
while len(moves) < N * N:
    me = len(moves) % 2
    nb = (a.nodes_black, a.nodes_white)[me]
    if nb: send(f"INFO max_node {nb}")
    send("BOARD")
    for i, (r, c) in enumerate(moves): send(f"{c},{r},{1 if i % 2 == me else 2}")
    send("DONE"); t = time.time(); last = ""
    while True:
        l = p.stdout.readline().strip()
        if l.startswith(("MESSAGE", "DEBUG")):
            if "Speed" in l or "Eval" in l: last = l
            continue
        if "," in l and not l.startswith(("OK", "ERROR")): break
    x, y = map(int, l.split(",")); moves.append((y, x))
    line = f"ply {len(moves):2d} {'B' if me == 0 else 'W'} {y},{x}  {time.time() - t:5.1f}s  {last[8:]}"
    print(line, flush=True); logf.write(line + "\n"); logf.flush()
    open(out, "w").write(" ".join(f"{r},{c}" for r, c in moves) + "\n")
    if five(moves):
        print("five by", "black" if me == 0 else "white", "at ply", len(moves), flush=True); break
send("END")
