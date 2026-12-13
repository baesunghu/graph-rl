"""Labelled positions for training a model across (m,n,k) games (freestyle: k or more in a row wins).

Two sources, one record format (JSON lines under games/results/labels/):

  certs   every node of every verified 11x11 certificate in the proof DB (games/results/proven)
          and of the final certified proofs. Each node is a position where black has a proven
          win; the label also says how large the proof below it is (proof_size, in certificate
          records) and, at white nodes, how large each white reply's subproof is (which replies
          are hard).

  gen     random but game-like positions of many (m,n,k) games, labelled by the solvers:
            exact   plain alpha-beta (mnk_label.exe, START=..., ALLMOVES=1): the game value and
                    the exact value of every legal move. Checked: the best move value must equal
                    the position value, else the record is dropped and counted.
            dfpn    a fresh df-pn run (new process, empty table, so the node count does not
                    depend on earlier queries): does black (the first player) force a win?
                    win / nowin are exact; unknown = not settled within the time limit.
                    nodes = df-pn work spent, a difficulty measure.

Record (fields that do not apply are left out):
  game        [m, n, k]
  black       [[r, c], ...]       stones of the first player
  white       [[r, c], ...]
  to_move     0 = black (first player), 1 = white
  source      "cert" | "exact" | "dfpn"
  value       exact game value for black: 1 black wins, 0 draw, -1 white wins   ("exact")
  move_values {"r,c": v}         exact value of each legal move for the side to move (+1/0/-1)
  black_win   true / false / null: does black force a win ("dfpn" and "cert"; null = unknown)
  dfpn        {"result": ..., "nodes": ..., "sec": ...}
  proof_size  certificate records below this position ("cert")
  win_moves   [[r, c], ...]       moves proven to win for black, black to move ("cert")
  replies     [[r, c, size], ...] white replies listed in the certificate with their subproof
                                  sizes ("cert"; at an X node only the replies that stop black's
                                  threat are listed, the others lose to it at once)
  threat      [[r, c], ...]       black's threat sequence at an X node

Labels are training data only: no proof depends on them.

Usage:
  python games/mnk_labels.py certs
  python games/mnk_labels.py gen [--hours 6] [--workers 3] [--games 5,5,4 7,7,5 ...]
"""
import argparse, ctypes, glob, json, os, random, subprocess, sys, time
from multiprocessing import Pool

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results", "labels")
ENV = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""))
EXACT_EXE = os.path.join(HERE, "mnk_label.exe")
DFPN_EXE = os.path.join(HERE, "mnk_serve5.exe")
GAMES = ["11,11,5"]   # the target game (황혼 = 정오 fine-tuned for 11x11); others only with --games
DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))


def below_normal():
    """run below normal priority (children inherit it): the proof runs come first"""
    if os.name == "nt":
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)


def run_len(board, m, n, r, c, who):
    best = 0
    for dr, dc in DIRS:
        cnt = 1
        for s in (1, -1):
            rr, cc = r + s * dr, c + s * dc
            while 0 <= rr < m and 0 <= cc < n and board.get((rr, cc)) == who:
                cnt += 1; rr += s * dr; cc += s * dc
        best = max(best, cnt)
    return best


def completing(board, m, n, k, who):
    return [(r, c) for r in range(m) for c in range(n)
            if (r, c) not in board and run_len(board, m, n, r, c, who) >= k]


# ---------------------------------------------------------------- certificates
class CertWalker:
    """walks a certificate (same records as verify_proof.py) and emits one label per node"""
    def __init__(self, lines, board, emit):
        self.lines, self.i, self.board, self.emit = lines, 0, board, emit

    def next(self):
        f = self.lines[self.i].split(); self.i += 1
        return f

    def node(self):
        """returns the number of records in this subtree"""
        i0 = self.i
        f = self.next()
        t = f[0]
        if t == "R":
            return 1
        if t == "B":
            r, c = int(f[2]), int(f[3])
            here = dict(self.board)
            self.board[(r, c)] = 1
            if run_len(self.board, 11, 11, r, c, 1) < 5:
                self.node()
            del self.board[(r, c)]
            size = self.i - i0
            self.emit(here, 0, {"black_win": True, "win_moves": [[r, c]], "proof_size": size})
            return size
        if t == "V":
            seq = [tuple(map(int, self.next()[1:3])) for _ in range(int(f[2]))]
            size = self.i - i0
            self.emit(dict(self.board), 0, {"black_win": True, "win_moves": [list(seq[0])], "proof_size": size,
                                            "threat": [list(x) for x in seq]})
            return size
        if t in ("W", "X"):
            k = int(f[2])
            threat = [tuple(map(int, self.next()[1:3])) for _ in range(int(f[3]))] if t == "X" else None
            here, replies = dict(self.board), []
            for _ in range(k):
                g = self.next(); r, c = int(g[1]), int(g[2])
                self.board[(r, c)] = 2
                replies.append([r, c, self.node()])
                del self.board[(r, c)]
            size = self.i - i0
            lab = {"black_win": True, "proof_size": size, "replies": replies}
            if threat:
                lab["threat"] = [list(x) for x in threat]
            self.emit(here, 1, lab)
            return size
        raise ValueError(f"unknown record {f}")


def cmd_certs(a):
    os.makedirs(OUT, exist_ok=True)
    best = {}   # (black, white, to_move) -> label; keep the smallest proof, merge winning moves

    def emit(board, to_move, lab):
        b = tuple(sorted(p for p, v in board.items() if v == 1))
        w = tuple(sorted(p for p, v in board.items() if v == 2))
        key = (b, w, to_move)
        old = best.get(key)
        if old is None or lab["proof_size"] < old["proof_size"]:
            if old and "win_moves" in old and "win_moves" in lab:
                lab["win_moves"] = [list(x) for x in sorted({tuple(x) for x in old["win_moves"] + lab["win_moves"]})]
            best[key] = lab
        elif "win_moves" in lab and "win_moves" in old:
            old["win_moves"] = [list(x) for x in sorted({tuple(x) for x in old["win_moves"] + lab["win_moves"]})]

    sources = []
    for l in open(os.path.join(a.db, "index.jsonl"), encoding="utf-8"):
        try:
            d = json.loads(l)
        except json.JSONDecodeError:
            continue            # a line the proof run is writing right now
        if not os.path.exists(os.path.join(a.db, d["cert"])):
            continue
        sources.append((os.path.join(a.db, d["cert"]), d["moves"]))
    for p in sorted(glob.glob(os.path.join(HERE, "results", "certified", "*.txt"))):
        meta = p[:-4] + ".json"
        if os.path.exists(meta):
            sources.append((p, [list(map(int, x.split(","))) for x in json.load(open(meta, encoding="utf-8"))["start"].split()]))
    t0, bad = time.time(), 0
    for i, (path, moves) in enumerate(sources):
        lines = [x for x in open(path).read().split("\n") if x.strip()]
        if not lines or lines[0].split()[:4] != ["H", "11", "11", "5"]:
            bad += 1; continue
        board = {tuple(mv): (1 if j % 2 == 0 else 2) for j, mv in enumerate(moves)}
        try:
            CertWalker(lines[1:], board, emit).node()
        except (ValueError, IndexError) as e:
            bad += 1; print(f"skipped {path}: {e!r}", flush=True)
        if (i + 1) % 1000 == 0:
            print(f"{i + 1}/{len(sources)} certificates, {len(best):,} positions, {time.time() - t0:.0f}s", flush=True)
    out = os.path.join(OUT, "cert_11_11_5.jsonl")
    with open(out + ".tmp", "w", encoding="utf-8") as f:
        for (b, w, tm), lab in best.items():
            f.write(json.dumps({"game": [11, 11, 5], "black": [list(x) for x in b], "white": [list(x) for x in w],
                                "to_move": tm, "source": "cert", **lab}) + "\n")
    os.replace(out + ".tmp", out)
    print(f"{len(sources) - bad} certificates -> {len(best):,} positions "
          f"(black to move {sum(1 for k in best if k[2] == 0):,}, white to move {sum(1 for k in best if k[2] == 1):,}); "
          f"{bad} skipped; saved {out}", flush=True)


# ---------------------------------------------------------------- generated positions
def playout(rnd, m, n, k):
    """a game-like unfinished position: moves near the stones, threats usually answered"""
    cells = m * n
    target = rnd.randint(0, min(cells - 1, max(4, int(cells * rnd.choice((0.25, 0.4, 0.6))))))
    board, moves = {}, []
    while len(moves) < target:
        who = len(moves) % 2
        empty = [(r, c) for r in range(m) for c in range(n) if (r, c) not in board]
        mine = completing(board, m, n, k, who)
        if mine:
            break                      # the side to move wins at once: stop here (still unfinished)
        theirs = completing(board, m, n, k, 1 - who)
        if theirs and rnd.random() < 0.85:
            mv = rnd.choice(theirs)
        elif board and rnd.random() < 0.9:
            near = [(r, c) for r, c in empty if any(abs(r - rr) <= 2 and abs(c - cc) <= 2 for rr, cc in board)]
            mv = rnd.choice(near or empty)
        else:
            cr, cc = (m - 1) / 2, (n - 1) / 2
            mv = min(rnd.sample(empty, min(3, len(empty))), key=lambda x: abs(x[0] - cr) + abs(x[1] - cc))
        board[mv] = who; moves.append(mv)
        if run_len(board, m, n, mv[0], mv[1], who) >= k:
            board.pop(mv); moves.pop()  # would end the game: take it back and stop
            break
    return moves


def label_one(job):
    game, seed, exact_sec, dfpn_sec = job
    m, n, k = map(int, game.split(","))
    rnd = random.Random(seed)
    moves = playout(rnd, m, n, k)
    board = {mv: i % 2 for i, mv in enumerate(moves)}
    if completing(board, m, n, k, len(moves) % 2) and rnd.random() < 0.9:
        return game, None, "trivial_skipped"   # side to move wins at once: keep only 1 in 10 of these
    start = " ".join(f"{r},{c}" for r, c in moves)
    try_exact = m * n <= 36 or m * n - len(moves) <= 24   # alpha-beta beyond this rarely finishes
    rec = {"game": [m, n, k], "black": [list(x) for x in moves[0::2]], "white": [list(x) for x in moves[1::2]],
           "to_move": len(moves) % 2, "moves": [list(x) for x in moves]}
    flags = 0x4000 if os.name == "nt" else 0
    try:
        if not try_exact:
            raise subprocess.TimeoutExpired("skipped", 0)
        t = time.time()
        out = subprocess.run([EXACT_EXE, str(m), str(n), str(k), "22"], capture_output=True, text=True, timeout=exact_sec,
                             env=dict(ENV, START=start, ALLMOVES="1"), creationflags=flags).stdout.split("\n")
        val = {"black_wins": 1, "draw": 0, "white_wins": -1}[out[0].split()[1]]
        mv = {}
        for line in out[1:]:
            f = line.split()
            if len(f) == 3 and f[0] == "MOVE":
                mv[f[1]] = int(f[2])
        side = val if rec["to_move"] == 0 else -val
        if not mv or max(mv.values()) != side:
            return game, None, "inconsistent"
        rec.update(source="exact", value=val, move_values=mv, exact_sec=round(time.time() - t, 3))
    except subprocess.TimeoutExpired:
        rec["source"] = "dfpn"
    except (IndexError, KeyError, ValueError):
        return game, None, "exact_error"
    try:
        p = subprocess.run([DFPN_EXE, str(m), str(n), str(k), "20"], input=f"{dfpn_sec} {start}\n", capture_output=True,
                           text=True, timeout=dfpn_sec * 4 + 30, env=dict(ENV, SERVE="1", VCF="20"), creationflags=flags)
        f = next(l for l in p.stdout.split("\n") if l.startswith("RESULT")).split()
        rec["dfpn"] = {"result": f[1], "nodes": int(f[4]), "sec": float(f[5])}
        rec["black_win"] = True if f[1] == "win" else False if f[1] == "nowin" else None
    except (subprocess.TimeoutExpired, StopIteration, IndexError, ValueError):
        rec["dfpn"] = None
    if rec["source"] == "exact" and rec.get("black_win") is not None and rec["black_win"] != (rec["value"] == 1):
        return game, None, "dfpn_vs_exact"      # the two solvers disagree: never keep such a label
    if rec["source"] == "dfpn" and rec.get("dfpn") is None:
        return game, None, "no_label"
    return game, rec, rec["source"]


def cmd_gen(a):
    below_normal()
    os.makedirs(OUT, exist_ok=True)
    games = a.games or GAMES
    seed0 = a.seed if a.seed is not None else int(time.time())
    stats_path = os.path.join(OUT, "gen_stats.json")
    stats = json.load(open(stats_path)) if os.path.exists(stats_path) else {}

    def jobs():
        i = 0
        while True:
            for g in games:
                yield g, seed0 * 1000003 + i, a.exact_sec, a.dfpn_sec
                i += 1

    def pos_key(game, rec):
        return game, tuple(map(tuple, sorted(rec["black"]))), tuple(map(tuple, sorted(rec["white"])))

    seen = set()   # one label per position (same stones, any move order), also across runs
    for p in glob.glob(os.path.join(OUT, "gen_*.jsonl")):
        for l in open(p, encoding="utf-8"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue
            seen.add(pos_key(",".join(map(str, r["game"])), r))
    t0, last = time.time(), 0
    files = {}
    with Pool(a.workers, initializer=below_normal) as pool:
        for game, rec, kind in pool.imap_unordered(label_one, jobs(), chunksize=1):
            if rec is not None:
                key = pos_key(game, rec)
                if key in seen:
                    rec, kind = None, "duplicate"
                else:
                    seen.add(key)
            s = stats.setdefault(game, {})
            s[kind] = s.get(kind, 0) + 1
            if rec is not None:
                if game not in files:
                    files[game] = open(os.path.join(OUT, f"gen_{game.replace(',', '_')}.jsonl"), "a", encoding="utf-8")
                files[game].write(json.dumps(rec) + "\n"); files[game].flush()
            if time.time() - last > 60:
                last = time.time()
                with open(stats_path + ".tmp", "w") as f:
                    json.dump(stats, f, indent=1)
                os.replace(stats_path + ".tmp", stats_path)
                tot = sum(v.get("exact", 0) + v.get("dfpn", 0) for v in stats.values())
                print(f"[{(time.time() - t0) / 60:6.1f} min] {tot:,} labelled positions in total | " +
                      " ".join(f"{g}:{v.get('exact', 0)}/{v.get('dfpn', 0)}" for g, v in stats.items()), flush=True)
            if time.time() - t0 > a.hours * 3600:
                pool.terminate()
                break
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("certs")
    c.add_argument("--db", default=os.path.join(HERE, "results", "proven"))
    g = sub.add_parser("gen")
    g.add_argument("--hours", type=float, default=6)
    g.add_argument("--workers", type=int, default=3)
    g.add_argument("--games", nargs="*")
    g.add_argument("--exact-sec", type=float, default=8, help="alpha-beta time limit; beyond it only df-pn labels")
    g.add_argument("--dfpn-sec", type=float, default=2)
    g.add_argument("--seed", type=int)
    a = ap.parse_args()
    {"certs": cmd_certs, "gen": cmd_gen}[a.cmd](a)


if __name__ == "__main__":
    main()
