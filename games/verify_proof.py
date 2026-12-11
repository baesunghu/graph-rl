"""Independent checker for proof trees written by mnk_solve.c (PROOF=<file>).

Claim checked: in the (m,n,k)-game, the first player ("B", moves first) wins from the root
position (the empty board, or the --start stones in play order).

Deliberately small and free of search: no hashing, no transposition table, no symmetry, no
heuristics. It walks the certificate with a real board and checks only the rules:
  B id r c   B to move: (r,c) is on the board and empty. If it makes k in a row the node is
             won; otherwise the next record must be the W node for the new position.
  W id k     W to move, W has no k in a row available... (checked per move): for EVERY empty
             cell w, W playing w must not make k in a row, and either w is one of the k listed
             replies ("M r c" + subtree proving B still wins), or after w B can complete k in a
             row immediately. A position with no empty cell left (draw) fails.
  R id       the current board must be exactly the board on which node <id> was proven.
  V id n     B to move wins by the forcing sequence in the next n "F r c" lines (see forcing_wins).
  X id k n   like W, with a forcing sequence for B in the next n "F" lines before the k replies;
             an unlisted W move is also fine if, after it, that sequence replayed still wins.
Any violation raises an error naming the record; success prints the node counts.

Usage: python games/verify_proof.py proof.txt [--start "r,c r,c ..."]
"""
import argparse, sys

sys.setrecursionlimit(100000)


class Bad(Exception):
    pass


class Checker:
    def __init__(self, lines, m, n, k):
        self.lines, self.i = lines, 0
        self.m, self.n, self.k = m, n, k
        self.board = [[0] * n for _ in range(m)]   # 0 empty, 1 = B (first player), 2 = W
        self.proven = {}                           # node id -> exact board snapshot it was proven on
        self.used = set()                          # every node id seen so far
        self.count = {"B": 0, "W": 0, "X": 0, "V": 0, "R": 0, "five": 0, "immediate": 0, "seq": 0}

    def snapshot(self):
        return tuple(tuple(row) for row in self.board)

    def line_through(self, r, c, who):
        """does the stone of `who` at (r,c) lie on k in a row?"""
        b = self.board
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            cnt = 1
            for s in (1, -1):
                rr, cc = r + s * dr, c + s * dc
                while 0 <= rr < self.m and 0 <= cc < self.n and b[rr][cc] == who:
                    cnt += 1; rr += s * dr; cc += s * dc
            if cnt >= self.k:
                return True
        return False

    def can_win_now(self, who):
        """can `who` complete k in a row with one stone?"""
        for r in range(self.m):
            for c in range(self.n):
                if self.board[r][c] == 0:
                    self.board[r][c] = who
                    w = self.line_through(r, c, who)
                    self.board[r][c] = 0
                    if w:
                        return True
        return False

    def completing_cells(self, who):
        """empty cells where `who` would complete k in a row (found by trying each cell)."""
        out = []
        for r in range(self.m):
            for c in range(self.n):
                if self.board[r][c] == 0:
                    self.board[r][c] = who
                    if self.line_through(r, c, who):
                        out.append((r, c))
                    self.board[r][c] = 0
        return out

    def forcing_wins(self, seq):
        """B to move: does the forcing sequence `seq` (list of cells) win? Board is restored.
        Rules: each B stone must be on an empty cell; if it makes k in a row it must be the last;
        afterwards W must have no completing cell; >= 2 B completing cells must be the last step;
        exactly 1 (not last) is W's forced block, which must not make k for W; 0 fails."""
        placed, ok = [], False
        try:
            for i, (r, c) in enumerate(seq):
                if not (0 <= r < self.m and 0 <= c < self.n) or self.board[r][c] != 0:
                    return False
                self.board[r][c] = 1; placed.append((r, c))
                if self.line_through(r, c, 1):
                    ok = i == len(seq) - 1; return ok
                if self.completing_cells(2):
                    return False
                cells = self.completing_cells(1)
                if len(cells) >= 2:
                    ok = i == len(seq) - 1; return ok
                if len(cells) == 0 or i == len(seq) - 1:
                    return False
                gr, gc = cells[0]
                self.board[gr][gc] = 2; placed.append((gr, gc))
                if self.line_through(gr, gc, 2):
                    return False
            return False
        finally:
            for r, c in placed:
                self.board[r][c] = 0

    def read_seq(self, count):
        if count < 1 or count > self.m * self.n:
            raise Bad(f"line {self.i}: bad sequence length {count}")
        seq = []
        for _ in range(count):
            g = self.next()
            if g[0] != "F" or len(g) != 3:
                raise Bad(f"line {self.i}: expected 'F r c', got {g}")
            seq.append((int(g[1]), int(g[2])))
        return seq

    def next(self):
        if self.i >= len(self.lines):
            raise Bad("certificate ended early")
        f = self.lines[self.i].split(); self.i += 1
        return f

    def cell(self, f, a, b):
        r, c = int(f[a]), int(f[b])
        if not (0 <= r < self.m and 0 <= c < self.n):
            raise Bad(f"line {self.i}: cell off the board {f}")
        if self.board[r][c] != 0:
            raise Bad(f"line {self.i}: cell not empty {f}")
        return r, c

    def node(self, to_move):
        """check the subtree at the current position; to_move is 1 (B) or 2 (W)."""
        f = self.next()
        if f[0] == "R":
            if len(f) != 2:
                raise Bad(f"line {self.i}: bad R record {f}")
            snap = self.proven.get(int(f[1]))
            if snap is None or snap != self.snapshot():
                raise Bad(f"line {self.i}: reference {f[1]} does not match the current board")
            self.count["R"] += 1
            return
        nid = int(f[1])
        if nid in self.used:   # strict, like the C checker: an id is never reused
            raise Bad(f"line {self.i}: node id {nid} reused")
        self.used.add(nid)
        snap = self.snapshot()
        if f[0] == "B":
            if to_move != 1:
                raise Bad(f"line {self.i}: B record where W is to move")
            if len(f) != 4:
                raise Bad(f"line {self.i}: bad B record {f}")
            r, c = self.cell(f, 2, 3)
            self.board[r][c] = 1
            if self.line_through(r, c, 1):
                self.count["five"] += 1
            else:
                self.node(2)
            self.board[r][c] = 0
            self.count["B"] += 1
        elif f[0] == "V":
            if to_move != 1 or len(f) != 3:
                raise Bad(f"line {self.i}: bad V record {f}")
            seq = self.read_seq(int(f[2]))
            if not self.forcing_wins(seq):
                raise Bad(f"node {nid}: the forcing sequence does not win")
            self.count["V"] += 1
        elif f[0] in ("W", "X"):
            if to_move != 2:
                raise Bad(f"line {self.i}: W record where B is to move")
            if len(f) != (3 if f[0] == "W" else 4):
                raise Bad(f"line {self.i}: bad field count {f}")
            seq = self.read_seq(int(f[3])) if f[0] == "X" else None
            listed = set()
            if int(f[2]) < 0:
                raise Bad(f"line {self.i}: bad reply count {f[2]}")
            for _ in range(int(f[2])):
                g = self.next()
                if g[0] != "M" or len(g) != 3:
                    raise Bad(f"line {self.i}: expected M, got {g}")
                r, c = self.cell(g, 1, 2)
                if (r, c) in listed:
                    raise Bad(f"line {self.i}: reply {r},{c} listed twice")
                listed.add((r, c))
                self.board[r][c] = 2
                if self.line_through(r, c, 2):
                    raise Bad(f"line {self.i}: W wins by playing {r},{c}")
                self.node(1)
                self.board[r][c] = 0
            empties = 0
            for r in range(self.m):
                for c in range(self.n):
                    if self.board[r][c] != 0 or (r, c) in listed:
                        empties += self.board[r][c] == 0
                        continue
                    empties += 1
                    self.board[r][c] = 2
                    if self.line_through(r, c, 2):
                        raise Bad(f"node {nid}: unlisted W move {r},{c} wins for W")
                    if self.can_win_now(1):
                        self.count["immediate"] += 1
                    elif seq and self.forcing_wins(seq):
                        self.count["seq"] += 1
                    else:
                        raise Bad(f"node {nid}: unlisted W move {r},{c} is not answered by an immediate B win"
                                  + (" or by the shared forcing sequence" if seq else ""))
                    self.board[r][c] = 0
            if empties == 0:
                raise Bad(f"node {nid}: board full without a win (draw)")
            self.count[f[0]] += 1
        else:
            raise Bad(f"line {self.i}: unknown record {f}")
        if self.snapshot() != snap:
            raise Bad(f"internal: board not restored at node {nid}")
        self.proven[nid] = snap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("proof")
    ap.add_argument("--start", default="", help="stones in play order, first player first")
    ap.add_argument("--game", default="", help='required game "m,n,k" (e.g. 11,11,5); rejects a certificate for any other game')
    a = ap.parse_args()
    try:
        lines = [l for l in open(a.proof).read().split("\n") if l.strip()]
    except OSError as e:
        raise SystemExit(f"REJECTED: cannot read certificate: {e}")
    if not lines:
        raise SystemExit("REJECTED: empty certificate")
    h = lines[0].split()
    if h[0] != "H":
        raise SystemExit("REJECTED: missing header")
    m, n, k = int(h[1]), int(h[2]), int(h[3])
    if a.game and (m, n, k) != tuple(int(x) for x in a.game.split(",")):
        raise SystemExit(f"REJECTED: certificate is for ({m},{n},{k}), not ({a.game})")
    if not (m >= 1 and n >= 1 and k >= 1):
        raise SystemExit("REJECTED: bad board size")
    ch = Checker(lines[1:], m, n, k)
    moves = [tuple(int(x) for x in t.split(",")) for t in a.start.split()] if a.start else []
    for i, (r, c) in enumerate(moves):   # the start must be a legal, unfinished game: alternate moves, no k in a row
        if not (0 <= r < m and 0 <= c < n) or ch.board[r][c]:
            raise SystemExit("REJECTED: bad --start (off board or occupied cell)")
        who = 1 if i % 2 == 0 else 2
        ch.board[r][c] = who
        if ch.line_through(r, c, who):
            raise SystemExit("REJECTED: --start already contains a finished game")
    to_move = 1 if len(moves) % 2 == 0 else 2
    try:
        ch.node(to_move)
        if ch.i != len(ch.lines):
            raise Bad(f"{len(ch.lines) - ch.i} unused records after the root")
    except Bad as e:
        print(f"REJECTED: {e}")
        sys.exit(1)
    except Exception as e:   # malformed records (bad numbers, too few fields, ...) are rejections too
        print(f"REJECTED: malformed certificate near line {ch.i}: {e!r}")
        sys.exit(1)
    c = ch.count
    print(f"VERIFIED: first player wins ({m},{n},{k}) from the given position | B {c['B']} W {c['W']} X {c['X']} "
          f"V {c['V']} R {c['R']} | fives {c['five']} immediate {c['immediate']} by-sequence {c['seq']}")


if __name__ == "__main__":
    main()
