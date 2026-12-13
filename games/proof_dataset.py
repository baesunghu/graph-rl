"""Training data for a proof-oriented policy, taken from verified certificates.

Every certificate in the proven database (games/results/proven/) is replayed from its start
position. At each black-to-move position where the certificate names black's move, one sample
is written: the board and the winning move.
  B id r c        -> (position, (r,c))
  V id n + F...   -> each four of the forcing sequence, with white's forced blocks played in
                     between (the position before each four, and that four)
These moves are not "good moves" by opinion: each one is part of a proof checked by both
independent verifiers.

Output: an .npz with
  boards  int8 (S, 11, 11)  0 empty, 1 black, 2 white   (black is always to move)
  moves   int16 (S,)        r * 11 + c
  depth   int16 (S,)        stones on the board
  kind    int8 (S,)         0 = B record, 1 = step of a V sequence
Duplicates (same board and move) are dropped.

Usage: python games/proof_dataset.py [--db games/results/proven] [--out games/results/proof_dataset.npz]
"""
import argparse, json, os
import numpy as np

N = 11


def completing(board, who):
    """cells where `who` completes five (board: dict (r,c) -> 1/2)"""
    out = []
    for r in range(N):
        for c in range(N):
            if (r, c) in board:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                n = 1
                for s in (1, -1):
                    rr, cc = r + s * dr, c + s * dc
                    while board.get((rr, cc)) == who:
                        n += 1; rr += s * dr; cc += s * dc
                if n >= 5:
                    out.append((r, c)); break
    return out


class Walker:
    def __init__(self, lines, board, sink):
        self.lines, self.i, self.board, self.sink = lines, 0, board, sink

    def next(self):
        f = self.lines[self.i].split(); self.i += 1
        return f

    def node(self):
        f = self.next()
        t = f[0]
        if t == "R":
            return
        if t == "B":
            r, c = int(f[2]), int(f[3])
            self.sink(self.board, (r, c), 0)
            self.board[(r, c)] = 1
            if not self.made_five(r, c):
                self.node()
            del self.board[(r, c)]
        elif t == "V":
            seq = [tuple(map(int, self.next()[1:3])) for _ in range(int(f[2]))]
            placed = []
            for i, (r, c) in enumerate(seq):
                self.sink(self.board, (r, c), 1)
                self.board[(r, c)] = 1; placed.append((r, c))
                cells = completing(self.board, 1)
                if len(cells) != 1 or i == len(seq) - 1:
                    break
                self.board[cells[0]] = 2; placed.append(cells[0])
            for m in placed:
                del self.board[m]
        elif t in ("W", "X"):
            k = int(f[2])
            if t == "X":
                for _ in range(int(f[3])):
                    self.next()
            for _ in range(k):
                g = self.next(); r, c = int(g[1]), int(g[2])
                self.board[(r, c)] = 2
                self.node()
                del self.board[(r, c)]
        else:
            raise ValueError(f"unknown record {f}")

    def made_five(self, r, c):
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            n = 1
            for s in (1, -1):
                rr, cc = r + s * dr, c + s * dc
                while self.board.get((rr, cc)) == 1:
                    n += 1; rr += s * dr; cc += s * dc
            if n >= 5:
                return True
        return False


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default=os.path.join(here, "results", "proven"))
    ap.add_argument("--out", default=os.path.join(here, "results", "proof_dataset.npz"))
    a = ap.parse_args()
    seen, boards, moves, depth, kind = set(), [], [], [], []

    def sink(board, mv, k):
        key = (tuple(sorted(board.items())), mv)
        if key in seen:
            return
        seen.add(key)
        b = np.zeros((N, N), np.int8)
        for (r, c), v in board.items():
            b[r, c] = v
        boards.append(b); moves.append(mv[0] * N + mv[1]); depth.append(len(board)); kind.append(k)

    certs = 0
    for l in open(os.path.join(a.db, "db.jsonl"), encoding="utf-8"):
        d = json.loads(l)
        lines = [x for x in open(os.path.join(a.db, d["cert"])).read().split("\n") if x.strip()][1:]
        board = {tuple(m): (1 if i % 2 == 0 else 2) for i, m in enumerate(d["moves"])}
        Walker(lines, board, sink).node()   # a white-to-move root starts at its W/X record
        certs += 1
    np.savez_compressed(a.out, boards=np.array(boards), moves=np.array(moves, np.int16),
                        depth=np.array(depth, np.int16), kind=np.array(kind, np.int8))
    d = np.array(depth)
    print(f"{certs} certificates -> {len(moves)} samples (B records {kind.count(0)}, VCF steps {kind.count(1)}); "
          f"stones on board {d.min() if len(d) else 0}..{d.max() if len(d) else 0}; saved {a.out}")


if __name__ == "__main__":
    main()
