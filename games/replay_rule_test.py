"""Exhaustive test of the forcing-sequence replay rule (V/X records) on a small board.

For random legal, unfinished positions with black to move on (m,n,k):
  * every black sequence of length 1..L (cells in any order) is given to the Python checker's
    forcing_wins(); if any sequence is accepted, the exact alpha-beta value of the position
    (mnk_proof.exe START=..., independent of the certificate format) must be "black_wins";
  * every accepted sequence, and a random sample of rejected ones, are also given to the C
    checker as a one-record certificate "V 0 n / F r c ..." and the verdicts must agree.

Usage: python games/replay_rule_test.py [m n k positions L seed]
"""
import os, random, subprocess, sys, tempfile
from itertools import product

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from verify_proof import Checker

ENV = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""))


def exact(m, n, k, moves):
    start = " ".join(f"{r},{c}" for r, c in moves)
    out = subprocess.run([os.path.join(HERE, "mnk_proof.exe"), str(m), str(n), str(k), "20"],
                         capture_output=True, text=True, env=dict(ENV, START=start)).stdout.split()
    return out[-1]


def c_verdict(m, n, k, moves, seq, path):
    with open(path, "w") as f:
        f.write(f"H {m} {n} {k}\nV 0 {len(seq)}\n" + "".join(f"F {r} {c}\n" for r, c in seq))
    out = subprocess.run([os.path.join(HERE, "verify_proof.exe"), path, "--start", " ".join(f"{r},{c}" for r, c in moves)],
                         capture_output=True, text=True, env=ENV).stdout
    return out.startswith("VERIFIED")


def main():
    m, n, k, count, L = (int(x) for x in (sys.argv[1:6] if len(sys.argv) > 5 else (5, 5, 4, 40, 3)))
    rnd = random.Random(int(sys.argv[6]) if len(sys.argv) > 6 else 7)
    tmp = os.path.join(tempfile.mkdtemp(), "v.txt")
    stats = dict(positions=0, sequences=0, accepted=0, pos_with_accept=0, c_checked=0, c_disagree=0, unsound=0)
    bad = []
    for _ in range(count):
        while True:   # random unfinished position, black to move (even number of stones)
            ch = Checker([], m, n, k); moves = []; ok = True
            for i in range(2 * rnd.randint(1, (m * n) // 4)):
                cells = [(r, c) for r in range(m) for c in range(n) if ch.board[r][c] == 0]
                r, c = rnd.choice(cells); who = 1 if i % 2 == 0 else 2
                ch.board[r][c] = who; moves.append((r, c))
                if ch.line_through(r, c, who):
                    ok = False; break
            if ok and not ch.can_win_now(2) and not ch.can_win_now(1):
                break     # skip trivial positions (immediate wins) to focus on real sequences
        stats["positions"] += 1
        empty = [(r, c) for r in range(m) for c in range(n) if ch.board[r][c] == 0]
        accepted, rejected_sample = [], []
        for length in range(1, L + 1):
            for seq in product(empty, repeat=length):
                if len(set(seq)) < length:
                    continue
                stats["sequences"] += 1
                if ch.forcing_wins(list(seq)):
                    accepted.append(seq)
                elif rnd.random() < 0.002:
                    rejected_sample.append(seq)
        stats["accepted"] += len(accepted)
        if accepted:
            stats["pos_with_accept"] += 1
            val = exact(m, n, k, moves)
            if val != "black_wins":
                stats["unsound"] += 1; bad.append((moves, accepted[0], val))
        for seq, want in [(s, True) for s in accepted[:30]] + [(s, False) for s in rejected_sample[:30]]:
            stats["c_checked"] += 1
            if c_verdict(m, n, k, moves, seq, tmp) != want:
                stats["c_disagree"] += 1; bad.append((moves, seq, "C disagrees"))
    print(f"({m},{n},{k}) sequences up to length {L}:", stats)
    print("VIOLATIONS:", bad[:5] if bad else "none")


if __name__ == "__main__":
    main()
