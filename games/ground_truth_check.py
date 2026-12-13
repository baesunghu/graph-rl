"""Ground-truth check of the whole certificate pipeline on small boards.

For random legal, unfinished positions of a small (m,n,k) game:
  * the exact value comes from the plain alpha-beta solver (mnk_solve.exe with START=...),
    which shares nothing with the certificate format;
  * a certificate for "black wins" is requested from the df-pn server (P command) and checked
    by both independent verifiers.
Soundness requires: VERIFIED  =>  exact value is "black_wins". Any violation is reported.
Also reports how often an exact black win got a verified certificate (completeness, not required).

Usage: python games/ground_truth_check.py m n k positions [seed]
"""
import os, random, subprocess, sys, tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ENV = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""))


def five(board, m, n, k, r, c, who):
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        cnt = 1
        for s in (1, -1):
            rr, cc = r + s * dr, c + s * dc
            while 0 <= rr < m and 0 <= cc < n and board.get((rr, cc)) == who:
                cnt += 1; rr += s * dr; cc += s * dc
        if cnt >= k:
            return True
    return False


def main():
    m, n, k, count = map(int, sys.argv[1:5])
    rnd = random.Random(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
    tmp = tempfile.mkdtemp()
    sub = os.path.join(tmp, "sub.txt")
    srv = subprocess.Popen([os.environ.get("MNK_SERVE", os.path.join(HERE, "mnk_serve.exe")), str(m), str(n), str(k), "20"], stdin=subprocess.PIPE,
                           stdout=subprocess.PIPE, text=True, bufsize=1, env=dict(ENV, SERVE="1", VCF="20", SUBPROOF=sub))
    assert srv.stdout.readline().strip() == "READY"
    tally = {}; bad = []
    for t in range(count):
        # random unfinished position with 2..m*n/2 stones
        while True:
            board, moves = {}, []
            target = rnd.randint(2, m * n // 2)
            ok = True
            while len(moves) < target:
                r, c = rnd.randrange(m), rnd.randrange(n)
                if (r, c) in board:
                    continue
                who = len(moves) % 2
                board[(r, c)] = who; moves.append((r, c))
                if five(board, m, n, k, r, c, who):
                    ok = False; break
            if ok:
                break
        start = " ".join(f"{r},{c}" for r, c in moves)
        exact = subprocess.run([os.path.join(HERE, "mnk_proof.exe"), str(m), str(n), str(k), "20"],
                               capture_output=True, text=True, env=dict(ENV, START=start)).stdout.split()[-1]
        srv.stdin.write(f"P 10 {start}\n"); srv.stdin.flush()
        got = srv.stdout.readline().split()
        verdicts = []
        if got[:2] == ["PROOF", "ok"]:
            for cmd in ([os.path.join(HERE, "verify_proof.exe"), sub],
                        [sys.executable, "-I", os.path.join(HERE, "verify_proof.py"), sub]):
                out = subprocess.run(cmd + ["--game", f"{m},{n},{k}", "--start", start],
                                     capture_output=True, text=True, env=ENV).stdout.strip()
                verdicts.append(out.startswith("VERIFIED"))
        cert = "none" if not verdicts else ("both" if all(verdicts) else "one" if any(verdicts) else "rejected")
        tally[(exact, cert)] = tally.get((exact, cert), 0) + 1
        if any(verdicts) and exact != "black_wins":
            bad.append((start, exact, verdicts))
        if cert in ("one", "rejected"):
            bad.append((start, exact, verdicts))
    srv.stdin.close(); srv.wait(timeout=10)
    print(f"({m},{n},{k}) {count} random positions: (exact value, certificate) -> count")
    for kk in sorted(tally):
        print(f"  {kk}: {tally[kk]}")
    print("VIOLATIONS (verified but not an exact black win, or verifiers disagree / reject):", bad if bad else "none")


if __name__ == "__main__":
    main()
