"""Prove "the first player (black, X) wins (11,11,5)" with a guided proof tree (PN^2 style).

Upper level (this script): proof-number search over a book tree.
  * black (OR) nodes expand only a few candidates: Rapfi's best move (classic eval; its NNUE
    only covers boards >= 13) plus the top policy moves of the 11x11 AlphaZero model.
    If every candidate is disproven, the node widens to the next model moves; it is only
    declared "no win" once every legal move is disproven. So guidance never makes the
    proof unsound, it only decides what is tried first.
  * white (AND) nodes expand every legal move; the child ordering / initial disproof
    numbers follow the model's policy for white (white's likely best defence first).
Lower level: each new node is probed by the C df-pn solver (games/mnk_solve.c, SERVE=1)
  for PROBE seconds; it answers win / nowin / unknown with its proof and disproof numbers.

Proven / disproven positions are appended to CACHE (jsonl) and reloaded on restart.

Usage: python games/book_prove.py [--minutes 60] [--probe 2] [--k 3] [--rapfi-nodes 100000]
                                  [--start "5,5 4,4"]   (moves in play order, row,col)
"""
import argparse, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = r"C:\Users\My PC\Desktop\final\11x11_v2"
RAPFI_DIR = r"C:\Users\My PC\Desktop\final\engines\rapfi"
RAPFI_EXE = os.path.join(RAPFI_DIR, "pbrain-rapfi-windows-avx2.exe")
SOLVER = os.path.join(HERE, "mnk_serve.exe")
N, K = 11, 5
INF = 10 ** 9


# ---------------------------------------------------------------- guides
class Model:
    def __init__(self, ckpt):
        sys.path.insert(0, V2)
        cwd = os.getcwd(); os.chdir(V2)
        import torch
        from alphago_lee import board_to_input_array_from_numeric
        from alphago_lee_v3_survival import AlphaZeroTicTacToeV3
        os.chdir(cwd)
        self.torch, self.enc = torch, board_to_input_array_from_numeric
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        sd = torch.load(ckpt, map_location=self.dev)
        if any(k.startswith("opp_policy_head.") for k in sd):
            sys.path.insert(1, os.path.join(V2, "v3"))
            from net_v3 import NetV3
            self.m = NetV3()
        else:
            self.m = AlphaZeroTicTacToeV3()
        self.m.load_state_dict(sd); self.m.to(self.dev).eval()

    def policy(self, moves):
        """policy over 121 cells and value for the side to move (illegal cells zeroed)."""
        b = np.zeros((N, N), np.int8)
        for i, (r, c) in enumerate(moves):
            b[r, c] = 1 if i % 2 == 0 else 2
        me = 'X' if len(moves) % 2 == 0 else 'O'
        x = self.torch.from_numpy(self.enc(b, me)[None]).float().to(self.dev)
        with self.torch.inference_mode():
            lp, v = self.m(x)
        p = self.torch.exp(lp).cpu().numpy().reshape(-1).astype(np.float64)
        p[(b.reshape(-1) != 0)] = 0
        return p, float(v.reshape(-1)[0])


class Rapfi:
    def __init__(self, nodes):
        self.p = subprocess.Popen([RAPFI_EXE], cwd=RAPFI_DIR, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True, bufsize=1)
        self.send(f"START {N}"); self._until_ok()
        for c in ("INFO rule 0", "INFO timeout_turn 60000", "INFO timeout_match 1000000000",
                  "INFO max_memory 0", f"INFO max_node {nodes}"):
            self.send(c)

    def send(self, s):
        self.p.stdin.write(s + "\n"); self.p.stdin.flush()

    def _line(self):
        l = self.p.stdout.readline()
        if not l:
            raise RuntimeError("rapfi exited")
        return l.strip()

    def _until_ok(self):
        while self._line() != "OK":
            pass

    def best(self, moves):
        me = len(moves) % 2
        self.send("BOARD")
        for i, (r, c) in enumerate(moves):
            self.send(f"{c},{r},{1 if i % 2 == me else 2}")
        self.send("DONE")
        while True:
            l = self._line()
            if not l or l.startswith(("MESSAGE", "DEBUG", "OK")):
                continue
            if l.startswith("ERROR"):
                raise RuntimeError(l)
            x, y = l.split(",")
            return int(y), int(x)

    def close(self):
        try:
            self.send("END"); self.p.wait(timeout=5)
        except Exception:
            self.p.kill()


class Solver:
    def __init__(self, tt_log2, vcf, subproof):
        self.args, self.vcf, self.restarts = [SOLVER, str(N), str(N), str(K), str(tt_log2)], vcf, 0
        self.subproof = subproof   # file the solver writes each requested certificate to
        self.start()

    def start(self):
        env = dict(os.environ, SERVE="1", VCF=str(self.vcf), SUBPROOF=self.subproof)
        env["PATH"] = r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", "")   # mingw runtime DLLs
        self.p = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        assert self.p.stdout.readline().strip() == "READY"

    def query(self, moves, sec):
        """returns (result, pn, dn, nodes); a crashed solver is restarted and the query counts as unknown"""
        try:
            self.p.stdin.write(f"{sec} " + " ".join(f"{r},{c}" for r, c in moves) + "\n"); self.p.stdin.flush()
            f = self.p.stdout.readline().split()
        except OSError:
            f = []
        if not f or f[0] != "RESULT":
            self.restarts += 1
            print(f"solver died (exit {self.p.poll()}) on {moves}; restart #{self.restarts}", flush=True)
            try: self.p.kill()
            except Exception: pass
            self.start()
            return "unknown", 1, 1, 0
        return f[1], int(f[2]), int(f[3]), int(f[4])

    def certificate(self, moves, sec):
        """ask for a certificate of the position (written to self.subproof); True if written"""
        try:
            self.p.stdin.write(f"P {sec} " + " ".join(f"{r},{c}" for r, c in moves) + "\n"); self.p.stdin.flush()
            f = self.p.stdout.readline().split()
        except OSError:
            f = []
        if not f or f[0] != "PROOF":
            self.restarts += 1
            print(f"solver died during certificate (exit {self.p.poll()}); restart #{self.restarts}", flush=True)
            try: self.p.kill()
            except Exception: pass
            self.start()
            return False
        return f[1] == "ok"


VERIFIER = os.path.join(HERE, "verify_proof.exe")
PY_VERIFIER = os.path.join(HERE, "verify_proof.py")


def verify(path, moves, python_too=False):
    """run the independent checker(s) on a certificate for the position after `moves`"""
    start = " ".join(f"{r},{c}" for r, c in moves)
    env = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""))
    outs = [subprocess.run([VERIFIER, path, "--game", f"{N},{N},{K}", "--start", start],
                           capture_output=True, text=True, env=env).stdout.strip()]
    if python_too:
        outs.append(subprocess.run([sys.executable, "-I", PY_VERIFIER, path, "--game", f"{N},{N},{K}", "--start", start],
                                   capture_output=True, text=True).stdout.strip())
    return all(o.startswith("VERIFIED") for o in outs), outs


# ---------------------------------------------------------------- symmetry (cache keys)
def _syms():
    out = []
    for t in range(8):
        def f(r, c, t=t):
            if t & 1: r = N - 1 - r
            if t & 2: c = N - 1 - c
            if t & 4: r, c = c, r
            return r, c
        out.append(f)
    return out
SYMS = _syms()


def key(moves):
    """canonical key: sorted black stones | sorted white stones, minimised over the 8 symmetries."""
    best = None
    for f in SYMS:
        b = sorted(f(*m) for m in moves[0::2]); w = sorted(f(*m) for m in moves[1::2])
        k = ";".join(f"{r},{c}" for r, c in b) + "|" + ";".join(f"{r},{c}" for r, c in w)
        if best is None or k < best:
            best = k
    return best


def exact_key(moves):
    """the position itself (no symmetry): certificates are only valid for the exact board"""
    b = sorted(moves[0::2]); w = sorted(moves[1::2])
    return "=" + ";".join(f"{r},{c}" for r, c in b) + "|" + ";".join(f"{r},{c}" for r, c in w)


def won(moves):
    """did the last move complete five?"""
    if not moves:
        return False
    me = set(moves[(len(moves) - 1) % 2::2]); r0, c0 = moves[-1]
    for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
        n = 1
        for s in (1, -1):
            r, c = r0 + s * dr, c0 + s * dc
            while (r, c) in me:
                n += 1; r += s * dr; c += s * dc
        if n >= K:
            return True
    return False


def black_can_five(moves):
    """black to move after `moves`: can black complete five with one stone?"""
    occ = {m: i % 2 for i, m in enumerate(moves)}
    for r in range(N):
        for c in range(N):
            if (r, c) in occ:
                continue
            for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
                n = 1
                for sg in (1, -1):
                    rr, cc = r + sg * dr, c + sg * dc
                    while occ.get((rr, cc)) == 0:
                        n += 1; rr += sg * dr; cc += sg * dc
                if n >= K:
                    return True
    return False


# ---------------------------------------------------------------- proof tree
class Node:
    __slots__ = ("moves", "pn", "dn", "kids", "pending", "probe", "status", "cert")

    def __init__(self, moves, pn=1, dn=1):
        self.moves, self.pn, self.dn = moves, pn, dn
        self.kids = None        # expanded children
        self.pending = []       # black nodes: further candidate moves not yet added (widening)
        self.probe = None       # solver result
        self.status = None      # "win" / "nowin" when settled
        self.cert = None        # verified certificate file, for wins settled by the solver

    @property
    def black(self):
        return len(self.moves) % 2 == 0


class Prover:
    def __init__(self, a):
        self.a = a
        self.model = Model(a.ckpt)
        self.rapfi = Rapfi(a.rapfi_nodes)
        self.certdir = a.certdir
        os.makedirs(self.certdir, exist_ok=True)
        self.solver = Solver(a.tt, a.vcf, os.path.join(self.certdir, "_pending.txt"))
        self.cache = {}             # "win": exact position -> certificate file; "nowin": canonical key
        self.cache_path = a.cache
        if os.path.exists(a.cache):
            for l in open(a.cache, encoding="utf-8"):
                d = json.loads(l)
                if d["status"] == "win" and not (d.get("cert") and os.path.exists(d["cert"])):
                    continue        # a win without its verified certificate is not trusted
                self.cache[d["key"]] = (d["status"], d.get("cert"))
        self.stats = dict(probes=0, solver_nodes=0, rapfi=0, net=0, cached=0, certs=0, cert_fail=0)

    def settle(self, nd, status, cert=None):
        nd.status, nd.cert = status, cert
        nd.pn, nd.dn = (0, INF) if status == "win" else (INF, 0)
        if status == "win" and cert is None:
            return              # won through its children (or a five on the board): nothing to cache
        k = exact_key(nd.moves) if status == "win" else key(nd.moves)
        if k not in self.cache:
            self.cache[k] = (status, cert)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": k, "status": status, "cert": cert, "moves": nd.moves,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")

    def quick(self, nd):
        """cheap checks for a fresh node: five on board, full board, cache. True if settled."""
        if won(nd.moves):   # the side that just moved made five
            self.settle(nd, "win" if len(nd.moves) % 2 == 1 else "nowin"); return True
        if len(nd.moves) == N * N:
            self.settle(nd, "nowin"); return True
        for k in (exact_key(nd.moves), key(nd.moves)):
            if k in self.cache and (k.startswith("=") or self.cache[k][0] == "nowin"):
                self.stats["cached"] += 1
                st, cert = self.cache[k]
                nd.status, nd.cert = st, cert
                nd.pn, nd.dn = (0, INF) if st == "win" else (INF, 0); return True
        return False

    def certify(self, nd):
        """extract the solver's certificate for this exact position and check it independently"""
        path = os.path.join(self.certdir, f"c{len(self.cache):07d}_{len(nd.moves)}.txt")
        if not self.solver.certificate(nd.moves, self.a.cert_sec):
            return None
        os.replace(self.solver.subproof, path)
        ok, outs = verify(path, nd.moves)
        if not ok:
            self.stats["cert_fail"] += 1
            print(f"CERTIFICATE REJECTED for {nd.moves}: {outs}", flush=True)
            os.replace(path, path + ".rejected")
            return None
        self.stats["certs"] += 1
        return path

    def probe(self, nd):
        """short df-pn probe of a node (done lazily, when the search first selects it)."""
        if nd.status is not None or self.quick(nd):
            return
        res, pn, dn, nodes = self.solver.query(nd.moves, self.a.probe)
        self.stats["probes"] += 1; self.stats["solver_nodes"] += nodes
        if res == "nowin":
            self.settle(nd, res); return
        if res == "win":
            cert = self.certify(nd)
            if cert:
                self.settle(nd, "win", cert); return
            pn = dn = 1     # unverified: keep it open, the book search will expand it
        # keep the solver's estimates, scaled down so that one book node is "worth" a few leaves
        nd.pn = max(1, pn // self.a.scale); nd.dn = max(1, dn // self.a.scale)
        nd.probe = (pn, dn)

    def candidates(self, nd):
        """ordered candidate moves: black -> Rapfi + model top moves first; white -> all, model order."""
        p, _ = self.model.policy(nd.moves); self.stats["net"] += 1
        order = [int(i) for i in np.argsort(-p) if p[i] > 0]
        legal = [(i // N, i % N) for i in order]
        occupied = set(nd.moves)
        legal += [(r, c) for r in range(N) for c in range(N) if (r, c) not in occupied and (r, c) not in legal]
        if not nd.black:
            return legal, []
        first = []
        rb = self.rapfi.best(nd.moves); self.stats["rapfi"] += 1
        if rb not in occupied:
            first.append(rb)
        for m in legal:
            if len(first) >= self.a.k:
                break
            if m not in first:
                first.append(m)
        rest = [m for m in legal if m not in first]
        return first, rest

    def add_kids(self, nd, moves, rank0):
        for i, m in enumerate(moves):
            ch = Node(nd.moves + [m])
            if not self.quick(ch):   # rank-based nudge, like DFPN_RANK in the solver
                if nd.black: ch.pn += (rank0 + i) // 2
                else: ch.dn += (rank0 + i) // 2
            nd.kids.append(ch)
            if nd.black and ch.status == "win":
                break               # one winning move settles an OR node
            if not nd.black and ch.status == "nowin":
                break

    def expand(self, nd):
        first, rest = self.candidates(nd)
        nd.kids, nd.pending = [], rest
        self.add_kids(nd, first, 0)

    def update(self, nd):
        if nd.status is not None or nd.kids is None:
            return
        if nd.black:
            # moves not added yet count one disproof leaf each, so dn reaches 0 only when every
            # legal move has been refuted
            if any(c.status == "win" for c in nd.kids):
                self.settle(nd, "win"); return
            if all(c.status == "nowin" for c in nd.kids):
                if nd.pending:   # all candidates refuted: widen instead of concluding
                    nxt, nd.pending = nd.pending[:self.a.k], nd.pending[self.a.k:]
                    self.add_kids(nd, nxt, len(nd.kids)); self.update(nd); return
                self.settle(nd, "nowin"); return
            nd.pn = min(c.pn for c in nd.kids)
            nd.dn = min(INF, sum(c.dn for c in nd.kids) + len(nd.pending))
        else:   # white node: kids hold every legal move (or stop early at a refutation)
            if any(c.status == "nowin" for c in nd.kids):
                self.settle(nd, "nowin"); return
            if all(c.status == "win" for c in nd.kids):
                self.settle(nd, "win"); return
            nd.pn = min(INF, sum(c.pn for c in nd.kids)); nd.dn = min(c.dn for c in nd.kids)

    def step(self, root):
        path, nd = [root], root
        while nd.kids is not None and nd.status is None:
            nd = min(nd.kids, key=(lambda c: c.pn) if nd.black else (lambda c: c.dn))
            path.append(nd)
        if nd.status is None:
            if nd.probe is None:
                self.probe(nd)          # first visit: let df-pn try it
            else:
                self.expand(nd)         # second visit: df-pn could not settle it, open it up
        for x in reversed(path):
            self.update(x)

    def run(self, start, minutes):
        root = Node(list(start))
        self.probe(root)
        if root.probe is None and root.status is None:
            root.probe = (1, 1)
        t0, last = time.time(), 0
        while root.status is None and time.time() - t0 < minutes * 60:
            self.step(root)
            if time.time() - last > self.a.report_sec:
                last = time.time(); self.report(root, t0)
        self.report(root, t0)
        return root

    # ------------------------------------------------------------ certificate assembly
    def write_certificate(self, root, path):
        """book tree + verified sub-certificates -> one certificate for the root position"""
        out = open(path, "w")
        out.write(f"H {N} {N} {K}\n")
        self.nid = 0

        def splice(cert):
            base, top = self.nid, -1
            for l in open(cert).read().split("\n")[1:]:
                f = l.split()
                if not f:
                    continue
                if f[0] in ("B", "W", "X", "V", "R"):
                    v = int(f[1]); top = max(top, v); f[1] = str(v + base)
                out.write(" ".join(f) + "\n")
            self.nid = base + top + 1

        def emit(nd):
            if nd.cert:
                splice(nd.cert); return
            if nd.black:
                wins = [c for c in (nd.kids or []) if c.status == "win"]
                if not wins:
                    raise RuntimeError(f"black node {nd.moves} has no proven child")
                kid = next((c for c in wins if won(c.moves)), wins[0])
                r, c = kid.moves[-1]
                out.write(f"B {self.nid} {r} {c}\n"); self.nid += 1
                if not won(kid.moves):
                    emit(kid)
            else:
                kids = nd.kids or []
                if not kids or any(c.status != "win" for c in kids):
                    raise RuntimeError(f"white node {nd.moves} is not fully proven")
                listed = [c for c in kids if not black_can_five(c.moves)]
                out.write(f"W {self.nid} {len(listed)}\n"); self.nid += 1
                for c in listed:
                    r, cc = c.moves[-1]
                    out.write(f"M {r} {cc}\n")
                    emit(c)

        emit(root)
        out.close()
        return verify(path, root.moves, python_too=True)

    def report(self, root, t0):
        pv, nd = [], root
        while nd.kids:
            nd = min(nd.kids, key=(lambda c: c.pn) if nd.black else (lambda c: c.dn)); pv.append(nd.moves[-1])
        s = self.stats
        print(f"[{time.time() - t0:6.0f}s] root pn={root.pn} dn={root.dn} status={root.status} | probes={s['probes']} "
              f"solver_nodes={s['solver_nodes']} rapfi={s['rapfi']} net={s['net']} cached={s['cached']} "
              f"settled={len(self.cache)} certs={s['certs']} cert_fail={s['cert_fail']} | pv {' '.join(f'{r},{c}' for r, c in pv[:12])}", flush=True)
        if self.a.progress:   # one JSON line per report, read by the dashboard
            book = self.count_tree(root)
            with open(self.a.progress, "a", encoding="utf-8") as f:
                f.write(json.dumps({"wall": time.strftime("%Y-%m-%d %H:%M:%S"), "t": round(time.time() - t0, 1),
                                    "pn": min(root.pn, INF), "dn": min(root.dn, INF), "status": root.status,
                                    "start_ply": len(root.moves), **s, "settled": len(self.cache),
                                    "solver_restarts": self.solver.restarts, "book": book,
                                    "pv": [list(m) for m in pv[:16]]}) + "\n")

    def count_tree(self, root):
        """book size by depth below the root: nodes, settled wins, settled no-wins, open"""
        out, stack = {}, [(root, 0)]
        while stack:
            nd, d = stack.pop()
            e = out.setdefault(d, [0, 0, 0, 0]); e[0] += 1
            e[1 if nd.status == "win" else 2 if nd.status == "nowin" else 3] += 1
            for c in nd.kids or []:
                stack.append((c, d + 1))
        return {str(d): v for d, v in sorted(out.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--probe", type=float, default=2.0, help="df-pn seconds per new node")
    ap.add_argument("--k", type=int, default=3, help="black candidates per widening step")
    ap.add_argument("--scale", type=int, default=50, help="divide solver pn/dn by this for the book level")
    ap.add_argument("--rapfi-nodes", type=int, default=100000)
    ap.add_argument("--tt", type=int, default=25)
    ap.add_argument("--vcf", type=int, default=20)
    ap.add_argument("--ckpt", default=os.path.join(V2, "model", "best_mcts_11x11.pth"))
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "book_11x11_certified.jsonl"))
    ap.add_argument("--certdir", default=os.path.join(HERE, "results", "certs_11x11"))
    ap.add_argument("--cert-sec", type=float, default=30, help="time cap per re-proof while extracting a certificate")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "proof_11x11.txt"), help="final certificate")
    ap.add_argument("--progress", default="", help="append one JSON status line per report (for the dashboard)")
    ap.add_argument("--report-sec", type=float, default=30)
    ap.add_argument("--start", default="", help='moves in play order, e.g. "5,5 4,4"')
    a = ap.parse_args()
    start = [tuple(int(x) for x in t.split(",")) for t in a.start.split()] if a.start else []
    pr = Prover(a)
    try:
        root = pr.run(start, a.minutes)
        print("RESULT", root.status or "unknown", flush=True)
        if root.status == "win":
            ok, outs = pr.write_certificate(root, a.out)
            print(f"certificate {a.out}:", *outs, sep="\n  ")
            print("PROVEN AND INDEPENDENTLY VERIFIED" if ok else "CERTIFICATE FAILED VERIFICATION", flush=True)
    finally:
        pr.rapfi.close()


if __name__ == "__main__":
    main()
