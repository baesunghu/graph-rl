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
import argparse, hashlib, json, math, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
V2 = r"C:\Users\My PC\Desktop\final\11x11_v2"
JEONGO = os.path.join(V2, "v3", "model", "v3_ep530.pth")


def default_guide():
    """the guide net: games/nets/guide.txt (written by hwanghon.py when a 황혼 version passes its
    evaluation), else 정오. Until 2026-12-11 the default was the older best_mcts_11x11.pth."""
    p = os.path.join(HERE, "nets", "guide.txt")
    if os.path.exists(p):
        q = open(p, encoding="utf-8").read().strip()
        if os.path.exists(q):
            return q
    return JEONGO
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

    def values(self, positions):
        """batched value for the side to move in each position (lists of moves)"""
        xs = []
        for moves in positions:
            b = np.zeros((N, N), np.int8)
            for i, (r, c) in enumerate(moves):
                b[r, c] = 1 if i % 2 == 0 else 2
            xs.append(self.enc(b, 'X' if len(moves) % 2 == 0 else 'O'))
        out = []
        with self.torch.inference_mode():
            for s in range(0, len(xs), 128):
                x = self.torch.from_numpy(np.stack(xs[s:s + 128])).float().to(self.dev)
                out.append(self.m(x)[1].reshape(-1).float().cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0)


class GuideSearch:
    """Batched Gumbel-style top-k search with sequential halving for black nodes: policy from the
    guide net (황혼), value from 정오 (황혼's value head was trained on proven positions only and
    says "black wins" everywhere). Instead of one network call per simulation, the positions of
    each halving round are collected in a buffer and evaluated in one batch:
      round 1: the top-k black moves (one batch);
      later rounds: the surviving moves get their best white replies (by the guide policy)
      evaluated, again one batch per round; a move's value is the worst case over the replies
      seen so far (white chooses).
    About `sims` positions are evaluated in total. Returns an improved policy (completed-Q
    style) used with Rapfi to choose and order black's candidates. Only the ORDER changes."""
    def __init__(self, model, sims, topk, value_model=None):
        import mnk_gumbel as mg
        self.mg, self.model, self.g = mg, model, mg.Game(N, N, K)
        self.value_model, self.sims, self.topk = value_model, sims, topk
        self.c_visit, self.c_scale = 50.0, 0.1

    def _eval(self, flats, players):
        """batched: (log-policy rows, values for the player to move) for positions as flat boards"""
        t = self.model.torch
        x = t.from_numpy(np.stack([self.model.enc(f.reshape(N, N).astype(np.int8), 'X' if p == 1 else 'O')
                                   for f, p in zip(flats, players)])).float().to(self.model.dev)
        with t.inference_mode():
            lp, v = self.model.m(x)
            if self.value_model is not None and self.value_model is not self.model:
                _, v = self.value_model.m(x)
        return lp.float().cpu().numpy(), v.reshape(-1).float().cpu().numpy()

    def policy(self, moves):
        g = self.g
        flat = np.zeros(N * N, np.int8)
        for i, (r, c) in enumerate(moves):
            flat[r * N + c] = 1 if i % 2 == 0 else 2
        me = 1 if len(moves) % 2 == 0 else 2
        acts, _ = g.legal(flat, me)
        out = np.zeros(N * N)
        if len(acts) == 1:
            out[int(acts[0])] = 1.0; return out
        lp, v0 = self._eval([flat], [me])
        logits = lp[0][acts].astype(np.float64)
        order = np.argsort(-logits)
        cand = [int(i) for i in order[:min(self.topk, len(acts))]]
        q, n = {}, {}                       # move index -> value for `me` (worst case so far), visits
        budget = self.sims
        # round 1: every candidate move, one batch
        kids = []
        for i in cand:
            f = flat.copy(); f[acts[i]] = me
            kids.append(f)
        won = [g.won(f, me) for f in kids]
        lpk, vk = self._eval(kids, [3 - me] * len(kids))
        for j, i in enumerate(cand):
            q[i] = 1.0 if won[j] else -float(vk[j]); n[i] = 1
        budget -= len(cand)
        kid_pol = {i: (kids[j], lpk[j]) for j, i in enumerate(cand)}
        tried = {i: set() for i in cand}
        alive = list(cand)
        while budget > 0 and len(alive) > 1:
            sg = lambda i: (self.c_visit + max(n.values())) * self.c_scale * (q[i] + 1) / 2
            alive.sort(key=lambda i: -(logits[i] + sg(i)))
            alive = alive[:max(1, len(alive) // 2)]
            per = max(1, budget // len(alive))
            batch, owner = [], []
            for i in alive:
                if q[i] >= 1.0:
                    continue                    # already a five
                f, lpc = kid_pol[i]
                reps, _ = g.legal(f, 3 - me)
                ranked = [int(r) for r in sorted(reps, key=lambda r: -lpc[int(r)]) if int(r) not in tried[i]][:per]
                for r in ranked:
                    tried[i].add(r)
                    f2 = f.copy(); f2[r] = 3 - me
                    if g.won(f2, 3 - me):
                        q[i] = -1.0; n[i] += 1; continue
                    batch.append(f2); owner.append(i)
            if not batch:
                break
            _, vg = self._eval(batch, [me] * len(batch))
            for f2v, i in zip(vg, owner):
                q[i] = min(q[i], float(f2v)); n[i] += 1
            budget -= len(batch)
        # improved policy: visited moves use their Q, the others the root value
        cq = np.array([q.get(i, float(v0[0])) for i in range(len(acts))])
        z = logits + (self.c_visit + max(n.values())) * self.c_scale * (cq + 1) / 2
        pi = np.exp(z - z.max()); pi /= pi.sum()
        out[np.asarray(acts, dtype=np.int64)] = pi
        return out


class SizeModel:
    """proof-size head (games/size_head.py) on its own copy of the trunk it was trained with:
    predicted log(proof records) below a position. Used only to ORDER black's candidate moves
    (smaller predicted proof first, so white is left fewer hard replies); proofs are unaffected."""
    def __init__(self, path):
        import torch
        sys.path.insert(0, V2); sys.path.insert(1, os.path.join(V2, "v3"))
        cwd = os.getcwd(); os.chdir(V2)
        from alphago_lee import board_to_input_array_from_numeric
        from net_v3 import NetV3
        os.chdir(cwd)
        sys.path.insert(0, HERE)
        from size_head import build_head
        self.torch, self.enc = torch, board_to_input_array_from_numeric
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        d = torch.load(path, map_location=self.dev)
        self.trunk = NetV3(); self.trunk.load_state_dict(torch.load(d["trunk"], map_location=self.dev)); self.trunk.to(self.dev).eval()
        self.head = build_head(torch); self.head.load_state_dict(d["head"]); self.head.to(self.dev).eval()
        self.info = {k: d.get(k) for k in ("trunk", "spearman", "time")}

    def scores(self, positions):
        """predicted log proof size for each move list (all with white to move)"""
        xs = []
        for moves in positions:
            b = np.zeros((N, N), np.int8)
            for i, (r, c) in enumerate(moves):
                b[r, c] = 1 if i % 2 == 0 else 2
            xs.append(self.enc(b, 'O'))
        x = self.torch.from_numpy(np.stack(xs)).float().to(self.dev)
        with self.torch.inference_mode():
            return self.head(self.trunk._trunk(x)).reshape(-1).cpu().numpy()


class Rapfi:
    def __init__(self, nodes):
        self.nodes = nodes
        self.start()

    def start(self):
        nodes = self.nodes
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
        """Rapfi's move; if the engine reports an error or exits, it is restarted and asked once more"""
        try:
            return self._best(moves)
        except (RuntimeError, OSError) as e:   # protocol error, or the engine process is gone
            print(f"rapfi: {e}; restarting the engine", flush=True)
            try: self.p.kill()
            except Exception: pass
            self.start()
            return self._best(moves)

    def _best(self, moves):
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


class RapfiPool:
    """K Rapfi engines answering in background threads, so a deep Rapfi search (millions of
    nodes) overlaps with the worker solvers' probes instead of stalling the main loop. A black
    leaf's Rapfi move is requested when its probe is dispatched; expand() later collects it
    (waiting only if it is not ready). Ordering only: every proof is still certified."""
    def __init__(self, nodes, k):
        import queue
        from concurrent.futures import ThreadPoolExecutor
        self.engines = queue.Queue()
        for _ in range(k):
            self.engines.put(Rapfi(nodes))
        self.ex, self.fut, self.k = ThreadPoolExecutor(k), {}, k

    def _ask(self, moves):
        e = self.engines.get()
        try:
            return e.best(moves)
        finally:
            self.engines.put(e)

    def prefetch(self, moves):
        key = exact_key(moves)
        if key not in self.fut:
            self.fut[key] = self.ex.submit(self._ask, list(moves))
            return True
        return False

    def best(self, moves):
        self.prefetch(moves)
        return self.fut.pop(exact_key(moves)).result()

    def close(self):
        self.ex.shutdown(wait=False, cancel_futures=True)
        while not self.engines.empty():
            self.engines.get().close()


class Solver:
    def __init__(self, tt_log2, vcf, subproof):
        self.args, self.vcf, self.restarts = [os.environ.get("MNK_SERVE", SOLVER), str(N), str(N), str(K), str(tt_log2)], vcf, 0
        self.subproof = subproof   # file the solver writes each requested certificate to
        self.pinned = []           # (id, moves) of proven wins, registered again after a restart
        self.pin_hits = 0          # solver-side hits on pinned positions (cumulative over restarts)
        self._pin_base = 0
        self.start()

    def start(self):
        env = dict(os.environ, SERVE="1", VCF=str(self.vcf), SUBPROOF=self.subproof, HLL_HELLO="1")
        env.setdefault("QPEN", os.environ.get("BOOK_QPEN", "40"))   # quiet black moves explored later (ordering only)
        env.setdefault("PREF", "1")                                  # prefetch child table entries
        env["PATH"] = r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", "")   # mingw runtime DLLs
        self.p = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env)
        hello = self.p.stdout.readline().strip()
        assert hello in ("READY", "READY HLL"), hello
        self.has_hll = hello == "READY HLL"   # older solvers have no distinct-position counter
        self._pin_base = self.pin_hits
        for pid, mv in getattr(self, "pinned", []):
            self._send_pin(pid, mv)

    def _send_pin(self, pid, moves):
        self.p.stdin.write(f"K {pid} " + " ".join(f"{r},{c}" for r, c in moves) + "\n"); self.p.stdin.flush()
        return self.p.stdout.readline().startswith("PINNED ok")

    def hll(self):
        """the solver's distinct-position registers (see hll_add in mnk_solve.c), or None"""
        if not self.has_hll:
            return None
        try:
            self.p.stdin.write("H\n"); self.p.stdin.flush()
            f = self.p.stdout.readline().split()
        except OSError:
            return None
        if len(f) < 3 or f[0] != "HLL":
            return None
        return bytes.fromhex(f[2])

    def pin(self, pid, moves):
        """register a proven win with the solver (all its symmetric copies count)"""
        self.pinned.append((pid, list(moves)))
        try:
            return self._send_pin(pid, moves)
        except OSError:
            return False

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
        if len(f) > 6:
            self.pin_hits = self._pin_base + int(f[6])
        return f[1], int(f[2]), int(f[3]), int(f[4])

    def threat(self, moves):
        """white to move: black's threat sequence and the white moves that refute it (None if no threat)"""
        try:
            self.p.stdin.write("T " + " ".join(f"{r},{c}" for r, c in moves) + "\n"); self.p.stdin.flush()
            f = self.p.stdout.readline().split()
        except OSError:
            f = []
        if not f or f[0] != "THREAT":
            self.restarts += 1
            try: self.p.kill()
            except Exception: pass
            self.start()
            return None, None
        n = int(f[1]); seq = [tuple(map(int, t.split(","))) for t in f[2:2 + n]]
        k = int(f[3 + n]); keep = [tuple(map(int, t.split(","))) for t in f[4 + n:4 + n + k]]
        return (seq, keep) if n else (None, None)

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
        self.last_includes = int(f[3]) if f[1] == "ok" and len(f) > 3 else 0
        return f[1] == "ok"


VERIFIER = os.path.join(HERE, "verify_proof.exe")
PY_VERIFIER = os.path.join(HERE, "verify_proof.py")
VCT_EXE = os.path.join(HERE, "vct.exe")


class ProbeWorker:
    """one extra solver process for parallel probes (Prover.step_parallel). It runs in its own
    thread but touches only its own solver; the book tree, the DB and all bookkeeping stay in
    the main thread. Proven positions registered while it was busy are sent before its next
    query."""
    def __init__(self, i, tt_log2, vcf, certdir, db=None):
        self.solver = Solver(tt_log2, vcf, os.path.join(certdir, f"_pending_{os.getpid()}_w{i}.txt"))
        self.pins, self.certdir, self.db, self.i = [], certdir, db, i

    def run(self, moves, sec, cert_sec):
        s = self.solver
        pins, self.pins = self.pins, []
        for pid, mv in pins:
            s.pinned.append((pid, list(mv)))
            try:
                s._send_pin(pid, mv)
            except OSError:
                pass
        res, pn, dn, nodes = s.query(moves, sec)
        pending = None
        if res == "win":   # extract the certificate right away, from this solver's warm table,
            pending = ""   # and check it here too, so the main thread only files the result
            if s.certificate(moves, cert_sec):
                path = unique_path(self.certdir, f"c{self.i}_", len(moves))
                os.replace(s.subproof, path)
                try:
                    n_inc = self.db.expand_includes(path) if self.db else 0
                    ok, outs = verify(path, moves)
                except (RuntimeError, OSError, KeyError, ValueError) as e:
                    n_inc, ok, outs = 0, False, [f"include expansion failed: {e!r}"]
                pending = (path, ok, outs, n_inc)
        return res, pn, dn, nodes, pending


_name_seq = [0]


def unique_path(folder, prefix, n_moves):
    """a certificate file name no other run or process has used: never overwrite a certificate
    that a cache entry or checkpoint may point to"""
    while True:
        _name_seq[0] += 1
        p = os.path.join(folder, f"{prefix}{int(time.time() * 1000):x}_{os.getpid()}_{_name_seq[0]:06d}_{n_moves}.txt")
        if not os.path.exists(p):
            return p


def verify(path, moves, python_too=False):
    """run the independent checker(s) on a certificate for the position after `moves`"""
    start = " ".join(f"{r},{c}" for r, c in moves)
    env = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""))
    def run_c():
        r = subprocess.run([VERIFIER, path, "--game", f"{N},{N},{K}", "--start", start],
                           capture_output=True, text=True, env=env, stdin=subprocess.DEVNULL)
        o = r.stdout.strip()
        # an empty answer is a failure to RUN the checker (e.g. new processes cannot start once
        # the console that launched this run is gone), not a verdict: say so, never accept it
        return o or f"VERIFIER DID NOT RUN rc={r.returncode} stderr={r.stderr.strip()[:200]!r}"
    outs = [run_c()]
    if outs[0].startswith("VERIFIER DID NOT RUN"):
        time.sleep(1); outs = [run_c()]          # one retry; still rejected if it fails again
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


def threat_tiers(moves, cells):
    """black to move: for each candidate cell, 2 if the stone makes a four (a 5-window with 4 black
    stones and no white), 1 if it makes a three in an open 5-window (3 black, no white), else 0"""
    occ = {m: i % 2 for i, m in enumerate(moves)}
    out = {}
    for (r, c) in cells:
        best = 0
        for dr, dc in ((0, 1), (1, 0), (1, 1), (1, -1)):
            for s in range(-4, 1):
                cnt, ok = 1, True
                for t in range(5):
                    rr, cc = r + (s + t) * dr, c + (s + t) * dc
                    if not (0 <= rr < N and 0 <= cc < N) or occ.get((rr, cc)) == 1:
                        ok = False; break
                    if (rr, cc) != (r, c) and occ.get((rr, cc)) == 0:
                        cnt += 1
                if ok and cnt >= 3:
                    best = max(best, 2 if cnt >= 4 else 1)
            if best == 2:
                break
        out[(r, c)] = best
    return out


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



# ---------------------------------------------------------------- global proven positions ("hard-coded")
def transform_cert(src, dst, f):
    """rewrite a certificate with every cell mapped by the board symmetry f (ids unchanged)"""
    with open(src) as fi, open(dst, "w") as fo:
        for line in fi:
            t = line.split()
            if not t:
                continue
            if t[0] == "B":
                r, c = f(int(t[2]), int(t[3])); t[2], t[3] = str(r), str(c)
            elif t[0] in ("M", "F"):
                r, c = f(int(t[1]), int(t[2])); t[1], t[2] = str(r), str(c)
            fo.write(" ".join(t) + "\n")


class ProvenDB:
    """Every verified win, shared by all runs, content-addressed:
      id   = SHA-256 of the canonical position string (smallest over the 8 symmetries)
      file = certs/<id>.txt (the certificate, in the orientation of the stored moves)
      index.jsonl: {"id", "key", "moves", "cert"}; the older db.jsonl (numbered files) is read
      and migrated into the index on start, without touching the old files.
    A hit in any symmetry is served by transforming the stored certificate to the exact position;
    the result is checked again by the C verifier before it is used."""

    def __init__(self, root):
        import hashlib, shutil
        self._sha = lambda k: hashlib.sha256(k.encode()).hexdigest()
        self.root = root; self.certs = os.path.join(root, "certs")
        os.makedirs(self.certs, exist_ok=True)
        self.index = os.path.join(root, "index.jsonl"); self.map = {}; self.by_id = {}
        if os.path.exists(self.index):
            for l in open(self.index, encoding="utf-8"):
                d = json.loads(l)
                if os.path.exists(os.path.join(root, d["cert"])):
                    self.map[d["key"]] = d; self.by_id[d["id"]] = d
        legacy = os.path.join(root, "db.jsonl")
        if os.path.exists(legacy):
            moved = 0
            for l in open(legacy, encoding="utf-8"):
                d = json.loads(l)
                src = os.path.join(root, d["cert"])
                if d["key"] in self.map or not os.path.exists(src):
                    continue
                self._store(d["key"], [tuple(m) for m in d["moves"]], src, d.get("time")); moved += 1
            if moved:
                print(f"proven DB: migrated {moved} entries to SHA-256 ids", flush=True)

    def _store(self, k, moves, cert, when=None):
        import shutil
        pid = self._sha(k)
        name = os.path.join("certs", pid + ".txt")
        shutil.copyfile(cert, os.path.join(self.root, name))
        d = {"id": pid, "key": k, "moves": [list(m) for m in moves], "cert": name,
             "time": when or time.strftime("%Y-%m-%d %H:%M:%S")}
        self.map[k] = d; self.by_id[pid] = d
        with open(self.index, "a", encoding="utf-8") as fo:
            fo.write(json.dumps(d) + "\n")
        return d

    def add(self, moves, cert):
        """store a verified certificate; returns the entry (new or existing)"""
        k = key(moves)
        return self.map.get(k) or self._store(k, moves, cert)

    def lookup(self, moves, outdir):
        d = self.map.get(key(moves))
        if not d:
            return None
        stored = [tuple(m) for m in d["moves"]]
        want_b, want_w = set(moves[0::2]), set(moves[1::2])
        for f in SYMS:
            if set(f(*m) for m in stored[0::2]) == want_b and set(f(*m) for m in stored[1::2]) == want_w:
                out = os.path.join(outdir, f"db_{d['id'][:16]}_{hashlib.sha1(exact_key(moves).encode()).hexdigest()[:12]}.txt")
                transform_cert(os.path.join(self.root, d["cert"]), out, f)
                ok, _ = verify(out, moves)
                return out if ok else None
        return None

    def expand_includes(self, path):
        """replace every "I <id> <ts> <tc>" line by the stored certificate <id>, mapped from its
        stored orientation to the current one (cell -> inverse(sym tc)(sym ts(cell))).
        Node ids of every inserted certificate are renumbered from one counter that starts above
        the largest id already in the file (references R are mapped the same way), so ids stay
        unique however deeply certificates were themselves built from earlier includes.
        Returns the number of includes expanded."""
        lines = open(path).read().split("\n")
        if not any(l.startswith("I ") for l in lines):
            return 0
        inv = []
        for f in SYMS:
            table = {f(r, c): (r, c) for r in range(N) for c in range(N)}
            inv.append(lambda r, c, t=table: t[(r, c)])
        top = -1
        for l in lines:
            t = l.split()
            if t and t[0] in ("B", "W", "X", "V", "R"):
                top = max(top, int(t[1]))
        nxt = top + 1
        out, n = [], 0
        for l in lines:
            t = l.split()
            if not t or t[0] != "I":
                if t:
                    out.append(l)
                continue
            d = self.by_id.get(t[1])
            if d is None:
                raise RuntimeError(f"include of unknown proof {t[1]}")
            ts, tc = int(t[2]), int(t[3]); n += 1
            fs, fi = SYMS[ts], inv[tc]
            remap = {}
            for m in open(os.path.join(self.root, d["cert"])).read().split("\n")[1:]:
                u = m.split()
                if not u:
                    continue
                if u[0] in ("B", "W", "X", "V"):
                    remap[u[1]] = str(nxt); u[1] = str(nxt); nxt += 1
                elif u[0] == "R":
                    if u[1] not in remap:
                        raise RuntimeError(f"included proof {t[1]} refers to an undefined node {u[1]}")
                    u[1] = remap[u[1]]
                if u[0] == "B":
                    u[2], u[3] = map(str, fi(*fs(int(u[2]), int(u[3]))))
                elif u[0] in ("M", "F"):
                    u[1], u[2] = map(str, fi(*fs(int(u[1]), int(u[2]))))
                out.append(" ".join(u))
        with open(path, "w") as fo:
            fo.write("\n".join(out) + "\n")
        return n

# ---------------------------------------------------------------- proof tree
class Node:
    __slots__ = ("moves", "pn", "dn", "kids", "pending", "probe", "status", "cert", "seq")

    def __init__(self, moves, pn=1, dn=1):
        self.moves, self.pn, self.dn = moves, pn, dn
        self.kids = None        # expanded children
        self.pending = []       # black nodes: further candidate moves not yet added (widening)
        self.probe = None       # solver result
        self.status = None      # "win" / "nowin" when settled
        self.cert = None        # verified certificate file, for wins settled by the solver
        self.seq = None         # white nodes: black's threat; only the moves that refute it are kids

    @property
    def black(self):
        return len(self.moves) % 2 == 0


class Prover:
    def __init__(self, a):
        self.a = a
        self.model = Model(a.ckpt)
        print(f"guide net: {a.ckpt}", flush=True)
        self.value_model = Model(JEONGO) if (a.search_sims > 0 or a.white_order) and os.path.abspath(a.ckpt) != os.path.abspath(JEONGO) else None
        self.searcher = GuideSearch(self.model, a.search_sims, a.search_topk, self.value_model) if a.search_sims > 0 else None
        if self.searcher:
            print(f"black moves ranked by Gumbel search ({a.search_sims} sims, top-{a.search_topk}) with the guide net", flush=True)
        self.sizer = None
        sp = os.path.join(HERE, "nets", "size_head.pth")
        if a.size_order and os.path.exists(sp):
            self.sizer = SizeModel(sp)
            print(f"black moves ordered by predicted proof size ({self.sizer.info})", flush=True)
        self.rapfi = RapfiPool(a.rapfi_nodes, a.rapfi_pool) if a.rapfi_pool > 0 else Rapfi(a.rapfi_nodes)
        self.hints = {}
        if getattr(a, "hints", ""):
            for l in open(a.hints, encoding="utf-8"):
                if l.strip():
                    h = json.loads(l); self.hints.setdefault(h["pos"], []).extend(tuple(m) for m in h["moves"])
        self.certdir = a.certdir
        os.makedirs(self.certdir, exist_ok=True)
        self.db = ProvenDB(a.db)
        self.solver = Solver(a.tt, a.vcf, os.path.join(self.certdir, f"_pending_{os.getpid()}.txt"))
        for d in self.db.map.values():
            self.solver.pin(d["id"], [tuple(m) for m in d["moves"]])
        print(f"pinned {len(self.db.map)} proven positions in the solver", flush=True)
        self.workers, self.pool = [], None
        if a.workers > 0:
            from concurrent.futures import ThreadPoolExecutor
            for i in range(a.workers):
                w = ProbeWorker(i, a.worker_tt, a.vcf, self.certdir, self.db)
                for d in self.db.map.values():
                    w.solver.pin(d["id"], [tuple(m) for m in d["moves"]])
                self.workers.append(w)
            self.pool = ThreadPoolExecutor(a.workers)
            print(f"{a.workers} parallel probe solvers (table 2^{a.worker_tt})", flush=True)
        from concurrent.futures import ThreadPoolExecutor as _TPE
        self.compact_pool = _TPE(max(1, a.compact_par))
        # distinct positions the solver has searched in this run directory, over all attempts and
        # solver restarts: HyperLogLog registers merged (max) from the solver into hll.bin
        self.hll_path = os.path.join(os.path.dirname(os.path.abspath(a.progress)), "hll.bin") if a.progress else None
        self.hll = bytearray(1 << 14)
        if self.hll_path and os.path.exists(self.hll_path):
            b = open(self.hll_path, "rb").read()
            if len(b) == len(self.hll):
                self.hll = bytearray(b)
        self.compact_queue, self.compact_inflight, self.detached = [], [], set()
        self.heavy, self.heavy_t = {}, 0.0
        self.probe_memo = {}       # exact position -> (pn, dn) of an unresolved probe (estimates only)
        self.cache = {}            # "win": exact position -> certificate file; "nowin": canonical key
        self.cache_path = a.cache
        if os.path.exists(a.cache):
            for l in open(a.cache, encoding="utf-8"):
                d = json.loads(l)
                if d["status"] == "win" and not (d.get("cert") and os.path.exists(d["cert"])):
                    continue        # a win without its verified certificate is not trusted
                self.cache[d["key"]] = (d["status"], d.get("cert"))
        self.vct_fail = set()
        self.stats = dict(probes=0, solver_nodes=0, rapfi=0, net=0, cached=0, certs=0, cert_fail=0,
                          compacted=0, compacted_nodes=0, compact_fail=0, size_calls=0, search_calls=0, five_skips=0,
                          threat_nodes=0, threat_pruned=0, db_hits=0, cert_includes=0,
                          probe_win=0, probe_nowin=0, probe_unknown=0, memo_hits=0, white_value_orders=0)

    def settle(self, nd, status, cert=None):
        nd.status, nd.cert = status, cert
        nd.pn, nd.dn = (0, INF) if status == "win" else (INF, 0)
        if status == "nowin" and nd.kids is not None:
            nd.kids, nd.pending = None, []   # a refuted subtree is never needed again: free it
        if status == "win" and cert is None:
            if nd.kids:          # won through its children: turn the subtree into one verified certificate
                self.compact_queue.append(nd)
            return              # (or a five on the board): nothing to cache
        k = exact_key(nd.moves) if status == "win" else key(nd.moves)
        if k not in self.cache:
            self.cache[k] = (status, cert)
            with open(self.cache_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"key": k, "status": status, "cert": cert, "moves": nd.moves,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")}) + "\n")

    def vct(self, nd):
        """C++ threat-space prover (vct.exe, PNS over black threats / exact white refutations) on a
        black-to-move leaf. Its certificate is checked by the independent verifier before use."""
        k = exact_key(nd.moves)
        if k in self.vct_fail: return False
        path = unique_path(self.certdir, "v", len(nd.moves))
        start = " ".join(f"{r},{c}" for r, c in nd.moves)
        try:
            r = subprocess.run([VCT_EXE, start, path, "30", "16", "30", "2000000", str(self.a.vct_sec)],
                               capture_output=True, text=True, env=dict(os.environ, VCT_PNS="1"),
                               stdin=subprocess.DEVNULL, timeout=self.a.vct_sec + 20)
        except subprocess.TimeoutExpired:
            self.vct_fail.add(k); return False
        self.stats["vct_calls"] = self.stats.get("vct_calls", 0) + 1
        if r.returncode != 0 or not os.path.exists(path):
            self.vct_fail.add(k); return False
        ok, outs = verify(path, nd.moves)
        if not ok:
            self.stats["vct_rejected"] = self.stats.get("vct_rejected", 0) + 1
            print(f"VCT CERTIFICATE REJECTED for {nd.moves}: {outs}", flush=True)
            os.replace(path, path + ".rejected"); self.vct_fail.add(k); return False
        self.stats["vct_wins"] = self.stats.get("vct_wins", 0) + 1
        d = self.db.add(nd.moves, path)
        self.pin_all(d["id"], nd.moves)
        self.settle(nd, "win", path)
        return True

    def quick(self, nd, vct=False):
        """cheap checks for a fresh node: five on board, full board, cache. True if settled."""
        if won(nd.moves):   # the side that just moved made five
            self.settle(nd, "win" if len(nd.moves) % 2 == 1 else "nowin"); return True
        if len(nd.moves) == N * N:
            self.settle(nd, "nowin"); return True
        if nd.black and black_can_five(nd.moves):
            # black completes five next move: won, and the certificate writer leaves such replies
            # out of W/X records (the verifiers check every unlisted reply for an immediate win),
            # so no probe, certificate, DB entry or pin is needed
            self.stats["five_skips"] += 1
            nd.status, nd.cert, nd.pn, nd.dn = "win", None, 0, INF
            return True
        for k in (exact_key(nd.moves), key(nd.moves)):
            if k in self.cache and (k.startswith("=") or self.cache[k][0] == "nowin"):
                self.stats["cached"] += 1
                st, cert = self.cache[k]
                nd.status, nd.cert = st, cert
                nd.pn, nd.dn = (0, INF) if st == "win" else (INF, 0); return True
        if nd.cert is None:
            hit = self.db.lookup(nd.moves, self.certdir)     # transformed and re-verified for this position
            if hit:
                self.stats["db_hits"] += 1
                self.settle(nd, "win", hit)                    # remembered: the next visit is a cache hit
                return True
        if vct and nd.black and self.a.vct_sec > 0 and self.vct(nd):
            return True
        return False

    def certify(self, nd, pending=None):
        """extract the solver's certificate for this exact position and check it independently.
        pending: a certificate file a probe worker already wrote for this position ("" = the
        worker could not write one)."""
        if isinstance(pending, tuple):          # a worker already expanded and checked it
            path, ok, outs, n_inc = pending
            self.stats["cert_includes"] += n_inc
        else:
            if pending == "":
                return None
            path = unique_path(self.certdir, "c", len(nd.moves))
            if not self.solver.certificate(nd.moves, self.a.cert_sec):
                return None
            os.replace(self.solver.subproof, path)
            try:
                self.stats["cert_includes"] += self.db.expand_includes(path)   # inline proofs reused from the DB
            except (RuntimeError, OSError, KeyError, ValueError) as e:
                print(f"include expansion failed for {nd.moves}: {e!r}", flush=True)
                return None
            ok, outs = verify(path, nd.moves)
        if not ok:
            self.stats["cert_fail"] += 1
            print(f"CERTIFICATE REJECTED for {nd.moves}: {outs}", flush=True)
            os.replace(path, path + ".rejected")
            with open(path + ".rejected.json", "w", encoding="utf-8") as fo:   # kept for diagnosis
                json.dump({"moves": [list(m) for m in nd.moves], "verifier": outs,
                           "includes": self.stats.get("cert_includes"), "time": time.strftime("%Y-%m-%d %H:%M:%S")}, fo)
            return None
        self.stats["certs"] += 1
        d = self.db.add(nd.moves, path)
        self.pin_all(d["id"], nd.moves)
        return path

    def pin_all(self, pid, moves):
        """register a proven position with the main solver now and with every worker before its
        next query"""
        self.solver.pin(pid, moves)
        for w in self.workers:
            w.pins.append((pid, list(moves)))

    def all_solvers(self):
        return [self.solver] + [w.solver for w in self.workers]

    def probe(self, nd):
        """short df-pn probe of a node (done lazily, when the search first selects it)."""
        if nd.status is not None or self.quick(nd, vct=True):
            return
        res, pn, dn, nodes = self.solver.query(nd.moves, self.probe_sec(nd))
        self.apply_probe(nd, res, pn, dn, nodes, None)

    def probe_sec(self, nd):
        """probe budget: measured, a black win is almost always found within ~20k nodes and longer
        white-to-move probes almost never settle anything"""
        if nd.black:
            return self.a.probe_black if self.a.probe_black > 0 else self.a.probe
        return self.a.probe_white if self.a.probe_white > 0 else self.a.probe

    def apply_probe(self, nd, res, pn, dn, nodes, pending):
        """book-keeping for one probe result (main thread)"""
        self.stats["probes"] += 1; self.stats["solver_nodes"] += nodes
        self.stats["probe_" + (res if res in ("win", "nowin") else "unknown")] += 1
        if self.a.progress:   # training labels (games/mnk_labels.py): position, result, work spent
            with open(os.path.join(os.path.dirname(os.path.abspath(self.a.progress)), "probes.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"moves": [list(m) for m in nd.moves], "result": res, "pn": min(pn, INF),
                                    "dn": min(dn, INF), "nodes": nodes, "sec": self.a.probe}) + "\n")
        if res == "nowin":
            self.settle(nd, res); return
        if res == "win":
            cert = self.certify(nd, pending)
            if cert:
                self.settle(nd, "win", cert); return
            pn = dn = 1     # unverified: keep it open, the book search will expand it
        # keep the solver's estimates, scaled down so that one book node is "worth" a few leaves
        nd.pn = max(1, pn // self.a.scale); nd.dn = max(1, dn // self.a.scale)
        nd.probe = (pn, dn)
        if res not in ("win", "nowin"):
            self.probe_memo[exact_key(nd.moves)] = (pn, dn)

    def candidates(self, nd):
        """ordered candidate moves: black -> Rapfi + model top moves first; white -> all, model order."""
        p, _ = self.model.policy(nd.moves); self.stats["net"] += 1
        order = [int(i) for i in np.argsort(-p) if p[i] > 0]
        legal = [(i // N, i % N) for i in order]
        occupied = set(nd.moves)
        legal += [(r, c) for r in range(N) for c in range(N) if (r, c) not in occupied and (r, c) not in legal]
        if not nd.black:
            seq, keep = self.solver.threat(nd.moves)
            if seq:                      # only the defences need children; the X record covers the rest
                nd.seq = seq; ks = set(keep); self.stats["threat_nodes"] += 1
                self.stats["threat_pruned"] += len(legal) - len(ks)
                legal = [m for m in legal if m in ks]
            if self.a.white_order and len(legal) > 1:
                # hardest replies first: lowest value for black (to move after the reply). A
                # refutation is found sooner and the work goes where the proof is hard. Order only.
                vm = self.value_model or self.model
                v = vm.values([nd.moves + [m] for m in legal]); self.stats["white_value_orders"] += 1
                legal = [m for _, _, m in sorted(zip(v, range(len(legal)), legal))]
            return legal, []
        first = []
        # optional external hints (e.g. Rapfi multi-PV at a large node budget) for this exact
        # position: tried before anything else. Ordering only; every proof is still verified.
        for m in self.hints.get(" ".join(f"{r},{c}" for r, c in nd.moves), []):
            if m not in occupied and m not in first:
                first.append(m); self.stats["hint_moves"] = self.stats.get("hint_moves", 0) + 1
        if first and self.a.hints_only:      # restrict this position to the hinted moves (sound: fewer
            return first, []                  # black options can only make a proof harder, never wrong)
        rb = self.rapfi.best(nd.moves); self.stats["rapfi"] += 1
        if rb not in occupied and rb not in first:
            first.append(rb)
        if self.searcher is not None:      # 황혼 with Gumbel search ranks the moves next to Rapfi
            ps = self.searcher.policy(nd.moves); self.stats["search_calls"] += 1
            order = [int(i) for i in np.argsort(-ps) if ps[i] > 0]
            searched = [(i // N, i % N) for i in order]
            legal = searched + [m for m in legal if m not in set(searched)]
            p = np.maximum(p, ps)
        if self.a.threat_first:
            # forcing black moves first (a four, then an open-three-like shape, then the rest; policy
            # order inside each tier): after them white's node keeps only the defences of black's
            # threat, which is what lowers the branching b. Ordering only; proofs are still verified.
            tier = threat_tiers(nd.moves, legal)
            legal = sorted(legal, key=lambda m: -tier[m])           # stable: keeps policy order per tier
        if self.sizer is not None:
            # pool: Rapfi's move + the policy's best moves; try first the ones whose resulting
            # position (white to move) has the smallest predicted proof
            pool = list(first)
            for m in legal:
                if len(pool) >= self.a.size_pool:
                    break
                if m not in pool and p[m[0] * N + m[1]] >= 0.002:
                    pool.append(m)
            sc = self.sizer.scores([nd.moves + [m] for m in pool]); self.stats["size_calls"] += 1
            pool = [m for _, m in sorted(zip(sc, pool), key=lambda t: t[0])]
            first = pool[:self.a.k]
            rest = pool[self.a.k:] + [m for m in legal if m not in pool]
            return first, rest
        k0 = self.a.k_first if self.a.k_first > 0 else self.a.k
        for m in legal:
            if len(first) >= k0:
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
        if not nd.black and nd.seq and not first:
            self.settle(nd, "win"); return   # no defence against black's threat (assembled as an X record)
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
            if self.a.widen_pn > 0 and nd.pending:
                # lazy widening: the next candidate joins only when every open black move already
                # tried looks expensive (pn above widen_pn per child), instead of k at once
                best = min(c.pn for c in nd.kids if c.status is None)
                if best > self.a.widen_pn * len(nd.kids):
                    nxt, nd.pending = nd.pending[:1], nd.pending[1:]
                    self.add_kids(nd, nxt, len(nd.kids))
                    if nd.kids[-1].status == "win":
                        self.settle(nd, "win"); return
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

    def _select_leaf(self, root, taken, budget):
        """most-proving descent that skips nodes in `taken` (in flight, or subtrees whose open
        leaves are all in flight). Expands probed-but-open nodes on the way (at most budget[0]
        times). Returns (leaf, path) of an unprobed leaf, or None."""
        for _ in range(64):
            if root.status is not None or id(root) in taken:
                return None
            path, nd = [root], root
            while nd.kids is not None and nd.status is None:
                open_kids = [c for c in nd.kids if c.status is None and id(c) not in taken]
                if not open_kids:
                    break
                nd = min(open_kids, key=(lambda c: c.pn) if nd.black else (lambda c: c.dn))
                path.append(nd)
            if nd.status is not None:
                for x in reversed(path): self.update(x)
                continue
            if nd.kids is not None:        # every open child is in flight: skip this subtree for now
                taken.add(id(nd)); continue
            if nd.probe is None:
                if self.quick(nd, vct=True):
                    for x in reversed(path): self.update(x)
                    continue
                return nd, path
            if budget[0] <= 0:
                return None
            budget[0] -= 1
            self.expand(nd)
            for x in reversed(path): self.update(x)
        return None

    def step_parallel(self, root):
        """one tick of the parallel search: give every idle worker solver an unprobed leaf (each
        chosen by a most-proving descent that skips leaves already in flight), wait until at
        least one probe finishes, apply the finished results and update their paths. Workers
        keep running across ticks, so a slow probe never holds the others back. The book tree,
        the DB and certificates are handled only here, in the main thread."""
        from concurrent.futures import wait, FIRST_COMPLETED
        if not hasattr(self, "inflight"):
            self.inflight, self.idle = {}, list(self.workers)
        taken = {id(nd) for nd, _, _ in self.inflight.values()}
        budget = [len(self.workers)]
        while self.idle:
            got = self._select_leaf(root, taken, budget)
            if got is None:
                break
            nd, path = got
            m = self.probe_memo.get(exact_key(nd.moves))
            if m is not None:                    # same position already probed elsewhere in the book:
                self.stats["memo_hits"] += 1     # reuse its estimate (ordering only), no solver call
                nd.pn, nd.dn, nd.probe = max(1, m[0] // self.a.scale), max(1, m[1] // self.a.scale), m
                for x in reversed(path): self.update(x)
                taken.add(id(nd)); continue
            w = self.idle.pop()
            taken.add(id(nd))
            self.inflight[self.pool.submit(w.run, nd.moves, self.probe_sec(nd), self.a.cert_sec)] = (nd, path, w)
        if not self.inflight:
            if budget[0] == len(self.workers):   # nothing to probe and nothing expanded: fall back
                self.step(root)
            return
        done, _ = wait(list(self.inflight), return_when=FIRST_COMPLETED)
        for f in done:
            nd, path, w = self.inflight.pop(f)
            self.idle.append(w)
            try:
                res, pn, dn, nodes, pending = f.result()
            except Exception as e:      # a worker solver failed: restart it, the leaf stays open
                print(f"worker probe failed on {nd.moves}: {e!r}; restarting that solver", flush=True)
                try:
                    w.solver.p.kill()
                except Exception:
                    pass
                try:
                    w.solver.start()
                except Exception as e2:
                    print(f"worker restart failed ({e2!r}); dropping it", flush=True)
                    self.idle.remove(w)
                    if w in self.workers: self.workers.remove(w)
                if nd.status is None and nd.probe is None:
                    nd.probe = (1, 1)     # expand it next time instead of probing it again
                continue
            if nd.status is None:
                self.apply_probe(nd, res, pn, dn, nodes, pending)
                # still open after its probe: it will be expanded, so ask Rapfi for its move now
                # (only such leaves, so the engines are not spent on leaves the probe settles)
                if nd.status is None and nd.black and isinstance(self.rapfi, RapfiPool) and self.rapfi.prefetch(nd.moves):
                    self.stats["rapfi_prefetch"] = self.stats.get("rapfi_prefetch", 0) + 1
            elif pending:
                try: os.remove(pending)
                except OSError: pass
            for x in reversed(path): self.update(x)

    def drain(self):
        """wait for probes still in flight (end of run) and apply them"""
        for f, (nd, path, w) in list(getattr(self, "inflight", {}).items()):
            try:
                res, pn, dn, nodes, pending = f.result()
            except Exception as e:
                print(f"worker probe failed on {nd.moves}: {e!r}", flush=True); continue
            if nd.status is None:
                self.apply_probe(nd, res, pn, dn, nodes, pending)
            for x in reversed(path): self.update(x)
        self.inflight, self.idle = {}, list(self.workers)

    # ------------------------------------------------------------ checkpoints
    # The whole book tree (open nodes, pn/dn, probe results, threat sequences, pending black
    # candidates) is pickled every --checkpoint-min minutes and at the end, atomically
    # (write to a temporary file, then rename). A run that is restarted for any reason resumes
    # from the last checkpoint instead of rebuilding its open frontier. Settled wins whose
    # certificate file has gone missing are reopened, so nothing unverified is carried over.
    def save_checkpoint(self, root):
        import pickle, sys
        path = self.a.checkpoint
        if not path:
            return
        sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump({"start": root.moves, "saved": time.strftime("%Y-%m-%d %H:%M:%S"), "root": root}, f,
                        protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, path)

    def load_checkpoint(self, start):
        import pickle, sys
        path = self.a.checkpoint
        if not path or not os.path.exists(path):
            return None
        sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
        try:
            with open(path, "rb") as f:
                d = pickle.load(f)
        except Exception as e:
            print(f"checkpoint {path} unreadable ({e!r}); starting fresh", flush=True)
            return None
        if [tuple(m) for m in d["start"]] != [tuple(m) for m in start]:
            print("checkpoint is for another start position; starting fresh", flush=True)
            return None
        root, reopened, n = d["root"], 0, 0
        stack = [root]
        while stack:
            nd = stack.pop(); n += 1
            if nd.status == "win" and nd.cert and not os.path.exists(nd.cert):
                nd.status, nd.cert, nd.pn, nd.dn = None, None, 1, 1; reopened += 1
            stack.extend(nd.kids or [])
        for x in self._postorder(root):     # recompute bottom-up: a win settled through children
            if x.status == "win" and x.cert is None and x.kids is not None and not won(x.moves):
                x.status, x.pn, x.dn = None, 1, 1   # is derived again from them, so a reopened
            self.update(x)                          # (cert-less) child also reopens its ancestors
        print(f"resumed from checkpoint {d['saved']}: {n} book nodes, {reopened} reopened", flush=True)
        return root

    def _postorder(self, root):
        out, stack = [], [(root, False)]
        while stack:
            nd, done = stack.pop()
            if done:
                out.append(nd); continue
            stack.append((nd, True))
            stack.extend((c, False) for c in nd.kids or [])
        return out

    def maybe_reload_guide(self):
        """with the default guide (no --ckpt given), switch to a newly promoted 황혼 version
        (games/nets/guide.txt) mid-run. The guide only orders the moves tried: proofs are
        unaffected."""
        if not getattr(self.a, "ckpt_auto", False):
            return
        g = default_guide()
        if g != self.a.ckpt:
            try:
                self.model = Model(g)
                if self.searcher is not None:
                    self.searcher.model = self.model
            except Exception as e:
                print(f"guide reload failed ({e!r}); keeping {self.a.ckpt}", flush=True); return
            print(f"guide net: {g} (reloaded)", flush=True)
            self.a.ckpt = g

    def run(self, start, minutes):
        root = self.load_checkpoint(list(start))
        if root is not None:
            self.enqueue_settled(root)
            print(f"{len(self.compact_queue)} settled subtrees queued for compaction", flush=True)
        if root is None:
            root = Node(list(start))
            self.probe(root)
            if root.probe is None and root.status is None:
                root.probe = (1, 1)
        t0, last, last_ck = time.time(), 0, time.time()
        try:
            self._loop(root, t0, minutes)
        finally:
            try:
                self.save_checkpoint(root)
            except Exception as e:
                print(f"final checkpoint failed: {e!r}", flush=True)
        if self.workers:
            self.drain()
            for x in self._postorder(root): self.update(x)
        self.report(root, t0)
        self.save_checkpoint(root)
        return root

    def _loop(self, root, t0, minutes):
        last, last_ck = 0, time.time()
        while root.status is None and time.time() - t0 < minutes * 60:
            self.step_parallel(root) if self.workers else self.step(root)
            self.process_compactions()
            if time.time() - last > self.a.report_sec:
                last = time.time(); self.report(root, t0)
            if self.a.checkpoint and time.time() - last_ck > self.a.checkpoint_min * 60:
                last_ck = time.time(); self.save_checkpoint(root)
                self.maybe_reload_guide()

    # ------------------------------------------------------------ certificate assembly
    def write_certificate(self, root, path, python_too=True, check=True):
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
                if (not kids and not nd.seq) or any(c.status != "win" for c in kids):
                    raise RuntimeError(f"white node {nd.moves} is not fully proven")
                listed = [c for c in kids if not black_can_five(c.moves)]
                if nd.seq:
                    out.write(f"X {self.nid} {len(listed)} {len(nd.seq)}\n"); self.nid += 1
                    for r, c in nd.seq:
                        out.write(f"F {r} {c}\n")
                else:
                    out.write(f"W {self.nid} {len(listed)}\n"); self.nid += 1
                for c in listed:
                    r, cc = c.moves[-1]
                    out.write(f"M {r} {cc}\n")
                    emit(c)

        emit(root)
        out.close()
        if not check:
            return None
        return verify(path, root.moves, python_too=python_too)

    # ------------------------------------------------------------ compaction
    # A node won through its children holds a whole proven subtree in memory, and every report,
    # checkpoint and descent walks it. Once it is settled, the subtree is written out as one
    # certificate (main thread: the settled subtree no longer changes), checked by the C verifier
    # in a background thread, and only when VERIFIED are the children dropped and the position
    # stored in the proof DB (so it is reused, like any other proven position). If the check
    # fails, nothing is dropped. The final certificate is assembled and checked as before.
    def _subtree_size(self, nd, cap):
        n, stack = 0, [nd]
        while stack and n < cap:
            x = stack.pop(); n += 1
            stack.extend(x.kids or [])
        return n

    def process_compactions(self, budget_sec=0.2):
        """turn settled-won subtrees into one verified certificate each; up to --compact-par
        verifications run at once in the compact pool (writing stays on the main thread)"""
        t0 = time.time()
        still = []
        for item in self.compact_inflight:
            fut, nd, path, size = item
            if not fut.done():
                still.append(item); continue
            ok, outs = fut.result()
            if ok and nd.status == "win" and nd.cert is None and id(nd) not in self.detached:
                stack = list(nd.kids or [])          # nodes below are detached now: never compact them
                while stack:
                    x = stack.pop(); self.detached.add(id(x)); stack.extend(x.kids or [])
                d = self.db.add(nd.moves, path)
                self.pin_all(d["id"], nd.moves)
                nd.kids, nd.pending = None, []
                self.settle(nd, "win", path)
                self.stats["compacted"] += 1; self.stats["compacted_nodes"] += size
            elif not ok:
                self.stats["compact_fail"] += 1
                print(f"COMPACTION REJECTED for {nd.moves}: {outs}", flush=True)
                try: os.replace(path, path + ".rejected")
                except OSError: pass
        self.compact_inflight = still
        if not self.compact_queue and not self.compact_inflight:
            self.detached.clear()
        busy = {id(x[1]) for x in self.compact_inflight}
        while self.compact_queue and len(self.compact_inflight) < self.a.compact_par and time.time() - t0 < budget_sec:
            nd = self.compact_queue.pop()          # newest first: a parent settles after its children
            if nd.status != "win" or nd.cert is not None or not nd.kids or id(nd) in self.detached or id(nd) in busy:
                continue
            size = self._subtree_size(nd, 10 ** 9)
            if size < self.a.compact_min:
                continue
            self.cert_seq = getattr(self, "cert_seq", 0) + 1
            path = os.path.join(self.certdir, f"s{len(self.cache):07d}_{self.cert_seq:06d}_{len(nd.moves)}.txt")
            try:
                self.write_certificate(nd, path, check=False)
            except RuntimeError as e:
                print(f"compaction skipped for {nd.moves}: {e}", flush=True); continue
            self.compact_inflight.append((self.compact_pool.submit(verify, path, list(nd.moves)), nd, path, size))
            busy.add(id(nd))

    def enqueue_settled(self, root):
        """after loading a checkpoint: queue every settled-won subtree whose parent is still open"""
        stack = [root]
        while stack:
            nd = stack.pop()
            if nd.status == "win" and nd.cert is None and nd.kids:
                self.compact_queue.append(nd); continue
            if nd.status == "nowin":
                nd.kids, nd.pending = None, []; continue
            stack.extend(nd.kids or [])

    def report(self, root, t0):
        pv, nd = [], root
        while nd.kids:
            nd = min(nd.kids, key=(lambda c: c.pn) if nd.black else (lambda c: c.dn)); pv.append(nd.moves[-1])
        s = self.stats
        print(f"[{time.time() - t0:6.0f}s] root pn={root.pn} dn={root.dn} status={root.status} | probes={s['probes']} "
              f"solver_nodes={s['solver_nodes']} rapfi={s['rapfi']} net={s['net']} cached={s['cached']} "
              f"settled={len(self.cache)} certs={s['certs']} cert_fail={s['cert_fail']} | pv {' '.join(f'{r},{c}' for r, c in pv[:12])}", flush=True)
        if self.a.progress:   # one JSON line per report, read by the dashboard
            if not self.heavy or time.time() - self.heavy_t > self.a.heavy_sec or root.status is not None:
                # whole-tree statistics are expensive on a large book: refreshed every --heavy-sec
                self.heavy = {"book": self.count_tree(root), "est": self.estimate(root, t0)}
                self.heavy_t = time.time()
            book = self.heavy["book"]
            distinct = self.merge_hll()
            with open(self.a.progress, "a", encoding="utf-8") as f:
                f.write(json.dumps({"wall": time.strftime("%Y-%m-%d %H:%M:%S"), "t": round(time.time() - t0, 1),
                                    "pn": min(root.pn, INF), "dn": min(root.dn, INF), "status": root.status,
                                    "start_ply": len(root.moves), **s, "settled": len(self.cache),
                                    "solver_restarts": sum(x.restarts for x in self.all_solvers()), "solver_pin_hits": sum(x.pin_hits for x in self.all_solvers()),
                                    "workers": len(self.workers),
                                    "db_size": len(self.db.map), "book": book, "est": self.heavy["est"],
                                    "needed": dict(zip(("white_open", "hard", "b"), self.needed_branching(root))),
                                    "distinct": distinct, "guide": os.path.basename(self.a.ckpt).replace(".pth", ""),
                                    "pv": [list(m) for m in pv[:16]]}) + "\n")

    def needed_branching(self, root):
        """branching on the part of the book the current proof attempt needs: at black nodes only
        the move the search bets on (least pn among open children), at white nodes every child.
        Returns (open white nodes, their hard replies, b). Hard = open and already probed or
        expanded (one solver probe did not settle it). The whole-book b in estimate() also counts
        the branches under black candidates the search has moved away from."""
        W = H = 0
        stack = [root]
        while stack:
            nd = stack.pop()
            if nd.kids is None or nd.status is not None:
                continue
            if nd.black:
                open_kids = [c for c in nd.kids if c.status is None]
                if open_kids:
                    stack.append(min(open_kids, key=lambda c: c.pn))
            else:
                W += 1
                H += sum(1 for c in nd.kids if c.status is None and (c.kids is not None or c.probe is not None))
                stack.extend(nd.kids)
        return W, H, (round(H / W, 2) if W else None)

    def merge_hll(self):
        """merge the solver's registers into this run's and return the estimated number of
        distinct (canonical) positions searched so far, or None if the solver has no counter.
        Standard HyperLogLog estimate with the small-range correction; error about 0.8%."""
        got = False
        idle = getattr(self, "idle", self.workers)   # a worker busy with a probe is merged next time
        for sv in [self.solver] + [w.solver for w in idle]:   # union of what every solver process has searched
            regs = sv.hll()
            if regs is None or len(regs) != len(self.hll):
                continue
            got = True
            for i, r in enumerate(regs):
                if r > self.hll[i]:
                    self.hll[i] = r
        if not got:
            return None
        if self.hll_path:
            tmp = self.hll_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(self.hll)
            os.replace(tmp, self.hll_path)
        m = len(self.hll)
        z = sum(2.0 ** -r for r in self.hll)
        e = 0.7213 / (1 + 1.079 / m) * m * m / z
        zeros = self.hll.count(0)
        if e <= 2.5 * m and zeros:
            e = m * math.log(m / zeros)
        return int(round(e))

    def estimate(self, root, t0, samples=400, boots=300):
        """Estimate of the work left, as a branching process.
        F: open leaves of the current proof attempt, by a Knuth-style random walk (black node:
           follow the unsettled child of least pn; white node: pick an unsettled child uniformly,
           weight x number of them; stop at a node not yet expanded).
        c, b: average number of "hard" children of an expanded black / white node, i.e. children
           that were expanded or that a solver probe could not settle (children settled at once,
           by the proof DB, a five or a probe, cost nothing more and are not counted).
        m = c * b: hard positions one hard position turns into two plies down. If m < 1 a leaf needs
           1/(1-m) probes in expectation, so the work left is about F/(1-m) probes, turned into
           time and solver nodes with this run's cost per probe (DB reuse excluded). If m >= 1
           the process does not converge at the current rate and no finite estimate is given.
        p50 uses the bootstrap median of F and the measured q; p90 uses the 90th percentile of F
        and a pessimistic q (one-sided 90% Wilson bound)."""
        import math, random
        s = self.stats
        if root.status is not None:
            return {"F_p50": 0, "F_p90": 0, "m": 0, "converges": True, "sec_p50": 0, "sec_p90": 0, "nodes_p50": 0, "nodes_p90": 0}
        rnd = random.Random(s["probes"])
        ws = []
        for _ in range(samples):
            nd, w = root, 1.0
            while nd.kids is not None and nd.status is None:
                open_kids = [c for c in nd.kids if c.status is None]
                if not open_kids:
                    break
                if nd.black:
                    nd = min(open_kids, key=lambda c: c.pn)
                else:
                    w *= len(open_kids); nd = rnd.choice(open_kids)
            ws.append(w)
        means = sorted(sum(rnd.choice(ws) for _ in ws) / len(ws) for _ in range(boots))
        F50, F90 = means[len(means) // 2], means[int(len(means) * 0.9)]
        # hard children: expanded, or probed without a result (they will be expanded); children
        # settled at once (DB, five, solver probe) and not yet probed ones are not counted
        def hard(c):
            return c.status is None and (c.kids is not None or c.probe is not None) or                    (c.status is not None and c.kids is not None)
        hb, nb, hw, nw = 0, 0, 0, 0
        stack = [root]
        while stack:
            nd = stack.pop()
            if nd.kids is not None:
                h = sum(1 for c in nd.kids if hard(c))
                if nd.black: nb += 1; hb += h
                else: nw += 1; hw += h
                stack.extend(nd.kids)
        h_b = hb / nb if nb else 1.0
        h_w = hw / nw if nw else 1.0
        n = s["probes"]; k = s["probe_win"] + s["probe_nowin"]
        q = k / n if n else 0.0
        # uncertainty of m: treat the white-node average as a Poisson mean (90% upper bound)
        h_w90 = (hw + 1.2816 * (hw ** 0.5) + 1) / nw if nw else 1.0
        m50, m90 = h_b * h_w, h_b * h_w90
        c, b, q_lo = h_b, h_w, q
        sec_probe = (time.time() - t0) / max(1, n)
        nodes_probe = s["solver_nodes"] / max(1, n)
        out = {"F_p50": round(F50, 1), "F_p90": round(F90, 1), "q": round(q, 3),
               "c": round(c, 2), "b": round(b, 2), "m": round(m50, 3), "m_p90": round(m90, 3),
               "sec_per_probe": round(sec_probe, 2), "nodes_per_probe": round(nodes_probe), "converges": m50 < 1}
        for tag, F, m in (("p50", F50, m50), ("p90", F90, m90)):
            probes = F / (1 - m) if m < 1 else None
            out["probes_" + tag] = round(probes) if probes is not None else None
            out["sec_" + tag] = round(probes * sec_probe) if probes is not None else None
            out["nodes_" + tag] = round(probes * nodes_probe) if probes is not None else None
        return out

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
    ap.add_argument("--rapfi-pool", type=int, default=0, help="Rapfi engines answering in background, requested when a black leaf is probed (0 = one engine, called inline)")
    ap.add_argument("--tt", type=int, default=25)
    ap.add_argument("--vcf", type=int, default=20)
    ap.add_argument("--ckpt", default=None,
                    help="guide net (default: the model named in games/nets/guide.txt, i.e. the latest "
                         "promoted 황혼, else 정오 v3_ep530)")
    ap.add_argument("--cache", default=os.path.join(HERE, "results", "book_11x11_certified.jsonl"))
    ap.add_argument("--certdir", default=os.path.join(HERE, "results", "certs_11x11"))
    ap.add_argument("--cert-sec", type=float, default=30, help="time cap per re-proof while extracting a certificate")
    ap.add_argument("--out", default=os.path.join(HERE, "results", "proof_11x11.txt"), help="final certificate")
    ap.add_argument("--db", default=os.path.join(HERE, "results", "proven"), help="global database of proven positions (shared by all runs)")
    ap.add_argument("--progress", default="", help="append one JSON status line per report (for the dashboard)")
    ap.add_argument("--report-sec", type=float, default=30)
    ap.add_argument("--heavy-sec", type=float, default=300, help="seconds between whole-tree statistics in the report")
    ap.add_argument("--size-order", type=int, default=0, help="1: order black candidates by the proof-size head (games/nets/size_head.pth) when present")
    ap.add_argument("--size-pool", type=int, default=8, help="black moves scored by the proof-size head")
    ap.add_argument("--search-sims", type=int, default=0, help="Gumbel search simulations of the guide net at black nodes (0 = raw policy)")
    ap.add_argument("--search-topk", type=int, default=8, help="Gumbel search: root moves considered")
    ap.add_argument("--compact-par", type=int, default=2, help="compaction verifications running at once")
    ap.add_argument("--compact-min", type=int, default=20, help="compact settled subtrees with at least this many nodes")
    ap.add_argument("--hints", default="", help="jsonl of {pos: 'r,c ...', moves: [[r,c],...]}: black moves tried first at those exact positions")
    ap.add_argument("--vct-sec", type=float, default=0, help="seconds for the C++ threat-space prover (vct.exe) on each probed black leaf (0 = off)")
    ap.add_argument("--hints-only", type=int, default=0, help="1: at hinted positions use only the hinted black moves")
    ap.add_argument("--checkpoint", default=None, help="book-tree checkpoint file (default: book.pkl next to --progress)")
    ap.add_argument("--checkpoint-min", type=float, default=20, help="minutes between checkpoints")
    ap.add_argument("--probe-black", type=float, default=1.5, help="probe seconds at black-to-move leaves (0 = --probe)")
    ap.add_argument("--probe-white", type=float, default=0.3, help="probe seconds at white-to-move leaves (0 = --probe)")
    ap.add_argument("--workers", type=int, default=6, help="extra solver processes probing book leaves in parallel (0 = one at a time)")
    ap.add_argument("--worker-tt", type=int, default=23, help="log2 table size of each worker solver")
    ap.add_argument("--white-order", type=int, default=0, help="1: white replies ordered hardest first (lowest black value by the value net)")
    ap.add_argument("--threat-first", type=int, default=0, help="1: black candidates that make a four / three first (after Rapfi's move)")
    ap.add_argument("--k-first", type=int, default=0, help="black candidates added at expansion (0 = --k); the rest join by --widen-pn or when all fail")
    ap.add_argument("--widen-pn", type=float, default=0, help="lazy widening: add the next black candidate when the best open one has pn > this x (#kids); 0 = off")
    ap.add_argument("--start", default="", help='moves in play order, e.g. "5,5 4,4"')
    a = ap.parse_args()
    a.ckpt_auto = a.ckpt is None
    if a.ckpt is None:
        a.ckpt = default_guide()
    if a.checkpoint is None:
        a.checkpoint = os.path.join(os.path.dirname(os.path.abspath(a.progress)), "book.pkl") if a.progress else ""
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
