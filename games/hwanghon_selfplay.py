"""황혼 self-play with proof-anchored values (from 정오, 2026-12-13).

Why: the proof data is almost all "black wins" (the prover explores black's best lines), so a
value head trained on it saturates at +1 and search becomes blind. Following 정오's value
would cap 황혼 at 정오. Self-play gives balanced, honest outcomes, and search makes the targets
stronger than the network that produced them.

  gen    G games at once, both sides play with a batched Gumbel-style search (policy + value of
         the current 황혼; all positions of a search round across all games are evaluated in
         ONE network batch). The first moves are sampled from the improved policy for variety.
         Targets: policy = improved search policy; value = game result, OVERRIDDEN by an exact
         result when the C solver settles the position (short df-pn query on later positions):
         "win" -> black wins exactly (+1), "nowin" -> black cannot win (at most 0).
         -> results/selfplay/sp_*.npz
  train  latest self-play samples (value + policy) mixed with the proof data (policy only:
         black's proven moves, white's longest defences), small KL to 정오; then the usual
         evaluation and the two promotions of hwanghon.py (guide / 황혼 대표).
  loop   gen and train alternately, forever.

Usage: python games/hwanghon_selfplay.py loop [--games 32] [--sims 16] [--train-every 256]
"""
import argparse, glob, json, math, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import hwanghon as H
import mnk_gumbel as mg

N, K = 11, 5
SP = os.path.join(HERE, "results", "selfplay")
SOLVER = os.path.join(HERE, "mnk_serve6.exe")
ENV = dict(os.environ, PATH=r"C:\msys64\mingw64\bin;" + os.environ.get("PATH", ""), SERVE="1", VCF="20")
G = mg.Game(N, N, K)


# ---------------------------------------------------------------- batched search over many games
class Batcher:
    def __init__(self, torch, net, enc, dev):
        self.torch, self.net, self.enc, self.dev = torch, net, enc, dev

    def __call__(self, flats, players):
        if not flats:
            return np.zeros((0, N * N)), np.zeros(0)
        x = self.torch.from_numpy(np.stack([self.enc(f.reshape(N, N).astype(np.int8), 'X' if p == 1 else 'O')
                                            for f, p in zip(flats, players)])).float().to(self.dev)
        with self.torch.inference_mode():
            lp, v = self.net(x)
        return lp.float().cpu().numpy(), v.reshape(-1).float().cpu().numpy()


def search_many(ev, roots, sims, topk, noise, rng):
    """roots: list of (flat, player). Returns per root (legal moves, improved policy over them,
    chosen index). Same algorithm as book_prove.GuideSearch, but every round evaluates the
    positions of ALL roots in one batch."""
    c_visit, c_scale = 50.0, 0.1
    R = len(roots)
    acts = [G.legal(f, p)[0] for f, p in roots]
    lp0, v0 = ev([f for f, _ in roots], [p for _, p in roots])
    st = []
    for r, (f, p) in enumerate(roots):
        a = acts[r]
        lg = lp0[r][a].astype(np.float64)
        gum = rng.gumbel(size=len(a)) if noise else np.zeros(len(a))
        cand = [int(i) for i in np.argsort(-(lg + gum))[:min(topk, len(a))]]
        st.append(dict(lg=lg, gum=gum, cand=cand, alive=list(cand), q={}, n={}, kid={}, tried={i: set() for i in cand}, budget=sims))
    # round 1: all candidate moves of all roots
    flats, pl, own = [], [], []
    for r, (f, p) in enumerate(roots):
        if len(acts[r]) == 1:
            continue
        for i in st[r]["cand"]:
            k = f.copy(); k[acts[r][i]] = p
            if G.won(k, p):
                st[r]["q"][i], st[r]["n"][i] = 1.0, 1; st[r]["kid"][i] = (k, None)
            else:
                flats.append(k); pl.append(3 - p); own.append((r, i))
    lpk, vk = ev(flats, pl)
    for j, (r, i) in enumerate(own):
        st[r]["q"][i], st[r]["n"][i] = -float(vk[j]), 1
        st[r]["kid"][i] = (flats[j], lpk[j])
    for r in range(R):
        st[r]["budget"] -= len(st[r]["cand"])
    # halving rounds
    while True:
        flats, pl, own = [], [], []
        for r, (f, p) in enumerate(roots):
            s = st[r]
            if len(acts[r]) == 1 or s["budget"] <= 0 or len(s["alive"]) <= 1:
                continue
            mx = max(s["n"].values())
            sg = lambda i: (c_visit + mx) * c_scale * (s["q"][i] + 1) / 2
            s["alive"].sort(key=lambda i: -(s["gum"][i] + s["lg"][i] + sg(i)))
            s["alive"] = s["alive"][:max(1, len(s["alive"]) // 2)]
            per = max(1, s["budget"] // len(s["alive"]))
            for i in s["alive"]:
                k, lpc = s["kid"][i]
                if lpc is None or s["q"][i] >= 1.0:
                    continue
                reps = G.legal(k, 3 - p)[0]
                ranked = [int(x) for x in sorted(reps, key=lambda x: -lpc[int(x)]) if int(x) not in s["tried"][i]][:per]
                for x in ranked:
                    s["tried"][i].add(x)
                    k2 = k.copy(); k2[x] = 3 - p
                    if G.won(k2, 3 - p):
                        s["q"][i] = -1.0; s["n"][i] += 1; continue
                    flats.append(k2); pl.append(p); own.append((r, i))
                    s["budget"] -= 1
        if not flats:
            break
        _, vg = ev(flats, pl)
        for j, (r, i) in enumerate(own):
            s = st[r]
            s["q"][i] = min(s["q"][i], float(vg[j])); s["n"][i] += 1
    out = []
    for r in range(R):
        a = acts[r]
        if len(a) == 1:
            out.append((a, np.array([1.0]), 0)); continue
        s = st[r]
        cq = np.array([s["q"].get(i, float(v0[r])) for i in range(len(a))])
        z = s["lg"] + (c_visit + max(s["n"].values())) * c_scale * (cq + 1) / 2
        pi = np.exp(z - z.max()); pi /= pi.sum()
        best = max(s["alive"], key=lambda i: s["gum"][i] + z[i])
        out.append((a, pi, best))
    return out


# ---------------------------------------------------------------- exact labels from the solver
class Exact:
    """short df-pn queries: does black force a win from this position? (sound either way)"""
    def __init__(self, sec):
        self.sec = sec
        self.p = subprocess.Popen([SOLVER, str(N), str(N), str(K), "21"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  text=True, bufsize=1, env=ENV, creationflags=0x4000 if os.name == "nt" else 0)
        assert self.p.stdout.readline().startswith("READY")

    def __call__(self, moves):
        self.p.stdin.write(f"{self.sec} " + " ".join(f"{m // N},{m % N}" for m in moves) + "\n"); self.p.stdin.flush()
        f = self.p.stdout.readline().split()
        return f[1] if f and f[0] == "RESULT" else "unknown"


# ---------------------------------------------------------------- self-play
def gen(a, torch, dev, ev, exact, rng):
    """play a.games games at once; returns arrays for one shard"""
    games = []
    for _ in range(a.games):
        flat = np.zeros(N * N, np.int8); moves = []
        for j in range(int(rng.integers(0, 3))):          # a few random stones near the centre for variety
            while True:
                m = int(rng.integers(3, 8)) * N + int(rng.integers(3, 8))
                if flat[m] == 0:
                    break
            flat[m] = 1 if len(moves) % 2 == 0 else 2; moves.append(m)
        games.append(dict(flat=flat, moves=moves, rec=[], result=None))
    while True:
        live = [g for g in games if g["result"] is None]
        if not live:
            break
        roots = [(g["flat"].copy(), 1 if len(g["moves"]) % 2 == 0 else 2) for g in live]
        res = search_many(ev, roots, a.sims, a.topk, noise=True, rng=rng)
        for g, (flat, p), (acts, pi, best) in zip(live, roots, res):
            full = np.zeros(N * N, np.float32); full[np.asarray(acts, np.int64)] = pi
            g["rec"].append((flat, p, full, list(g["moves"])))
            ply = len(g["moves"])
            if ply < a.sample_plies and len(acts) > 1:      # opening: sample from the improved policy
                t = pi ** (1 / a.temp); t /= t.sum()
                m = int(acts[int(rng.choice(len(acts), p=t))])
            else:
                m = int(acts[best])
            g["flat"][m] = p; g["moves"].append(m)
            if G.won(g["flat"], p):
                g["result"] = 1 if p == 1 else -1
            elif not (g["flat"] == 0).any():
                g["result"] = 0
    B, TM, PI, Z, EX = [], [], [], [], []
    n_exact = 0
    for g in games:
        z = g["result"]
        for flat, p, pi, mv in g["rec"]:
            zb, ex = z, 0
            if exact is not None and len(mv) >= a.exact_from:
                r = exact(mv)
                if r == "win":
                    zb, ex = 1, 1
                elif r == "nowin":
                    zb, ex = min(z, 0), 1
                n_exact += ex
            B.append(flat.reshape(N, N)); TM.append(0 if p == 1 else 1); PI.append(pi)
            Z.append(zb if p == 1 else -zb); EX.append(ex)       # value target for the side to move
    wins = sum(g["result"] == 1 for g in games); losses = sum(g["result"] == -1 for g in games)
    return (np.array(B, np.int8), np.array(TM, np.int8), np.array(PI, np.float32), np.array(Z, np.float32), np.array(EX, np.int8)), \
        dict(games=len(games), black_wins=int(wins), white_wins=int(losses), draws=len(games) - int(wins) - int(losses),
             positions=len(B), exact=int(n_exact), plies=float(np.mean([len(g["moves"]) for g in games])))


# ---------------------------------------------------------------- training
def train(a, torch, dev):
    import torch.nn.functional as F
    init = H.current_guide()
    student, enc = H.load_net(torch, init, dev)
    teacher, _ = H.load_net(torch, H.JEONGO, dev); teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    shards = sorted(glob.glob(os.path.join(SP, "sp_*.npz")))[-a.buffer_shards:]
    parts = [np.load(s) for s in shards]
    B = np.concatenate([d["boards"] for d in parts]); TM = np.concatenate([d["to_move"] for d in parts])
    PI = np.concatenate([d["pi"] for d in parts]); Z = np.concatenate([d["z"] for d in parts])
    pd = np.load(H.DATA)          # proof data: policy targets only
    rng = np.random.default_rng(int(time.time()))
    opt = torch.optim.Adam(student.parameters(), lr=a.lr)
    student.train(); t0 = time.time(); steps = 0
    nsp = len(Z); bs = a.batch; nproof = max(1, int(round(bs * getattr(a, 'proof_frac', 0.25))))
    pval_w = getattr(a, 'proof_val_w', 0.0)

    def enc_batch(boards, tms):
        xs = []
        for b, t in zip(boards, tms):
            s = int(rng.integers(8)); bb = b
            xs.append((bb, t, s))
        return xs

    def sym_board(b, s):
        if s & 1: b = b[::-1, :]
        if s & 2: b = b[:, ::-1]
        if s & 4: b = b.T
        return np.ascontiguousarray(b)

    def sym_pi(pi, s):
        return sym_board(pi.reshape(N, N), s).reshape(-1)

    for ep in range(a.epochs):
        order = rng.permutation(nsp)
        for st_ in range(0, nsp, bs - nproof):
            ids = order[st_:st_ + bs - nproof]
            ss = rng.integers(8, size=len(ids))
            x1 = np.stack([enc(sym_board(B[i], s), 'X' if TM[i] == 0 else 'O') for i, s in zip(ids, ss)])
            pi1 = np.stack([sym_pi(PI[i], s) for i, s in zip(ids, ss)])
            pids = rng.integers(len(pd["moves"]), size=nproof)
            x2, y2, v2 = [], [], []
            for i in pids:
                b, mv = H.sym(pd["boards"][i], pd["moves"][i], int(rng.integers(8)))
                x2.append(enc(b, 'X' if pd["to_move"][i] == 0 else 'O')); y2.append(mv); v2.append(float(pd["values"][i]))
            x = torch.from_numpy(np.concatenate([x1, np.stack(x2)])).float().to(dev)
            lp, v = student(x)
            with torch.no_grad():
                tlp, _ = teacher(x)
            n1 = len(ids)
            pol_sp = -(torch.from_numpy(pi1).to(dev) * lp[:n1]).sum(1).mean()
            pol_pf = F.nll_loss(lp[n1:], torch.tensor(y2, device=dev))
            val = F.mse_loss(v.reshape(-1)[:n1], torch.from_numpy(Z[ids]).to(dev))
            val_pf = F.mse_loss(v.reshape(-1)[n1:], torch.tensor(v2, device=dev))   # proven result, side to move
            kl = F.kl_div(lp, tlp, log_target=True, reduction="batchmean")
            loss = pol_sp + a.proof_w * pol_pf + a.val_w * val + pval_w * val_pf + a.kl_w * kl
            opt.zero_grad(); loss.backward(); opt.step(); steps += 1
            if steps % 100 == 0:
                print(f"step {steps} pol_sp {pol_sp.item():.3f} pol_proof {pol_pf.item():.3f} value {val.item():.3f} val_proof {val_pf.item():.3f} kl {kl.item():.3f} ({time.time() - t0:.0f}s)", flush=True)
    trained = sum(1 for l in open(H.LOG, encoding="utf-8") if '"event": "train"' in l) if os.path.exists(H.LOG) else 0
    out = os.path.join(H.NETS, f"hwanghon_v{trained + 1:03d}.pth")
    os.makedirs(H.NETS, exist_ok=True)
    torch.save(student.state_dict(), out)
    H.log({"event": "train", "out": out, "init": init, "steps": steps, "sec": round(time.time() - t0), "samples": int(nsp),
           "method": "selfplay+proof", "shards": len(shards), "lr": a.lr, "kl_w": a.kl_w, "val_w": a.val_w, "epochs": a.epochs, "proof_frac": nproof / bs, "proof_w": a.proof_w, "proof_val_w": pval_w})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "train", "loop"])
    ap.add_argument("--games", type=int, default=32, help="games played at once (one network batch per search round)")
    ap.add_argument("--sims", type=int, default=16)
    ap.add_argument("--topk", type=int, default=8)
    ap.add_argument("--sample-plies", type=int, default=10, help="opening plies sampled from the improved policy")
    ap.add_argument("--temp", type=float, default=1.0)
    ap.add_argument("--exact-from", type=int, default=14, help="label positions with at least this many stones by the solver")
    ap.add_argument("--exact-sec", type=float, default=0.2)
    ap.add_argument("--train-every", type=int, default=256, help="games between training rounds")
    ap.add_argument("--buffer-shards", type=int, default=40)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--kl-w", type=float, default=0.1)
    ap.add_argument("--val-w", type=float, default=1.0)
    ap.add_argument("--proof-w", type=float, default=0.5)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu-frac", type=float, default=0.35)
    # evaluation / promotion (passed to hwanghon.cmd_eval)
    ap.add_argument("--eval-games", type=int, default=120)
    ap.add_argument("--jeongo-games", type=int, default=60)
    ap.add_argument("--min-score", type=float, default=0.47)
    ap.add_argument("--jeongo-floor", type=float, default=0.40)
    ap.add_argument("--champion-score", type=float, default=0.55)
    a = ap.parse_args()
    if os.name == "nt":
        import ctypes
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    os.makedirs(SP, exist_ok=True)
    torch, dev = H.torch_setup(a)
    rng = np.random.default_rng()
    exact = Exact(a.exact_sec) if a.exact_from > 0 else None
    since, cur = 0, None
    while True:
        if a.cmd in ("gen", "loop"):
            g = H.current_guide()
            if g != cur:
                net, enc = H.load_net(torch, g, dev); net.eval(); ev = Batcher(torch, net, enc, dev); cur = g
                print(f"self-play with {os.path.basename(g)}", flush=True)
            t0 = time.time()
            arrs, info = gen(a, torch, dev, ev, exact, rng)
            path = os.path.join(SP, f"sp_{time.strftime('%Y%m%d_%H%M%S')}.npz")
            np.savez_compressed(path, boards=arrs[0], to_move=arrs[1], pi=arrs[2], z=arrs[3], exact=arrs[4])
            info.update(sec=round(time.time() - t0), net=os.path.basename(cur), shard=os.path.basename(path))
            with open(os.path.join(SP, "selfplay.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M:%S"), **info}) + "\n")
            print(json.dumps(info), flush=True)
            since += info["games"]
        if a.cmd == "train" or (a.cmd == "loop" and since >= a.train_every):
            since = 0
            out = train(a, torch, dev)
            ea = argparse.Namespace(**vars(a)); ea.games = a.eval_games; ea.search_sims = 0; ea.search_topk = 4
            H.cmd_promote(H.cmd_eval(ea, out))
            if a.cmd == "train":
                break
        if a.cmd == "gen" and False:
            break


if __name__ == "__main__":
    main()
