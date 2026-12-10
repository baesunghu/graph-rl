"""Gumbel AlphaZero on a local-edit game. --problem picks the conjecture (problems.py).

Game: start from a whole graph (one of the best graphs found so far, or a random tree), then
make T moves; a move flips one of the n(n-1)/2 edges. The return of an episode is the BEST
score met along the way, so a path may go down through a valley and still count if it comes
back up higher (the -0.48 trap: losing the third star costs score before it pays).

Differences from gumbel_az.py (build-edge-by-edge game):
  * 171 actions per move instead of 2, short episodes (T moves) instead of 171 moves;
  * max backup (--backup max): a node's Q is the best return seen through it, not the mean;
  * Gumbel root with m candidates and sequential halving over the simulation budget;
  * an elite pool of good graphs, distinct up to isomorphism, supplies the start states
    (as in PatternBoost).
"""
import argparse
import heapq
import json
import math
import random
import time
from collections import deque

import numpy as np
import pynauty
import torch
import torch.nn as nn
import torch.nn.functional as F

from problems import PROBLEMS


class Net(nn.Module):
    def __init__(self, E, T, hidden=256):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(E + T + 1, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, E)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.pi(h), self.v(h).squeeze(-1)


class Node:
    __slots__ = ("bits", "left", "score", "connected", "logits", "prior", "value", "children", "N", "W", "best")

    def __init__(self, bits, left):
        self.bits, self.left = bits, left
        self.score = self.logits = self.prior = self.value = None
        self.children = {}
        self.N, self.W, self.best = 0, 0.0, -math.inf


class Search:
    def __init__(self, net, scorer, E, T, args):
        self.net, self.scorer, self.E, self.T, self.a = net, scorer, E, T, args
        self.lo, self.hi = math.inf, -math.inf
        self.on_graph = None  # callback(bits, score, connected) for every graph scored

    def see(self, v):
        self.lo, self.hi = min(self.lo, v), max(self.hi, v)

    def norm(self, v):
        return 0.5 if self.hi <= self.lo else (v - self.lo) / (self.hi - self.lo)

    def features(self, node):
        x = np.zeros(self.E + self.T + 1, dtype=np.float32)
        x[:self.E] = node.bits
        x[self.E + node.left] = 1.0
        return x

    @torch.no_grad()
    def expand(self, node):
        node.score, node.connected = self.scorer(node.bits)
        self.see(node.score)
        if self.on_graph:
            self.on_graph(node.bits, node.score, node.connected)
        if node.left == 0:
            node.value = node.score
            return node.value
        logits, v = self.net(torch.from_numpy(self.features(node))[None])
        node.logits = logits[0].numpy().astype(np.float64)
        p = np.exp(node.logits - node.logits.max())
        node.prior = p / p.sum()
        node.value = max(node.score, float(v[0]))  # return = best score from here on
        self.see(node.value)
        return node.value

    def child(self, node, a):
        ch = node.children.get(a)
        if ch is None:
            bits = node.bits.copy()
            bits[a] = 1.0 - bits[a]
            ch = node.children[a] = Node(bits, node.left - 1)
        return ch

    def q(self, node):
        return node.best if self.a.backup == "max" else node.W / node.N

    def puct(self, node):
        sq = math.sqrt(node.N)
        fpu = self.norm(node.value) - 0.1
        best, best_a = -math.inf, 0
        # only score actions that are visited or among the top-prior ones, to keep this cheap
        cand = set(node.children) | set(np.argpartition(-node.prior, 8)[:8].tolist())
        for a in cand:
            ch = node.children.get(a)
            if ch is not None and ch.N > 0:
                qv, n = self.norm(self.q(ch)), ch.N
            else:
                qv, n = fpu, 0
            s = qv + self.a.c_puct * node.prior[a] * sq / (1 + n)
            if s > best:
                best, best_a = s, a
        return best_a

    def simulate(self, root, a):
        path = [root]
        cur = self.child(root, a)
        path.append(cur)
        while cur.value is not None and cur.left > 0:
            cur = self.child(cur, self.puct(cur))
            path.append(cur)
        ret = cur.value if cur.value is not None else self.expand(cur)
        for nd in reversed(path):
            ret = max(ret, nd.score)  # max-return game: a node's own score counts too
            nd.N += 1
            nd.W += ret
            nd.best = max(nd.best, ret)

    def sigma(self, root, qv):
        maxn = max((ch.N for ch in root.children.values()), default=0)
        return (self.a.c_visit + maxn) * self.a.c_scale * self.norm(qv)

    def run(self, root):
        if root.value is None:
            self.expand(root)
        logits = root.logits
        g = np.random.gumbel(size=self.E)
        sel = logits
        if self.a.dirichlet_frac > 0:
            noise = np.random.dirichlet([self.a.dirichlet_alpha] * self.E)
            sel = np.log((1 - self.a.dirichlet_frac) * root.prior + self.a.dirichlet_frac * noise + 1e-12)
        m = min(self.a.m, self.E)
        rem = list(np.argpartition(-(g + sel), m)[:m])
        phases = max(1, math.ceil(math.log2(m)))

        def comp_q(a):
            ch = root.children.get(a)
            return self.q(ch) if ch is not None and ch.N > 0 else root.value

        for _ in range(phases):
            k = max(1, self.a.sims // (phases * len(rem)))
            for a in rem:
                for _ in range(k):
                    self.simulate(root, a)
            if len(rem) > 1:
                rem.sort(key=lambda a: -(g[a] + sel[a] + self.sigma(root, comp_q(a))))
                rem = rem[:max(1, len(rem) // 2)]
        chosen = int(rem[0])
        sig = np.array([self.sigma(root, comp_q(a)) for a in range(self.E)])
        z = logits + sig
        target = np.exp(z - z.max())
        return chosen, target / target.sum()


def random_tree_bits(n, iu_index, rng):
    bits = np.zeros(len(iu_index), dtype=np.float32)
    order = list(range(n))
    rng.shuffle(order)
    for i in range(1, n):
        u, v = order[i], order[rng.randrange(i)]
        bits[iu_index[(min(u, v), max(u, v))]] = 1.0
    return bits


def random_cycle_bits(n, iu_index, rng, chords=2):
    bits = np.zeros(len(iu_index), dtype=np.float32)
    order = list(range(n))
    rng.shuffle(order)
    for i in range(n):
        u, v = order[i], order[(i + 1) % n]
        bits[iu_index[(min(u, v), max(u, v))]] = 1.0
    for _ in range(rng.randrange(chords + 1)):
        u, v = rng.sample(range(n), 2)
        bits[iu_index[(min(u, v), max(u, v))]] = 1.0
    return bits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", choices=sorted(PROBLEMS), default="wagner")
    ap.add_argument("--n", type=int, default=19)
    ap.add_argument("--T", type=int, default=8, help="moves (edge flips) per episode")
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--m", type=int, default=16, help="Gumbel root candidates")
    ap.add_argument("--backup", choices=["max", "mean"], default="max")
    ap.add_argument("--c-puct", type=float, default=1.25)
    ap.add_argument("--c-visit", type=float, default=50.0)
    ap.add_argument("--c-scale", type=float, default=1.0)
    ap.add_argument("--dirichlet-alpha", type=float, default=0.03)
    ap.add_argument("--dirichlet-frac", type=float, default=0.0)
    ap.add_argument("--pool", type=int, default=200, help="elite pool size (distinct graphs)")
    ap.add_argument("--p-fresh", type=float, default=0.2, help="chance an episode starts from a fresh random graph")
    ap.add_argument("--start", choices=["tree", "cycle"], default="tree",
                    help="fresh start graph: a random tree, or a random Hamiltonian cycle plus a few chords")
    ap.add_argument("--episodes-per-iter", type=int, default=8)
    ap.add_argument("--train-steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=400)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--exact-above", type=float, default=1e-9,
                    help="run the exact counterexample check on graphs whose search score is above this")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="best_flip.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)
    torch.set_num_threads(1)
    n, T = args.n, args.T
    scorer = PROBLEMS[args.problem](n)
    graph_problem = hasattr(scorer, "iu")
    E = len(scorer.iu[0]) if graph_problem else scorer.E
    iu_index = {(int(scorer.iu[0][k]), int(scorer.iu[1][k])): k for k in range(E)} if graph_problem else None
    net = Net(E, T)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    search = Search(net, scorer, E, T, args)
    buf = deque(maxlen=args.buffer)

    pool, in_pool = [], set()  # min-heap of (score, key, bits) over connected graphs
    best = {"score": -math.inf}
    t0 = time.time()
    found = {"done": False}

    def canonical_key(bits):
        """Same key for isomorphic graphs (nauty certificate), so the pool keeps distinct shapes,
        not relabelled copies of one graph."""
        if not graph_problem:
            return scorer.key(bits)
        adj = {v: [] for v in range(n)}
        for k in np.flatnonzero(bits):
            u, v = int(scorer.iu[0][k]), int(scorer.iu[1][k])
            adj[u].append(v)
        return pynauty.certificate(pynauty.Graph(n, adjacency_dict=adj))

    def describe(bits):
        if not graph_problem:
            return scorer.describe(bits)
        return {"edges": [list(map(int, (scorer.iu[0][k], scorer.iu[1][k]))) for k in range(E) if bits[k]]}

    def on_graph(bits, score, connected):
        if not connected:
            return
        if len(pool) >= args.pool and score <= pool[0][0]:
            return
        key = canonical_key(bits)
        if key not in in_pool and (len(pool) < args.pool or score > pool[0][0]):
            heapq.heappush(pool, (score, key, bits.copy()))
            in_pool.add(key)
            if len(pool) > args.pool:
                in_pool.discard(heapq.heappop(pool)[1])
        if score > best["score"]:
            best["score"] = score
            with open(args.out, "w") as f:
                json.dump({"problem": args.problem, "n": n, "score": float(score), "seconds": time.time() - t0,
                           **describe(bits)}, f)
        if score > args.exact_above:
            exact, valid = scorer.exact(bits)
            if valid and exact > 1e-9:
                edges = [list(map(int, (scorer.iu[0][k], scorer.iu[1][k]))) for k in range(E) if bits[k]]
                with open(args.out, "w") as f:
                    json.dump({"problem": args.problem, "n": n, "score": float(exact), "seconds": time.time() - t0,
                               "edges": edges}, f)
                found["done"] = True

    search.on_graph = on_graph
    it = 0
    while time.time() - t0 < args.hours * 3600:
        it += 1
        net.eval()
        rets = []
        for _ in range(args.episodes_per_iter):
            if pool and rng.random() > args.p_fresh:
                start = rng.choice(pool)[2].copy()
            elif not graph_problem:
                start = scorer.fresh(rng)
            else:
                start = (random_cycle_bits(n, iu_index, rng) if args.start == "cycle"
                         else random_tree_bits(n, iu_index, rng))
            node = Node(start, T)
            traj = []
            while node.left > 0:
                a, pi = search.run(node)
                traj.append((search.features(node), pi, node.score))
                node = search.child(node, a)
            if node.value is None:
                search.expand(node)
            # Monte-Carlo max-return target for each visited state
            ret, samples = node.score, []
            for x, pi, s in reversed(traj):
                ret = max(ret, s)
                samples.append((x, pi, ret))
            buf.append(samples)
            rets.append(ret)
            if found["done"]:
                print(f"COUNTEREXAMPLE found at iteration {it}: saved to {args.out}", flush=True)
                return
        net.train()
        flat = [s for ep in buf for s in ep]
        X = torch.from_numpy(np.array([x for x, _, _ in flat]))
        P = torch.from_numpy(np.array([p for _, p, _ in flat], dtype=np.float32))
        Z = torch.from_numpy(np.array([z for _, _, z in flat], dtype=np.float32))
        for _ in range(args.train_steps):
            idx = torch.randint(len(X), (min(args.batch, len(X)),))
            logits, v = net(X[idx])
            loss = -(P[idx] * F.log_softmax(logits, -1)).sum(-1).mean() + F.mse_loss(v, Z[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"it {it:5d}  best {best['score']:+.4f}  ep_ret_max {max(rets):+.4f}  ep_ret_mean {np.mean(rets):+.4f}  "
              f"pool_min {pool[0][0] if pool else float('nan'):+.4f}  loss {loss.item():.3f}  {time.time() - t0:7.1f}s",
              flush=True)


if __name__ == "__main__":
    main()
