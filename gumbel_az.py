"""Single-player Gumbel AlphaZero for graph counterexamples (same conjecture as cem_wagner.py).

Game: decide the n(n-1)/2 edges in order; action 1 = put the edge in, 0 = leave it out.
Score = sqrt(n-1) + 1 - lambda_1 - mu - (components - 1)  (the last term keeps disconnected
graphs finite so the value net can learn from them). A CONNECTED graph with score > 0 is a
counterexample.

Changes from the two-player Gomoku search (omok-ai, 11x11_v2/v3/cpp/mcts_core_solver.cpp):
  * no sign flip on backup or in PUCT: every node is scored from the one player's side;
  * scores are unbounded, so Q is min-max normalised to [0, 1] with the range seen so far
    before it enters sigma(q) or PUCT (the Gomoku code assumes q in [-1, 1]);
  * no win check / VCF / proven nodes; a node is terminal once every edge is decided and its
    value is the exact score;
  * optional Dirichlet noise on the root prior (--dirichlet-frac) and an entropy bonus in the
    policy loss (--entropy), both against the policy collapsing onto one graph;
  * root: Gumbel-top-k + sequential halving (Danihelka et al., ICLR 2022); below the root
    plain PUCT, as in the Gomoku v3 engine. Training target = softmax(logit + sigma(q)).
"""
import argparse
import json
import math
import random
import time
from collections import deque

import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class Scorer:
    def __init__(self, n):
        self.n = n
        self.iu = np.triu_indices(n, 1)
        self.bound = math.sqrt(n - 1) + 1
        self.cache = {}

    def __call__(self, bits):
        key = bits.tobytes()
        if key in self.cache:
            return self.cache[key]
        A = np.zeros((self.n, self.n))
        A[self.iu] = bits
        A = A + A.T
        lam1 = np.linalg.eigvalsh(A)[-1]
        G = nx.from_numpy_array(A)
        mu = len(nx.max_weight_matching(G, maxcardinality=True))
        comps = nx.number_connected_components(G)
        out = (self.bound - lam1 - mu - (comps - 1), comps == 1)
        if len(self.cache) > 200000:
            self.cache.clear()
        self.cache[key] = out
        return out


class Net(nn.Module):
    """Input: decided edges (E) + one-hot of the edge being decided (E). Output: 2 logits, value."""

    def __init__(self, E, hidden=256):
        super().__init__()
        self.trunk = nn.Sequential(nn.Linear(2 * E, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU())
        self.pi = nn.Linear(hidden, 2)
        self.v = nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.trunk(x)
        return self.pi(h), self.v(h).squeeze(-1)


class Node:
    __slots__ = ("t", "bits", "prior", "logits", "children", "N", "W", "value")

    def __init__(self, t, bits):
        self.t, self.bits = t, bits
        self.prior = self.logits = None
        self.children = {}
        self.N, self.W, self.value = 0, 0.0, None

    def q(self):
        return self.W / self.N


class Search:
    def __init__(self, net, scorer, E, args):
        self.net, self.scorer, self.E, self.a = net, scorer, E, args
        self.lo, self.hi = math.inf, -math.inf  # score range seen, for normalising Q

    def see(self, v):
        self.lo, self.hi = min(self.lo, v), max(self.hi, v)

    def norm(self, v):
        return 0.5 if self.hi <= self.lo else (v - self.lo) / (self.hi - self.lo)

    def features(self, node):
        x = np.zeros(2 * self.E, dtype=np.float32)
        x[:node.t] = node.bits[:node.t]
        x[self.E + node.t] = 1.0
        return x

    @torch.no_grad()
    def expand(self, node):
        """Evaluate a leaf; returns its value (exact score at a terminal)."""
        if node.t == self.E:
            node.value = self.scorer(node.bits)[0]
        else:
            logits, v = self.net(torch.from_numpy(self.features(node))[None])
            node.logits = logits[0].numpy().astype(np.float64)
            node.prior = np.exp(node.logits - node.logits.max())
            node.prior /= node.prior.sum()
            node.value = float(v[0])
        self.see(node.value)
        return node.value

    def child(self, node, a):
        if a not in node.children:
            bits = node.bits.copy()
            bits[node.t] = a
            node.children[a] = Node(node.t + 1, bits)
        return node.children[a]

    def puct(self, node):
        sq = math.sqrt(node.N)
        best, best_a = -math.inf, 0
        for a in (0, 1):
            ch = node.children.get(a)
            if ch is not None and ch.N > 0:
                q, n = self.norm(ch.q()), ch.N
            else:
                q, n = self.norm(node.q()) if node.N else 0.5, 0
            s = q + self.a.c_puct * node.prior[a] * sq / (1 + n)
            if s > best:
                best, best_a = s, a
        return best_a

    def simulate(self, node, first_action):
        """One simulation starting with first_action at `node`; backs up with no sign flip."""
        path = [node]
        cur = self.child(node, first_action)
        path.append(cur)
        while cur.value is not None and cur.t < self.E:
            cur = self.child(cur, self.puct(cur))
            path.append(cur)
        v = cur.value if cur.value is not None else self.expand(cur)
        for nd in path:
            nd.N += 1
            nd.W += v

    def sigma(self, root, q):
        maxn = max((ch.N for ch in root.children.values()), default=0)
        return (self.a.c_visit + maxn) * self.a.c_scale * self.norm(q)

    def run(self, root):
        """Gumbel root over the two actions. Returns (chosen action, improved policy target)."""
        if root.value is None:
            self.expand(root)
        if root.N == 0:
            root.N, root.W = 1, root.value
        g = np.random.gumbel(size=2) if self.a.gumbel_noise else np.zeros(2)
        # Dirichlet on top of Gumbel (as in omok-ai v3, 2026-10-23): the move choice uses the
        # noised prior; the training target below keeps the clean logits.
        sel_logits = root.logits
        if self.a.dirichlet_frac > 0:
            noise = np.random.dirichlet([self.a.dirichlet_alpha] * 2)
            mixed = (1 - self.a.dirichlet_frac) * root.prior + self.a.dirichlet_frac * noise
            sel_logits = np.log(mixed + 1e-12)
        # m = 2 candidates, so sequential halving is a single phase: split the budget evenly.
        for k in range(self.a.sims):
            self.simulate(root, k % 2)
        vmix = root.q()
        q = [root.children[a].q() if a in root.children and root.children[a].N else vmix for a in (0, 1)]
        sig = np.array([self.sigma(root, q[a]) for a in (0, 1)])
        chosen = int(np.argmax(g + sel_logits + sig))
        z = root.logits + sig
        target = np.exp(z - z.max())
        return chosen, target / target.sum()


def play_episode(search, E):
    root = Node(0, np.zeros(E, dtype=np.float32))
    samples = []
    while root.t < E:
        a, pi = search.run(root)
        samples.append((search.features(root), pi))
        root = search.child(root, a)  # keep the subtree
    score, connected = search.scorer(root.bits)
    search.see(score)
    return root.bits, score, connected, samples


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=19)
    ap.add_argument("--sims", type=int, default=8, help="simulations per move")
    ap.add_argument("--c-puct", type=float, default=1.25)
    ap.add_argument("--c-visit", type=float, default=50.0)
    ap.add_argument("--c-scale", type=float, default=1.0)
    ap.add_argument("--no-gumbel-noise", dest="gumbel_noise", action="store_false")
    ap.add_argument("--dirichlet-alpha", type=float, default=0.3)
    ap.add_argument("--dirichlet-frac", type=float, default=0.0, help="0 = no Dirichlet noise at the root")
    ap.add_argument("--entropy", type=float, default=0.0, help="entropy bonus weight in the policy loss")
    ap.add_argument("--episodes-per-iter", type=int, default=8)
    ap.add_argument("--train-steps", type=int, default=50)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--buffer", type=int, default=200, help="episodes kept for training")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--hours", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="best_gumbel.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    n = args.n
    scorer = Scorer(n)
    E = len(scorer.iu[0])
    net = Net(E)
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    search = Search(net, scorer, E, args)
    buf = deque(maxlen=args.buffer)
    best, t0, it = -math.inf, time.time(), 0
    while time.time() - t0 < args.hours * 3600:
        it += 1
        net.eval()
        scores = []
        for _ in range(args.episodes_per_iter):
            bits, score, connected, samples = play_episode(search, E)
            scores.append(score)
            buf.append((samples, score))
            if connected and score > best:
                best = score
                edges = [(int(scorer.iu[0][k]), int(scorer.iu[1][k])) for k in range(E) if bits[k]]
                with open(args.out, "w") as f:
                    json.dump({"n": n, "score": float(score), "iteration": it, "edges": edges}, f)
            if connected and score > 1e-9:
                print(f"COUNTEREXAMPLE found at iteration {it}: saved to {args.out}", flush=True)
                return
        net.train()
        X = np.array([x for s, _ in buf for x, _ in s])
        P = np.array([p for s, _ in buf for _, p in s], dtype=np.float32)
        Z = np.array([z for s, z in buf for _ in s], dtype=np.float32)
        X, P, Z = map(torch.from_numpy, (X, P, Z))
        for _ in range(args.train_steps):
            idx = torch.randint(len(X), (args.batch,))
            logits, v = net(X[idx])
            logp = F.log_softmax(logits, -1)
            loss = -(P[idx] * logp).sum(-1).mean() + F.mse_loss(v, Z[idx])
            if args.entropy > 0:
                loss = loss + args.entropy * (logp.exp() * logp).sum(-1).mean()  # minus entropy
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"it {it:5d}  best {best:+.4f}  iter_max {max(scores):+.4f}  iter_mean {np.mean(scores):+.4f}  "
              f"loss {loss.item():.3f}  range [{search.lo:+.2f}, {search.hi:+.2f}]  {time.time() - t0:7.1f}s", flush=True)


if __name__ == "__main__":
    main()
