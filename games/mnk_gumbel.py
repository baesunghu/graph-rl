"""Gumbel AlphaZero self-play for (m,n,k)-games, the same recipe as the omok-ai v3 engine
(Gumbel top-k at the root, sequential halving, completed-Q policy targets), on a small fully
convolutional net that works on any board size, so one net learns several (m,n,k) at once.

The net is meant as a move-ordering oracle for the exact solver (mnk_solve.c): export it with
--export and the solver orders moves near the root by the net's policy.

Tactical rule inside search and self-play (sound for k-in-a-row): if the side to move can
complete a line it does; otherwise if the opponent has a completing cell, that cell is the only move.
"""
import argparse
import math
import random
import struct
import time
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

DIRS = [(0, 1), (1, 0), (1, 1), (1, -1)]


class Game:
    """Board b[r, c] in {0 empty, 1 first player, 2 second player}; player to move is 1 or 2."""

    def __init__(self, m, n, k):
        self.m, self.n, self.k = m, n, k
        lines = []
        for r in range(m):
            for c in range(n):
                for dr, dc in DIRS:
                    er, ec = r + dr * (k - 1), c + dc * (k - 1)
                    if 0 <= er < m and 0 <= ec < n:
                        lines.append([(r + dr * j) * n + c + dc * j for j in range(k)])
        self.lines = np.array(lines, dtype=np.int64)

    def completing(self, flat, p):
        """Cells where player p completes a line now."""
        L = flat[self.lines]
        own, opp = (L == p).sum(1), ((L != 0) & (L != p)).sum(1)
        sel = self.lines[(own == self.k - 1) & (opp == 0)]
        cells = sel[flat[sel] == 0]
        return np.unique(cells)

    def won(self, flat, p):
        return bool(((flat[self.lines] == p).sum(1) == self.k).any())

    def legal(self, flat, p):
        """Moves after the tactical rule; returns (moves, forced_value or None)."""
        win = self.completing(flat, p)
        if len(win):
            return win[:1], None
        block = self.completing(flat, 3 - p)
        if len(block) >= 2:
            return block[:1], None  # lost anyway; any block
        if len(block) == 1:
            return block, None
        return np.flatnonzero(flat == 0), None


class Net(nn.Module):
    def __init__(self, ch=48, layers=6):
        super().__init__()
        self.inp = nn.Conv2d(4, ch, 3, padding=1)
        self.body = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=1) for _ in range(layers)])
        self.pol = nn.Conv2d(ch, 1, 1)
        self.val = nn.Linear(ch, 1)

    def forward(self, x):
        h = F.relu(self.inp(x))
        for i, conv in enumerate(self.body):
            h = F.relu(conv(h)) + (h if i % 2 else 0)
        logits = self.pol(h).flatten(1)
        v = torch.tanh(self.val(h.mean((2, 3)))).squeeze(-1)
        return logits, v


def planes(g, flat, p):
    b = flat.reshape(g.m, g.n)
    x = np.zeros((4, g.m, g.n), dtype=np.float32)
    x[0] = b == p
    x[1] = (b != 0) & (b != p)
    x[2] = 1.0                 # marks the board (zero padding is off-board)
    x[3] = g.k / 10.0
    return x


class Node:
    __slots__ = ("flat", "p", "term", "moves", "prior", "logits", "v", "N", "W", "kids")

    def __init__(self, flat, p, term):
        self.flat, self.p, self.term = flat, p, term
        self.moves = self.prior = self.logits = self.v = None
        self.N, self.W, self.kids = 0, 0.0, {}


class Gumbel:
    def __init__(self, g, net, sims, m_top, c_visit=50.0, c_scale=0.1):
        self.g, self.net, self.sims, self.m_top = g, net, sims, m_top
        self.c_visit, self.c_scale = c_visit, c_scale

    @torch.no_grad()
    def expand(self, nd):
        if nd.term is not None:
            nd.v = nd.term
            return nd.v
        nd.moves, _ = self.g.legal(nd.flat, nd.p)
        logits, v = self.net(torch.from_numpy(planes(self.g, nd.flat, nd.p))[None])
        lg = logits[0].numpy().astype(np.float64)[nd.moves]
        nd.logits = lg
        e = np.exp(lg - lg.max())
        nd.prior = e / e.sum()
        nd.v = float(v[0])
        return nd.v

    def child(self, nd, i):
        ch = nd.kids.get(i)
        if ch is None:
            a = nd.moves[i]
            f = nd.flat.copy()
            f[a] = nd.p
            term = None
            if self.g.won(f, nd.p):
                term = -1.0          # value for the player to move in the child: they lost
            elif not (f == 0).any():
                term = 0.0
            ch = nd.kids[i] = Node(f, 3 - nd.p, term)
        return ch

    def q(self, nd, i):  # value of move i for the player at nd
        ch = nd.kids.get(i)
        return -ch.W / ch.N if ch is not None and ch.N else None

    def sigma(self, nd, qv):
        maxn = max((c.N for c in nd.kids.values()), default=0)
        return (self.c_visit + maxn) * self.c_scale * (qv + 1) / 2

    def completed(self, nd):
        """Completed Q: visited moves use their Q, others the mixed value estimate."""
        vis = [(i, self.q(nd, i)) for i in range(len(nd.moves))]
        seen = [(i, q) for i, q in vis if q is not None]
        if seen:
            pw = sum(nd.prior[i] for i, _ in seen)
            sn = sum(nd.kids[i].N for i, _ in seen)
            vmix = (nd.v + sn / pw * sum(nd.prior[i] * q for i, q in seen)) / (1 + sn) if pw > 0 else nd.v
        else:
            vmix = nd.v
        return np.array([q if q is not None else vmix for _, q in vis])

    def sim(self, nd, first=None):
        path = [nd]
        i = first
        while True:
            ch = self.child(path[-1], i)
            path.append(ch)
            if ch.v is None or ch.term is not None:
                break
            # interior: deterministic Gumbel selection argmax(pi' - N / (1 + sum N))
            cq = self.completed(ch)
            z = ch.logits + self.sigma(ch, cq)
            pi = np.exp(z - z.max())
            pi /= pi.sum()
            ns = np.array([ch.kids[j].N if j in ch.kids else 0 for j in range(len(ch.moves))])
            i = int(np.argmax(pi - ns / (1 + ns.sum())))
        v = path[-1].v if path[-1].v is not None else self.expand(path[-1])
        for nd2 in reversed(path):   # v is from the view of the player to move at nd2
            nd2.N += 1
            nd2.W += v
            v = -v

    def run(self, root, greedy=False):
        if root.v is None:
            self.expand(root)
        nm = len(root.moves)
        if nm == 1:
            return 0, np.array([1.0])
        gum = np.zeros(nm) if greedy else np.random.gumbel(size=nm)
        m = min(self.m_top, nm)
        rem = list(np.argsort(-(gum + root.logits))[:m])
        phases = max(1, math.ceil(math.log2(m)))
        for _ in range(phases):
            per = max(1, self.sims // (phases * len(rem)))
            for i in rem:
                for _ in range(per):
                    self.sim(root, i)
            if len(rem) > 1:
                cq = self.completed(root)
                sg = self.sigma(root, cq)
                rem.sort(key=lambda i: -(gum[i] + root.logits[i] + sg[i]))
                rem = rem[:max(1, len(rem) // 2)]
        cq = self.completed(root)
        z = root.logits + self.sigma(root, cq)
        pi = np.exp(z - z.max())
        return int(rem[0]), pi / pi.sum()


def selfplay(g, net, sims, m_top):
    s = Gumbel(g, net, sims, m_top)
    flat = np.zeros(g.m * g.n, dtype=np.int8)
    p, hist = 1, []
    root = Node(flat, p, None)
    while True:
        i, pi = s.run(root)
        full = np.zeros(g.m * g.n, dtype=np.float32)
        full[root.moves] = pi
        hist.append((planes(g, root.flat, root.p), full, root.p))
        root = s.child(root, i)
        if root.term is not None:
            winner = 0 if root.term == 0 else 3 - root.p
            break
    out = []
    for x, pi, pl in hist:
        z = 0.0 if winner == 0 else (1.0 if pl == winner else -1.0)
        out.append((x, pi.reshape(g.m, g.n), z))
    return out, winner


def augment(x, pi):
    """Random flip/rotation that keeps the board shape (rot180 and both flips; transpose if square)."""
    t = random.randrange(8 if x.shape[1] == x.shape[2] else 4)
    if t & 1:
        x, pi = x[:, ::-1], pi[::-1]
    if t & 2:
        x, pi = x[:, :, ::-1], pi[:, ::-1]
    if t & 4:
        x, pi = x.transpose(0, 2, 1), pi.T
    return np.ascontiguousarray(x), np.ascontiguousarray(pi)


def export(net, path):
    """Plain float32 dump for the C solver: for each conv (inp, body..., pol): out, in, kh, kw, weights, bias;
    then the value linear (unused by the solver)."""
    with open(path, "wb") as f:
        convs = [net.inp] + list(net.body) + [net.pol]
        f.write(struct.pack("i", len(convs)))
        for c in convs:
            w = c.weight.detach().numpy().astype(np.float32)
            f.write(struct.pack("4i", *w.shape))
            f.write(w.tobytes())
            f.write(c.bias.detach().numpy().astype(np.float32).tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default="9x5x5,10x5x5,11x5x5,12x5x5,9x9x5,8x8x5,9x4x4,10x4x4")
    ap.add_argument("--sims", type=int, default=32)
    ap.add_argument("--m", type=int, default=8)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--games-per-iter", type=int, default=8)
    ap.add_argument("--train-steps", type=int, default=40)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--buffer", type=int, default=30000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="mnk_net.pt")
    ap.add_argument("--export", default="mnk_net.bin")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(1)
    games = [Game(*map(int, s.split("x"))) for s in args.games.split(",")]
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=args.lr, weight_decay=1e-4)
    buf = {(g.m, g.n, g.k): deque(maxlen=args.buffer // len(games)) for g in games}
    stats = {(g.m, g.n, g.k): [0, 0, 0] for g in games}  # first wins, draws, second wins
    t0, it = time.time(), 0
    while time.time() - t0 < args.hours * 3600:
        it += 1
        net.eval()
        for _ in range(args.games_per_iter):
            g = random.choice(games)
            data, w = selfplay(g, net, args.sims, args.m)
            buf[(g.m, g.n, g.k)].extend(data)
            stats[(g.m, g.n, g.k)][{1: 0, 0: 1, 2: 2}[w]] += 1
        net.train()
        keys = [k for k in buf if len(buf[k]) >= 16]
        for _ in range(args.train_steps):
            key = random.choice(keys)   # one board shape per batch
            b = buf[key]
            idx = np.random.randint(len(b), size=min(args.batch, len(b)))
            xs, ps, zs = [], [], []
            for j in idx:
                x, pi, z = b[j]
                x, pi = augment(x, pi)
                xs.append(x); ps.append(pi.reshape(-1)); zs.append(z)
            logits, v = net(torch.from_numpy(np.stack(xs)))
            P = torch.from_numpy(np.stack(ps))
            loss = -(P * F.log_softmax(logits, -1)).sum(-1).mean() + F.mse_loss(v, torch.tensor(zs, dtype=torch.float32))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if it % 5 == 0:
            torch.save(net.state_dict(), args.out)
            export(net, args.export)
            st = "  ".join(f"{a}x{b}x{c}:{s[0]}/{s[1]}/{s[2]}" for (a, b, c), s in stats.items())
            print(f"it {it:4d}  loss {loss.item():.3f}  {time.time() - t0:7.0f}s  W/D/L {st}", flush=True)
    torch.save(net.state_dict(), args.out)
    export(net, args.export)


if __name__ == "__main__":
    main()
