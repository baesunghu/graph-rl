"""Cross-entropy method baseline for graph counterexamples (after Wagner 2021,
"Constructions in combinatorics via neural networks", Conjecture 2.1).

Conjecture: every connected graph G on n vertices satisfies
    lambda_1(G) + mu(G) >= sqrt(n - 1) + 1
(lambda_1 = largest adjacency eigenvalue, mu = matching number).
Score = sqrt(n-1) + 1 - lambda_1 - mu; a connected graph with score > 0 is a counterexample.

A graph is built as a one-player game: decide each of the n(n-1)/2 edges in turn.
Optional --entropy adds an entropy bonus so the policy does not collapse onto one graph.
Each iteration samples a batch of games from the policy net, keeps the top
`elite_frac` and trains on their decisions, and carries the top `super_frac`
games into the next batch.
"""
import argparse
import json
import math
import time

import networkx as nx
import numpy as np
import torch
import torch.nn as nn


def score_graphs(edge_bits, n, iu):
    """edge_bits: (B, E) 0/1 array. Returns (B,) scores; -inf for disconnected graphs."""
    B = edge_bits.shape[0]
    A = np.zeros((B, n, n))
    A[:, iu[0], iu[1]] = edge_bits
    A = A + A.transpose(0, 2, 1)
    lam1 = np.linalg.eigvalsh(A)[:, -1]
    target = math.sqrt(n - 1) + 1
    scores = np.full(B, -np.inf)
    for b in range(B):
        G = nx.from_numpy_array(A[b])
        if not nx.is_connected(G):
            continue
        mu = len(nx.max_weight_matching(G, maxcardinality=True))
        scores[b] = target - lam1[b] - mu
    return scores


class Policy(nn.Module):
    def __init__(self, E):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2 * E, 128), nn.ReLU(),
            nn.Linear(128, 64), nn.ReLU(),
            nn.Linear(64, 4), nn.ReLU(),
            nn.Linear(4, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)  # logit of "put this edge in"


@torch.no_grad()
def play(policy, batch, E):
    """Sample `batch` graphs. Returns states (batch, E, 2E) and actions (batch, E)."""
    states = torch.zeros(batch, E, 2 * E)
    actions = torch.zeros(batch, E)
    cur = torch.zeros(batch, 2 * E)
    for t in range(E):
        cur[:, E + t] = 1.0
        states[:, t] = cur
        p = torch.sigmoid(policy(cur))
        a = (torch.rand(batch) < p).float()
        actions[:, t] = a
        cur = cur.clone()
        cur[:, t] = a
        cur[:, E + t] = 0.0
    return states, actions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=19)
    ap.add_argument("--batch", type=int, default=1000)
    ap.add_argument("--elite-frac", type=float, default=0.07)
    ap.add_argument("--super-frac", type=float, default=0.06)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--entropy", type=float, default=0.0,
                    help="weight of the entropy bonus: loss = BCE - entropy * mean policy entropy")
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="best_graph.json")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    n = args.n
    iu = np.triu_indices(n, 1)
    E = len(iu[0])
    policy = Policy(E)
    opt = torch.optim.Adam(policy.parameters(), lr=args.lr)
    bce = nn.BCEWithLogitsLoss()

    keep_states = torch.zeros(0, E, 2 * E)
    keep_actions = torch.zeros(0, E)
    keep_scores = np.zeros(0)
    best = -np.inf
    t0 = time.time()
    for it in range(1, args.iters + 1):
        s, a = play(policy, args.batch, E)
        sc = score_graphs(a.numpy(), n, iu)
        s = torch.cat([s, keep_states])
        a = torch.cat([a, keep_actions])
        sc = np.concatenate([sc, keep_scores])

        order = np.argsort(-sc)
        n_elite = max(1, int(args.elite_frac * args.batch))
        n_super = max(1, int(args.super_frac * args.batch))
        elite = torch.as_tensor(order[:n_elite])
        sup = torch.as_tensor(order[:n_super])

        x = s[elite].reshape(-1, 2 * E)
        y = a[elite].reshape(-1)
        perm = torch.randperm(len(x))
        for i in range(0, len(x), 512):
            idx = perm[i:i + 512]
            logits = policy(x[idx])
            loss = bce(logits, y[idx])
            if args.entropy > 0:
                # Bernoulli entropy H(p) = -(p log p + (1-p) log(1-p)), written via logits for stability
                p = torch.sigmoid(logits)
                ent = -(p * nn.functional.logsigmoid(logits) + (1 - p) * nn.functional.logsigmoid(-logits))
                loss = loss - args.entropy * ent.mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

        keep_states, keep_actions, keep_scores = s[sup], a[sup], sc[order[:n_super]]
        top = sc[order[0]]
        if top > best:
            best = top
            bits = a[order[0]].numpy().astype(int)
            edges = [(int(iu[0][k]), int(iu[1][k])) for k in range(E) if bits[k]]
            with open(args.out, "w") as f:
                json.dump({"n": n, "score": float(top), "iteration": it, "edges": edges}, f)
        print(f"it {it:5d}  best {best:+.4f}  top {top:+.4f}  "
              f"elite_mean {np.mean(sc[order[:n_elite]]):+.4f}  {time.time() - t0:7.1f}s", flush=True)
        if best > 1e-9:
            print(f"COUNTEREXAMPLE found at iteration {it}: saved to {args.out}")
            break


if __name__ == "__main__":
    main()
