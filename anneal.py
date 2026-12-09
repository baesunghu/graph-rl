"""Simulated-annealing baseline: flip one edge at a time, never leave the set of connected graphs.
Same score as cem_wagner.py: sqrt(n-1) + 1 - lambda_1 - mu (> 0 is a counterexample)."""
import argparse
import json
import math
import random
import time

import networkx as nx
import numpy as np


def score(G, n):
    lam1 = max(np.linalg.eigvalsh(nx.to_numpy_array(G, nodelist=range(n))))
    mu = len(nx.max_weight_matching(G, maxcardinality=True))
    return math.sqrt(n - 1) + 1 - lam1 - mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=19)
    ap.add_argument("--restarts", type=int, default=1000)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--t0", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="best_anneal.json")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    n = args.n
    pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    best, t_start = -math.inf, time.time()
    for r in range(args.restarts):
        G = nx.random_labeled_tree(n, seed=rng.randrange(1 << 30))
        cur = score(G, n)
        for step in range(args.steps):
            T = args.t0 * (1 - step / args.steps) + 1e-4
            u, v = rng.choice(pairs)
            had = G.has_edge(u, v)
            if had:
                G.remove_edge(u, v)
                if not nx.is_connected(G):
                    G.add_edge(u, v)
                    continue
            else:
                G.add_edge(u, v)
            new = score(G, n)
            if new >= cur or rng.random() < math.exp((new - cur) / T):
                cur = new
            else:
                G.remove_edge(u, v) if not had else G.add_edge(u, v)
            if cur > best:
                best = cur
                with open(args.out, "w") as f:
                    json.dump({"n": n, "score": best, "restart": r, "edges": [list(e) for e in G.edges()]}, f)
                if best > 1e-9:
                    print(f"COUNTEREXAMPLE restart {r} step {step}: saved to {args.out}", flush=True)
                    return
        print(f"restart {r:4d}  last {cur:+.4f}  best {best:+.4f}  {time.time() - t_start:7.1f}s", flush=True)


if __name__ == "__main__":
    main()
