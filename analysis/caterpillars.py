"""Exhaustively score every caterpillar on n vertices (a spine path, each spine vertex with
some leaves), for the conjecture lambda_1 + mu >= sqrt(n-1) + 1. Prints the best few."""
import itertools
import math
import sys

import numpy as np

n = int(sys.argv[1]) if len(sys.argv) > 1 else 19
bound = math.sqrt(n - 1) + 1


def tree_matching(adj):
    """Maximum matching of a tree: repeatedly match a leaf to its neighbour (exact for forests)."""
    adj = [set(a) for a in adj]
    alive = set(range(len(adj)))
    m = 0
    leaves = [v for v in alive if len(adj[v]) <= 1]
    while leaves:
        v = leaves.pop()
        if v not in alive:
            continue
        if not adj[v]:
            alive.discard(v)
            continue
        u = next(iter(adj[v]))
        m += 1
        for w in (u, v):
            alive.discard(w)
            for x in list(adj[w]):
                adj[x].discard(w)
                if x in alive and len(adj[x]) <= 1:
                    leaves.append(x)
            adj[w].clear()
    return m


results = []
for k in range(1, n + 1):  # spine length
    L = n - k
    # weak compositions of L into k parts, up to reversal
    for cuts in itertools.combinations(range(L + k - 1), k - 1):
        parts, prev = [], -1
        for c in cuts + (L + k - 1,):
            parts.append(c - prev - 1)
            prev = c
        if tuple(parts) > tuple(reversed(parts)):
            continue
        adj = [[] for _ in range(n)]
        A = np.zeros((n, n))
        def add(a, b):
            adj[a].append(b); adj[b].append(a); A[a, b] = A[b, a] = 1
        for i in range(k - 1):
            add(i, i + 1)
        nxt = k
        for i, p in enumerate(parts):
            for _ in range(p):
                add(i, nxt); nxt += 1
        lam1 = np.linalg.eigvalsh(A)[-1]
        mu = tree_matching(adj)
        results.append((bound - lam1 - mu, parts))
results.sort(key=lambda r: -r[0])
print(f"n={n} caterpillars scored: {len(results)}  bound={bound:.4f}")
for s, p in results[:10]:
    print(f"{s:+.4f}  leaves per spine vertex {p}")
