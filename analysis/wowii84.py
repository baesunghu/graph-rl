"""WOWII Conjecture 84 (Graffiti.pc, open): for a connected graph G,
    tree(G) >= 2 * rad(G) / delta(G),
tree = order of a largest induced subtree, rad = radius, delta = minimum degree.
score(G) = 2*rad/delta - tree; a connected graph with score > 0 is a counterexample.

Reads graph6 lines on stdin (e.g. from nauty-geng -c) and reports the best scores."""
import sys

import networkx as nx


def max_induced_tree(G, budget=0):
    """Largest induced tree, by growing induced trees one vertex at a time.
    budget > 0 stops after that many states and returns the best size found (a lower bound).
    A vertex can join the tree S iff it has exactly one neighbour in S (keeps it induced and acyclic)."""
    nodes = list(G)
    idx = {v: i for i, v in enumerate(nodes)}
    nb = [0] * len(nodes)
    for u, v in G.edges():
        nb[idx[u]] |= 1 << idx[v]
        nb[idx[v]] |= 1 << idx[u]
    n = len(nodes)
    best = 1 if n else 0
    seen = set()
    stack = [1 << i for i in range(n)]
    while stack:
        S = stack.pop()
        if S in seen:
            continue
        seen.add(S)
        if budget and len(seen) > budget:
            return best
        size = bin(S).count("1")
        best = max(best, size)
        if best == n:
            return n
        frontier = 0
        T = S
        while T:
            b = T & -T
            frontier |= nb[b.bit_length() - 1]
            T ^= b
        frontier &= ~S
        while frontier:
            b = frontier & -frontier
            frontier ^= b
            if bin(nb[b.bit_length() - 1] & S).count("1") == 1:
                stack.append(S | b)
    return best


def max_induced_tree_through(G, v, budget=0):
    """Largest induced tree that contains vertex v (same growth rule as max_induced_tree)."""
    nodes = list(G)
    idx = {u: i for i, u in enumerate(nodes)}
    nb = [0] * len(nodes)
    for a, b in G.edges():
        nb[idx[a]] |= 1 << idx[b]
        nb[idx[b]] |= 1 << idx[a]
    best, seen, stack = 1, set(), [1 << idx[v]]
    while stack:
        S = stack.pop()
        if S in seen:
            continue
        seen.add(S)
        if budget and len(seen) > budget:
            return best
        best = max(best, bin(S).count("1"))
        frontier, T = 0, S
        while T:
            b = T & -T
            frontier |= nb[b.bit_length() - 1]
            T ^= b
        frontier &= ~S
        while frontier:
            b = frontier & -frontier
            frontier ^= b
            if bin(nb[b.bit_length() - 1] & S).count("1") == 1:
                stack.append(S | b)
    return best


def score(G):
    """Exact score. Shortcut (see README): a shortest path between two vertices at distance
    diam(G) is an induced path, so tree >= diam + 1 >= rad + 1. Hence delta >= 2 gives
    2*rad/delta <= rad < tree, and only delta = 1 with diam + 1 < 2*rad can beat the bound.
    Graphs ruled out this way get the upper bound 2*rad/delta - (diam + 1) <= 0 as their score."""
    delta = min(d for _, d in G.degree())
    ecc = nx.eccentricity(G)
    rad, diam = min(ecc.values()), max(ecc.values())
    if 2 * rad / delta - (diam + 1) < 0:
        return 2 * rad / delta - (diam + 1), rad, delta
    return 2 * rad / delta - max_induced_tree(G), rad, delta


if __name__ == "__main__":
    best, count, top = -1e9, 0, []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        G = nx.from_graph6_bytes(line.encode())
        count += 1
        s, rad, delta = score(G)
        if s >= best - 1e-9:
            if s > best + 1e-9:
                top = []
            best = s
            if len(top) < 5:
                top.append((line, rad, delta))
        if s > 1e-9:
            print("COUNTEREXAMPLE", line, s, flush=True)
    print(f"graphs {count}  best score {best:+.4f}")
    for g6, rad, delta in top:
        print(f"  {g6}  rad={rad} delta={delta}")
