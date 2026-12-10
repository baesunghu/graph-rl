"""Graphs with tree(G) = 2 rad(G) - 1 (the smallest seen): for each, check that every vertex lies in an induced tree of that size.
Usage: nauty-geng -cq 9 | python wowii84_through.py"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
import networkx as nx
from wowii84 import max_induced_tree

def tree_through(G, v):
    # largest induced tree containing v: grow induced trees from {v} only
    nodes = list(G); idx = {u: i for i, u in enumerate(nodes)}
    nb = [0] * len(nodes)
    for a, b in G.edges():
        nb[idx[a]] |= 1 << idx[b]; nb[idx[b]] |= 1 << idx[a]
    best, seen, stack = 1, set(), [1 << idx[v]]
    while stack:
        S = stack.pop()
        if S in seen: continue
        seen.add(S); best = max(best, bin(S).count("1"))
        fr, T = 0, S
        while T:
            b = T & -T; fr |= nb[b.bit_length() - 1]; T ^= b
        fr &= ~S
        while fr:
            b = fr & -fr; fr ^= b
            if bin(nb[b.bit_length() - 1] & S).count("1") == 1: stack.append(S | b)
    return best

for line in sys.stdin:
    G = nx.from_graph6_bytes(line.strip().encode())
    ecc = nx.eccentricity(G); rad = min(ecc.values()); diam = max(ecc.values())
    if diam + 1 > 2 * rad - 1: continue
    if max_induced_tree(G) != 2 * rad - 1: continue
    tv = {v: tree_through(G, v) for v in G}
    print(line.strip(), "rad", rad, "min_v t_v - (2rad-1) =", min(tv.values()) - (2 * rad - 1))
