"""Check tree(G) >= 2 rad(G) - 1 on graphs from stdin (graph6) and list the graphs where it is tight.
Usage: nauty-geng -cq 9 | python wowii84_ess.py"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__file__))
from collections import Counter
import networkx as nx
from wowii84 import max_induced_tree
worst = None; ext = []
for line in sys.stdin:
    G = nx.from_graph6_bytes(line.strip().encode())
    ecc = nx.eccentricity(G); rad = min(ecc.values()); diam = max(ecc.values())
    if diam + 1 > 2 * rad - 1:   # diameter path already gives tree >= 2rad - 1
        continue
    t = max_induced_tree(G)
    s = t - (2 * rad - 1)
    worst = s if worst is None else min(worst, s)
    if s == 0:
        ext.append((line.strip(), rad, diam, min(d for _, d in G.degree()), nx.is_regular(G)))
print("min of tree-(2rad-1) over graphs not settled by the diameter path:", worst, " extremal:", len(ext))
print(Counter((r, d, dl) for _, r, d, dl, _ in ext).most_common(10))
for e in ext[:6]: print(" ", e)
