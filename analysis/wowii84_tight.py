"""Look at the graphs where WOWII 84 is closest to failing.

A counterexample needs delta = 1 and diam + 1 < 2 rad (see README). For every connected graph
read from stdin (graph6) with that property, compute slack = tree(G) - 2 rad(G) (>= 0 while the
conjecture holds) and summarise the structure of the graphs with the smallest slack."""
import sys
from collections import Counter

import networkx as nx

from wowii84 import max_induced_tree


def describe(G):
    rad = nx.radius(G)
    diam = nx.diameter(G)
    leaves = [v for v in G if G.degree(v) == 1]
    core = G.copy()
    # strip pendant trees repeatedly: what is left is the 2-core (the part with cycles)
    while True:
        lv = [v for v in core if core.degree(v) <= 1]
        if not lv:
            break
        core.remove_nodes_from(lv)
    center = set(nx.center(G))
    return {
        "rad": rad, "diam": diam, "leaves": len(leaves),
        "core_n": core.number_of_nodes(), "core_m": core.number_of_edges(),
        "core_is_cycle": core.number_of_nodes() > 0 and all(d == 2 for _, d in core.degree()) and nx.is_connected(core),
        "core_girth": nx.girth(core) if core.number_of_nodes() else None,
        "tree_part": G.number_of_nodes() - core.number_of_nodes(),
        "leaf_at_center": any(next(iter(G[v])) in center for v in leaves),
    }


if __name__ == "__main__":
    total = cand = 0
    slack_hist = Counter()
    tight = []
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        G = nx.from_graph6_bytes(line.encode())
        total += 1
        if min(d for _, d in G.degree()) != 1:
            continue
        ecc = nx.eccentricity(G)
        rad, diam = min(ecc.values()), max(ecc.values())
        if diam + 1 >= 2 * rad:
            continue
        cand += 1
        slack = max_induced_tree(G) - 2 * rad
        slack_hist[slack] += 1
        if slack == 0:
            tight.append((line, describe(G)))
    print(f"graphs {total}  delta=1 and diam+1<2rad: {cand}  slack histogram {dict(sorted(slack_hist.items()))}")
    keys = Counter()
    for g6, d in tight:
        keys[(d["rad"], d["diam"], d["core_n"], d["core_m"], d["core_is_cycle"], d["core_girth"], d["tree_part"])] += 1
    print("tight (slack 0) graphs by (rad, diam, core_n, core_m, core_is_cycle, core_girth, pendant-tree vertices):")
    for k, c in keys.most_common(15):
        print(f"  {k}: {c}")
    for g6, d in tight[:5]:
        print("  example", g6, d)
