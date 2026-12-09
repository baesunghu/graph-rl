"""Re-check a saved graph independently of the search code (exact matching, numpy eigenvalue)."""
import json
import math
import sys

import networkx as nx
import numpy as np

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "best_graph.json"))
n = d["n"]
G = nx.Graph()
G.add_nodes_from(range(n))
G.add_edges_from(d["edges"])
lam1 = max(np.linalg.eigvalsh(nx.to_numpy_array(G)))
mu = len(nx.max_weight_matching(G, maxcardinality=True))
bound = math.sqrt(n - 1) + 1
print(f"n={n} edges={G.number_of_edges()} connected={nx.is_connected(G)}")
print(f"lambda_1={lam1:.10f} mu={mu} lambda_1+mu={lam1 + mu:.10f} bound={bound:.10f}")
print("COUNTEREXAMPLE" if nx.is_connected(G) and lam1 + mu < bound - 1e-9 else "not a counterexample")
