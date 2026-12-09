"""Score functions for the edge-flip search. Each scorer maps an edge-indicator vector
(upper triangle of the adjacency matrix) to (score, valid); a VALID graph with score > 0 is a
counterexample, and `exact(bits)` re-checks such a graph without any search shortcuts."""
import math

import networkx as nx
import numpy as np

from analysis.wowii84 import max_induced_tree


class _Base:
    def __init__(self, n):
        self.n = n
        self.iu = np.triu_indices(n, 1)
        self.cache = {}

    def graph(self, bits):
        A = np.zeros((self.n, self.n))
        A[self.iu] = bits
        return A + A.T

    def __call__(self, bits):
        key = bits.tobytes()
        out = self.cache.get(key)
        if out is None:
            out = self.score(bits)
            if len(self.cache) > 200000:
                self.cache.clear()
            self.cache[key] = out
        return out

    def exact(self, bits):
        return self.score(bits)


class Wagner(_Base):
    """lambda_1 + mu >= sqrt(n-1) + 1 for connected graphs (Wagner 2021, Conjecture 2.1).
    score = sqrt(n-1) + 1 - lambda_1 - mu - (components - 1)."""

    def score(self, bits):
        A = self.graph(bits)
        lam1 = np.linalg.eigvalsh(A)[-1]
        G = nx.from_numpy_array(A)
        mu = len(nx.max_weight_matching(G, maxcardinality=True))
        comps = nx.number_connected_components(G)
        return math.sqrt(self.n - 1) + 1 - lam1 - mu - (comps - 1), comps == 1


class Wowii84(_Base):
    """WOWII 84 (open): tree(G) >= 2 rad(G) / delta(G) for connected G.
    score = 2 rad / delta - tree.
    Shortcut: tree >= diam + 1, so 2 rad / delta - (diam + 1) is an upper bound on the score;
    when it is negative it is returned as the score without computing tree(G).
    The induced-tree search has a state budget during the search; if the budget runs out the
    tree size found so far is used (so the score is optimistic), and exact() redoes it fully.

    Tie-break (search only): with delta = 1 the score is an integer and many graphs sit at 0.
    A counterexample needs diam + 1 < 2 rad, so the search score adds
    tiebreak * (2 rad - diam - 1) to prefer graphs closer to that condition.
    exact() returns the plain score, and only exact() decides a counterexample."""

    def __init__(self, n, budget=50000, tiebreak=0.01):
        super().__init__(n)
        self.budget = budget
        self.tiebreak = tiebreak

    def score(self, bits, budget=None, tiebreak=None):
        tb = self.tiebreak if tiebreak is None else tiebreak
        G = nx.from_numpy_array(self.graph(bits))
        comps = nx.number_connected_components(G)
        if comps > 1:
            return -2.0 - comps, False
        delta = min(d for _, d in G.degree())
        ecc = nx.eccentricity(G)
        rad, diam = min(ecc.values()), max(ecc.values())
        bound = 2 * rad / delta
        extra = tb * (2 * rad - diam - 1)
        if bound - (diam + 1) < 0:
            return bound - (diam + 1) + extra, True
        tree = max_induced_tree(G, budget=self.budget if budget is None else budget)
        return bound - tree + extra, True

    def exact(self, bits):
        return self.score(bits, budget=0, tiebreak=0.0)


PROBLEMS = {"wagner": Wagner, "wowii84": Wowii84}
