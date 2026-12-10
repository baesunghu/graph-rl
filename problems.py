"""Score functions for the edge-flip search. Each scorer maps an edge-indicator vector
(upper triangle of the adjacency matrix) to (score, valid); a VALID graph with score > 0 is a
counterexample, and `exact(bits)` re-checks such a graph without any search shortcuts."""
import math

import networkx as nx
import numpy as np

from analysis.wowii84 import max_induced_tree, max_induced_tree_through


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


class Wowii84Lonely(_Base):
    """Search for the route to a WOWII 84 counterexample found in the n <= 9 data (README):
    a graph H with tree(H) = 2 rad(H) - 1 and a "lonely" vertex v that lies in no induced tree
    of more than 2 rad(H) - 2 vertices. Hanging a leaf on v then gives G with
    tree(G) <= 2 rad(H) - 1 <= 2 rad(G) - 1, a counterexample.

    With a = 2 rad - 1 - tree and b = 2 rad - 2 - min_v t_v (t_v = largest induced tree through v),
    BOTH must be >= 0, so the search score is min(a, 0) + min(b, 0) - tiebreak * (diam - rad):
    at most 0, and (up to the tie-break) 0 exactly when both conditions hold. A plain a + b
    would let a big b pay for a < 0, which is not a counterexample.
    Shortcuts: tree >= diam + 1, so a graph with diam + 1 > 2 rad is scored by that bound only,
    and t_v is computed only when tree <= 2 rad.
    exact() builds G = H + leaf on the most lonely vertex and returns WOWII 84's own score on G
    (no budget, no tie-break); only that decides a counterexample."""

    def __init__(self, n, budget=20000, tiebreak=0.01):
        super().__init__(n)
        self.budget = budget
        self.tiebreak = tiebreak

    def _parts(self, G, budget):
        ecc = nx.eccentricity(G)
        rad, diam = min(ecc.values()), max(ecc.values())
        return rad, diam

    def score(self, bits):
        G = nx.from_numpy_array(self.graph(bits))
        comps = nx.number_connected_components(G)
        if comps > 1:
            return -5.0 - comps, False
        rad, diam = self._parts(G, self.budget)
        tb = -self.tiebreak * (diam - rad)
        if diam + 1 > 2 * rad:
            return min((2 * rad - 1) - (diam + 1), 0) - 2 + tb, True
        tree = max_induced_tree(G, budget=self.budget)
        if tree > 2 * rad:
            return min((2 * rad - 1) - tree, 0) - 2 + tb, True
        tmin = min(max_induced_tree_through(G, v, budget=self.budget) for v in G)
        return min(2 * rad - 1 - tree, 0) + min(2 * rad - 2 - tmin, 0) + tb, True

    def exact(self, bits):
        G = nx.from_numpy_array(self.graph(bits))
        if not nx.is_connected(G):
            return -1.0, False
        tv = {v: max_induced_tree_through(G, v) for v in G}
        v = min(tv, key=tv.get)
        leaf = self.n
        G.add_edge(v, leaf)
        rad = nx.radius(G)
        return 2 * rad / 1 - max_induced_tree(G), True


class SidonSquares:
    """Erdős #773: a large Sidon subset A of {1^2, ..., N^2} (a^2 + b^2 = c^2 + d^2 with a, b, c, d in A
    forces {a, b} = {c, d}; a = b allowed). The state is the indicator of A over x = 1..N, one move
    adds or removes one x (the same flip game as for graphs, with N actions instead of n(n-1)/2).
    score = |A| - penalty * V, V = sum over sums s of (pairs of A giving s) - 1, so a valid set
    (V = 0) scores its size. "valid" plays the role of "connected" in gumbel_flip.py: only valid
    sets enter the elite pool and the best file. There is no counterexample to detect: the goal
    is a lower bound, compared with OEIS A390813 (N <= 68) and with sidon_squares_sa.c."""

    def __init__(self, n, penalty=1.5):
        self.n, self.E, self.penalty = n, n, penalty
        self.sq = (np.arange(1, n + 1, dtype=np.int64)) ** 2
        self.cache = {}

    def violations(self, xs):
        s = self.sq[xs]
        i, j = np.triu_indices(len(s))
        _, c = np.unique(s[i] + s[j], return_counts=True)
        return int((c - 1).sum())

    def __call__(self, bits):
        key = bits.tobytes()
        out = self.cache.get(key)
        if out is None:
            xs = np.flatnonzero(bits)
            v = self.violations(xs) if len(xs) else 0
            out = (len(xs) - self.penalty * v, v == 0)
            if len(self.cache) > 200000:
                self.cache.clear()
            self.cache[key] = out
        return out

    def exact(self, bits):
        return 0.0, False  # nothing to certify: a lower bound, not a counterexample

    def key(self, bits):
        return bits.tobytes()

    def describe(self, bits):
        return {"set": [int(x) + 1 for x in np.flatnonzero(bits)], "verified_sidon": self.violations(np.flatnonzero(bits)) == 0}

    def fresh(self, rng):
        """A random maximal Sidon set: insert x in random order when it creates no repeated sum."""
        bits = np.zeros(self.n, dtype=np.float32)
        sums, chosen = set(), []
        order = list(range(self.n))
        rng.shuffle(order)
        for x in order:
            new = [int(self.sq[x] + self.sq[y]) for y in chosen] + [int(2 * self.sq[x])]
            if len(set(new)) == len(new) and not sums.intersection(new):
                sums.update(new)
                chosen.append(x)
                bits[x] = 1.0
        return bits


PROBLEMS = {"wagner": Wagner, "wowii84": Wowii84, "wowii84_lonely": Wowii84Lonely,
            "sidon_squares": SidonSquares}
