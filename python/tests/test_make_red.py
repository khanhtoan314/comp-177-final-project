"""Testbench for nodeScore() and makeRed() (AI-generated, per the project's
testbench-only rule).

Uses a small inline graph, NOT graph_red.json, so the tests do not depend on
the contents of that file. Expected values are computed BY HAND:

    alphas: accident .4, vandalism .3, theft .2, general .1
    node scores a_j:  a1 = .4*.2           = 0.08
                      a2 = .4*.5 + .3*.5   = 0.35
                      a3 = 1.0 (all ones)
    edges (u-v: time, dist, a_ij = (a_i + a_j) / 2):
        1-2: time 2, dist 4, a = 0.215
        2-3: time 4, dist 2, a = 0.675
        1-3: time 8, dist 3, a = 0.54
    maxima: tmax = 8, dmax = 4, amax = 0.675

Each step term is divided by its max, so every term lands in [0, 1].

Run from python/:  python3 -m unittest discover -s tests -v
"""

import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dijkstra import dijkstra, makeRed, nodeScore  # noqa: E402

TMAX, DMAX, AMAX = 8, 4, 0.675
A12 = 0.215

ALPHAS = {"accident": 0.4, "vandalism": 0.3, "theft": 0.2, "general": 0.1}

GRAPH = {
    "alphas": ALPHAS,
    "nodes": [
        {"id": 1, "scores": {"accident": 0.2, "vandalism": 0.0,
                             "theft": 0.0, "general": 0.0}},
        {"id": 2, "scores": {"accident": 0.5, "vandalism": 0.5,
                             "theft": 0.0, "general": 0.0}},
        {"id": 3, "scores": {"accident": 1.0, "vandalism": 1.0,
                             "theft": 1.0, "general": 1.0}},
    ],
    "edges": [
        {"u": 1, "v": 2, "time": 2, "dist": 4},
        {"u": 2, "v": 3, "time": 4, "dist": 2},
        {"u": 1, "v": 3, "time": 8, "dist": 3},
    ],
}


def find_edge(graph, a, b):
    """Return the undirected edge joining a and b."""
    for e in graph["edges"]:
        if {e["u"], e["v"]} == {a, b}:
            return e
    raise KeyError((a, b))


class TestNodeScore(unittest.TestCase):
    def test_weighted_sum(self):
        n1, n2, n3 = GRAPH["nodes"]
        self.assertAlmostEqual(nodeScore(n1, ALPHAS), 0.08, places=9)
        self.assertAlmostEqual(nodeScore(n2, ALPHAS), 0.35, places=9)
        self.assertAlmostEqual(nodeScore(n3, ALPHAS), 1.0, places=9)

    def test_all_ones_equals_alpha_sum(self):
        # alphas sum to 1, so a node scoring 1 on everything scores 1
        n = {"scores": {k: 1.0 for k in ALPHAS}}
        self.assertAlmostEqual(nodeScore(n, ALPHAS), sum(ALPHAS.values()), places=9)


class TestMakeRed(unittest.TestCase):
    g = GRAPH

    # --- validation (tests 3-7) ----------------------------------------------
    def test_rejects_alphas_not_summing_to_one(self):
        g = copy.deepcopy(self.g)
        g["alphas"]["accident"] = 0.9
        with self.assertRaises(ValueError):
            makeRed(g, 0.4, 0.3, 0.3)

    def test_rejects_weight_sum_above_one(self):
        with self.assertRaises(ValueError):
            makeRed(self.g, 0.9, 0.9, 0.9)

    def test_rejects_weight_sum_below_one(self):
        with self.assertRaises(ValueError):
            makeRed(self.g, 0.2, 0.2, 0.2)

    def test_rejects_negative_weight(self):
        # sums to 1 but contains a negative weight
        with self.assertRaises(ValueError):
            makeRed(self.g, -0.5, 1.0, 0.5)

    def test_rejects_all_zero_weights(self):
        with self.assertRaises(ValueError):
            makeRed(self.g, 0, 0, 0)

    # --- single-criterion limits (tests 8-11) --------------------------------
    def test_time_only_route_and_cost(self):
        # via 2: 2/8 + 4/8 = 0.75, direct: 8/8 = 1.0
        cost, path = dijkstra(self.g, 1, 3, makeRed(self.g, 1, 0, 0))
        self.assertEqual(path, [1, 2, 3])
        self.assertAlmostEqual(cost, 0.75, places=9)

    def test_dist_only_route_and_cost(self):
        # direct: 3/4 = 0.75, via 2: 4/4 + 2/4 = 1.5
        cost, path = dijkstra(self.g, 1, 3, makeRed(self.g, 0, 1, 0))
        self.assertEqual(path, [1, 3])
        self.assertAlmostEqual(cost, 0.75, places=9)

    def test_risk_only_route_and_cost(self):
        # direct: .54/.675 = 0.8, via 2: .215/.675 + .675/.675 = 1.3185...
        cost, path = dijkstra(self.g, 1, 3, makeRed(self.g, 0, 0, 1))
        self.assertEqual(path, [1, 3])
        self.assertAlmostEqual(cost, 0.54 / AMAX, places=9)

    def test_largest_edge_risk_is_exactly_one(self):
        # amax is taken over edges, so the riskiest edge (2-3) scores 1.0
        f = makeRed(self.g, 0, 0, 1)
        self.assertAlmostEqual(f(self.g, 2, 3, find_edge(self.g, 2, 3)), 1.0, places=9)

    # --- step values and symmetry (tests 12-14) ------------------------------
    def test_mixed_step_value(self):
        # (wT,wD,wR) = (.5,.25,.25), step 1->2 (time 2, dist 4, a_ij .215):
        #   .5*(2/8) + .25*(4/4) + .25*(.215/.675)
        f = makeRed(self.g, 0.5, 0.25, 0.25)
        expected = 0.5 * (2 / TMAX) + 0.25 * (4 / DMAX) + 0.25 * (A12 / AMAX)
        self.assertAlmostEqual(f(self.g, 1, 2, find_edge(self.g, 1, 2)), expected, places=9)

    def test_step_cost_is_symmetric(self):
        # a_ij = (a_i + a_j) / 2, so direction must not matter
        f = makeRed(self.g, 0.4, 0.3, 0.3)
        for a, b in [(1, 2), (2, 3), (1, 3)]:
            e = find_edge(self.g, a, b)
            self.assertAlmostEqual(f(self.g, a, b, e), f(self.g, b, a, e), places=9)

    def test_path_cost_equals_sum_of_steps(self):
        f = makeRed(self.g, 0.4, 0.3, 0.3)
        cost, path = dijkstra(self.g, 1, 3, f)
        total = sum(f(self.g, a, b, find_edge(self.g, a, b))
                    for a, b in zip(path, path[1:]))
        self.assertAlmostEqual(cost, total, places=9)

    # --- edge cases (test 15) ------------------------------------------------
    def test_all_zero_scores_do_not_crash(self):
        # amax is 0 here; the risk term must be 0, not a ZeroDivisionError
        g = copy.deepcopy(self.g)
        for n in g["nodes"]:
            n["scores"] = {k: 0.0 for k in ALPHAS}
        cost, path = dijkstra(g, 1, 3, makeRed(g, 0.4, 0.3, 0.3))
        self.assertEqual(path[0], 1)
        self.assertEqual(path[-1], 3)


if __name__ == "__main__":
    unittest.main()
