"""Testbench for makeCombined() (AI-generated, per the project's testbench-only rule).

Expected values are computed BY HAND from ../../graph.json (fixture graph):

    max time on any edge  = 9    (edge 10-8)
    max dist on any edge  = 7    (edge 10-8)
    node cost N = average of the 5 factors:
        N[0]=0.12  N[2]=0.08  N[4]=0.08  N[6]=0.30  N[8]=0.04  N[10]=0.22
    max node cost         = 0.30 (node 6)

Costs are divided by these maxima, so every term lands in (0, 1].
Node cost is charged when ENTERING v, and wR currently has no effect.

Run from python/:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dijkstra import (  # noqa: E402
    dijkstra,
    dist_weight,
    load_graph,
    makeCombined,
    time_weight,
)

GRAPH_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "graph.json")

TMAX, DMAX, NMAX = 9, 7, 0.30


def find_edge(graph, a, b):
    """Return the undirected edge joining a and b."""
    for e in graph["edges"]:
        if {e["u"], e["v"]} == {a, b}:
            return e
    raise KeyError((a, b))


class TestMakeCombined(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_graph(GRAPH_PATH)

    def routes(self, fn):
        return (dijkstra(self.g, 8, 4, fn)[1], dijkstra(self.g, 10, 6, fn)[1])

    # --- weight validation (tests 1-4) ---------------------------------------
    def test_rejects_sum_above_one(self):
        with self.assertRaises(ValueError):
            makeCombined(self.g, 0.9, 0.9, 0.9, 0.9)

    def test_rejects_sum_below_one(self):
        with self.assertRaises(ValueError):
            makeCombined(self.g, 0.2, 0.2, 0.2, 0.2)

    def test_rejects_negative_weight(self):
        # sums to 1 but contains a negative weight
        with self.assertRaises(ValueError):
            makeCombined(self.g, -0.1, 0.6, 0.3, 0.2)

    def test_rejects_all_zero(self):
        with self.assertRaises(ValueError):
            makeCombined(self.g, 0, 0, 0, 0)

    # --- single-criterion limits (tests 5-8) ---------------------------------
    def test_time_only_matches_time_weight_routes(self):
        # wT=1 must pick the same routes as raw time: 8->4 and 10->6
        self.assertEqual(self.routes(makeCombined(self.g, 1, 0, 0, 0)),
                         ([8, 0, 2, 4], [10, 2, 0, 6]))
        self.assertEqual(self.routes(time_weight), ([8, 0, 2, 4], [10, 2, 0, 6]))

    def test_dist_only_matches_dist_weight_routes(self):
        self.assertEqual(self.routes(makeCombined(self.g, 0, 1, 0, 0)),
                         ([8, 6, 4], [10, 8, 6]))
        self.assertEqual(self.routes(dist_weight), ([8, 6, 4], [10, 8, 6]))

    def test_time_only_cost_is_raw_time_over_max(self):
        # raw time 8->4 is 10, so cost = 10/9
        cost, _ = dijkstra(self.g, 8, 4, makeCombined(self.g, 1, 0, 0, 0))
        self.assertAlmostEqual(cost, 10 / TMAX, places=9)

    def test_dist_only_cost_is_raw_dist_over_max(self):
        # raw dist 8->4 is 9 and 10->6 is 11
        f = makeCombined(self.g, 0, 1, 0, 0)
        self.assertAlmostEqual(dijkstra(self.g, 8, 4, f)[0], 9 / DMAX, places=9)
        self.assertAlmostEqual(dijkstra(self.g, 10, 6, f)[0], 11 / DMAX, places=9)

    # --- node risk term (tests 9-11) -----------------------------------------
    def test_node_cost_alone_per_step(self):
        # wN=1: step into node 6 costs N[6]/nmax = 1.0, into node 8 costs 0.04/0.30
        f = makeCombined(self.g, 0, 0, 0, 1)
        self.assertAlmostEqual(f(self.g, 8, 6, find_edge(self.g, 8, 6)), 0.30 / NMAX, places=9)
        self.assertAlmostEqual(f(self.g, 6, 8, find_edge(self.g, 6, 8)), 0.04 / NMAX, places=9)

    def test_mixed_step_value(self):
        # (wT,wD,wR,wN)=(.5,.25,0,.25), step 8->6 (time 3, dist 4), entering node 6:
        #   .5*(3/9) + .25*(4/7) + .25*1.0 = 0.5595238...
        f = makeCombined(self.g, 0.5, 0.25, 0, 0.25)
        expected = 0.5 * (3 / TMAX) + 0.25 * (4 / DMAX) + 0.25 * 1.0
        self.assertAlmostEqual(f(self.g, 8, 6, find_edge(self.g, 8, 6)), expected, places=9)

    def test_node_risk_is_directional(self):
        # Same edge, opposite directions: entering node 6 (risky) vs node 8 (safe).
        f = makeCombined(self.g, 0.5, 0.25, 0, 0.25)
        e = find_edge(self.g, 8, 6)
        into_6 = f(self.g, 8, 6, e)
        into_8 = f(self.g, 6, 8, e)
        self.assertAlmostEqual(into_8, 0.5 * (3 / TMAX) + 0.25 * (4 / DMAX)
                               + 0.25 * (0.04 / NMAX), places=9)
        self.assertGreater(into_6, into_8)

    # --- consistency, characterization, edge cases (tests 12-15) -------------
    def test_path_cost_equals_sum_of_steps(self):
        f = makeCombined(self.g, 0.4, 0.3, 0, 0.3)
        cost, path = dijkstra(self.g, 8, 4, f)
        total = sum(f(self.g, a, b, find_edge(self.g, a, b))
                    for a, b in zip(path, path[1:]))
        self.assertAlmostEqual(cost, total, places=9)
        self.assertEqual((path[0], path[-1]), (8, 4))

    def test_wR_currently_has_no_effect(self):
        # CHARACTERIZATION: edge risk R is not wired in yet, so wR adds nothing.
        # Update this test when R is implemented.
        # step 8->6: .5*(3/9) + .3*(4/7), no node or risk term
        f = makeCombined(self.g, 0.5, 0.3, 0.2, 0)
        expected = 0.5 * (3 / TMAX) + 0.3 * (4 / DMAX)
        self.assertAlmostEqual(f(self.g, 8, 6, find_edge(self.g, 8, 6)), expected, places=9)

    def test_unreachable_goal_raises(self):
        # two disconnected components: 1-2 and 3-4
        g = {"nodes": [], "edges": [{"u": 1, "v": 2, "time": 1, "dist": 1},
                                    {"u": 3, "v": 4, "time": 1, "dist": 1}]}
        with self.assertRaises(ValueError):
            dijkstra(g, 1, 4, time_weight)

    def test_all_zero_node_factors_do_not_crash(self):
        # KNOWN BUG: if every node cost is 0, nmax is 0 and N[v] / nmax divides by
        # zero. Desired behavior: node term is 0. Remove expectedFailure once fixed.
        zero = {"construction": 0, "crime": 0, "accident": 0, "weather": 0, "traffic": 0}
        g = {"nodes": [{"id": 1, "factors": dict(zero)}, {"id": 2, "factors": dict(zero)}],
             "edges": [{"u": 1, "v": 2, "time": 4, "dist": 2}]}
        f = makeCombined(g, 0.4, 0.3, 0, 0.3)
        cost, path = dijkstra(g, 1, 2, f)
        self.assertEqual(path, [1, 2])


if __name__ == "__main__":
    unittest.main()
