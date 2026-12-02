"""Testbench for nodeScores() and riskyCount() (AI-generated).

riskyCount implements k(p) from whiteboard IMG_4978: the number of nodes on a
path whose score is >= Q. Expected values are computed BY HAND.

Threshold tests use scores that are exact in binary (0.25, 0.5, 1.0) so that
the "exactly equal to Q" boundary does not depend on float rounding:

    scores = {1: 0.25, 2: 0.5, 3: 1.0}

The route test reuses the inline graph of test_make_red.py:

    alphas: accident .4, vandalism .3, theft .2, general .1
    a1 = 0.08, a2 = 0.35, a3 = 1.0
    time-only route 1->2->3, risk-only route 1->3 (see test_make_red.py)
    with Q = 0.3:  [1, 2, 3] has 2 dangerous nodes (a2, a3)
                   [1, 3]    has 1 dangerous node  (a3)

Run from python/:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dijkstra import dijkstra, makeRed, nodeScores, riskyCount  # noqa: E402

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

SCORES = {1: 0.25, 2: 0.5, 3: 1.0}


class TestNodeScores(unittest.TestCase):
    def test_values_per_node(self):
        s = nodeScores(GRAPH)
        self.assertEqual(set(s), {1, 2, 3})
        self.assertAlmostEqual(s[1], 0.08, places=9)
        self.assertAlmostEqual(s[2], 0.35, places=9)
        self.assertAlmostEqual(s[3], 1.0, places=9)


class TestRiskyCount(unittest.TestCase):
    def test_counts_nodes_at_or_above_threshold(self):
        # Q = 0.5: nodes 2 (0.5) and 3 (1.0) qualify, node 1 (0.25) does not
        self.assertEqual(riskyCount([1, 2, 3], SCORES, 0.5), 2)

    def test_equal_to_threshold_counts(self):
        # node 2 scores exactly 0.5, so ">= Q" must include it
        self.assertEqual(riskyCount([2], SCORES, 0.5), 1)

    def test_just_below_threshold_does_not_count(self):
        self.assertEqual(riskyCount([2], SCORES, 0.5000001), 0)

    def test_start_and_goal_are_counted(self):
        # both ends are dangerous at Q = 0.25 (node 1) and Q = 1.0 (node 3)
        self.assertEqual(riskyCount([1], SCORES, 0.25), 1)
        self.assertEqual(riskyCount([3], SCORES, 1.0), 1)

    def test_threshold_above_every_score_gives_zero(self):
        self.assertEqual(riskyCount([1, 2, 3], SCORES, 2.0), 0)

    def test_threshold_zero_counts_every_node(self):
        self.assertEqual(riskyCount([1, 2, 3], SCORES, 0.0), 3)

    def test_empty_path_is_zero(self):
        self.assertEqual(riskyCount([], SCORES, 0.5), 0)

    def test_unknown_node_raises(self):
        with self.assertRaises(KeyError):
            riskyCount([1, 99], SCORES, 0.5)

    def test_does_not_modify_inputs(self):
        path = [1, 2, 3]
        scores = dict(SCORES)
        riskyCount(path, scores, 0.5)
        self.assertEqual(path, [1, 2, 3])
        self.assertEqual(scores, SCORES)


class TestRiskyCountOnRoutes(unittest.TestCase):
    """The metric should tell the time route and the safe route apart."""

    def test_time_route_has_more_dangerous_nodes_than_risk_route(self):
        s = nodeScores(GRAPH)
        _, time_path = dijkstra(GRAPH, 1, 3, makeRed(GRAPH, 1, 0, 0))
        _, risk_path = dijkstra(GRAPH, 1, 3, makeRed(GRAPH, 0, 0, 1))
        self.assertEqual(time_path, [1, 2, 3])
        self.assertEqual(risk_path, [1, 3])
        self.assertEqual(riskyCount(time_path, s, 0.3), 2)
        self.assertEqual(riskyCount(risk_path, s, 0.3), 1)


if __name__ == "__main__":
    unittest.main()
