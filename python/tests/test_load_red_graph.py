"""Testbench for load_red_graph() (AI-generated).

The loader turns every score into risk on a 0..1 scale (0 = safest):

    risk   -> score / score_max
    safety -> 1 - score / score_max

Expected values are computed BY HAND:

    risk, score_max 100:  20 -> 0.2,  100 -> 1.0
    safety, score_max 100: 100 -> 0.0, 0 -> 1.0, 25 -> 0.75
    safety, score_max 1:   0.2 -> 0.8

Each test writes a tiny graph file into a temporary folder, so nothing depends
on graph_red.json.

Run from python/:  python3 -m unittest discover -s tests -v
"""

import copy
import json
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dijkstra import dijkstra, load_red_graph, makeRed  # noqa: E402

REAL_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "graph_red.json")

BASE = {
    "alphas": {"accident": 0.5, "vandalism": 0.5},
    "nodes": [
        {"id": 1, "scores": {"accident": 0.0, "vandalism": 0.0}},
        {"id": 2, "scores": {"accident": 0.2, "vandalism": 0.5}},
        {"id": 3, "scores": {"accident": 1.0, "vandalism": 1.0}},
    ],
    "edges": [
        {"u": 1, "v": 2, "time": 2, "dist": 4},
        {"u": 2, "v": 3, "time": 4, "dist": 2},
    ],
}


class TestLoadRedGraph(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def write(self, graph, name="g.json"):
        path = os.path.join(self.tmp.name, name)
        with open(path, "w") as f:
            json.dump(graph, f)
        return path

    def scores(self, graph, node_id):
        return next(n for n in graph["nodes"] if n["id"] == node_id)["scores"]

    def graph(self, **extra):
        g = copy.deepcopy(BASE)
        g.update(extra)
        return g

    # --- conversions ---------------------------------------------------------
    def test_default_is_risk_and_unchanged(self):
        g = load_red_graph(self.write(self.graph()))
        self.assertAlmostEqual(self.scores(g, 2)["accident"], 0.2, places=9)
        self.assertAlmostEqual(self.scores(g, 2)["vandalism"], 0.5, places=9)

    def test_risk_scaled_by_score_max(self):
        base = self.graph(score_max=100)
        base["nodes"][1]["scores"] = {"accident": 20, "vandalism": 50}
        base["nodes"][2]["scores"] = {"accident": 100, "vandalism": 100}
        g = load_red_graph(self.write(base))
        self.assertAlmostEqual(self.scores(g, 2)["accident"], 0.2, places=9)
        self.assertAlmostEqual(self.scores(g, 3)["accident"], 1.0, places=9)

    def test_safety_on_0_to_100_is_flipped(self):
        base = self.graph(score_kind="safety", score_max=100)
        base["nodes"][0]["scores"] = {"accident": 100, "vandalism": 100}
        base["nodes"][1]["scores"] = {"accident": 25, "vandalism": 0}
        base["nodes"][2]["scores"] = {"accident": 0, "vandalism": 0}
        g = load_red_graph(self.write(base))
        self.assertAlmostEqual(self.scores(g, 1)["accident"], 0.0, places=9)
        self.assertAlmostEqual(self.scores(g, 2)["accident"], 0.75, places=9)
        self.assertAlmostEqual(self.scores(g, 2)["vandalism"], 1.0, places=9)
        self.assertAlmostEqual(self.scores(g, 3)["accident"], 1.0, places=9)

    def test_safety_on_0_to_1_is_flipped(self):
        base = self.graph(score_kind="safety")
        base["nodes"][1]["scores"] = {"accident": 0.2, "vandalism": 0.2}
        g = load_red_graph(self.write(base))
        self.assertAlmostEqual(self.scores(g, 2)["accident"], 0.8, places=9)

    # --- what stays the same -------------------------------------------------
    def test_result_is_labelled_risk_on_unit_scale(self):
        g = load_red_graph(self.write(self.graph(score_kind="safety", score_max=100)))
        self.assertEqual(g["score_kind"], "risk")
        self.assertEqual(g["score_max"], 1)

    def test_other_fields_are_kept(self):
        g = load_red_graph(self.write(self.graph(score_kind="safety", score_max=100)))
        self.assertEqual(g["edges"], BASE["edges"])
        self.assertEqual(g["alphas"], BASE["alphas"])
        self.assertEqual([n["id"] for n in g["nodes"]], [1, 2, 3])

    def test_loading_the_result_again_changes_nothing(self):
        base = self.graph(score_kind="safety", score_max=100)
        base["nodes"][1]["scores"] = {"accident": 25, "vandalism": 75}
        once = load_red_graph(self.write(base, "a.json"))
        twice = load_red_graph(self.write(once, "b.json"))
        self.assertEqual(once, twice)

    # --- validation ----------------------------------------------------------
    def test_rejects_unknown_kind(self):
        with self.assertRaises(ValueError):
            load_red_graph(self.write(self.graph(score_kind="danger")))

    def test_rejects_non_positive_scale(self):
        for bad in (0, -100):
            with self.subTest(score_max=bad):
                with self.assertRaises(ValueError):
                    load_red_graph(self.write(self.graph(score_max=bad)))

    def test_rejects_score_above_scale(self):
        base = self.graph(score_max=100)
        base["nodes"][0]["scores"] = {"accident": 101, "vandalism": 0}
        with self.assertRaises(ValueError):
            load_red_graph(self.write(base))

    def test_rejects_negative_score(self):
        base = self.graph()
        base["nodes"][0]["scores"] = {"accident": -0.1, "vandalism": 0}
        with self.assertRaises(ValueError):
            load_red_graph(self.write(base))

    def test_rejects_missing_factor(self):
        base = self.graph()
        base["nodes"][0]["scores"] = {"accident": 0.1}
        with self.assertRaises(ValueError):
            load_red_graph(self.write(base))

    def test_rejects_extra_factor(self):
        base = self.graph()
        base["nodes"][0]["scores"]["weather"] = 0.1
        with self.assertRaises(ValueError):
            load_red_graph(self.write(base))

    # --- end to end ----------------------------------------------------------
    def test_converted_graph_works_with_makeRed(self):
        base = self.graph(score_kind="safety", score_max=100)
        base["nodes"][0]["scores"] = {"accident": 100, "vandalism": 100}
        base["nodes"][1]["scores"] = {"accident": 50, "vandalism": 50}
        base["nodes"][2]["scores"] = {"accident": 0, "vandalism": 0}
        g = load_red_graph(self.write(base))
        cost, path = dijkstra(g, 1, 3, makeRed(g, 0.4, 0.3, 0.3))
        self.assertEqual(path, [1, 2, 3])
        self.assertGreater(cost, 0)

    def test_red_graph_file_loads_with_scores_in_unit_range(self):
        g = load_red_graph(REAL_PATH)
        for node in g["nodes"]:
            for value in node["scores"].values():
                self.assertTrue(0 <= value <= 1)


if __name__ == "__main__":
    unittest.main()
