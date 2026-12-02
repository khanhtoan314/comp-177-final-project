"""Known-answer tests, computed BY HAND from ../../graph.json (fixture graph).

Run from ~/qcar_routing/python:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dijkstra import dijkstra, dist_weight, load_graph, time_weight  # noqa: E402

GRAPH_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "graph.json")


class TestDijkstra(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g = load_graph(GRAPH_PATH)

    def test_same_node(self):
        self.assertEqual(dijkstra(self.g, 8, 8, dist_weight), (0, [8]))

    # 8 -> 4: distance and time pick DIFFERENT routes (the point of steps 2-3)
    def test_dist_8_to_4(self):
        self.assertEqual(dijkstra(self.g, 8, 4, dist_weight), (9, [8, 6, 4]))

    def test_time_8_to_4(self):
        self.assertEqual(dijkstra(self.g, 8, 4, time_weight), (10, [8, 0, 2, 4]))

    # 10 -> 6: again two different routes
    def test_dist_10_to_6(self):
        self.assertEqual(dijkstra(self.g, 10, 6, dist_weight), (11, [10, 8, 6]))

    def test_time_10_to_6(self):
        self.assertEqual(dijkstra(self.g, 10, 6, time_weight), (10, [10, 2, 0, 6]))

    def test_undirected(self):
        # edges must work in both directions
        self.assertEqual(dijkstra(self.g, 4, 8, dist_weight), (9, [4, 6, 8]))

    def test_unknown_node(self):
        with self.assertRaises(ValueError):
            dijkstra(self.g, 8, 99, dist_weight)


if __name__ == "__main__":
    unittest.main()
