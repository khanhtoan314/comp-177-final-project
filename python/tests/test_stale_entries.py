"""Testbench for the stale-entry skip in dijkstra() (AI-generated).

heapq has no decrease-key, so a node can sit in the heap more than once. When
a cheaper entry is popped first, the older, costlier entry is "stale" and must
be skipped. The answer is the same either way (the cross-check tests cover
that); skipping only saves work, so this test COUNTS weight_fn calls.

Graph, undirected, cost = time (ids: s=0, a=1, b=2, t=3):

    s-a 10,  s-b 1,  b-a 1,  a-t 20

Trace by hand (goal = t):
    pop s(0):  relax a (10) and b (1)                   2 calls
    pop b(1):  relax s (no gain) and a (2, beats 10)    2 calls
    pop a(2):  relax s, b (no gain) and t (22)          3 calls
    pop a(10): STALE. Without the skip it would relax   3 calls (wasted)
               s, b and t again; with the skip it does nothing.
    pop t(22): goal, stop.
With the skip: 2 + 2 + 3 = 7 calls. Without it: 10 calls.
Best route: 0 -> 2 -> 1 -> 3, cost 1 + 1 + 20 = 22.

Run from python/:  python3 -m unittest discover -s tests -v
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dijkstra import dijkstra  # noqa: E402

S, A, B, T = 0, 1, 2, 3

GRAPH = {
    "nodes": [{"id": n} for n in (S, A, B, T)],
    "edges": [
        {"u": S, "v": A, "time": 10},
        {"u": S, "v": B, "time": 1},
        {"u": B, "v": A, "time": 1},
        {"u": A, "v": T, "time": 20},
    ],
}


def counting(weight_fn):
    """Wrap weight_fn so the number of calls can be read afterwards."""
    calls = []

    def wrapped(graph, u, v, edge):
        calls.append((u, v))
        return weight_fn(graph, u, v, edge)

    wrapped.calls = calls
    return wrapped


def time_cost(graph, u, v, edge):
    return edge["time"]


class TestStaleEntries(unittest.TestCase):
    def test_route_and_cost_are_correct(self):
        cost, path = dijkstra(GRAPH, S, T, time_cost)
        self.assertEqual(cost, 22)
        self.assertEqual(path, [S, B, A, T])

    def test_stale_entry_is_skipped(self):
        fn = counting(time_cost)
        dijkstra(GRAPH, S, T, fn)
        self.assertEqual(len(fn.calls), 7)

    def test_no_node_is_expanded_twice(self):
        # a node's neighbours are relaxed once, when its cheapest entry is
        # popped: the calls out of node a (1) must be exactly its 3 edges
        fn = counting(time_cost)
        dijkstra(GRAPH, S, T, fn)
        from_a = [c for c in fn.calls if c[0] == A]
        self.assertEqual(len(from_a), 3)


if __name__ == "__main__":
    unittest.main()
