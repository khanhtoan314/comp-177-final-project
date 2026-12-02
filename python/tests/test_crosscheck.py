"""Cross-check of dijkstra() against independent references (AI-generated).

Two references, neither one shares code with dijkstra():

  1. BRUTE FORCE (always runs, no dependencies): try every simple path from
     start to goal and keep the cheapest total. With weights >= 0 the cheapest
     simple path IS the shortest path, so Dijkstra must match it exactly.
  2. NETWORKX (runs only if the library is installed, otherwise skipped): the
     same graph as a directed graph, one weight per direction.

Both are used because weight functions can depend on direction (makeCombined
charges the node cost when ENTERING v), so edges are checked in both ways.

What is checked, for every start/goal pair on graph.json and graph_red.json:
    time_weight, dist_weight, makeCombined (5 weight sets), makeRed (4 sets)
and on 100 seeded random graphs (zero-cost edges and per-node penalties
included, so ties and direction-dependent costs are exercised).

For each route the test checks: cost equals the reference cost, the path starts
at start and ends at goal, repeats no node, uses real edges only, and its steps
add up to the reported cost.

Run from python/:  python3 -m unittest discover -s tests -v
"""

import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from dijkstra import (  # noqa: E402
    dijkstra,
    dist_weight,
    load_graph,
    load_red_graph,
    makeCombined,
    makeRed,
    time_weight,
)

try:
    import networkx as nx
except ImportError:
    nx = None

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
GRAPH_PATH = os.path.join(ROOT, "graph.json")
RED_PATH = os.path.join(ROOT, "graph_red.json")

COMBINED_WEIGHTS = [
    (1, 0, 0, 0),
    (0, 1, 0, 0),
    (0, 0, 0, 1),
    (0.5, 0.2, 0.0, 0.3),
    (0.25, 0.25, 0.25, 0.25),
]
RED_WEIGHTS = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0.4, 0.3, 0.3)]


# --- helpers -----------------------------------------------------------------
def adjacency(graph):
    adj = {n["id"]: [] for n in graph["nodes"]}
    for e in graph["edges"]:
        adj[e["u"]].append((e["v"], e))
        adj[e["v"]].append((e["u"], e))
    return adj


def find_edge(graph, a, b):
    for e in graph["edges"]:
        if {e["u"], e["v"]} == {a, b}:
            return e
    raise KeyError((a, b))


def brute_force(graph, start, goal, weight_fn):
    """Cheapest total over ALL simple paths from start to goal."""
    adj = adjacency(graph)
    best = [float("inf")]

    def walk(node, seen, cost):
        if cost >= best[0]:
            return  # cannot improve (weights are >= 0)
        if node == goal:
            best[0] = cost
            return
        for nxt, edge in adj[node]:
            if nxt not in seen:
                seen.add(nxt)
                walk(nxt, seen, cost + weight_fn(graph, node, nxt, edge))
                seen.discard(nxt)

    walk(start, {start}, 0)
    return best[0]


def path_cost(graph, path, weight_fn):
    return sum(weight_fn(graph, u, v, find_edge(graph, u, v))
               for u, v in zip(path, path[1:]))


def cases():
    """(label, graph, weight_fn) for every real-graph combination."""
    g = load_graph(GRAPH_PATH)
    r = load_red_graph(RED_PATH)
    out = []
    for name, graph in (("graph", g), ("graph_red", r)):
        out.append((name + " time", graph, time_weight))
        out.append((name + " dist", graph, dist_weight))
    for w in COMBINED_WEIGHTS:
        out.append(("combined %s" % (w,), g, makeCombined(g, *w)))
    for w in RED_WEIGHTS:
        out.append(("red %s" % (w,), r, makeRed(r, *w)))
    return out


def random_graph(rng):
    """Connected undirected graph, 4-7 nodes, integer times 0..20."""
    n = rng.randint(4, 7)
    ids = list(range(n))
    pairs = set()
    for i in range(1, n):  # random spanning tree keeps it connected
        pairs.add((rng.randrange(i), i))
    for a in range(n):
        for b in range(a + 1, n):
            if rng.random() < 0.3:
                pairs.add((a, b))
    edges = [{"u": a, "v": b, "time": rng.randint(0, 20)} for a, b in sorted(pairs)]
    return {"nodes": [{"id": i} for i in ids], "edges": edges}


# --- tests -------------------------------------------------------------------
class TestAgainstBruteForce(unittest.TestCase):
    def check_route(self, graph, start, goal, fn, label=""):
        cost, path = dijkstra(graph, start, goal, fn)
        msg = "%s %s->%s" % (label, start, goal)
        self.assertEqual(path[0], start, msg)
        self.assertEqual(path[-1], goal, msg)
        self.assertEqual(len(path), len(set(path)), msg + " repeats a node")
        self.assertAlmostEqual(cost, path_cost(graph, path, fn), places=9, msg=msg)
        self.assertAlmostEqual(cost, brute_force(graph, start, goal, fn), places=9, msg=msg)

    def test_real_graphs_every_pair_every_weight(self):
        for label, graph, fn in cases():
            ids = [n["id"] for n in graph["nodes"]]
            for start in ids:
                for goal in ids:
                    with self.subTest(case=label, start=start, goal=goal):
                        self.check_route(graph, start, goal, fn, label)

    def test_random_graphs(self):
        rng = random.Random(20261106)
        for k in range(100):
            graph = random_graph(rng)
            ids = [n["id"] for n in graph["nodes"]]
            for start in ids:
                for goal in ids:
                    with self.subTest(graph=k, start=start, goal=goal):
                        self.check_route(graph, start, goal, time_weight, "random")

    def test_random_graphs_with_direction_dependent_costs(self):
        # cost of stepping u -> v = time + penalty of v (like makeCombined's
        # node cost), so going a->b and b->a cost different amounts
        rng = random.Random(7)
        for k in range(100):
            graph = random_graph(rng)
            penalty = {n["id"]: rng.randint(0, 5) for n in graph["nodes"]}

            def fn(g, u, v, e, penalty=penalty):
                return e["time"] + penalty[v]

            ids = [n["id"] for n in graph["nodes"]]
            for start in ids:
                for goal in ids:
                    with self.subTest(graph=k, start=start, goal=goal):
                        self.check_route(graph, start, goal, fn, "directional")

    def test_unreachable_goal_raises(self):
        graph = {"nodes": [{"id": n} for n in (0, 1, 2)],
                 "edges": [{"u": 0, "v": 1, "time": 1}]}
        with self.assertRaises((ValueError, KeyError)):
            dijkstra(graph, 0, 2, time_weight)


@unittest.skipIf(nx is None, "networkx not installed")
class TestAgainstNetworkX(unittest.TestCase):
    def digraph(self, graph, fn):
        d = nx.DiGraph()
        for u, nbrs in adjacency(graph).items():
            d.add_node(u)
            for v, edge in nbrs:
                d.add_edge(u, v, weight=fn(graph, u, v, edge))
        return d

    def test_real_graphs_every_pair_every_weight(self):
        for label, graph, fn in cases():
            d = self.digraph(graph, fn)
            ids = [n["id"] for n in graph["nodes"]]
            for start in ids:
                for goal in ids:
                    with self.subTest(case=label, start=start, goal=goal):
                        cost, _ = dijkstra(graph, start, goal, fn)
                        expected = nx.dijkstra_path_length(d, start, goal, weight="weight")
                        self.assertAlmostEqual(cost, expected, places=9)


if __name__ == "__main__":
    unittest.main()
