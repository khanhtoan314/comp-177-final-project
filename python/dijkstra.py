"""Dijkstra routing for the QCar node graph. Core algorithm is authored by Toan Nguyen.

Later additions made with AI help are marked "(AI-generated)" in their
docstrings: load_red_graph, nodeScores, riskyCount, _checkWeights, and the
stale-entry skip inside dijkstra(). The testbenches in tests/ are AI-generated.

Contract
--------
dijkstra(graph, start, goal, weight_fn) -> (cost, path)

    graph      dict as returned by load_graph(): {"nodes": [...], "edges": [...]}.
               Edges are UNDIRECTED: edge {"u": a, "v": b} is traversable a->b and b->a.
    start/goal node ids (the "id" field, not "alt_id").
    weight_fn  weight_fn(graph, u, v, edge) -> float, the cost of stepping u -> v
               along `edge`. Must be >= 0 (Dijkstra requirement). Passing the weight
               as a function lets the same algorithm minimize time, distance, or risk.
    returns    (total_cost, [start, ..., goal]). start == goal -> (0, [start]).
               Raise ValueError if goal is unreachable or an id is unknown.

References: see ../REFERENCES.md
"""

import json
import heapq
from collections import defaultdict


# --- loading -----------------------------------------------------------------

def load_graph(path):
    """Load graph.json. Plumbing only, not part of the exercise."""
    with open(path) as f:
        return json.load(f)


def load_red_graph(path):
    """Load a red-board graph (graph_red.json style); scores come back as risk 0..1. (AI-generated)

    The board rates safety 0-100 (higher is better) while the code uses risk
    0-1 (higher is worse). This converts once, here, so nothing else has to.
    Two optional top-level keys in the file say how the scores were written:

        "score_kind"  "risk" (default) or "safety"
        "score_max"   top of the scale, default 1 (use 100 for a 0-100 rating)

    risk   -> score / score_max
    safety -> 1 - score / score_max
    The returned graph says "risk" and 1, so loading its output again changes
    nothing. The input dict is never modified. Raises ValueError for an unknown
    kind, a non-positive scale, a score outside 0..score_max, or a node whose
    score names differ from the alphas.
    """
    graph = load_graph(path)
    kind = graph.get("score_kind", "risk")
    top = graph.get("score_max", 1)
    if kind not in ("risk", "safety"):
        raise ValueError("score_kind must be 'risk' or 'safety'")
    if top <= 0:
        raise ValueError("score_max must be positive")

    factors = set(graph["alphas"])
    nodes = []
    for node in graph["nodes"]:
        if set(node["scores"]) != factors:
            raise ValueError("Node %s scores do not match the alpha factors" % node["id"])
        scores = {}
        for name, value in node["scores"].items():
            if not 0 <= value <= top:
                raise ValueError("Node %s score %s is outside 0..%s" % (node["id"], name, top))
            fraction = value / top
            scores[name] = 1 - fraction if kind == "safety" else fraction
        nodes.append({**node, "scores": scores})
    return {**graph, "nodes": nodes, "score_kind": "risk", "score_max": 1}


# --- the algorithm -----------------------------------------------------------

def dijkstra(graph, start, goal, weight_fn):
    adj = defaultdict(list)
    for edge in graph["edges"]:
        u, v = edge["u"], edge["v"]
        adj[u].append((v, edge))
        adj[v].append((u, edge))

    if start not in adj or goal not in adj:
        raise ValueError("Start or goal is not on any edge of the graph: %r, %r" % (start, goal))

    best = {}  # cost to reach each node from start
    prev = {}  # predecessor of each node on its best path
    for node in adj:
        best[node] = float("inf")
        prev[node] = None
    best[start] = 0

    heap = [(0, start)]  # priority queue of (cost_so_far, node)
    while heap:
        cost_so_far, node = heapq.heappop(heap)
        if cost_so_far > best[node]:
            continue  # stale entry: a cheaper route to node was already found (AI-generated)
        if node == goal:
            break
        for neighbor, edge in adj[node]:
            new_cost = cost_so_far + weight_fn(graph, node, neighbor, edge)
            if new_cost < best[neighbor]:
                best[neighbor] = new_cost
                prev[neighbor] = node
                heapq.heappush(heap, (new_cost, neighbor))

    if best[goal] == float("inf"):
        raise ValueError("Goal is unreachable from start.")

    path = []
    node = goal
    while node is not None:
        path.append(node)
        node = prev[node]
    path.reverse()
    return (best[goal], path)


# --- single-criterion weight functions (steps 2-3) ---------------------------

def time_weight(graph, u, v, edge):
    return edge["time"]


def dist_weight(graph, u, v, edge):
    return edge["dist"]


# --- helpers shared by the combined weight functions -------------------------

def ratio(x, mx):
    """x / mx, or 0.0 when mx is 0 (an all-zero column must not divide by zero)."""
    if mx == 0:
        return 0.0
    return x / mx


def nodeCost(node):
    """Average of a node's risk factors (graph.json style: node["factors"])."""
    f = node["factors"]
    return sum(f.values()) / len(f)


def _checkWeights(*weights):
    """Raise ValueError unless every weight is >= 0 and they sum to 1. (AI-generated)"""
    if min(weights) < 0 or abs(sum(weights) - 1) > 1e-9:
        raise ValueError("Weights must be >= 0 and sum to 1")


# --- combined weight function with node cost (graph.json) --------------------

def makeCombined(graph, wT, wD, wR, wN):
    """Weight function mixing time, distance and node cost; each term divided by its max.

    The node cost is charged when ENTERING v. wR is accepted and validated but
    has no effect here; makeRed is the version that uses edge risk.
    """
    _checkWeights(wT, wD, wR, wN)

    edges = graph["edges"]
    tmax = max(e["time"] for e in edges)
    dmax = max(e["dist"] for e in edges)
    N = {n["id"]: nodeCost(n) for n in graph["nodes"]}
    nmax = max(N.values())

    def weight_fn(graph, u, v, edge):
        t = ratio(edge["time"], tmax)
        d = ratio(edge["dist"], dmax)
        n = ratio(N[v], nmax)  # node cost is charged on entering v
        return wT*t + wD*d + wN*n
    return weight_fn


# --- red-board model (graph_red.json) ----------------------------------------

def nodeScore(node, alphas):
    """a_j = sum of alpha_k * score_k over the factors named in alphas."""
    return sum(alphas[k] * node["scores"][k] for k in alphas)


def nodeScores(graph):
    """Return {node_id: a_j} for every node, using the graph's alphas. (AI-generated)"""
    alphas = graph["alphas"]
    return {n["id"]: nodeScore(n, alphas) for n in graph["nodes"]}


def makeRed(graph, wT, wD, wR):
    """Weight function mixing time, distance and edge risk; each term divided by its max.

    Edge risk is a_ij = (a_i + a_j) / 2, so the step cost is the same in both
    directions. The riskiest edge scores exactly 1.0.
    """
    alphas = graph["alphas"]
    if abs(sum(alphas.values()) - 1) > 1e-9:
        raise ValueError("Alphas must sum to 1")
    _checkWeights(wT, wD, wR)

    a = nodeScores(graph)

    edges = graph["edges"]
    tmax = max(e["time"] for e in edges)
    dmax = max(e["dist"] for e in edges)
    amax = max((a[e["u"]] + a[e["v"]]) / 2 for e in edges)

    def weight_fn(graph, u, v, edge):
        t = ratio(edge["time"], tmax)
        d = ratio(edge["dist"], dmax)
        r = ratio((a[u] + a[v]) / 2, amax)
        return wT*t + wD*d + wR*r
    return weight_fn


def riskyCount(path, scores, Q):
    """k(p): how many nodes on the path have a score >= Q. (AI-generated)

    Whiteboard IMG_4978: a node is "dangerous" when N_j >= Q, and
    k(p) = sum of 1(N_j >= Q) over the nodes j on the path.
    Every node on the path counts, the start and the goal included.

    path    list of node ids, e.g. the second item returned by dijkstra()
    scores  dict {node_id: risk score}, e.g. from nodeScores(graph)
    Q       threshold; a score exactly equal to Q counts as dangerous
    """
    return sum(1 for n in path if scores[n] >= Q)
