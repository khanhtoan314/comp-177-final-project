"""Scale test: invented road-like graphs of 10, 15 and 20 nodes through the same pipeline.

AI-generated at the author's request (the professor allows AI use). It only
CALLS dijkstra.py; it does not change it. Everything here is INVENTED: random
node positions, edge lengths, speeds and risk scores (seeded, so repeatable).

For each size n it:
  1. builds a connected graph (each node joined to its 3 nearest neighbours,
     plus a minimum spanning tree so nothing is cut off) and saves
     ../graph_demo_n<n>.json
  2. runs the four demo strategies from the two farthest-apart nodes and
     checks each answer against an exhaustive branch-and-bound search
  3. writes one diagram per distinct route and one column chart
  4. repeats over random start/goal pairs for a summary table, so one pair
     is not an anecdote

Usage (from python/):
    python3 scale.py              # sizes 10 15 20
    python3 scale.py 10 15 20 30
"""

import csv
import math
import os
import random
import shutil
import subprocess
import sys

from dijkstra import load_red_graph, dijkstra, nodeScores
from demo import evaluate, chart_svg, STRATEGIES, Q

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, "..")
OUT = os.path.join(ROOT, "docs", "demo")
FACTORS = ["accident", "vandalism", "theft", "general"]
PAIRS = 40


# --- invented graph ----------------------------------------------------------

def make_graph(n, seed):
    rng = random.Random(seed)
    pts = []
    while len(pts) < n:  # keep nodes apart so the picture stays readable
        p = (rng.random(), rng.random())
        if all(math.dist(p, q) > 0.12 for q in pts):
            pts.append(p)

    pairs = set()
    for i in range(n):  # 3 nearest neighbours
        near = sorted((j for j in range(n) if j != i), key=lambda j: math.dist(pts[i], pts[j]))
        for j in near[:3]:
            pairs.add((min(i, j), max(i, j)))
    seen = {0}  # Prim minimum spanning tree guarantees one connected component
    while len(seen) < n:
        i, j = min(((i, j) for i in seen for j in range(n) if j not in seen),
                   key=lambda e: math.dist(pts[e[0]], pts[e[1]]))
        pairs.add((min(i, j), max(i, j)))
        seen.add(j)

    edges = []
    for i, j in sorted(pairs):
        dist = round(math.dist(pts[i], pts[j]) * 10, 1)
        speed = rng.uniform(0.8, 1.6)  # time is NOT just a multiple of dist
        edges.append({"u": i, "v": j, "time": round(dist * speed, 1), "dist": dist})

    hot = [(rng.random(), rng.random(), rng.uniform(0.5, 0.9)) for _ in range(3)]
    nodes = []
    for i, (x, y) in enumerate(pts):
        base = sum(a * math.exp(-((x - hx) ** 2 + (y - hy) ** 2) / 0.06) for hx, hy, a in hot)
        scores = {f: round(min(1.0, max(0.0, base + rng.uniform(-0.08, 0.12))), 2) for f in FACTORS}
        nodes.append({"id": i, "x": round(x, 3), "y": round(y, 3), "scores": scores})
    return {"_note": "DEMO DATA, INVENTED and seeded (scale.py). Not measured.",
            "alphas": {f: 0.25 for f in FACTORS}, "nodes": nodes, "edges": edges}


# --- exhaustive check --------------------------------------------------------

def exhaustive_cost(graph, start, goal, weight_fn):
    """Cheapest simple-path cost by depth-first search with pruning. Exact."""
    adj = {}
    for e in graph["edges"]:
        adj.setdefault(e["u"], []).append((e["v"], e))
        adj.setdefault(e["v"], []).append((e["u"], e))
    best = [float("inf")]

    def walk(node, cost, seen):
        if cost >= best[0]:
            return
        if node == goal:
            best[0] = cost
            return
        for nxt, e in adj[node]:
            if nxt not in seen:
                walk(nxt, cost + weight_fn(graph, node, nxt, e), seen | {nxt})
    walk(start, 0.0, {start})
    return best[0]


# --- drawing -----------------------------------------------------------------

def route_svg(graph, row, start, goal, banner):
    W, H, pad = 1000, 900, 70
    pos = {n["id"]: (pad + n["x"] * (W - 2 * pad), pad + 60 + n["y"] * (H - 2 * pad - 140))
           for n in graph["nodes"]}
    score = nodeScores(graph)
    on = {frozenset(p) for p in zip(row["path"], row["path"][1:])}
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="20" y="32" font-size="20" fill="#c0392b" font-weight="bold">{banner}</text>']
    for e in graph["edges"]:
        (x1, y1), (x2, y2) = pos[e["u"]], pos[e["v"]]
        hot = frozenset((e["u"], e["v"])) in on
        out.append(f'<line x1="{x1:.0f}" y1="{y1:.0f}" x2="{x2:.0f}" y2="{y2:.0f}" '
                   f'stroke="{row["colour"] if hot else "#c8c8c8"}" stroke-width="{8 if hot else 2}" '
                   f'stroke-linecap="round"/>')
    for n in graph["nodes"]:
        x, y = pos[n["id"]]
        s = score[n["id"]]
        fill = "#f5b7b1" if s >= Q else ("#fdebd0" if s >= Q * 0.5 else "#d5f5e3")
        big = n["id"] in (start, goal)
        out.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="17" fill="{fill}" stroke="#000" '
                   f'stroke-width="{5 if big else 1.5}"/>')
        out.append(f'<text x="{x:.0f}" y="{y+5:.0f}" font-size="14" text-anchor="middle" '
                   f'font-weight="bold" fill="#111">{n["id"]}</text>')
        if big:
            out.append(f'<text x="{x:.0f}" y="{y-24:.0f}" font-size="16" text-anchor="middle" '
                       f'fill="#111">{"START" if n["id"] == start else "GOAL"}</text>')
    out.append(f'<text x="20" y="{H-50}" font-size="18" fill="#222">{row["label"]}: '
               f'{" - ".join(map(str, row["path"]))}</text>')
    out.append(f'<text x="20" y="{H-22}" font-size="16" fill="#222">time {row["time"]:.1f}  '
               f'dist {row["dist"]:.1f}  mean risk {row["risk"]:.2f}  k(p) {row["k"]}  '
               f'(node fill: red a &gt;= Q={Q}, orange a &gt;= Q/2, green below)</text>')
    out.append("</svg>")
    return "\n".join(out)


def to_png(base):
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-w", "1600", base + ".svg", "-o", base + ".png"], check=True)


def write(base, text):
    with open(base + ".svg", "w") as f:
        f.write(text)
    to_png(base)


# --- one size ----------------------------------------------------------------

def run_size(n):
    import json
    raw = make_graph(n, 1000 + n)
    gpath = os.path.join(ROOT, f"graph_demo_n{n}.json")
    with open(gpath, "w") as f:
        json.dump(raw, f, indent=1)
    graph = load_red_graph(gpath)

    xy = {nd["id"]: (nd["x"], nd["y"]) for nd in graph["nodes"]}
    start, goal = max(((a, b) for a in xy for b in xy if a < b),
                      key=lambda p: math.dist(xy[p[0]], xy[p[1]]))
    rows = evaluate(graph, start, goal)

    ok = True
    for label, colour, build in STRATEGIES:
        fn = build(graph)
        cost, _ = dijkstra(graph, start, goal, fn)
        ok = ok and abs(cost - exhaustive_cost(graph, start, goal, fn)) < 1e-9

    banner = f"DEMO - INVENTED GRAPH AND SCORES, NOT MEASURED DATA (n={n})"
    tag = f"n{n}_{start}-{goal}"
    for sub in ("diagrams", "charts", "tables"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r["path"]), []).append(r)
    for i, grp in enumerate(groups.values(), 1):
        one = dict(grp[0], label=" / ".join(g["label"] for g in grp))
        write(os.path.join(OUT, "diagrams", f"routes_{tag}_{i}-of-{len(groups)}"),
              route_svg(graph, one, start, goal, banner))
    write(os.path.join(OUT, "charts", f"chart_{tag}"), chart_svg(rows, banner))

    # many pairs: how often does safety-first take a different road, and at what price
    ids = sorted(xy)
    rng = random.Random(7 + n)
    pairs = [(a, b) for a in ids for b in ids if a < b]
    rng.shuffle(pairs)
    differ, t_cost, r_save, k_fast, k_safe = 0, [], [], [], []
    used = pairs[:PAIRS]
    for a, b in used:
        r = evaluate(graph, a, b)
        fast, safe = r[0], r[3]
        differ += fast["path"] != safe["path"]
        t_cost.append(safe["time"] / fast["time"] - 1)
        r_save.append(1 - safe["risk"] / fast["risk"] if fast["risk"] else 0.0)
        k_fast.append(fast["k"])
        k_safe.append(safe["k"])
    mean = lambda v: sum(v) / len(v)
    return {"n": n, "edges": len(graph["edges"]), "start": start, "goal": goal,
            "routes": len(groups), "exhaustive_ok": ok, "pairs": len(used),
            "differ_pct": 100.0 * differ / len(used), "time_cost_pct": 100 * mean(t_cost),
            "risk_cut_pct": 100 * mean(r_save), "k_fast": mean(k_fast), "k_safe": mean(k_safe)}


def main():
    sizes = [int(a) for a in sys.argv[1:]] or [10, 15, 20]
    results = [run_size(n) for n in sizes]
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    path = os.path.join(OUT, "tables", "scale_summary.csv")
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["nodes", "edges", "diagram_pair", "distinct_routes", "matches_exhaustive",
                    "pairs_tested", "pct_pairs_safety_route_differs", "mean_time_cost_pct",
                    "mean_risk_cut_pct", "mean_k_fastest", "mean_k_safety"])
        for r in results:
            w.writerow([r["n"], r["edges"], f'{r["start"]}-{r["goal"]}', r["routes"],
                        r["exhaustive_ok"], r["pairs"], f'{r["differ_pct"]:.0f}',
                        f'{r["time_cost_pct"]:.1f}', f'{r["risk_cut_pct"]:.1f}',
                        f'{r["k_fast"]:.2f}', f'{r["k_safe"]:.2f}'])
            print(f'n={r["n"]:>3} edges={r["edges"]:>3} pair={r["start"]}-{r["goal"]} '
                  f'routes={r["routes"]} exhaustive_ok={r["exhaustive_ok"]} | over {r["pairs"]} pairs: '
                  f'safety route differs {r["differ_pct"]:.0f}%, time {r["time_cost_pct"]:+.1f}%, '
                  f'risk {-r["risk_cut_pct"]:+.1f}%, k {r["k_fast"]:.2f}->{r["k_safe"]:.2f}')
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
