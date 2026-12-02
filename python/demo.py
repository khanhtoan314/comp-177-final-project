"""Demonstration report: routes per strategy on the graph, plus a column chart.

AI-generated at the author's request (the professor allows AI use). It only
CALLS dijkstra.py; it does not change it. Default data is graph_demo.json,
which is INVENTED demo data, and every output says so.

Usage (from python/):
    python3 demo.py                    # 8 -> 4 on ../graph_demo.json
    python3 demo.py 8 4 ../graph_red.json
Writes, tagged with the start-goal pair so runs can be compared side by side:
    ../docs/demo/diagrams/routes_<s>-<g>.{svg,png}          all strategies overlaid
    ../docs/demo/diagrams/routes_<s>-<g>_<n>-of-<m>.{svg,png}  one per distinct route
    ../docs/demo/charts/chart_<s>-<g>.{svg,png}
    ../docs/demo/report_<s>-<g>.html
(PNGs only if rsvg-convert exists.)
"""

import os
import shutil
import subprocess
import sys

from dijkstra import (load_red_graph, dijkstra, time_weight, dist_weight,
                      makeRed, nodeScores, riskyCount)
from viz import POS, R

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "demo")
Q = 0.5  # DEMO threshold for k(p); the real Q is not set yet

# (label, colour, weight builder). Colours are distinct in hue and in lightness.
STRATEGIES = [
    ("Fastest (time only)",   "#1f77b4", lambda g: time_weight),
    ("Shortest (dist only)",  "#e67e22", lambda g: dist_weight),
    ("Balanced 40/30/30",     "#2e8b57", lambda g: makeRed(g, 0.4, 0.3, 0.3)),
    ("Safety-first 10/10/80", "#8e44ad", lambda g: makeRed(g, 0.1, 0.1, 0.8)),
]


def edge_of(graph, a, b):
    for e in graph["edges"]:
        if {e["u"], e["v"]} == {a, b}:
            return e
    raise KeyError((a, b))


def evaluate(graph, start, goal):
    """Run every strategy; return rows with the route and four raw metrics."""
    score = nodeScores(graph)
    rows = []
    for label, colour, build in STRATEGIES:
        _, path = dijkstra(graph, start, goal, build(graph))
        legs = [edge_of(graph, a, b) for a, b in zip(path, path[1:])]
        rows.append({
            "label": label, "colour": colour, "path": path,
            "time": sum(e["time"] for e in legs),
            "dist": sum(e["dist"] for e in legs),
            "risk": sum(score[n] for n in path) / len(path),  # mean node score
            "k": riskyCount(path, score, Q),
        })
    return rows


# --- routes picture ----------------------------------------------------------

def routes_svg(graph, rows, start, goal, banner):
    score = nodeScores(graph)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="250 560 1250 1080" '
           'font-family="sans-serif">',
           '<rect x="250" y="560" width="1250" height="1080" fill="white"/>',
           f'<text x="270" y="600" font-size="26" fill="#c0392b" font-weight="bold">{banner}</text>']
    for e in graph["edges"]:
        (x1, y1), (x2, y2) = POS[e["u"]], POS[e["v"]]
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#bbb" stroke-width="3"/>')
    # Each strategy is drawn as a parallel offset line so shared edges stay readable.
    for i, r in enumerate(rows):
        off = (i - (len(rows) - 1) / 2) * 13
        for a, b in zip(r["path"], r["path"][1:]):
            (x1, y1), (x2, y2) = POS[a], POS[b]
            dx, dy = x2 - x1, y2 - y1
            n = (dx * dx + dy * dy) ** 0.5
            ox, oy = -dy / n * off, dx / n * off
            out.append(f'<line x1="{x1+ox:.0f}" y1="{y1+oy:.0f}" x2="{x2+ox:.0f}" y2="{y2+oy:.0f}" '
                       f'stroke="{r["colour"]}" stroke-width="8" stroke-linecap="round"/>')
    for e in graph["edges"]:
        (x1, y1), (x2, y2) = POS[e["u"]], POS[e["v"]]
        out.append(f'<text x="{(x1+x2)/2:.0f}" y="{(y1+y2)/2 - 4:.0f}" font-size="22" '
                   f'text-anchor="middle" fill="#222" stroke="white" stroke-width="6" '
                   f'paint-order="stroke">t={e["time"]} d={e["dist"]}</text>')
    for n in graph["nodes"]:
        x, y = POS[n["id"]]
        s = score[n["id"]]
        fill = "#f5b7b1" if s >= Q else ("#fdebd0" if s >= Q * 0.5 else "#d5f5e3")
        ring = "#000" if n["id"] in (start, goal) else "#333"
        out.append(f'<circle cx="{x}" cy="{y}" r="{R}" fill="{fill}" stroke="{ring}" '
                   f'stroke-width="{7 if n["id"] in (start, goal) else 3}"/>')
        out.append(f'<text x="{x}" y="{y+8}" font-size="30" text-anchor="middle" '
                   f'font-weight="bold" fill="#111">{n["id"]}</text>')
        tag = "START" if n["id"] == start else ("GOAL" if n["id"] == goal else "")
        out.append(f'<text x="{x}" y="{y+R+26}" font-size="22" text-anchor="middle" fill="#222">'
                   f'a={s:.2f} {tag}</text>')
    # legend
    for i, r in enumerate(rows):
        y = 1440 + i * 32
        out.append(f'<line x1="270" y1="{y}" x2="330" y2="{y}" stroke="{r["colour"]}" stroke-width="8"/>')
        out.append(f'<text x="345" y="{y+7}" font-size="22" fill="#222">{r["label"]}: '
                   f'{" - ".join(map(str, r["path"]))}</text>')
    out.append(f'<text x="270" y="1620" font-size="20" fill="#222">Node fill: red a &gt;= Q={Q}, '
               f'orange a &gt;= Q/2, green below. a = node risk score (0..1).</text>')
    out.append("</svg>")
    return "\n".join(out)


# --- column chart ------------------------------------------------------------

METRICS = [("time", "Total time"), ("dist", "Total distance"),
           ("risk", "Mean node risk"), ("k", "Risky nodes k(p)")]


def chart_svg(rows, banner):
    W, H, left, top, plot_h = 1100, 640, 70, 90, 380
    group_w = (W - left - 30) / len(METRICS)
    bar_w = group_w / (len(rows) + 1.2)
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="20" y="30" font-size="20" fill="#c0392b" font-weight="bold">{banner}</text>',
           f'<text x="20" y="58" font-size="16" fill="#222">Each bar = value as % of the '
           f'largest value among the strategies for that metric (100% = worst route).</text>']
    for p in (0, 25, 50, 75, 100):
        y = top + plot_h * (1 - p / 100)
        out.append(f'<line x1="{left}" y1="{y:.0f}" x2="{W-20}" y2="{y:.0f}" stroke="#e3e3e3"/>')
        out.append(f'<text x="{left-8}" y="{y+5:.0f}" font-size="13" text-anchor="end" fill="#444">{p}%</text>')
    for gi, (key, name) in enumerate(METRICS):
        vals = [r[key] for r in rows]
        mx = max(vals)
        gx = left + gi * group_w + bar_w * 0.6
        for ri, r in enumerate(rows):
            pct = 100.0 * r[key] / mx if mx else 0.0
            h = plot_h * pct / 100
            x = gx + ri * bar_w
            out.append(f'<rect x="{x:.0f}" y="{top+plot_h-h:.0f}" width="{bar_w-4:.0f}" '
                       f'height="{h:.0f}" fill="{r["colour"]}"/>')
            raw = f'{r[key]:.2f}' if key == "risk" else f'{r[key]}'
            out.append(f'<text x="{x+(bar_w-4)/2:.0f}" y="{top+plot_h-h-6:.0f}" font-size="12" '
                       f'text-anchor="middle" fill="#111">{pct:.0f}%</text>')
            out.append(f'<text x="{x+(bar_w-4)/2:.0f}" y="{top+plot_h+16}" font-size="11" '
                       f'text-anchor="middle" fill="#444">{raw}</text>')
        out.append(f'<text x="{gx + len(rows)*bar_w/2 - 2:.0f}" y="{top+plot_h+42}" font-size="15" '
                   f'text-anchor="middle" font-weight="bold" fill="#111">{name}</text>')
    for i, r in enumerate(rows):
        x = left + i * 255
        out.append(f'<rect x="{x}" y="{H-42}" width="18" height="18" fill="{r["colour"]}"/>')
        out.append(f'<text x="{x+26}" y="{H-28}" font-size="14" fill="#222">{r["label"]}</text>')
    out.append("</svg>")
    return "\n".join(out)


def table_html(rows):
    head = "<tr><th>Strategy</th><th>Route</th><th>Time</th><th>Dist</th><th>Mean risk</th><th>k(p)</th></tr>"
    body = "".join(
        f'<tr><td><span style="color:{r["colour"]}">&#9632;</span> {r["label"]}</td>'
        f'<td>{" &rarr; ".join(map(str, r["path"]))}</td><td>{r["time"]}</td><td>{r["dist"]}</td>'
        f'<td>{r["risk"]:.2f}</td><td>{r["k"]}</td></tr>' for r in rows)
    return f"<table>{head}{body}</table>"


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    goal = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    gpath = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "graph_demo.json")
    graph = load_red_graph(gpath)
    banner = "DEMO - INVENTED SCORES, NOT MEASURED DATA" if "demo" in gpath or "red" in gpath else "SCORES: see source file"
    rows = evaluate(graph, start, goal)

    tag = f"{start}-{goal}"
    ddir, cdir = os.path.join(OUT, "diagrams"), os.path.join(OUT, "charts")
    os.makedirs(ddir, exist_ok=True)
    os.makedirs(cdir, exist_ok=True)
    rs, cs = routes_svg(graph, rows, start, goal, banner), chart_svg(rows, banner)
    targets = [(os.path.join(ddir, f"routes_{tag}"), rs), (os.path.join(cdir, f"chart_{tag}"), cs)]
    # One diagram per DISTINCT route; strategies that agree share a diagram.
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r["path"]), []).append(r)
    for i, grp in enumerate(groups.values(), 1):
        one = dict(grp[0], label=" / ".join(g["label"] for g in grp))
        targets.append((os.path.join(ddir, f"routes_{tag}_{i}-of-{len(groups)}"),
                        routes_svg(graph, [one], start, goal, banner)))
    for base, text in targets:
        with open(base + ".svg", "w") as f:
            f.write(text)
    html = ("<!doctype html><meta charset='utf-8'><title>QCar routing demo</title>"
            "<style>body{font-family:sans-serif;max-width:1100px;margin:20px auto;color:#222}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 10px}"
            "svg{width:100%;height:auto}</style>"
            f"<h2>QCar routing demo: node {start} to node {goal}</h2>"
            f"<p><b style='color:#c0392b'>{banner}.</b> Weights are (time/dist/risk). "
            f"Q = {Q} is a demo threshold.</p>{table_html(rows)}{rs}{cs}")
    with open(os.path.join(OUT, f"report_{tag}.html"), "w") as f:
        f.write(html)
    if shutil.which("rsvg-convert"):
        for base, _ in targets:
            subprocess.run(["rsvg-convert", "-w", "1600", base + ".svg", "-o", base + ".png"],
                           check=True)
    for r in rows:
        print(f'{r["label"]:24} {r["path"]}  t={r["time"]} d={r["dist"]} risk={r["risk"]:.2f} k={r["k"]}')
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
