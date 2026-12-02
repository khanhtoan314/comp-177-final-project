"""Risk-weight sweep: how the chosen route changes as wR goes from 0 to 1.

AI-generated at the author's request (the professor allows AI use). It only
CALLS dijkstra.py; it does not change it. Time and distance share the rest of
the weight equally: wT = wD = (1 - wR) / 2. Default data is graph_demo.json,
which is INVENTED demo data, and every output says so.

Usage (from python/):
    python3 sweep.py                          # 8 -> 4 on ../graph_demo.json
    python3 sweep.py 8 4 ../graph_red.json
Writes:
    ../docs/demo/tables/sweep_<s>-<g>.csv
    ../docs/demo/charts/sweep_<s>-<g>.{svg,png}   (PNG only if rsvg-convert exists)
"""

import csv
import os
import shutil
import subprocess
import sys

from dijkstra import load_red_graph, dijkstra, makeRed, nodeScores, riskyCount
from demo import edge_of, Q

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "demo")
STEPS = [i / 10 for i in range(11)]

# (key, label, colour, dash). Dashes differ so the lines survive grayscale printing.
SERIES = [
    ("time", "Total time",       "#1f77b4", ""),
    ("dist", "Total distance",   "#e67e22", "10 5"),
    ("risk", "Total edge risk",  "#8e44ad", "3 4"),
    ("k",    "Risky nodes k(p)", "#2e8b57", "16 4 3 4"),
]


def sweep(graph, start, goal):
    score = nodeScores(graph)
    rows = []
    for wR in STEPS:
        w = (1 - wR) / 2
        _, path = dijkstra(graph, start, goal, makeRed(graph, w, w, wR))
        legs = [edge_of(graph, a, b) for a, b in zip(path, path[1:])]
        rows.append({
            "wR": wR, "path": path,
            "time": sum(e["time"] for e in legs),
            "dist": sum(e["dist"] for e in legs),
            # the quantity the optimizer sees: sum of (a_i + a_j) / 2 over edges
            "risk": sum((score[a] + score[b]) / 2 for a, b in zip(path, path[1:])),
            "k": riskyCount(path, score, Q),
        })
    return rows


def chart_svg(rows, banner, start, goal):
    W, H, left, top, pw, ph = 1000, 620, 80, 100, 880, 360
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" font-family="sans-serif">',
           f'<rect width="{W}" height="{H}" fill="white"/>',
           f'<text x="20" y="30" font-size="20" fill="#c0392b" font-weight="bold">{banner}</text>',
           f'<text x="20" y="58" font-size="16" fill="#222">Node {start} to {goal}. '
           f'x = risk weight wR (time and distance split the rest equally). '
           f'y = % of the largest value over the sweep.</text>']
    for p in (0, 25, 50, 75, 100):
        y = top + ph * (1 - p / 100)
        out.append(f'<line x1="{left}" y1="{y:.0f}" x2="{left+pw}" y2="{y:.0f}" stroke="#e3e3e3"/>')
        out.append(f'<text x="{left-8}" y="{y+5:.0f}" font-size="13" text-anchor="end" fill="#444">{p}%</text>')
    for wR in STEPS:
        x = left + pw * wR
        out.append(f'<text x="{x:.0f}" y="{top+ph+22}" font-size="13" text-anchor="middle" fill="#444">{wR:.1f}</text>')
    out.append(f'<text x="{left+pw/2}" y="{top+ph+48}" font-size="15" text-anchor="middle" '
               f'font-weight="bold" fill="#111">risk weight wR</text>')
    for key, label, colour, dash in SERIES:
        mx = max(r[key] for r in rows)
        pts = [(left + pw * r["wR"], top + ph * (1 - (r[key] / mx if mx else 0))) for r in rows]
        d = " ".join(f"{x:.0f},{y:.0f}" for x, y in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<polyline points="{d}" fill="none" stroke="{colour}" stroke-width="3"{da}/>')
        for x, y in pts:
            out.append(f'<circle cx="{x:.0f}" cy="{y:.0f}" r="4" fill="{colour}"/>')
    for i, (key, label, colour, dash) in enumerate(SERIES):
        x = left + i * 225
        da = f' stroke-dasharray="{dash}"' if dash else ""
        out.append(f'<line x1="{x}" y1="{H-30}" x2="{x+44}" y2="{H-30}" stroke="{colour}" '
                   f'stroke-width="3"{da}/>')
        out.append(f'<text x="{x+52}" y="{H-25}" font-size="14" fill="#222">{label}</text>')
    out.append("</svg>")
    return "\n".join(out)


def main():
    start = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    goal = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    gpath = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "..", "graph_demo.json")
    graph = load_red_graph(gpath)
    banner = ("DEMO - INVENTED SCORES, NOT MEASURED DATA"
              if "demo" in gpath or "red" in gpath else "SCORES: see source file")
    rows = sweep(graph, start, goal)

    tag = f"{start}-{goal}"
    for sub in ("tables", "charts"):
        os.makedirs(os.path.join(OUT, sub), exist_ok=True)
    with open(os.path.join(OUT, "tables", f"sweep_{tag}.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["wR", "wT", "wD", "route", "time", "dist", "total_edge_risk", "k"])
        for r in rows:
            w.writerow([f'{r["wR"]:.1f}', f'{(1-r["wR"])/2:.2f}', f'{(1-r["wR"])/2:.2f}',
                        "-".join(map(str, r["path"])), r["time"], r["dist"],
                        f'{r["risk"]:.3f}', r["k"]])
    base = os.path.join(OUT, "charts", f"sweep_{tag}")
    with open(base + ".svg", "w") as f:
        f.write(chart_svg(rows, banner, start, goal))
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-w", "1600", base + ".svg", "-o", base + ".png"], check=True)
    for r in rows:
        print(f'wR={r["wR"]:.1f} {str(r["path"]):18} t={r["time"]:>2} d={r["dist"]:>2} '
              f'risk={r["risk"]:.3f} k={r["k"]}')
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
