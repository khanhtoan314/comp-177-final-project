"""Draw graph.json as an SVG (stdlib only). Node positions mirror the whiteboard map.

Usage (from ~/qcar_routing/python):
    python3 viz.py                       # writes ../graph.svg
    python3 viz.py out.svg               # custom output file
    python3 viz.py out.svg 8 6 4         # highlight the path 8 -> 6 -> 4
"""

import os
import sys

from dijkstra import load_graph

HERE = os.path.dirname(os.path.abspath(__file__))
GRAPH_PATH = os.path.join(HERE, "..", "graph.json")

# Positions taken from the whiteboard photo (IMG_4947), keyed by node id (red label).
POS = {8: (495, 740), 6: (990, 740), 0: (740, 970), 4: (1220, 1070), 2: (990, 1380), 10: (375, 1190)}
RED, GREEN, GREY, HILITE = "#c0392b", "#1e8449", "#777777", "#2563eb"
R = 48
# Where the green (alt) label sits relative to the node centre; default is top-right.
# Node 0 has edges going up-left, up-right and down-right, so its label goes down-left.
ALT_OFFSET = {0: (-R - 22, R + 4)}
DEFAULT_ALT_OFFSET = (R + 6, -R + 12)


def build_svg(graph, path=()):
    on_path = {frozenset(p) for p in zip(path, path[1:])}
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="250 620 1250 880" '
           'font-family="sans-serif">',
           '<rect x="250" y="620" width="1250" height="880" fill="white"/>']
    for e in graph["edges"]:
        (x1, y1), (x2, y2) = POS[e["u"]], POS[e["v"]]
        hot = frozenset((e["u"], e["v"])) in on_path
        out.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
                   f'stroke="{HILITE if hot else GREY}" stroke-width="{9 if hot else 3}"/>')
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        out.append(f'<text x="{mx}" y="{my - 8}" font-size="24" text-anchor="middle" '
                   f'fill="#333" stroke="white" stroke-width="6" paint-order="stroke">'
                   f't={e["time"]} d={e["dist"]}</text>')
    for n in graph["nodes"]:
        x, y = POS[n["id"]]
        hot = n["id"] in path
        out.append(f'<circle cx="{x}" cy="{y}" r="{R}" fill="white" '
                   f'stroke="{HILITE if hot else "#333"}" stroke-width="{7 if hot else 3}"/>')
        out.append(f'<text x="{x}" y="{y + 9}" font-size="30" text-anchor="middle" '
                   f'font-weight="bold" fill="{RED}">{n["id"]}</text>')
        dx, dy = ALT_OFFSET.get(n["id"], DEFAULT_ALT_OFFSET)
        out.append(f'<text x="{x + dx}" y="{y + dy}" font-size="28" fill="{GREEN}" '
                   f'stroke="white" stroke-width="6" paint-order="stroke">{n["alt_id"]}</text>')
    out.append("</svg>")
    return "\n".join(out)


if __name__ == "__main__":
    out_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "graph.svg")
    path = [int(a) for a in sys.argv[2:]]
    with open(out_file, "w") as f:
        f.write(build_svg(load_graph(GRAPH_PATH), path))
    print(f"wrote {os.path.abspath(out_file)}")
