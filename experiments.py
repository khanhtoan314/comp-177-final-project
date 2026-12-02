"""
experiments.py -- sweeps, plots, scenario table and network drawings for the report.

Uses network.py. Everything is saved into ./results/ :
  fig_failures.png         throughput vs number of failed nodes (0-5)
  fig_nodes.png            throughput and LSA overhead vs number of nodes
  fig_cycles.png           throughput vs cycles
  fig_packet_delay.png     throughput vs new-packet delay
  fig_networks.png         six random networks (like the sample's Fig. 3)
  fig_failure_sequence.png the Figure 5 network as 0, 1, 3, 5 random nodes fail
  table_scenarios.csv/.md  throughput (dynamic / static) for 18 parameter scenarios
  sweeps.csv               every number behind the plots

Run:  python experiments.py [--iterations 100] [--out results]
Needs: pip install networkx matplotlib
"""
import argparse
import csv
import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

import network as N

DYN, STA = "#257de0", "#f47230"          # series 1 (blue), series 2 (orange)
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e6e6e6", "#bbbbbb"
LABEL = {"dynamic": "Dynamic Dijkstra re-routing", "static": "Static routing (no re-route)"}
STYLE = {"dynamic": dict(color=DYN, linestyle="-", marker="o"),
         "static": dict(color=STA, linestyle="--", marker="s")}

BASE = dict(num_nodes=16, cycles=400, packet_delay=4, fail_count=3,
            topology="random", max_cost=5, seed=1)

plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                     "figure.facecolor": "white", "axes.facecolor": "white"})


# ------------------------------------------------------------------- helpers --
def sweep(key, values, iterations, **override):
    out = []
    for v in values:
        kw = dict(BASE)
        kw.update(override)
        kw[key] = v
        out.append(N.runSim(iterations=iterations, quiet=True, **kw))
    return out


def style_axes(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_modes(ax, xs, res, title, xlabel, ylabel="Packets delivered per network"):
    ends = {}
    for mode in N.MODES:
        y = [r[mode]["delivered"] for r in res]
        ax.plot(xs, y, linewidth=2, markersize=5, label=LABEL[mode], **STYLE[mode])
        ends[mode] = y[-1]
    span = (xs[-1] - xs[0]) or 1
    ax.set_xlim(xs[0] - 0.03 * span, xs[-1] + 0.30 * span)
    upper = max(ends, key=ends.get)
    for mode in N.MODES:                      # direct labels, kept apart
        ax.annotate("Dynamic" if mode == "dynamic" else "Static",
                    xy=(xs[-1], ends[mode]), xytext=(7, 0), textcoords="offset points",
                    va="bottom" if mode == upper else "top", fontsize=9, color=INK)
    ax.set_title(title, loc="left", fontsize=11)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    style_axes(ax)


def finish(fig, path, legend=True):
    if legend:
        h, l = fig.axes[0].get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=9)
        fig.tight_layout(rect=[0, 0.07, 1, 1])
    else:
        fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print("saved", path)


def table_print(title, xs, res, xname):
    print(f"\n{title}")
    print(f"{xname:>10} {'dynamic':>9} {'static':>9} {'gain (paired +/- SE)':>22} "
          f"{'deliv.dyn':>10} {'LSAs':>7}")
    for x, r in zip(xs, res):
        d, s = r["dynamic"], r["static"]
        print(f"{x:>10} {d['delivered']:9.1f} {s['delivered']:9.1f} "
              f"{r['paired_gain']:+10.1f} +/- {r['paired_gain_se']:<6.1f} "
              f"{d['delivery_ratio']:10.3f} {d['lsa_msgs']:7.1f}")


def rows_for_csv(name, xs, res):
    for x, r in zip(xs, res):
        for m in N.MODES:
            yield dict(sweep=name, value=x, routing=m,
                       throughput=round(r[m]["delivered"], 2),
                       throughput_se=round(r[m]["throughput_se"], 2),
                       dynamic_gain_paired=round(r["paired_gain"], 2),
                       dynamic_gain_paired_se=round(r["paired_gain_se"], 2),
                       delivery_ratio=round(r[m]["delivery_ratio"], 4),
                       lsa_messages=round(r[m]["lsa_msgs"], 1),
                       avg_latency=round(r[m]["avg_latency"], 2))


# ------------------------------------------------------------------ experiments --
def exp_failures(it, out, csv_rows):
    ks = list(range(0, N.MAX_FAILS + 1))
    rnd = sweep("fail_count", ks, it)
    # Figure 5 is tree-like with few cut nodes, so at a packet every 4 cycles it is
    # already saturated with ZERO failures and failures only relieve congestion.
    # A packet every 8 cycles keeps it under capacity so the failure effect shows.
    fig_net = sweep("fail_count", ks, it, topology="figure", packet_delay=8)
    table_print("Throughput vs failed nodes (16-node random networks, packet every 4)",
                ks, rnd, "failed")
    table_print("Throughput vs failed nodes (Figure 5 network, packet every 8)",
                ks, fig_net, "failed")
    csv_rows += list(rows_for_csv("failures_random16_delay4", ks, rnd))
    csv_rows += list(rows_for_csv("failures_figure5_delay8", ks, fig_net))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2), sharey=False)
    xl = "Nodes that fail (random, one after another)"
    plot_modes(ax[0], ks, rnd, "16-node random networks (packet every 4 cycles)", xl)
    plot_modes(ax[1], ks, fig_net, "Figure 5 network (packet every 8 cycles)", xl)
    finish(fig, os.path.join(out, "fig_failures.png"))


def exp_nodes(it, out, csv_rows):
    xs = list(range(5, 45, 5))
    res = sweep("num_nodes", xs, it)
    table_print("Throughput vs number of nodes", xs, res, "nodes")
    csv_rows += list(rows_for_csv("nodes", xs, res))
    fig, ax = plt.subplots(1, 2, figsize=(10, 4.2))
    plot_modes(ax[0], xs, res, "Throughput vs number of nodes", "Nodes in the network")
    y = [r["dynamic"]["lsa_msgs"] for r in res]
    ax[1].plot(xs, y, linewidth=2, markersize=5, **STYLE["dynamic"])
    ax[1].set_title("Routing overhead: LSA messages sent (dynamic)", loc="left", fontsize=11)
    ax[1].set_xlabel("Nodes in the network")
    ax[1].set_ylabel("LSA messages per network")
    style_axes(ax[1])
    fig.axes[0].get_legend_handles_labels()
    finish(fig, os.path.join(out, "fig_nodes.png"))


def exp_cycles(it, out, csv_rows):
    xs = [100, 200, 300, 400, 600, 800, 1000]
    res = sweep("cycles", xs, it)
    table_print("Throughput vs cycles", xs, res, "cycles")
    csv_rows += list(rows_for_csv("cycles", xs, res))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    plot_modes(ax, xs, res, "Throughput vs cycles per simulation", "Cycles per simulation")
    finish(fig, os.path.join(out, "fig_cycles.png"))


def exp_delay(it, out, csv_rows):
    xs = [1, 2, 3, 4, 6, 8, 10, 12]
    res = sweep("packet_delay", xs, it)
    table_print("Throughput vs new packet delay", xs, res, "delay")
    csv_rows += list(rows_for_csv("packet_delay", xs, res))
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    plot_modes(ax, xs, res, "Throughput vs new packet delay", "New packet delay (cycles between new packets)")
    finish(fig, os.path.join(out, "fig_packet_delay.png"))


# ---------------------------------------------------------------- scenario table --
def scenario_table(out):
    header = ["# of Nodes", "Cycles", "New Packet Delay", "Node Failures", "Iterations",
              "Throughput (dynamic / static)", "Notes"]
    rows = []
    for nodes in (10, 30):
        scenarios = [
            ({}, "Default"),
            ({"fail_count": 1}, "Fewer failures"),
            ({"fail_count": 5}, "More failures"),
            ({"cycles": 200}, "Lower cycles"),
            ({"cycles": 800}, "Higher cycles"),
            ({"packet_delay": 1}, "Lower new packet delay"),
            ({"packet_delay": 8}, "Higher new packet delay"),
            ({"iterations": 5}, "Lower iterations"),
            ({"iterations": 50}, "Higher iterations"),
        ]
        for change, note in scenarios:
            kw = dict(BASE, num_nodes=nodes, iterations=10)
            kw.update(change)
            r = N.runSim(quiet=True, **kw)
            rows.append([nodes, kw["cycles"], kw["packet_delay"], kw["fail_count"],
                         kw["iterations"],
                         f"{r['dynamic']['delivered']:.1f} / {r['static']['delivered']:.1f}",
                         note])
    with open(os.path.join(out, "table_scenarios.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    with open(os.path.join(out, "table_scenarios.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    print("\nScenario table (defaults: cycles 400, delay 4, failures 3, iterations 10)")
    print("\n".join(md))


# ------------------------------------------------------------------- drawings --
def _draw(ax, G, pos, dead=(), edge_labels=None, font=9, node_size=420):
    dead = set(dead)
    live = [n for n in G if n not in dead]
    live_edges = [e for e in G.edges if e[0] not in dead and e[1] not in dead]
    dead_edges = [e for e in G.edges if e[0] in dead or e[1] in dead]
    nx.draw_networkx_edges(G, pos, edgelist=live_edges, ax=ax, edge_color="#888888", width=1.3)
    nx.draw_networkx_edges(G, pos, edgelist=dead_edges, ax=ax, edge_color="#cccccc",
                           width=1.0, style="dashed")
    nx.draw_networkx_nodes(G, pos, nodelist=live, ax=ax, node_color="white",
                           edgecolors=DYN, linewidths=1.6, node_size=node_size)
    if dead:
        nx.draw_networkx_nodes(G, pos, nodelist=list(dead), ax=ax, node_color="#fbe3e3",
                               edgecolors="#ec4647", linewidths=1.6, node_size=node_size)
        nx.draw_networkx_nodes(G, pos, nodelist=list(dead), ax=ax, node_color="#ec4647",
                               node_shape="x", node_size=node_size * 0.35, linewidths=1.8)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=font, font_color=INK)
    if edge_labels:
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax, font_size=7,
                                     font_color=INK2, bbox=dict(fc="white", ec="none", pad=0.4))
    ax.set_axis_off()


def _graph(cost):
    G = nx.Graph()
    for (u, v), c in cost.items():
        if u < v:
            G.add_edge(u, v, cost=c)
    return G


def draw_random_networks(out):
    fig, axes = plt.subplots(2, 3, figsize=(11, 7))
    for i, ax in enumerate(axes.flat):
        rng = random.Random(40 + i)
        n = [6, 7, 8, 8, 9, 10][i]
        _, cost = N.random_network(n, rng, 9)
        G = _graph(cost)
        pos = nx.kamada_kawai_layout(G)
        _draw(ax, G, pos, edge_labels={(u, v): d["cost"] for u, v, d in G.edges(data=True)})
        ax.set_title(f"Network {i + 1}: {n} nodes, {G.number_of_edges()} links", loc="left",
                     fontsize=10)
    fig.tight_layout()
    p = os.path.join(out, "fig_networks.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("saved", p)


def draw_failure_sequence(out):
    rng = random.Random(7)
    nodes, cost = N.figure_network(rng, 5)
    fails = N.make_failures(nodes, 5, 400, rng)
    G = _graph(cost)
    pos = nx.kamada_kawai_layout(G)
    stages = [0, 1, 3, 5]
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.8))
    for ax, k in zip(axes, stages):
        dead = [n for _, n in fails[:k]]
        _draw(ax, G, pos, dead=dead, font=8, node_size=300)
        ax.set_title("Healthy network" if k == 0 else
                     f"{k} node{'s' if k > 1 else ''} down: {', '.join(sorted(dead))}",
                     loc="left", fontsize=10)
    fig.tight_layout()
    p = os.path.join(out, "fig_failure_sequence.png")
    fig.savefig(p, dpi=200)
    plt.close(fig)
    print("saved", p)
    print("failure order:", ", ".join(f"{n}@cycle {t}" for t, n in fails))


# ------------------------------------------------------------------------ main --
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iterations", type=int, default=100)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    draw_random_networks(a.out)
    draw_failure_sequence(a.out)
    exp_failures(a.iterations, a.out, rows)
    exp_nodes(a.iterations, a.out, rows)
    exp_cycles(a.iterations, a.out, rows)
    exp_delay(a.iterations, a.out, rows)
    scenario_table(a.out)
    with open(os.path.join(a.out, "sweeps.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nsaved", os.path.join(a.out, "sweeps.csv"))


if __name__ == "__main__":
    main()
