"""
network.py -- dynamic routing (Dijkstra link-state) in a faulty network.

What it simulates
  * A network of nodes joined by links with random costs. Link cost = the number
    of cycles a packet needs to cross that link (its transmission delay).
  * Time moves in cycles. Every `packet_delay` cycles each live node creates a
    packet for a random destination it can still reach. A node sends one packet
    per cycle from the front of its queue.
  * Random node failures: `fail_count` randomly chosen nodes die at random
    cycles, one after another (1st failure, then 2nd, ... up to 5). A dead node
    drops everything it holds and everything that arrives at it.
  * Routing, two modes run on identical networks and failures (paired):
      dynamic : link-state. A node that sees a neighbor die floods a new link
                announcement (LSA); every node runs its own Dijkstra on what it
                knows, so routes adapt around failed nodes.
      static  : routing tables are built once and never change (baseline that
                shows what dynamic re-routing buys you).

Main metric: THROUGHPUT = packets that reach their final destination.

Assumption: a node notices a dead neighbor instantly (no heartbeat delay), and
LSAs travel one hop per cycle.

Run (examples):
    python network.py
    python network.py --iterations 50 --nodes 20 --cycles 600 --fail-count 5
    python network.py --print-tables          # routing table before/after a failure
    python network.py --selfcheck
or from Python:
    python3 -c 'import network; network.runSim(iterations=10, num_nodes=16,
                cycles=400, packet_delay=4, fail_count=3)'
"""
import argparse
import heapq
import random
import statistics
from collections import defaultdict, deque

# Figure 5 topology (letters read left-to-right from the assignment figure).
FIGURE_EDGES = [
    ("A", "B"), ("B", "C"), ("B", "E"), ("C", "D"), ("D", "G"), ("D", "E"),
    ("E", "F"), ("E", "H"), ("H", "I"), ("F", "I"), ("F", "J"), ("J", "K"),
    ("K", "L"), ("K", "O"), ("L", "M"), ("L", "N"), ("L", "O"), ("L", "P"),
    ("M", "N"), ("N", "P"), ("O", "P"),
]
TTL = 64             # max hops before a packet is discarded (guards routing loops)
MAX_FAILS = 5        # the project's upper limit on simultaneous node failures
MODES = ("dynamic", "static")
MODE_LABEL = {
    "dynamic": "dynamic Dijkstra re-routing",
    "static": "static routing (no re-route)",
}


# ------------------------------------------------------------------ Dijkstra --
def dijkstra(adj, src):
    """adj: {node: {neighbor: cost}}.  Returns (dist, first_hop).
    first_hop[d] = neighbor of src to send to in order to reach d."""
    dist = {src: 0}
    first = {src: src}
    done = set()
    heap = [(0, src)]
    while heap:
        d, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        for v in sorted(adj.get(u, ())):
            nd = d + adj[u][v]
            if v not in dist or nd < dist[v]:
                dist[v] = nd
                first[v] = v if u == src else first[u]
                heapq.heappush(heap, (nd, v))
    return dist, first


# ------------------------------------------------------------ network builders --
def figure_network(rng, max_cost=5):
    """The 16-node Figure 5 topology with random link costs."""
    nodes = sorted({n for e in FIGURE_EDGES for n in e})
    cost = {}
    for u, v in FIGURE_EDGES:
        cost[(u, v)] = cost[(v, u)] = rng.randint(1, max_cost)
    return nodes, cost


def random_network(n, rng, max_cost=5, extra=None):
    """Connected random network, every node has at least 2 links (a random ring
    plus `extra` additional random links, default n//2), random link costs."""
    if n < 3:
        raise ValueError("need at least 3 nodes")
    nodes = list(range(n))
    ring = nodes[:]
    rng.shuffle(ring)
    edges = {frozenset((ring[i], ring[(i + 1) % n])) for i in range(n)}
    want = min(len(edges) + (n // 2 if extra is None else extra), n * (n - 1) // 2)
    while len(edges) < want:
        edges.add(frozenset(rng.sample(nodes, 2)))
    cost = {}
    for e in sorted(edges, key=sorted):
        u, v = sorted(e)
        cost[(u, v)] = cost[(v, u)] = rng.randint(1, max_cost)
    return nodes, cost


def build_network(topology, num_nodes, rng, max_cost):
    if topology == "figure":
        return figure_network(rng, max_cost)
    return random_network(num_nodes, rng, max_cost)


def alive_adj(cost, alive):
    adj = {n: {} for n in alive}
    for (u, v), c in cost.items():
        if u in alive and v in alive:
            adj[u][v] = c
    return adj


def components(adj):
    comp, cid = {}, 0
    for n in sorted(adj):
        if n in comp:
            continue
        stack = [n]
        while stack:
            u = stack.pop()
            if u not in comp:
                comp[u] = cid
                stack.extend(adj[u])
        cid += 1
    return comp


def make_failures(nodes, k, cycles, rng):
    """k distinct random nodes failing one after another at distinct random
    cycles, kept inside the middle 60% of the run so there is time before and
    after. Returns [(cycle, node), ...] sorted by cycle."""
    k = max(0, min(k, MAX_FAILS, len(nodes) - 2))
    lo, hi = cycles // 5, (cycles * 4) // 5
    k = min(k, hi - lo)
    if k == 0:
        return []
    victims = rng.sample(sorted(nodes), k)
    times = sorted(rng.sample(range(lo, hi), k))
    return list(zip(times, victims))


# ----------------------------------------------------------------- link state --
class LinkState:
    """Every node keeps a link-state database (LSDB). An LSA says 'here are my
    alive neighbors and their costs'. A link is believed only if BOTH ends
    advertise it, so a dead node's stale LSA cannot keep its links alive."""

    def __init__(self, nodes, cost):
        self.nodes = list(nodes)
        self.cost = cost
        full = alive_adj(cost, set(nodes))
        lsa0 = {n: (0, dict(full[n])) for n in nodes}
        self.lsdb = {n: dict(lsa0) for n in nodes}
        self.outbox = {n: [] for n in nodes}
        self.table, self.dist = {}, {}
        for n in nodes:
            self.recompute(n)

    def view(self, n):
        db = self.lsdb[n]
        adj = {o: {} for o in db}
        for u, (_, nbrs) in db.items():
            for v, c in nbrs.items():
                if v in db and u in db[v][1]:
                    adj[u][v] = c
        return adj

    def recompute(self, n):
        self.dist[n], self.table[n] = dijkstra(self.view(n), n)

    def detect(self, alive, adj):
        """Nodes whose alive-neighbor set changed issue a new LSA."""
        issued = 0
        for n in sorted(alive):
            seq, old = self.lsdb[n][n]
            now = dict(adj[n])
            if now != old:
                lsa = (seq + 1, now)
                self.lsdb[n][n] = lsa
                self.outbox[n].append((n, lsa, None))
                self.recompute(n)
                issued += 1
        return issued

    def pending(self):
        return any(self.outbox[n] for n in self.outbox)

    def round(self, alive, adj):
        """One flooding step (one hop). Returns number of LSA transmissions."""
        sent, msgs = [], 0
        for n in sorted(alive):
            for origin, lsa, src in self.outbox[n]:
                for v in sorted(adj[n]):
                    if v != src:
                        sent.append((v, origin, lsa, n))
                        msgs += 1
            self.outbox[n] = []
        changed = set()
        for v, origin, lsa, frm in sent:
            have = self.lsdb[v].get(origin)
            if have is None or lsa[0] > have[0]:
                self.lsdb[v][origin] = lsa
                self.outbox[v].append((origin, lsa, frm))
                changed.add(v)
        for v in changed:
            self.recompute(v)
        return msgs


# ----------------------------------------------------------------- simulation --
def simulate(nodes, cost, cycles, packet_delay, failures, routing, seed):
    """One individual network simulation. Returns a dict of counters."""
    dynamic = routing == "dynamic"
    rng = random.Random(seed)
    alive = set(nodes)
    order = sorted(nodes)
    adj = alive_adj(cost, alive)
    ls = LinkState(nodes, cost)
    queues = {n: deque() for n in nodes}
    inflight = defaultdict(list)             # arrival cycle -> [(node, dst, born, hops)]

    def refresh():
        comp = components(adj)
        return {n: [d for d in order if d in alive and d != n and comp[d] == comp[n]]
                for n in order if n in alive}

    dests = refresh()
    st = dict(generated=0, delivered=0, no_route=0, next_hop_down=0,
              node_failed=0, ttl=0, lsa_msgs=0)
    latency, hops_total = 0, 0
    fi = 0
    for t in range(cycles):
        # 1. node failures scheduled for this cycle
        while fi < len(failures) and failures[fi][0] == t:
            dead = failures[fi][1]
            fi += 1
            alive.discard(dead)
            st["node_failed"] += len(queues[dead])
            queues[dead].clear()
            adj = alive_adj(cost, alive)
            dests = refresh()
            if dynamic:
                ls.detect(alive, adj)
        # 2. link-state flooding (one hop per cycle)
        if dynamic and ls.pending():
            st["lsa_msgs"] += ls.round(alive, adj)
        # 3. packets arriving this cycle
        for v, dst, born, hops in inflight.pop(t, ()):
            if v not in alive:
                st["node_failed"] += 1
            elif v == dst:
                st["delivered"] += 1
                latency += t - born
                hops_total += hops
            elif hops >= TTL:
                st["ttl"] += 1
            else:
                queues[v].append((dst, born, hops))
        # 4. packet generation
        if t % packet_delay == 0:
            for n in order:
                if n in alive and dests[n]:
                    queues[n].append((rng.choice(dests[n]), t, 0))
                    st["generated"] += 1
        # 5. each live node sends the packet at the front of its queue
        for n in order:
            if n not in alive or not queues[n]:
                continue
            dst, born, hops = queues[n].popleft()
            nxt = ls.table[n].get(dst)
            if nxt is None:
                st["no_route"] += 1
            elif nxt not in alive:
                st["next_hop_down"] += 1
            else:
                inflight[t + cost[(n, nxt)]].append((nxt, dst, born, hops + 1))

    st["unfinished"] = (sum(len(queues[n]) for n in alive)
                        + sum(len(v) for v in inflight.values()))
    d = st["delivered"]
    st["avg_latency"] = latency / d if d else 0.0
    st["avg_hops"] = hops_total / d if d else 0.0
    st["dropped"] = st["no_route"] + st["next_hop_down"] + st["node_failed"] + st["ttl"]
    return st


# --------------------------------------------------------------------- runSim --
SUMMARY_KEYS = ["generated", "delivered", "dropped", "no_route", "next_hop_down",
                "node_failed", "ttl", "lsa_msgs", "avg_latency", "avg_hops"]


def runSim(iterations=10, num_nodes=16, cycles=400, packet_delay=4, fail_count=3,
           topology="random", max_cost=5, seed=1, print_tables=False, quiet=False):
    """Simulate `iterations` random networks and average the results.
    Both routing modes see exactly the same networks, failures and traffic.

    Returns {mode: {key: mean, ..., 'throughput_se': ..., 'raw': [per-iteration
    throughput]}}."""
    runs = {m: [] for m in MODES}
    for i in range(iterations):
        s = seed * 1_000_003 + i
        rng = random.Random(s)
        nodes, cost = build_network(topology, num_nodes, rng, max_cost)
        failures = make_failures(nodes, fail_count, cycles, rng)
        for m in MODES:
            runs[m].append(simulate(nodes, cost, cycles, packet_delay, failures, m, s))
    out = {}
    for m in MODES:
        r = runs[m]
        out[m] = {k: statistics.mean(x[k] for x in r) for k in SUMMARY_KEYS}
        raw = [x["delivered"] for x in r]
        out[m]["raw"] = raw
        out[m]["throughput_se"] = (statistics.stdev(raw) / len(raw) ** 0.5
                                   if len(raw) > 1 else 0.0)
        out[m]["delivery_ratio"] = out[m]["delivered"] / max(out[m]["generated"], 1)
    # both modes saw the same network and traffic, so compare them pairwise
    diffs = [a - b for a, b in zip(out["dynamic"]["raw"], out["static"]["raw"])]
    out["paired_gain"] = statistics.mean(diffs)
    out["paired_gain_se"] = (statistics.stdev(diffs) / len(diffs) ** 0.5
                             if len(diffs) > 1 else 0.0)

    if not quiet:
        net = "Figure 5 network" if topology == "figure" else f"{num_nodes}-node random networks"
        print(f"{iterations} iterations on {net}, {cycles} cycles, new packet every "
              f"{packet_delay} cycles, {fail_count} random node failure(s), seed {seed}\n")
        for m in MODES:
            print(f"Average throughput using {MODE_LABEL[m]}: {out[m]['delivered']:.1f}")
        print()
        print(f"{'':30} {'dynamic':>10} {'static':>10}")
        rows = [("packets generated", "generated", "{:10.1f}"),
                ("packets delivered", "delivered", "{:10.1f}"),
                ("delivery ratio", "delivery_ratio", "{:10.3f}"),
                ("dropped: no route", "no_route", "{:10.1f}"),
                ("dropped: next hop down", "next_hop_down", "{:10.1f}"),
                ("dropped: lost at failed node", "node_failed", "{:10.1f}"),
                ("dropped: TTL (loops)", "ttl", "{:10.1f}"),
                ("avg latency (cycles)", "avg_latency", "{:10.2f}"),
                ("avg hops", "avg_hops", "{:10.2f}"),
                ("LSA messages (overhead)", "lsa_msgs", "{:10.1f}")]
        for label, key, fmt in rows:
            print(f"{label:30} {fmt.format(out['dynamic'][key])} {fmt.format(out['static'][key])}")
        gain = out["paired_gain"]
        print(f"\nDynamic re-routing delivers {gain:+.1f} (+/- {out['paired_gain_se']:.1f} "
              f"standard error) packets per network, "
              f"{gain / max(out['static']['delivered'], 1):+.1%} vs static routing.")
    if print_tables:
        print()
        show_tables(seed=seed)
    return out


# -------------------------------------------------- routing table before/after --
def show_tables(num_nodes=6, seed=3, max_cost=9):
    """Print node 0's routing table before and after a node on one of its
    routes fails (the 'error handling' example)."""
    rng = random.Random(seed)
    nodes, cost = random_network(num_nodes, rng, max_cost)
    src = nodes[0]
    ls = LinkState(nodes, cost)
    before = (dict(ls.dist[src]), dict(ls.table[src]))

    def connected_after(v):
        alive = set(nodes) - {v}
        return len(dijkstra(alive_adj(cost, alive), src)[0]) == len(alive)

    multi = sorted((d for d in nodes if d != src and before[1][d] != d),
                   key=lambda d: -before[0][d])
    victim = None
    for d in multi:
        if connected_after(before[1][d]):
            victim = before[1][d]
            break
    if victim is None:
        victim = multi[0] if multi else nodes[1]
    alive = set(nodes) - {victim}
    adj = alive_adj(cost, alive)
    ls.detect(alive, adj)
    rounds = msgs = 0
    while ls.pending():
        msgs += ls.round(alive, adj)
        rounds += 1

    def dump(title, dist, nxt):
        print(title)
        print(f"  {'dest':>4} {'next hop':>9} {'cost':>5}")
        for d in nodes:
            if d == src:
                continue
            if d in dist:
                print(f"  {d:>4} {nxt[d]:>9} {dist[d]:>5}")
            else:
                print(f"  {d:>4} {'-':>9} {'inf':>5}")
        print()

    print(f"Routing table of node {src} ({num_nodes}-node random network, seed {seed})")
    print("links: " + ", ".join(f"{u}-{v}:{c}" for (u, v), c in sorted(cost.items()) if u < v))
    print()
    dump("BEFORE any failure:", *before)
    print(f"*** node {victim} fails ***  (re-converged after {rounds} flooding "
          f"rounds, {msgs} LSA messages)\n")
    dump(f"AFTER node {victim} failed:", ls.dist[src], ls.table[src])


# ------------------------------------------------------------------ self check --
def selfcheck():
    import networkx as nx
    rng = random.Random(0)
    for _ in range(100):                                   # 1. Dijkstra vs networkx
        nodes, cost = random_network(rng.randint(5, 25), rng)
        alive = set(rng.sample(nodes, rng.randint(3, len(nodes))))
        adj = alive_adj(cost, alive)
        G = nx.Graph()
        G.add_nodes_from(alive)
        G.add_weighted_edges_from((u, v, c) for u in adj for v, c in adj[u].items())
        for s in alive:
            assert dijkstra(adj, s)[0] == nx.single_source_dijkstra_path_length(G, s)
    print("1. Dijkstra matches networkx on 100 random graphs with failures: ok")

    for _ in range(100):                                   # 2. flooding converges
        nodes, cost = random_network(rng.randint(6, 20), rng)
        ls, alive = LinkState(nodes, cost), set(nodes)
        for v in rng.sample(nodes, rng.randint(1, min(MAX_FAILS, len(nodes) - 2))):
            alive.discard(v)
            adj = alive_adj(cost, alive)
            ls.detect(alive, adj)
            while ls.pending():
                ls.round(alive, adj)
            for s in alive:
                assert ls.dist[s] == dijkstra(adj, s)[0]
    print("2. After flooding, every node's table equals the true shortest paths: ok")

    for i in range(60):                                    # 3. conservation + pairing
        s = 500 + i
        r = random.Random(s)
        nodes, cost = random_network(r.randint(8, 20), r, 5)
        fails = make_failures(nodes, r.randint(0, 5), 300, r)
        delay = r.randint(1, 6)
        res = {m: simulate(nodes, cost, 300, delay, fails, m, s) for m in MODES}
        for m in MODES:
            x = res[m]
            assert x["generated"] == x["delivered"] + x["dropped"] + x["unfinished"], \
                "packet conservation broken"
        assert res["dynamic"]["generated"] == res["static"]["generated"]
        if not fails:
            assert res["dynamic"]["delivered"] == res["static"]["delivered"]
    print("3. Every packet is accounted for; both modes see identical traffic; "
          "no failures => identical throughput: ok")


# ------------------------------------------------------------------------ CLI --
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--iterations", type=int, default=10)
    ap.add_argument("--nodes", type=int, default=16)
    ap.add_argument("--cycles", type=int, default=400)
    ap.add_argument("--packet-delay", type=int, default=4)
    ap.add_argument("--fail-count", type=int, default=3, help="random node failures, 0-5")
    ap.add_argument("--topology", choices=["random", "figure"], default="random")
    ap.add_argument("--max-cost", type=int, default=5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--print-tables", action="store_true")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck()
        return
    runSim(a.iterations, a.nodes, a.cycles, a.packet_delay, a.fail_count,
           a.topology, a.max_cost, a.seed, a.print_tables)


if __name__ == "__main__":
    main()
