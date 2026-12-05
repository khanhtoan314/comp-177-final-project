# COMP/ECPE 177 Final Project: Dynamic Routing in a Faulty Network

Topic 4: Dynamic routing mechanism design in a faulty network.

Team: `Khanh Toan Nguyen`, `Truc Nhat Minh Bui`

## Overview

This project simulates a mesh network of routers in which nodes fail while
traffic is flowing. When a node dies, the network has to detect the failure,
spread the news, and re-route packets around the dead node.

Routing is link-state, as in OSPF. Each node keeps its own view of the
topology and runs Dijkstra's algorithm on it to build its forwarding table.
When a node sees a neighbor fail, it floods a link-state announcement (LSA).
Each node that receives it updates its view and recomputes its routes.

To measure what dynamic re-routing actually buys, every run is paired with a
static baseline. The static baseline uses the same network, traffic and failure
times, but its routing tables are built once and never change.

## How the simulation works

| Aspect | Model |
|---|---|
| Time | Discrete cycles |
| Links | Undirected, random integer cost 1..`max_cost`. The cost is the number of cycles a packet needs to cross the link (transmission delay). |
| Traffic | Every `packet_delay` cycles, each live node creates a packet for a random destination it can still reach. Each node sends one packet per cycle from the front of its queue. |
| Failures | `fail_count` randomly chosen nodes (0 to 5) die at random cycles, one after another. A dead node drops everything it holds and everything sent to it. |
| Dynamic routing | Link-state. The neighbors of a dead node flood an LSA one hop per cycle. Each node re-runs Dijkstra on its own link-state database. |
| Static routing | Tables are computed once at the start and never updated (baseline). |
| Loop guard | TTL of 64 hops, after which a packet is discarded |
| Main metric | Throughput: packets delivered to their final destination |
| Other metrics | Delivery ratio, LSA message overhead, average latency, and drop reasons (dead next hop, no route, node failed, TTL) |

Topologies:
- `figure`: the 16-node network from Figure 5 of the assignment, with nodes
  labeled A to P from left to right.
- `random`: a connected random network with `num_nodes` nodes: a random ring
  (so every node has at least 2 links) plus `num_nodes // 2` extra random links.

Both modes run on identical networks and failure schedules, so every
comparison between dynamic and static is paired.

### Assumptions and limitations

- A node notices a dead neighbor instantly. There is no heartbeat or timeout
  delay.
- LSAs travel one hop per cycle and are never lost.
- Only nodes fail. Links fail only as a consequence of a node failure.
- Failed nodes do not recover during a run.

## Files

| File | Purpose |
|---|---|
| `network.py` | The simulator: topology generation, Dijkstra, link-state flooding, the packet-level simulation, and the paired dynamic/static runs |
| `experiments.py` | Parameter sweeps, figures, the scenario table and network drawings. Imports `network.py`. |
| `results/` | Generated output from `experiments.py` |

## Setup

Python 3 is required, along with `networkx`, `matplotlib` and `scipy`.

```bash
python -m venv .venv
source .venv/bin/activate          # fish: source .venv/bin/activate.fish
pip install networkx matplotlib scipy
```

## Running

Single simulation (averaged over several iterations):

```bash
python network.py
python network.py --iterations 50 --nodes 20 --cycles 600 --fail-count 5
python network.py --topology figure
python network.py --print-tables     # routing tables before and after a failure
python network.py --selfcheck        # built-in correctness checks
```

| Option | Default | Meaning |
|---|---|---|
| `--iterations` | 10 | Runs to average over |
| `--nodes` | 16 | Nodes in a random network |
| `--cycles` | 400 | Simulation length |
| `--packet-delay` | 4 | Cycles between new packets at each node |
| `--fail-count` | 3 | Random node failures (0 to 5) |
| `--topology` | random | `random` or `figure` |
| `--max-cost` | 5 | Maximum link cost |
| `--seed` | 1 | Random seed |

All experiments and figures for the report:

```bash
python experiments.py --iterations 100 --out results
```

## Results

All results are in `results/`.

| Output | Content |
|---|---|
| `fig_failures.png` | Throughput vs. number of failed nodes (16-node random network, and the Figure 5 network) |
| `fig_nodes.png` | Throughput and LSA overhead vs. network size |
| `fig_cycles.png` | Throughput vs. simulation length |
| `fig_packet_delay.png` | Throughput vs. packet generation rate |
| `fig_networks.png` | Six sample random networks |
| `fig_failure_sequence.png` | The Figure 5 network as 0, 1, 3 and 5 nodes fail |
| `table_scenarios.md` / `.csv` | Dynamic vs. static throughput for 18 parameter scenarios |
| `sweeps.csv` | Every number behind the plots |

### Key observations

- **Without failures, the two modes are identical.** With 0 failed nodes,
  dynamic and static deliver exactly the same packets, which confirms that the
  comparison is fair.
- **The gap grows with the number of failures.** On 16-node random networks,
  dynamic routing delivers about 21 more packets than static with 1 failure,
  and about 66 more with 5 failures. The dynamic delivery ratio stays near 0.79
  while the static ratio falls to about 0.75.
- **On the Figure 5 network, dynamic routing's delivery ratio rises from 0.90
  to about 0.95** as failures increase, while static stays between 0.90 and
  0.92.
- **Re-routing costs control traffic.** LSA messages grow with the number of
  failures (about 80 messages for 1 failure, about 245 for 5, on 16 nodes) and
  with network size.
- **The overall gain is moderate, at about 1 to 10 percent.** Most source and
  destination pairs never route through a failed node, and some packets are
  lost before the LSA reaches every node. Some destinations also become
  unreachable no matter which routing is used, because the network splits.
- **Dynamic routing has higher average latency.** Re-routed packets travel
  longer detours instead of being dropped, so they still arrive but take
  longer.

## References

- Dijkstra, E. W. (1959). A note on two problems in connexion with graphs. *Numerische Mathematik*, *1*(1), 269–271.
    https://doi.org/10.1007/BF01386390
- Floyd, R. W. (1962). Algorithm 97: Shortest path. *Communications of the ACM*, *5*(6), 345.
    https://doi.org/10.1145/367766.368168
- Kurose, J. F., & Ross, K. W. (2021). *Computer networking: A top-down approach* (8th ed.). Pearson.
- Moy, J. (1998). *OSPF version 2* (RFC 2328). Internet Engineering Task Force.
    https://doi.org/10.17487/RFC2328
- Python Software Foundation. (n.d.). *unittest — Unit testing framework*. Python 3 Documentation.
    https://docs.python.org/3/library/unittest.html
