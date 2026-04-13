"""
Adversarial Input Discovery via Cross-Entropy Method (CEM)
==========================================================
Usage
-----
  python main_fixed.py                           # run both algorithms
  python main_fixed.py --algo bf                 # Bellman-Ford only
  python main_fixed.py --algo dijk               # Dijkstra only
  python main_fixed.py --vertices 8 --pop 100    # larger graphs
  python main_fixed.py --save results.json       # also write JSON

More flags can be found at the bottom of this file.
"""

from __future__ import annotations

import argparse
import heapq
import json
import math
import random
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch
import numpy as np
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)


# ---------------------------------------------------------------------------
#  ALGORITHM IMPLEMENTATIONS
# ---------------------------------------------------------------------------

@dataclass
class BFResult:
    distances:     List[float]
    predecessor:   List[Optional[int]]
    active_passes: int
    has_neg_cycle: bool


def bellman_ford(n: int, edges: Sequence[Tuple[int, int, float]], src: int) -> BFResult:
    dist = [math.inf] * n
    pred: List[Optional[int]] = [None] * n
    dist[src] = 0.0
    active_passes = 0
    for _ in range(n - 1):
        updated = False
        for u, v, w in edges:
            if dist[u] != math.inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                pred[v] = u
                updated = True
        if not updated:
            break
        active_passes += 1
    neg_cycle = any(
        dist[u] != math.inf and dist[u] + w < dist[v]
        for u, v, w in edges
    )
    return BFResult(distances=dist, predecessor=pred,
                    active_passes=active_passes, has_neg_cycle=neg_cycle)


@dataclass
class DijkResult:
    distances:  List[float]
    stale_pops: int


def dijkstra(n: int, edges: Sequence[Tuple[int, int, float]], src: int) -> DijkResult:
    adj: List[List[Tuple[int, float]]] = [[] for _ in range(n)]
    for u, v, w in edges:
        adj[u].append((v, w))
    dist = [math.inf] * n
    dist[src] = 0.0
    heap = [(0.0, src)]
    visited: set = set()
    stale = 0
    while heap:
        d, u = heapq.heappop(heap)
        if u in visited:
            stale += 1
            continue
        visited.add(u)
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                heapq.heappush(heap, (nd, v))
    return DijkResult(distances=dist, stale_pops=stale)


# ---------------------------------------------------------------------------
#  GRAPH ENCODING  (theta -> GraphSpec)
# ---------------------------------------------------------------------------

@dataclass
class GraphSpec:
    n:     int
    src:   int
    edges: List[Tuple[int, int, float]]


def _all_pairs(n: int) -> List[Tuple[int, int]]:
    return [(u, v) for u in range(n) for v in range(n) if u != v]


def decode(theta: torch.Tensor, n: int, src: int,
           algo: str, threshold: float = 0.5, w_scale: float = 8.0) -> GraphSpec:

    pairs = _all_pairs(n)
    m     = len(pairs)
    probs      = torch.sigmoid(theta[:m])
    raw_w      = theta[m:2*m]
    order_keys = theta[2*m:]

    if algo == 'bf':
        # Build one potential per node by averaging its outgoing raw_w values
        h      = torch.zeros(n)
        counts = torch.zeros(n)
        for i, (u, _) in enumerate(pairs):
            h[u] += raw_w[i]
            counts[u] += 1
        h = torch.tanh(h / counts.clamp(min=1)) * (w_scale / 2)
        delta   = torch.sigmoid(raw_w) * w_scale
        weights = torch.tensor([
            float(h[v] - h[u] + delta[i]) for i, (u, v) in enumerate(pairs)
        ])
    else:
        weights = torch.sigmoid(raw_w) * w_scale   # non-negative for Dijkstra

    candidates: List[Tuple[float, int, int, float]] = []
    for i, (u, v) in enumerate(pairs):
        if probs[i].item() >= threshold:
            candidates.append((float(order_keys[i].item()), u, v,
                                round(float(weights[i].item()), 2)))

    candidates.sort(key=lambda x: x[0])
    edges = [(u, v, w) for _, u, v, w in candidates]
    return GraphSpec(n=n, src=src, edges=edges)


# ---------------------------------------------------------------------------
#  FITNESS / SCORING
# ---------------------------------------------------------------------------

def score(graph: GraphSpec, algo: str) -> Tuple[float, object]:
    if algo == 'bf':
        r = bellman_ford(graph.n, graph.edges, graph.src)
        if r.has_neg_cycle:          # should never happen; safety net
            return -50.0, r
        # Fitness: active_passes (primary) + chain_bonus (steers toward [1,1,1,...]).
        counts      = _bf_pass_counts(graph)
        chain_bonus = sum(1.0 for c in counts if c == 1) / max(graph.n - 1, 1)
        return float(r.active_passes) + 0.5 * chain_bonus, r
    else:
        if any(w < 0 for _, _, w in graph.edges):
            return -50.0, DijkResult(distances=[], stale_pops=0)
        r = dijkstra(graph.n, graph.edges, graph.src)
        # Fitness: stale_pops (primary) + density_bonus.
        e_actual      = len(graph.edges)
        e_max         = graph.n * (graph.n - 1)
        density_bonus = e_actual / e_max
        return float(r.stale_pops) + 0.5 * density_bonus, r


# ---------------------------------------------------------------------------
#  CROSS-ENTROPY METHOD
# ---------------------------------------------------------------------------

@dataclass
class SearchResult:
    algo:         str
    best_graph:   GraphSpec
    best_score:   float
    best_result:  object
    cem_history:  List[float]
    rand_history: List[float]


def cem_search(
    n:              int   = 6,
    src:            int   = 0,
    algo:           str   = 'bf',
    pop:            int   = 80,
    elite_frac:     float = 0.2,
    iterations:     int   = 60,
    threshold:      float = 0.5,
    w_scale:        float = 8.0,
    init_std:       float = 1.6,
    min_std:        float = 0.12,
    plateau_window: int   = 10,
    restart_std:    float = 0.8,
    verbose:        bool  = True,
) -> SearchResult:

    pairs   = _all_pairs(n)
    m       = len(pairs)
    dim     = 3 * m
    n_elite = max(2, int(pop * elite_frac))

    effective_min_std = max(min_std, 0.02 * n)

    mu  = torch.zeros(dim)
    std = torch.full((dim,), init_std)

    if algo == 'bf':
        mu[m:2*m] = 1.0 + 0.12 * n
        if n > 8:
            threshold = max(0.55, threshold + 0.02 * (n - 8))
    elif algo == 'dijk':
        # Bias 1 -- presence: push all edges toward being included (dense graph).
        mu[:m] = 1.0 + 0.08 * n
        # Bias 2 -- weights: source-outgoing edges get large weights so nodes are
        # initially pushed onto the heap with expensive distances.  Relay edges get
        # small weights so cheaper paths keep being discovered later, causing each
        # node to be re-pushed and producing stale pops when the old entries are popped.
        for i, (u, _) in enumerate(pairs):
            mu[m + i] = 3.0 if u == src else -3.0

    best_score  = -math.inf
    best_graph  = None
    best_result = None
    cem_history: List[float] = []

    rand_mu  = torch.zeros(dim)
    rand_std = torch.full((dim,), init_std)
    rand_best    = -math.inf
    rand_history: List[float] = []
    for _ in range(pop * iterations):
        theta_r = rand_mu + rand_std * torch.randn(dim)
        g_r = decode(theta_r, n, src, algo, threshold, w_scale)
        s_r, _ = score(g_r, algo)
        rand_best = max(rand_best, s_r)
        rand_history.append(max(rand_best, 0.0))

    last_restart_it = -plateau_window   # ensures no restart fires in the first window

    for it in range(iterations):
        samples = mu.unsqueeze(0) + std.unsqueeze(0) * torch.randn(pop, dim)
        scored  = []
        for i in range(pop):
            g = decode(samples[i], n, src, algo, threshold, w_scale)
            s, r = score(g, algo)
            scored.append((s, samples[i], g, r))
            if s > best_score:
                best_score, best_graph, best_result = s, g, r

        scored.sort(key=lambda x: x[0], reverse=True)
        elites = torch.stack([x[1] for x in scored[:n_elite]])
        mu     = elites.mean(0)
        std    = torch.clamp(elites.std(0, unbiased=False), min=effective_min_std)
        cem_history.append(max(best_score, 0.0))

        no_improvement = (it >= plateau_window and
                          cem_history[-1] == cem_history[-plateau_window - 1])
        cooled_down    = (it - last_restart_it) >= plateau_window
        if no_improvement and cooled_down:
            std = torch.clamp(std * 3.0, min=restart_std)
            last_restart_it = it
            if verbose:
                print(f"  [{algo.upper()}] plateau at iter {it+1} -- restarting std")

        if verbose and (it == 0 or (it + 1) % 10 == 0 or it == iterations - 1):
            elite_mean = sum(x[0] for x in scored[:n_elite]) / n_elite
            print(f"  [{algo.upper()}] iter {it+1:>3}/{iterations} | "
                  f"best={best_score:6.3f}  elite_mean={elite_mean:6.3f}")

    return SearchResult(algo=algo, best_graph=best_graph, best_score=best_score,
                        best_result=best_result, cem_history=cem_history,
                        rand_history=rand_history)


# ---------------------------------------------------------------------------
#  DISPLAY
# ---------------------------------------------------------------------------

ALGO_COLOR    = {'bf': '#c0392b', 'dijk': '#2471a3'}
ALGO_LABEL    = {'bf': 'Bellman-Ford', 'dijk': 'Dijkstra'}
FITNESS_LABEL = {'bf': 'Active Passes + Chain Bonus', 'dijk': 'Stale Heap Pops + Density Bonus'}


def _div(c: str = '-', w: int = 62) -> None:
    print(c * w)


def _bf_pass_counts(g: GraphSpec) -> List[int]:
    dist = [math.inf] * g.n
    dist[g.src] = 0.0
    counts = []
    for _ in range(g.n - 1):
        c = 0
        for u, v, w in g.edges:
            if dist[u] != math.inf and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                c += 1
        counts.append(c)
        if c == 0:
            break
    return counts


def print_result(sr: SearchResult) -> None:
    g, r = sr.best_graph, sr.best_result
    _div('=')
    print(f"  {ALGO_LABEL[sr.algo].upper()}  -  Best Adversarial Graph Found")
    _div('=')
    print(f"  Vertices : {g.n}")
    print(f"  Edges    : {len(g.edges)}")
    print(f"  Fitness  : {sr.best_score:.3f}  ({FITNESS_LABEL[sr.algo]})")
    if sr.algo == 'bf':
        passes = r.active_passes
        print(f"  Active passes    : {passes} / {g.n-1} max (V-1)")
        print(f"  % of worst case  : {100*passes/max(g.n-1,1):.1f}%")
        print(f"  Negative cycle   : {r.has_neg_cycle}")
        print(f"  Pass counts      : {_bf_pass_counts(g)}")
        dists = ['inf' if math.isinf(d) else f'{d:.2f}' for d in r.distances]
        print(f"  Distances        : [{', '.join(dists)}]")
    else:
        e_actual  = len(g.edges)
        e_max     = g.n * (g.n - 1)
        true_max  = (g.n - 1) * (g.n - 2) // 2
        reachable = sum(1 for d in r.distances if math.isfinite(d))
        pct       = 100 * r.stale_pops / true_max if true_max > 0 else 0.0
        print(f"  Reachable nodes  : {reachable}/{g.n}")
        print(f"  Stale pops       : {r.stale_pops} / {true_max} true max  (V-1)(V-2)/2  ({pct:.1f}%)")
        print(f"  Edge density     : {e_actual}/{e_max} ({100*e_actual/e_max:.1f}%)")
        dists = ['inf' if math.isinf(d) else f'{d:.2f}' for d in r.distances]
        print(f"  Distances        : [{', '.join(dists)}]")
    _div()
    print("  Edges  (u -> v   weight)")
    _div()
    for u, v, w in sorted(g.edges):
        print(f"    {u} -> {v}   {w:+.3f}" if sr.algo == 'bf' else f"    {u} -> {v}    {w:.3f}")
    _div()
    rand_final = sr.rand_history[-1] if sr.rand_history else 0
    pct = (sr.best_score - rand_final) / max(abs(rand_final), 0.001) * 100
    print(f"\n  CEM best        : {sr.best_score:.3f}")
    print(f"  Random best     : {rand_final:.3f}")
    print(f"  CEM improvement : {pct:+.1f}%")
    _div('=')


def _draw_graph(ax, g: GraphSpec, title: str, algo: str) -> None:
    G = nx.DiGraph()
    G.add_nodes_from(range(g.n))
    G.add_weighted_edges_from(g.edges)
    pos         = nx.spring_layout(G, seed=7)
    edge_labels = {(u, v): f"{w:+.1f}" if algo == 'bf' else f"{w:.1f}" for u, v, w in g.edges}
    ecols = ['#e74c3c' if w < 0 else '#27ae60' for _, _, w in g.edges] \
            if algo == 'bf' else ['#2980b9'] * len(g.edges)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color='#5d7a9e', node_size=600)
    nx.draw_networkx_nodes(G, pos, nodelist=[g.src], ax=ax,
                           node_color=ALGO_COLOR[algo], node_size=700)
    nx.draw_networkx_labels(G, pos, ax=ax, font_color='white',
                            font_weight='bold', font_size=9)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color=ecols, arrows=True,
                           arrowsize=18, connectionstyle='arc3,rad=0.12', width=1.6)
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, ax=ax,
                                 font_size=7.5,
                                 bbox=dict(boxstyle='round,pad=0.15',
                                           fc='white', alpha=0.7, ec='none'))
    ax.set_title(title, fontsize=10, fontweight='bold', pad=6)
    ax.axis('off')


def _best_random_graph(sr: SearchResult) -> Tuple[GraphSpec, float]:
    n, src = sr.best_graph.n, sr.best_graph.src
    dim = 3 * len(_all_pairs(n))
    best_s: float = -math.inf
    best_g: Optional[GraphSpec] = None
    for _ in range(500):
        theta = torch.randn(dim) * 1.6
        g = decode(theta, n, src, sr.algo)
        s, _ = score(g, sr.algo)
        if s > best_s:
            best_s, best_g = s, g
    return best_g, best_s


def plot_all(results: List[SearchResult], save_path: str = "results.png") -> None:
    n_algos = len(results)
    fig = plt.figure(figsize=(18, 5.5 * n_algos))
    fig.suptitle("Adversarial Input Discovery  -  CEM vs Random Search",
                 fontsize=15, fontweight='bold', y=0.98)
    gs = gridspec.GridSpec(n_algos, 3, figure=fig,
                           hspace=0.5, wspace=0.35, left=0.05, right=0.97)
    for row, sr in enumerate(results):
        ax_conv = fig.add_subplot(gs[row, 0])
        ax_best = fig.add_subplot(gs[row, 1])
        ax_rand = fig.add_subplot(gs[row, 2])

        col   = ALGO_COLOR[sr.algo]
        iters = range(len(sr.cem_history))
        rand_aligned = np.interp(
            np.linspace(0, len(sr.rand_history)-1, len(sr.cem_history)),
            np.arange(len(sr.rand_history)), sr.rand_history)
        ax_conv.plot(iters, sr.cem_history, color=col, lw=2.2, label='CEM best')
        ax_conv.plot(iters, rand_aligned, color='#95a5a6', lw=1.5,
                     linestyle='--', label='Random best')
        ax_conv.fill_between(iters, rand_aligned, sr.cem_history, alpha=0.12, color=col)
        ax_conv.set_title(f"{ALGO_LABEL[sr.algo]} - Convergence", fontsize=10, fontweight='bold')
        ax_conv.set_xlabel("CEM Iteration", fontsize=8)
        ax_conv.set_ylabel(FITNESS_LABEL[sr.algo], fontsize=8)
        ax_conv.legend(fontsize=8)
        ax_conv.grid(True, alpha=0.25)
        ax_conv.tick_params(labelsize=7)

        _draw_graph(ax_best, sr.best_graph, f"CEM Best  (fit={sr.best_score:.2f})", sr.algo)

        rand_graph, rand_fit = _best_random_graph(sr)
        _draw_graph(ax_rand, rand_graph, f"Random Best  (fit={rand_fit:.2f})", sr.algo)

    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\nPlot saved -> {save_path}")


# ---------------------------------------------------------------------------
#  JSON EXPORT
# ---------------------------------------------------------------------------

def save_json(results: List[SearchResult], path: str) -> None:
    out = []
    for sr in results:
        r = sr.best_result
        g = sr.best_graph
        serialized_edges = [[u, v, w] for u, v, w in g.edges]
        entry = {
            "algo":        sr.algo,
            "fitness":     sr.best_score,
            "cem_history": sr.cem_history,
            "rand_final":  sr.rand_history[-1] if sr.rand_history else None,
            "graph": {
                "n":     g.n,
                "src":   g.src,
                "edges": serialized_edges,
            },
        }
        if isinstance(r, BFResult):
            entry["bf_result"] = {"active_passes": r.active_passes,
                                  "has_neg_cycle": r.has_neg_cycle,
                                  "distances":     r.distances}
        elif isinstance(r, DijkResult):
            entry["dijk_result"] = {"stale_pops": r.stale_pops,
                                    "distances":  r.distances}
        out.append(entry)
    with open(path, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"Results saved -> {path}")


# ---------------------------------------------------------------------------
#  CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument('--algo',           choices=['bf', 'dijk', 'both'], default='both')
    p.add_argument('--vertices',       type=int,   default=6)
    p.add_argument('--source',         type=int,   default=0)
    p.add_argument('--pop',            type=int,   default=80)
    p.add_argument('--iterations',     type=int,   default=60)
    p.add_argument('--elite',          type=float, default=0.2)
    p.add_argument('--threshold',      type=float, default=0.5)
    p.add_argument('--wscale',         type=float, default=8.0)
    p.add_argument('--seed',           type=int,   default=42)
    p.add_argument('--save',           type=str,   default=None)
    p.add_argument('--plateau-window', type=int,   default=10,
                   help='iters without improvement before injecting noise (default: 10)')
    p.add_argument('--restart-std',    type=float, default=0.8,
                   help='std floor applied on plateau restart (default: 0.8)')
    p.add_argument('--quiet',          action='store_true')
    p.add_argument('--no-plot',        action='store_true')
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.source < 0 or args.source >= args.vertices:
        raise ValueError(
            f"--source {args.source} is out of range for --vertices {args.vertices}. "
            f"Must be in [0, {args.vertices - 1}]."
        )

    if args.pop < 10:
        raise ValueError(
            f"--pop {args.pop} is too small. Use at least 10 for stable CEM behaviour."
        )

    set_seed(args.seed)
    algos   = ['bf', 'dijk'] if args.algo == 'both' else [args.algo]
    results: List[SearchResult] = []
    for algo in algos:
        print(f"\n{'='*62}\n  CEM search  ->  {ALGO_LABEL[algo]}\n{'='*62}")
        sr = cem_search(n=args.vertices, src=args.source, algo=algo,
                        pop=args.pop, elite_frac=args.elite,
                        iterations=args.iterations, threshold=args.threshold,
                        w_scale=args.wscale, plateau_window=args.plateau_window,
                        restart_std=args.restart_std, verbose=not args.quiet)
        print_result(sr)
        results.append(sr)
    if args.save:
        save_json(results, args.save)
    if not args.no_plot:
        plot_all(results)


if __name__ == '__main__':
    main()