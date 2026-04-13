# Adversarial Input Discovery via Cross-Entropy Method

Automatically finds worst-case inputs for classical graph algorithms using the Cross-Entropy Method (CEM). Rather than constructing adversarial graphs by hand, this project reformulates worst-case discovery as an optimization problem and searches the space of weighted directed graphs to maximize each algorithm's cost metric.

**Algorithms targeted:**
- **Bellman-Ford** — maximizes relaxation passes (worst case: V-1 passes, one new node settled per pass)
- **Dijkstra** — maximizes stale heap pops (worst case: (V-1)(V-2)/2 wasted pops)

## How it works

Each graph is encoded as a continuous parameter vector `theta` with three components per directed pair `(u, v)`:
- **Presence logit** — sigmoid-transformed to decide whether the edge is included
- **Weight value** — encoded via a potential function (Bellman-Ford) or sigmoid (Dijkstra)
- **Ordering key** — controls edge presentation order for Bellman-Ford, letting CEM learn the reverse-chain structure that forces one relaxation per pass

CEM maintains a Gaussian distribution over `theta` vectors and iteratively refines it:
1. Sample a population of candidate graphs
2. Score each graph by running the target algorithm and measuring its cost metric
3. Keep the top 20% (elites) and refit the distribution to their parameters
4. Repeat — with a plateau restart that re-injects noise if the best score stagnates

**Fitness functions:**

| Algorithm | Fitness |
|-----------|---------|
| Bellman-Ford | `active_passes + 0.5 * chain_bonus` |
| Dijkstra | `stale_pops + 0.5 * density_bonus` |

The chain bonus rewards passes with exactly one relaxation — the signature of the ideal reverse-chain worst case. The density bonus encourages CEM to explore denser graphs where the stale-pop ceiling is higher.

## Results

On an 8-vertex graph, CEM reliably finds:
- **Bellman-Ford**: pass counts `[1, 1, 1, 1, 1, 1, 1]` — 100% of the V-1 worst case
- **Dijkstra**: 21 stale pops — 100% of the (V-1)(V-2)/2 true maximum

## Requirements

```
torch
numpy
networkx
matplotlib
```

Install with:

```bash
pip install torch numpy networkx matplotlib
```

## Usage

```bash
# Run both algorithms (default: 6 vertices)
python main.py

# Bellman-Ford only
python main.py --algo bf

# Dijkstra only
python main.py --algo dijk

# Larger graph with more search budget
python main.py --vertices 8 --pop 150 --iterations 300

# Save results to JSON
python main.py --save results.json

# Suppress plots
python main.py --no-plot

# Quiet mode (no per-iteration output)
python main.py --quiet
```

## All options

| Flag | Default | Description |
|------|---------|-------------|
| `--algo` | `both` | Algorithm to run: `bf`, `dijk`, or `both` |
| `--vertices` | `6` | Number of vertices in the graph |
| `--source` | `0` | Source node index |
| `--pop` | `80` | CEM population size per iteration |
| `--iterations` | `60` | Number of CEM iterations |
| `--elite` | `0.2` | Fraction of population kept as elites |
| `--threshold` | `0.5` | Edge inclusion threshold (sigmoid cutoff) |
| `--wscale` | `8.0` | Weight scale for edge weights |
| `--seed` | `42` | Random seed |
| `--save` | `None` | Path to save results as JSON |
| `--plateau-window` | `10` | Iterations without improvement before restart |
| `--restart-std` | `0.8` | Std floor applied on plateau restart |
| `--quiet` | `False` | Suppress per-iteration progress output |
| `--no-plot` | `False` | Skip saving and showing the results plot |

## Output

Running the script prints a summary for each algorithm:

```
==============================================================
  BELLMAN-FORD  -  Best Adversarial Graph Found
==============================================================
  Vertices : 8
  Edges    : 8
  Fitness  : 7.500  (Active Passes + Chain Bonus)
  Active passes    : 7 / 7 max (V-1)
  % of worst case  : 100.0%
  Negative cycle   : False
  Pass counts      : [1, 1, 1, 1, 1, 1, 1]
  Distances        : [0.00, 24.11, 10.01, 26.86, 21.43, 24.93, 9.01, 17.10]
```

```
==============================================================
  DIJKSTRA  -  Best Adversarial Graph Found
==============================================================
  Vertices : 8
  Edges    : 56
  Fitness  : 21.500  (Stale Heap Pops + Density Bonus)
  Reachable nodes  : 8/8
  Stale pops       : 21 / 21 true max  (V-1)(V-2)/2  (100.0%)
  Edge density     : 56/56 (100.0%)
  Distances        : [0.00, 0.26, 0.41, 0.22, 0.02, 0.34, 0.27, 0.00]
```

A plot is also saved to `results.png` showing convergence curves for CEM vs random search alongside visualizations of the best graphs found.

## Notes

- Population size (`--pop`) should be at least 10 for stable CEM std estimates. For graphs with 8+ vertices, `--pop 150 --iterations 300` is recommended.
- Bellman-Ford uses a potential-based weight encoding that guarantees no negative cycles by construction — no rejection sampling needed.
- The plateau restart fires at most once per `--plateau-window` iterations to prevent compounding std inflation.
