# Quantum Annealing for the Traveling Salesman Problem (TSP)

A benchmark and exploration of **QUBO-based annealing optimization** versus classical exact and heuristic solvers for the **Traveling Salesman Problem (TSP)**, implemented in a self-contained Google Colab Jupyter notebook ([`QCS_Project_Manish_Yash.ipynb`](QCS_Project_Manish_Yash.ipynb)) using **OpenJij** (`oj.SASampler`), **NumPy**, and **Matplotlib**.

---

## Overview & Motivation

The **Traveling Salesman Problem (TSP)** is a canonical NP-hard combinatorial optimization problem whose exact search space grows factorially ($n!$ permutations, or $(n-1)!$ unique directed cycles). As the number of cities $n$ rises from $8$ to $11$, exhaustive search rapidly hits a computational wall—exploding from **0.27 s** at $n = 8$ to **169.05 s** at $n = 11$ in this benchmark.

Developed as a **Quantum Computing Systems (QCS) course project** by **Manish Gayen** and **Yash**, this notebook evaluates the **speed vs. solution-quality trade-off** across three distinct paradigms on deterministic random integer distance matrices (`seed=99`, $n \in \{8, 9, 10, 11\}$):

1. **Exact Exhaustive Search (`solve_tsp_bruteforce`)** — enumerates all $n!$ city permutations to guarantee the globally optimal closed TSP tour.
2. **QUBO + Simulated Annealing (`solve_tsp_qaoa` + `create_qubo_matrix`)** — maps the $n$-city instance into an $n^2 \times n^2$ QUBO matrix, draws $1{,}000$ samples per attempt across $5$ attempts ($5{,}000$ reads total) using OpenJij's `oj.SASampler()`, and decodes candidate routes via a greedy city-transition walk.
3. **Greedy Nearest-Neighbor Heuristic (`solve_tsp_serial`)** — constructs a closed tour from city `0` in $O(n^2)$ time by always stepping to the closest unvisited city.

> **Terminology & Audit Transparency:** Although the notebook labels the OpenJij solver *"Quantum Annealing"* and names its function `solve_tsp_qaoa`, the code instantiates **`oj.SASampler()`** (classical Simulated Annealing via thermal Monte Carlo, rather than `oj.SQASampler()` or gate-model QAOA). Additionally, forensic inspection reveals two important evaluation nuances—an omitted return-to-start edge in `solve_tsp_qaoa` and a simplified penalty-free QUBO structure—both preserved untouched in the notebook and documented quantitatively below and in [`docs/`](docs/code-walkthrough.md).

---

## End-to-End Benchmark Pipeline

```mermaid
flowchart LR
    GEN["generate_distance_matrix(n, seed=99) — Asymmetric n x n ints in 1..99, diag=0"]

    GEN --> BF["solve_tsp_bruteforce(dist) — Exact n! permutations (closed tour)"]
    GEN --> QUBO["create_qubo_matrix(dist) — n^2 x n^2 QUBO (upper-tri d_ij couplings)"]
    GEN --> SER["solve_tsp_serial(dist) — Nearest-Neighbor from city 0 (closed tour)"]

    QUBO --> SA["oj.SASampler.sample_qubo(Q, num_reads=1000) x 5 attempts"]
    SA --> DEC["Greedy Lexicographic Path Decoder — start city 0, open path (n-1 edges)"]

    BF --> OUT["Console Report + 2 Matplotlib Figures (Total Distance vs n, Time vs n)"]
    DEC --> OUT
    SER --> OUT
```

---

## Methods Compared

| Dimension | Brute Force (`solve_tsp_bruteforce`) | OpenJij QUBO / SA (`solve_tsp_qaoa`) | Greedy Nearest Neighbor (`solve_tsp_serial`) |
| :--- | :--- | :--- | :--- |
| **Paradigm** | Exact exhaustive enumeration | QUBO + classical Simulated Annealing (`oj.SASampler`) + greedy graph-walk decoder | Deterministic constructive greedy heuristic |
| **Problem Encoding** | Direct `itertools.permutations(range(n))` | $n^2 \times n^2$ dense NumPy QUBO matrix $Q$ (`create_qubo_matrix`) | Direct distance-matrix lookup (`np.argmin`) |
| **Tour Objective Scored** | **Closed TSP tour** ($n$ edges, includes `perm[-1] -> perm[0]`) | **Open Hamiltonian path** ($n - 1$ edges; omits `tour[-1] -> 0`) | **Closed TSP tour** ($n$ edges, includes `tour[-1] -> 0`) |
| **Time Complexity** | $O(n \cdot n!)$ (checks all $n$ cyclic rotations) | $O(n^4)$ dense QUBO allocation ($O(n^2)$ non-zero writes) + $5 \times 1{,}000$ SA reads over $n^2$ variables + $O(n^2)$/sample decode | $O(n^2)$ |
| **Key Parameters** | None (deterministic) | `num_reads=1000`, `max_resamples=5`, OpenJij 0.9.2 default schedule & sweeps | Starts deterministically at city `0` |
| **Measured Timing Scope** | Full `solve_tsp_bruteforce` wall clock | Single best-improving `sampler.sample_qubo` call only (`total_qaoa_time` unused) | Full `solve_tsp_serial` wall clock |
| **Optimality Guarantee** | **Global optimum** (exact) | Stochastic heuristic (no guarantee) | Myopic local heuristic (no guarantee) |

See [`docs/problem-formulation.md`](docs/problem-formulation.md) and [`docs/theory-and-algorithms.md`](docs/theory-and-algorithms.md) for the exact QUBO/Ising derivations, canonical Lucas (2014) comparison, and complexity analysis.

---

## Key Experimental Results (`n = 8..11`, `seed = 99`)

All figures below are extracted verbatim from the saved outputs of Cell 1 in [`QCS_Project_Manish_Yash.ipynb`](QCS_Project_Manish_Yash.ipynb) (executed on Google Colab, Python 3.10, `openjij==0.9.2`), augmented with the verified closed-tour correction for `solve_tsp_qaoa` (`+ dist[tour[-1], 0]`):

| Cities ($n$) | QUBO Vars ($n^2$) | Brute Force Closed Dist (Time) | OpenJij Reported Open Dist (`+ Return = True Closed`) | OpenJij Reported Time (1 Attempt) | Serial Closed Dist (Time) | BF / OpenJij Speedup (1-Attempt) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | 64 | **181** (0.270586 s) | **156** (`+ 76 = 232`) | 2.448965 s | 248 (0.000199 s) | 0.11× *(BF faster)* |
| **9** | 81 | **179** (1.211793 s) | **223** (`+ 54 = 277`) | 3.423241 s | 260 (0.000182 s) | 0.35× *(BF faster)* |
| **10** | 100 | **145** (14.667758 s) | **215** (`+ 32 = 247`) | 4.696800 s | 225 (0.000153 s) | **3.12×** |
| **11** | 121 | **197** (169.050248 s) | **232** (`+ 28 = 260`) | 7.526094 s | 260 (0.000169 s) | **22.46×** |

### Key Takeaways

- **Runtime Crossover Between $n = 9$ and $n = 10$:** Brute Force scales factorially ($0.27\text{ s} \to 1.21\text{ s} \to 14.67\text{ s} \to 169.05\text{ s}$ across $8! \to 11! = 39{,}916{,}800$ permutations), whereas a single 1,000-read `SASampler` call scales smoothly ($2.45\text{ s} \to 7.53\text{ s}$, a **22.46×** single-attempt speedup at $n = 11$, or **~4.5×** even across all 5 resampling attempts).
- **Why $n = 8$ Shows `156 < 181` in the Notebook Plot:** `solve_tsp_qaoa` sums only the $n - 1$ forward transitions and omits the return edge `dist[tour[-1], 0]` (`76` for $n=8$). Once closed, its true closed tour length is `232` (`+28.18%` above Brute Force's exact optimum `181`).
- **Why the QUBO Solver Trails Brute Force on Distance:** `create_qubo_matrix` omits one-hot tour-validity penalty terms and populates only symmetric anti-parallel couplings $Q_{in+j,\,jn+i} = Q_{jn+i,\,in+j} = d_{i,j}$ ($i < j$). Under the Ising mapping this decomposes into $\binom{n}{2}$ decoupled 2-spin dimers whose zero-energy ground states are degenerate regardless of edge weight—making `SASampler` act as a randomized anti-parallel graph sampler filtered by the greedy decoder.
- **Greedy Nearest Neighbor Speed vs. Quality:** Runs in sub-millisecond time (`0.15–0.20 ms`) across all tested sizes, achieving `+31.98%` to `+55.17%` above Brute Force—comparable to or better than the unpenalized QUBO solver once closed-tour return edges are included.

For edge-by-edge route breakdowns, exact Held-Karp open-path bounds, and visual descriptions of both notebook figures, see [`docs/experiments-and-results.md`](docs/experiments-and-results.md).

---

## Quickstart & Environment Setup

### 1. Dependencies

The notebook imports three third-party packages (`openjij`, `numpy`, `matplotlib`) alongside Python standard-library modules (`time`, `itertools`). The original Google Colab run resolved the following exact versions:

```bash
# Matches the verified Colab environment (Python 3.10)
pip install openjij==0.9.2 "numpy<1.27.0" "scipy<1.12.0" matplotlib jupyter
```

> **Compatibility Note:** `openjij==0.9.2` pins `numpy<1.27.0,>=1.17.3`, `scipy<1.12.0,>=1.7.3`, `dimod<0.13.0`, and `jij-cimod>=1.6.0,<1.7.0`. On Python 3.11+ or newer NumPy 2.x environments, install a newer `openjij` release (`pip install openjij numpy matplotlib jupyter`) or run inside a Python 3.10 virtual environment / Google Colab.

### 2. Run the Notebook

Open [`QCS_Project_Manish_Yash.ipynb`](QCS_Project_Manish_Yash.ipynb) in **Google Colab** or local **Jupyter Notebook / JupyterLab**:

```bash
jupyter notebook QCS_Project_Manish_Yash.ipynb
```

- **Cell 0:** Installs `openjij` (`!pip install openjij`). Skip if already installed in your local environment.
- **Cell 1:** Defines all 6 functions and runs `compare_methods()` over `n_values = range(8, 12)`, printing all routes, distances, and runtimes and rendering both Matplotlib comparison charts. Expect **~3.5–4.5 minutes** total execution time on a standard CPU (dominated by Brute Force at $n = 11$ and $5 \times 1{,}000$ SA reads per $n$).
- **Cell 2:** Empty trailing cell.

*(Because `oj.SASampler().sample_qubo` is called without a fixed `seed`, Brute Force and Serial Traversal reproduce the exact saved routes and distances under `seed=99`, whereas the OpenJij routes and distances vary slightly across runs.)*

---

## Repository Structure

```text
quantum-annealing-tsp-benchmark/
├── README.md                         # Project overview & showcase (this file)
├── LICENSE                           # MIT License (Copyright 2024 Manish Gayen)
├── QCS_Project_Manish_Yash.ipynb     # Original Google Colab notebook (3 cells, untouched)
├── archived/
│   └── README.md                     # Original pre-upgrade README (preserved byte-for-byte)
└── docs/
    ├── architecture.md               # Repo structure, notebook layout, pipeline & git history
    ├── problem-formulation.md        # Asymmetric TSP generator, implemented QUBO/Ising math & Lucas (2014)
    ├── theory-and-algorithms.md      # QA vs SA vs SQA vs QAOA, solver mechanics & complexity analysis
    ├── code-walkthrough.md           # Cell-by-cell, function-by-function recall guide & quirks audit
    └── experiments-and-results.md    # Full benchmark tables, closed-tour audit, plots & reproduction
```

---

## Documentation Index

| Document | What It Covers |
| :--- | :--- |
| [**`docs/architecture.md`**](docs/architecture.md) | Complete repository & notebook inventory (all 3 cells, metadata, Colab pip footprint), Mermaid pipeline & call-sequence diagrams, and full Git history timeline. |
| [**`docs/problem-formulation.md`**](docs/problem-formulation.md) | Exact Asymmetric TSP generator (`seed=99`, matrix stats), mathematical derivation of `create_qubo_matrix` and its decoupled Ising dimer decomposition, and side-by-side comparison with the canonical Lucas (2014) TSP QUBO. |
| [**`docs/theory-and-algorithms.md`**](docs/theory-and-algorithms.md) | Quantum annealing Hamiltonian theory, `SASampler` vs. `SQASampler` vs. QAOA distinctions, complexity bounds, and analytical valid-path yield of the greedy QUBO decoder. |
| [**`docs/code-walkthrough.md`**](docs/code-walkthrough.md) | Line-by-line recall guide of every cell and all 6 functions in `QCS_Project_Manish_Yash.ipynb`, severity-ranked table of 8 verified quirks/gotchas, and non-invasive improvement roadmap. |
| [**`docs/experiments-and-results.md`**](docs/experiments-and-results.md) | Exhaustive $n=8\dots 11$ results archive (routes, edge sums, return-edge audit, Held-Karp open-path optima, runtimes), walkthrough of both embedded Matplotlib plots, and reproduction notes. |
| [**`archived/README.md`**](archived/README.md) | Exact byte-for-byte archive of the repository's original `README.md`. |

---

## License

This project is released under the **MIT License** — see [`LICENSE`](LICENSE) for full details (`Copyright (c) 2024 Manish Gayen`).
