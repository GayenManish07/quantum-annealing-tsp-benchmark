# Code Walkthrough & Forensic Quirks Audit

This document is a complete cell-by-cell, function-by-function recall guide to [`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb), followed by a severity-ranked catalogue of all **8 verified implementation quirks/gotchas** and a non-invasive roadmap of recommended improvements (the notebook itself is preserved completely untouched).

---

## 1. Cell-by-Cell Inventory

[`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb) contains **3 code cells** and **0 markdown cells**:

### Cell 0 (`exec=1`, 1 line) — Package Installation

```python
!pip install openjij
```

- **Purpose:** Installs OpenJij inside the Google Colab runtime.
- **Saved Output:** Installs `openjij==0.9.2`, `dimod==0.12.18`, `jij-cimod==1.6.2`, `scipy==1.11.4` (downgrading Colab's `1.13.1`), and `requests==2.31.0` (downgrading Colab's `2.32.3`, causing a non-fatal `google-colab 1.0.0` dependency conflict warning). Confirms `numpy==1.26.4` is already satisfied.

### Cell 1 (`exec=4`, 200 lines) — Complete Implementation, Execution & Plotting

Contains all imports, 6 function definitions, and the top-level `compare_methods()` call. Detailed section-by-section below.

### Cell 2 (`exec=None`, 0 lines) — Empty Trailing Cell

Contains an empty source array and no outputs.

---

## 2. Detailed Walkthrough of Cell 1 (Lines 1–200)

### 2.1 Imports (Lines 1–5)

| Line | Statement | Used By |
| :---: | :--- | :--- |
| L1 | `import numpy as np` | `generate_distance_matrix`, `create_qubo_matrix`, `solve_tsp_serial` |
| L2 | `import time` | `solve_tsp_qaoa`, `compare_methods` (`time.time()`) |
| L3 | `import matplotlib.pyplot as plt` | `compare_methods` (2 figures) |
| L4 | `import openjij as oj` | `solve_tsp_qaoa` (`oj.SASampler()`) |
| L5 | `from itertools import permutations` | `solve_tsp_bruteforce` |

---

### 2.2 `generate_distance_matrix(n, seed=99)` (Lines 8–14)

- **Signature:** `(n: int, seed: int | None = 99) -> np.ndarray`
- **Behavior:**
  - If `seed is not None`, sets global legacy NumPy RNG state via `np.random.seed(seed)`.
  - Draws an `n x n` matrix of random integers in `[1, 100)` (`1..99` inclusive).
  - Sets the main diagonal to `0` via `np.fill_diagonal(dist, 0)`.
- **Key Detail:** Does **not** symmetrize `dist`, producing Asymmetric TSP (ATSP) matrices. Because `seed=99` resets before every `n`, matrices for $n=8, 9, 10, 11$ share the same leading flattened integer sequence.

---

### 2.3 `solve_tsp_bruteforce(dist)` (Lines 17–27)

- **Signature:** `(dist: np.ndarray) -> tuple[tuple[int, ...], np.int64]`
- **Behavior:**
  - Initializes `min_distance = float('inf')` and `best_tour = None`.
  - Loops over all $n!$ tuples `perm` in `permutations(range(n))`.
  - Computes closed tour distance: `sum(dist[perm[i], perm[i + 1]] for i in range(n - 1)) + dist[perm[-1], perm[0]]`.
  - Updates `min_distance` and `best_tour` on strict inequality `<`.
- **Key Detail:** Checks all $n!$ permutations rather than fixing city `0` at index `0` (`(n - 1)!`), repeating every directed cycle $n$ times. Strict `<` over lexicographic permutations ensures `best_tour[0] == 0`.

---

### 2.4 `solve_tsp_qaoa(dist)` (Lines 30–91)

- **Signature:** `(dist: np.ndarray) -> tuple[list[int] | None, float | np.int64, float]`
- **Internal Structure:**
  1. **Setup (L31–42):** Calls `Q = create_qubo_matrix(dist)` (defined later at L94; valid because `solve_tsp_qaoa` is only called after all functions are defined). Instantiates `sampler = oj.SASampler()`, sets `num_reads = 1000`, `max_resamples = 5`, initializes `best_tour = None`, `best_distance = float('inf')`, `best_time = float('inf')`, `total_qaoa_time = 0`, `attempts = 0`.
  2. **Resampling Loop (L44–88):** Runs `while attempts < max_resamples:`:
     - **Timing & Sampling (L45–51):** Measures `attempt_time = end_time - start_time` around `response = sampler.sample_qubo(Q, num_reads=num_reads)` only, and adds `attempt_time` to `total_qaoa_time`.
     - **Sample Decoding Loop (L54–82):** Iterates `for sample in response.data():` (`1,000` samples). Extracts `solution = sample[0]`, starts at `current_city = 0`, `tour = [0]`, `visited = [True, False, ...]`, `total_distance = 0`.
     - **Greedy Transition Walk (L64–76):** While `len(tour) < n`, scans `j` in `range(n)`. On the **first** unvisited `j` where `solution[current_city * n + j] == 1`, appends `j`, adds `dist[current_city][j]`, marks `visited[j] = True`, advances `current_city = j`, and `break`s. If no such `j` exists, breaks out early with `len(tour) < n`.
     - **Best Update (L79–82):** If `len(tour) == n and total_distance < best_distance`, updates `best_tour = tour`, `best_distance = total_distance`, and `best_time = attempt_time`. **Does NOT add `dist[current_city][0]` (return edge).**
     - **Attempt Counter (L84–88):** Both `if best_tour:` and `else:` increment `attempts += 1` without `break` (the `else` branch also prints `f"Attempt {attempts} failed. Resampling..."`). Thus all 5 attempts always execute.
  3. **Return (L91):** Returns `best_tour, best_distance, best_time`. Note that `total_qaoa_time` is **never returned or logged**.

---

### 2.5 `create_qubo_matrix(dist)` (Lines 94–101)

- **Signature:** `(dist: np.ndarray) -> np.ndarray`
- **Behavior:**
  - Allocates zero `float64` matrix `Q = np.zeros((n*n, n*n))`.
  - For `i in range(n)` and `j in range(i+1, n)`:
    - Sets `Q[i*n + j, j*n + i] = dist[i, j]`
    - Sets `Q[j*n + i, i*n + j] = dist[i, j]`
- **Key Detail:** Populates strictly $n(n-1)$ off-diagonal entries using only upper-triangle weights `dist[i, j]`. Leaves all $n^2$ diagonal terms at `0`, includes zero tour-feasibility penalty constraints, and ignores `dist[j, i]` for $j > i$.

---

### 2.6 `solve_tsp_serial(dist)` (Lines 104–120)

- **Signature:** `(dist: np.ndarray) -> tuple[list[int], np.int64]`
- **Behavior:**
  - Starts at `current_city = 0`, `visited = [True, False, ...]`, `tour = [0]`, `total_distance = 0`.
  - Loops `while len(tour) < n:`: chooses `next_city = np.argmin([dist[current_city, i] if not visited[i] else np.inf for i in range(n)])`, appends `next_city`, adds `dist[current_city, next_city]`, marks visited, updates `current_city`.
  - After visiting all $n$ cities, adds the return edge `total_distance += dist[current_city, tour[0]]` (L119).
  - Returns `tour, total_distance`.

---

### 2.7 `compare_methods()` & Main Invocation (Lines 123–200)

- **Loop Range (L124):** `n_values = range(8, 12)` $\implies n \in \{8, 9, 10, 11\}$.
- **Storage Lists (L125–133):** Nine parallel lists (`{qaoa, brute_force, serial}_{distances, times, routes}`).
- **Per-$n$ Benchmark (L135–158):**
  - Calls `dist_matrix = generate_distance_matrix(n)` (default `seed=99`).
  - Times `solve_tsp_bruteforce(dist_matrix)` externally with `time.time()`.
  - Calls `solve_tsp_qaoa(dist_matrix)` and stores its internally returned `best_time`.
  - Times `solve_tsp_serial(dist_matrix)` externally with `time.time()`.
- **Console Reporting (L161–171):** Loops over `enumerate(n_values)` and prints route, distance, and `:.6f` runtime for all three solvers.
- **Plot 1 — Total Distance Comparison (L174–184):** `figsize=(10, 6)`, plots `qaoa_distances` (`marker='o'`, solid blue), `brute_force_distances` (`marker='x'`, dashed orange), and `serial_distances` (`marker='s'`, dash-dot green) against `n_values`, with grid and legend.
- **Plot 2 — Time Comparison (L187–197):** Identical styling plotting `qaoa_times`, `brute_force_times`, and `serial_times` in seconds.
- **Entry Point (L200):** Unconditionally calls `compare_methods()`.

---

## 3. Master Audit Table of Known Quirks, Bugs & Caveats

Every item below was verified directly against Cell 0 and Cell 1 of [`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb) (no code was edited):

| # | Severity | Location | Issue / Quirk | Concrete Impact on Results |
| :-: | :---: | :--- | :--- | :--- |
| **1** | **Critical** | `solve_tsp_qaoa` (L64–82) | **Missing return-to-start edge (`dist[current_city][0]`)** when scoring decoded routes | `solve_tsp_qaoa` reports **open Hamiltonian path** length ($n-1$ edges) while Brute Force & Serial report **closed TSP tour** length ($n$ edges). Causes the impossible `156 < 181` result at $n=8$ and understates QA distances by `76, 54, 32, 28` for $n=8..11$. |
| **2** | **Critical** | `create_qubo_matrix` (L94–101) | **No TSP penalty constraints & decoupled 2-spin dimer QUBO** (`Q[in+j, jn+i] = Q[jn+i, in+j] = dist[i, j]`) | $E(\mathbf{x}) = \sum_{i<j} 2 d_{i,j} x_{i,j} x_{j,i} \ge 0$ has $3^{\binom{n}{2}} 2^n$ degenerate $E=0$ ground states independent of edge lengths and drops lower-triangle asymmetric costs `dist[j, i]`. SA effectively samples random anti-parallel directed graphs rather than minimizing TSP cost. |
| **3** | **High** | `solve_tsp_qaoa` (L45–51, L82, L91) | **Single-attempt partial timing (`best_time` returned instead of `total_qaoa_time`)** | Reported runtime covers **only 1 of 5** `sample_qubo` calls (whichever attempt last improved `best_distance`) and excludes QUBO creation and Python decoding over 5,000 samples. True wall-clock time is $\ge 5\times$ reported (`~37.6+ s` vs `7.53 s` at $n=11$). |
| **4** | **High** | `solve_tsp_qaoa` (L30, L35) & labels | **Terminology conflation (`SASampler` vs. QA / SQA / QAOA)** | Function is named `solve_tsp_qaoa` and labeled *"Quantum Annealing"*, while executing classical thermal Simulated Annealing (`oj.SASampler()`) rather than `oj.SQASampler()`, hardware QA, or gate-model QAOA. |
| **5** | **Medium** | `solve_tsp_qaoa` (L84–88) | **Redundant `if/else` resampling control flow** | Both branches execute `attempts += 1` with no `break`, so all `max_resamples = 5` attempts always run even when Attempt 1 succeeds (making `"Resampling..."` act as a failure log rather than an early-exit retry). |
| **6** | **Medium** | `solve_tsp_bruteforce` (L21) | **Unfixed start city checks $n!$ instead of $(n-1)!$ permutations** | Redundantly evaluates every directed cycle $n$ times, inflating Brute Force runtime by $8\times\text{–}11\times$ (`169.05 s` at $n=11$ vs. `~15.4 s` if city `0` were fixed). |
| **7** | **Low** | `generate_distance_matrix` (L8–14) | **Asymmetric matrices + repeated `seed=99` prefix correlation** | Matrices are asymmetric ATSP instances (never symmetrized), and re-seeding `99` per $n$ reuses the same leading flattened integer stream across $n=8,9,10,11$. |
| **8** | **Low** | Cell 0 (`!pip install openjij`) & `solve_tsp_serial` (L113–114) | **Dependency pinning & NumPy 2.x printing** | `openjij==0.9.2` downgrades `scipy` and `requests` (triggering a Colab warning) and requires `numpy<1.27`. Also `np.argmin` inserts `np.int64` elements into `tour`, which format as `np.int64(k)` under NumPy 2.0+. |

---

## 4. Recommended Future Enhancements (Documented Only — Notebook Untouched)

If extending this project in a future version (outside this documentation-only upgrade), the highest-leverage fixes are:

1. **Implement the canonical Lucas (2014) TSP QUBO** with city-position variables $x_{v,p}$, row/column one-hot penalty $A > \max d_{u,v}$, and wrap-around directed tour cost $d_{u,v} x_{u,p} x_{v,(p+1)\bmod n}$ (optionally fixing $x_{0,0} = 1$ to cut variables to $(n-1)^2$).
2. **Add the return-to-start edge** `total_distance += dist[current_city][0]` inside `solve_tsp_qaoa` before comparing against `best_distance` so all solvers optimize the exact same closed-tour objective.
3. **Measure end-to-end wall-clock time** around the entire `solve_tsp_qaoa(dist_matrix)` call in `compare_methods()` (matching Brute Force and Serial), and optionally log per-stage breakdown (`qubo_build`, `sa_sample`, `decode`).
4. **Compare `oj.SQASampler()` (Simulated Quantum Annealing) alongside `oj.SASampler()`** with fixed random seeds and multiple problem seeds (`seed = 0..9`) to measure mean/std optimality gaps.
5. **Fix city `0` in `solve_tsp_bruteforce`** (`for perm in permutations(range(1, n)):` prepending `0`) or add Held-Karp dynamic programming ($O(n^2 2^n)$) to enable exact ground-truth benchmarks up to $n = 18\text{–}20$.
