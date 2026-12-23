# Experiments, Numerical Results & Visual Analysis

This document archives every numerical result, route, timing metric, and Matplotlib visualization saved inside [`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb), together with an independent **closed-tour reconciliation audit** and exact **Held-Karp open-path optima** computed against the reconstructed `seed=99` distance matrices.

---

## 1. Experimental Setup (Verified from Notebook Outputs)

| Parameter | Value | Source |
| :--- | :--- | :--- |
| **Execution Platform** | Google Colab (`Python 3.10`, `manylinux_2_28_x86_64`) | Cell 0 pip logs & notebook metadata |
| **Solver Stack** | `openjij==0.9.2`, `dimod==0.12.18`, `jij-cimod==1.6.2`, `numpy==1.26.4`, `scipy==1.11.4` | Cell 0 stdout |
| **Problem Family** | Synthetic Asymmetric TSP (ATSP), off-diagonal weights $\sim \text{Uniform}\{1, \dots, 99\}$, diagonal $= 0$ | Cell 1, L8–14 (`generate_distance_matrix`) |
| **Random Seed** | `seed = 99` (re-seeded independently for each $n$) | Cell 1, L8–10 |
| **Problem Sizes Tested** | `n_values = range(8, 12)` $\implies n \in \{8, 9, 10, 11\}$ | Cell 1, L124 |
| **OpenJij Sampling Budget** | `oj.SASampler()`, `num_reads = 1000`, `max_resamples = 5` (`5,000` reads/instance; unseeded) | Cell 1, L35–44 |
| **Resampling Failure Logs** | `0` failed attempts across all $n \in \{8, 9, 10, 11\}$ | Cell 1 stdout |

---

## 2. Master Benchmark Results (`n = 8, 9, 10, 11`)

### 2.1 Distance & Optimality Gap Comparison (Raw Reported vs. Apples-to-Apples Closed Tour)

Because `solve_tsp_qaoa` omits the return edge `dist[tour[-1], 0]` while `solve_tsp_bruteforce` and `solve_tsp_serial` include it, the table below presents **both** the exact notebook-printed distances and the verified closed-tour distances (plus exact optimal open-path costs from city `0` computed via Held-Karp DP):

| $n$ | Brute Force Closed Opt | Optimal Open Path (from 0) | OpenJij Reported *(Open Path)* | Missing Return Edge (`last -> 0`) | OpenJij True Closed Tour | Serial Closed Tour | Gap vs. BF *(OpenJij Reported)* | Gap vs. BF *(OpenJij True Closed)* | Gap vs. BF *(Serial Closed)* |
| :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | **181** | 121 | `156` | `+76` (`6 -> 0`) | **232** | 248 | `-13.81%` *(invalid: open vs closed)* | `+28.18%` | `+37.02%` |
| **9** | **179** | 177 | `223` | `+54` (`8 -> 0`) | **277** | 260 | `+24.58%` | `+54.75%` | `+45.25%` |
| **10** | **145** | 132 | `215` | `+32` (`8 -> 0`) | **247** | 225 | `+48.28%` | `+70.34%` | `+55.17%` |
| **11** | **197** | 165 | `232` | `+28` (`10 -> 0`) | **260** | 260 | `+17.77%` | `+31.98%` | `+31.98%` |

**Key Observations on Solution Quality:**
- **Resolving the $n = 8$ Paradox (`156 < 181`):** On a closed tour, no valid route can beat Brute Force's global minimum of `181`. The notebook printed `156` solely because `solve_tsp_qaoa` summed only the 7 forward edges (`36+36+18+1+22+41+2 = 156`) and omitted the return arc `dist[6, 0] = 76`. Including that return arc brings the route to **`232`** (`+28.18%` above optimal). Even against the exact optimal *open* path from city `0` (`121`), `156` is `+28.93%` above optimal.
- **Re-Ranking Against Greedy Nearest Neighbor:** In the raw notebook plot, *"Quantum Annealing"* appears to beat *"Serial Traversal"* at all four sizes (`156 vs 248`, `223 vs 260`, `215 vs 225`, `232 vs 260`). Once the return edge is restored for a fair closed-tour comparison, OpenJij beats Serial only at **$n = 8$** (`232 vs 248`), loses to Serial at **$n = 9$** (`277 vs 260`) and **$n = 10$** (`247 vs 225`), and **ties** Serial exactly at **$n = 11$** (`260 vs 260`).

---

### 2.2 Runtime & Scaling Benchmark

| $n$ | Permutations Checked ($n!$) | Brute Force Time (s) | BF Throughput (perms/s) | OpenJij Reported Time (1 Attempt, s) | Est. OpenJij 5-Attempt SA Time ($\approx 5\times$, s) | Serial Time (s) | Speedup: BF / OpenJij (1-Attempt) | Speedup: BF / OpenJij (Est. 5-Attempt) | Ratio: OpenJij (1-Attempt) / Serial |
| :-: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **8** | 40,320 | `0.270586` | ~149,010 | `2.448965` | ~12.24 | `0.000199` | `0.11x` | `0.02x` | `12,306x` |
| **9** | 362,880 | `1.211793` | ~299,457 | `3.423241` | ~17.12 | `0.000182` | `0.35x` | `0.07x` | `18,809x` |
| **10** | 3,628,800 | `14.667758` | ~247,400 | `4.696800` | ~23.48 | `0.000153` | **`3.12x`** | `0.62x` | `30,698x` |
| **11** | 39,916,800 | `169.050248` | ~236,124 | `7.526094` | ~37.63 | `0.000169` | **`22.46x`** | **`4.49x`** | `44,533x` |

**Key Observations on Runtime:**
- **Factorial Wall in Brute Force:** Increasing $n$ by 1 multiplies runtime roughly by $n$: `0.27 s` $\to$ `1.21 s` ($4.48\times$) $\to$ `14.67 s` ($12.10\times$) $\to$ `169.05 s` ($11.53\times$). Extrapolating at ~240k perms/s, $n = 12$ ($12! = 479{,}001{,}600$) would require **~33 minutes**.
- **Smooth Polynomial Scaling in OpenJij SA:** Single-attempt `sample_qubo` time grows gently with $n^2$ variables (`64 -> 81 -> 100 -> 121`): `2.45 s` $\to$ `3.42 s` ($1.40\times$) $\to$ `4.70 s` ($1.37\times$) $\to$ `7.53 s` ($1.60\times$). Even accounting for all 5 resampling attempts (~37.6 s at $n=11$, excluding Python decoding overhead), SA overtakes unoptimized $n!$ Brute Force decisively by $n = 11$.
- **Sub-Millisecond Greedy Baseline:** `solve_tsp_serial` remains flat at `0.15–0.20 ms` across $n = 8 \dots 11$—more than $10^4\times$ faster than a single SA attempt and $10^6\times$ faster than Brute Force at $n = 11$.

---

## 3. Edge-by-Edge Route Verification (Reconstructed from `seed = 99`)

Every route printed by Cell 1 was cross-checked directly against the deterministic matrices produced by `generate_distance_matrix(n, seed=99)`:

### $n = 8$ Cities
- **Brute Force:** `(0, 3, 7, 4, 5, 6, 1, 2)` $\to$ edges `[41, 18, 1, 23, 2, 12, 24]` (open `121`) + return `2->0` (`60`) = **`181`** (exact match).
- **OpenJij (`solve_tsp_qaoa`):** `[0, 1, 3, 7, 4, 2, 5, 6]` $\to$ edges `[36, 36, 18, 1, 22, 41, 2]` = **`156`** (reported open match); + return `6->0` (`76`) = **`232`** true closed.
- **Serial (`solve_tsp_serial`):** `[0, 1, 2, 4, 5, 6, 7, 3]` $\to$ edges `[36, 24, 13, 23, 2, 78, 12]` (open `188`) + return `3->0` (`60`) = **`248`** (exact match).

### $n = 9$ Cities
- **Brute Force:** `(0, 3, 4, 6, 7, 8, 2, 5, 1)` $\to$ edges `[41, 18, 13, 24, 36, 22, 21, 2]` (open `177`) + return `1->0` (`2`) = **`179`** (exact match).
- **OpenJij (`solve_tsp_qaoa`):** `[0, 3, 4, 5, 1, 2, 6, 7, 8]` $\to$ edges `[41, 18, 6, 2, 36, 60, 24, 36]` = **`223`** (reported open match); + return `8->0` (`54`) = **`277`** true closed.
- **Serial (`solve_tsp_serial`):** `[0, 1, 2, 5, 4, 6, 7, 8, 3]` $\to$ edges `[36, 36, 21, 12, 13, 24, 36, 34]` (open `212`) + return `3->0` (`48`) = **`260`** (exact match).

### $n = 10$ Cities
- **Brute Force:** `(0, 9, 6, 1, 8, 3, 7, 5, 4, 2)` $\to$ edges `[2, 8, 24, 3, 12, 23, 34, 13, 13]` (open `132`) + return `2->0` (`13`) = **`145`** (exact match).
- **OpenJij (`solve_tsp_qaoa`):** `[0, 1, 4, 2, 3, 7, 5, 9, 6, 8]` $\to$ edges `[36, 49, 13, 21, 23, 34, 12, 8, 19]` = **`215`** (reported open match); + return `8->0` (`32`) = **`247`** true closed.
- **Serial (`solve_tsp_serial`):** `[0, 9, 5, 4, 6, 3, 1, 8, 2, 7]` $\to$ edges `[2, 4, 13, 2, 12, 18, 3, 95, 48]` (open `197`) + return `7->0` (`28`) = **`225`** (exact match).

### $n = 11$ Cities
- **Brute Force:** `(0, 9, 3, 8, 2, 1, 7, 6, 5, 4, 10)` $\to$ edges `[2, 40, 6, 24, 21, 3, 12, 36, 12, 13]` (open `169`) + return `10->0` (`28`) = **`197`** (exact match).
- **OpenJij (`solve_tsp_qaoa`):** `[0, 3, 1, 5, 8, 7, 6, 4, 2, 9, 10]` $\to$ edges `[41, 22, 60, 12, 4, 12, 28, 2, 18, 33]` = **`232`** (reported open match); + return `10->0` (`28`) = **`260`** true closed.
- **Serial (`solve_tsp_serial`):** `[0, 9, 10, 7, 6, 2, 1, 3, 8, 5, 4]` $\to$ edges `[2, 33, 14, 12, 19, 21, 49, 6, 38, 12]` (open `206`) + return `4->0` (`54`) = **`260`** (exact match).

---

## 4. Walkthrough of the Two Embedded Notebook Plots

Cell 1 saves two Matplotlib figures configured with `figsize=(10, 6)` (`text/plain`: `<Figure size 1000x600 with 1 Axes>`, exported as `850x547` px PNGs via Colab tight-bbox rendering) directly inside [`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb):

### Figure 1: `"Comparison of Quantum Annealing, Brute Force, and Serial Traversal for TSP"`

- **Axes:** X = `Number of Cities (n)` (`8.0` to `11.0`, ticks every `0.5`), Y = `Total Distance` (`~140` to `~265`), with background grid and bottom-right legend.
- **Plotted Series:**
  - **Quantum Annealing** (solid blue, circle `o`): `(8, 156) -> (9, 223) -> (10, 215) -> (11, 232)`
  - **Brute Force** (dashed orange, cross `x`): `(8, 181) -> (9, 179) -> (10, 145) -> (11, 197)`
  - **Serial Traversal** (dash-dot green, square `s`): `(8, 248) -> (9, 260) -> (10, 225) -> (11, 260)`
- **Visual Highlights & Diagnostic Reading:**
  - At $n = 8$, the blue *"Quantum Annealing"* curve visibly dips **below** the dashed orange *"Brute Force"* curve (`156` vs. `181`) before crossing back above it between $n = 8$ and $n = 9$. This visual crossing is the direct signature of the omitted return edge in `solve_tsp_qaoa`.
  - All three curves dip at $n = 10$ because the `seed=99` $10 \times 10$ instance happens to contain an unusually low-cost cycle (`145`, mean edge weight `47.88`—the lowest mean among the four sizes).
  - The green *"Serial Traversal"* curve sits highest at every $n$ in this unadjusted plot, whereas restoring the return edge places the blue curve above green at $n = 9$ and $n = 10$ and coincident with green at $n = 11$.

### Figure 2: `"Time Comparison for TSP Solution Methods"`

- **Axes:** X = `Number of Cities (n)` (`8.0` to `11.0`, ticks every `0.5`), Y = `Time Taken (seconds)` (`0` to `~175`), with background grid and top-left legend.
- **Plotted Series:**
  - **Quantum Annealing** (solid blue, circle `o`): `(8, 2.45) -> (9, 3.42) -> (10, 4.70) -> (11, 7.53)`
  - **Brute Force** (dashed orange, cross `x`): `(8, 0.27) -> (9, 1.21) -> (10, 14.67) -> (11, 169.05)`
  - **Serial Traversal** (dash-dot green, square `s`): visually flat along `y = 0` (`~0.00015–0.00020 s`)
- **Visual Highlights & Diagnostic Reading:**
  - Clearly captures the **exponential/factorial runtime explosion** of Brute Force: nearly flat at $n = 8, 9$, crossing above the single-attempt SA curve just after $n = 9$ (around $n \approx 9.2$ on the interpolated line), climbing to `14.67 s` at $n = 10$, and spiking steeply to `169.05 s` at $n = 11$.
  - The blue *"Quantum Annealing"* curve stays visually near the bottom of the 0–175 s y-axis (`2.45 s` $\to$ `7.53 s`), illustrating why approximate/annealing solvers are essential beyond $n \approx 10$—even though the plotted blue values represent a single 1,000-read `sample_qubo` call rather than the full 5-attempt wall-clock time.

---

## 5. Reproduction Guide & Stochastics Notes

To reproduce the benchmark locally or in Google Colab without modifying [`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb):

1. **Install compatible dependencies (Python 3.10 recommended to match Colab):**
   ```bash
   pip install openjij==0.9.2 "numpy<1.27.0" "scipy<1.12.0" matplotlib jupyter
   ```
2. **Execute Cell 1 in Jupyter / Colab:**
   - **Exact Reproduction Guaranteed:** `generate_distance_matrix(n, seed=99)`, `solve_tsp_bruteforce`, and `solve_tsp_serial` are 100% deterministic under legacy `np.random.seed(99)` and reproduce the exact saved routes and distances (`181, 179, 145, 197` and `248, 260, 225, 260`).
   - **Expected Stochastic Variation:** Because `oj.SASampler().sample_qubo(Q, num_reads=1000)` does not pass a fixed `seed`, the OpenJij routes and open-path distances vary slightly across runs (typically in the `~150–245` open-path range for $n = 8 \dots 11$).
   - **Runtime Expectation:** Hardware-dependent; expect `~2–4 minutes` total on a typical laptop/Colab CPU (dominated by $11!$ Brute Force permutations and $4 \times 5 \times 1{,}000 = 20{,}000$ total SA reads).
