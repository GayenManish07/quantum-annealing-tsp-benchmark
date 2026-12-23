# Theory & Algorithms: Quantum Annealing, OpenJij SA, and Classical TSP Solvers

This document explains the theoretical background of **Quantum Annealing (QA)**, clarifies the exact solver executed by [`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb) (**OpenJij `SASampler`** vs. **Simulated Quantum Annealing** and **QAOA**), and analyzes the mechanics and computational complexity of all three benchmarked TSP algorithms.

---

## 1. Quantum Annealing & Adiabatic Optimization Theory

### 1.1 Transverse-Field Ising Hamiltonian

In physical **Quantum Annealing** (Kadowaki & Nishimori, 1998; Farhi et al., 2000), a combinatorial optimization problem is encoded as the ground state of a classical **problem Hamiltonian** $H_P$ written in Pauli-$Z$ operators ($\sigma_i^z$, eigenvalues $\pm 1$):

$$
H_P = \sum_{i} h_i \sigma_i^z + \sum_{i < j} J_{ij} \sigma_i^z \sigma_j^z
$$

The quantum system is initialized in the known, easily prepared ground state (uniform superposition $|+\rangle^{\otimes N}$) of a non-commuting **driver (transverse-field) Hamiltonian**:

$$
H_0 = -\sum_{i=1}^{N} \sigma_i^x
$$

Over the annealing time $t \in [0, T]$ (dimensionless schedule parameter $s = t/T \in [0, 1]$), the system evolves under the time-dependent Hamiltonian:

$$
H(s) = A(s)\, H_0 + B(s)\, H_P
$$

with monotonic schedule functions satisfying $A(0) \gg B(0) \approx 0$ and $A(1) \approx 0 \ll B(1)$. By the **Adiabatic Theorem**, if the evolution is slow compared to the inverse squared minimum spectral gap $\Delta_{\min}^{-2}$ between the instantaneous ground state and first excited state, the system tracks the ground state from $s = 0$ to $s = 1$ and measures an optimal solution of $H_P$ with high probability.

### 1.2 Quantum Tunneling vs. Thermal Hopping

- **Quantum Annealing (QA):** Uses the transverse field $A(s) \sigma_i^x$ to induce **quantum tunneling** through tall, narrow energy barriers separating local minima.
- **Classical Simulated Annealing (SA):** Replaces the transverse field with a classical **inverse temperature schedule** $\beta(t) = 1 / T(t)$ (sweeping from hot $\beta_{\min}$ to cold $\beta_{\max}$). State transitions jump **over** energy barriers via Metropolis-Hastings thermal fluctuations with acceptance probability $\min(1, e^{-\beta \Delta E})$.
- **Simulated Quantum Annealing (SQA):** Simulates a quantum transverse-field Ising model on classical CPUs via **Path-Integral Monte Carlo (PIMC)** using a **Suzuki-Trotter decomposition** across $M$ coupled classical replicas (Trotter slices).

---

## 2. Terminology Clarification: QA vs. SQA vs. SA vs. QAOA

A crucial recall point for this repository is that three distinct optimization paradigms are conflated in the notebook's identifiers and prose:

| Concept | Where Referenced in Repo | Physical / Algorithmic Mechanism | Implemented in Notebook? |
| :--- | :--- | :--- | :---: |
| **Classical Simulated Annealing (SA)** | `sampler = oj.SASampler()` (Cell 1, L35) | Classical thermal Monte Carlo (`jij-cimod` C++ single-spin-flip sweeps over $\beta_{\min} \to \beta_{\max}$) | **YES (actual solver run)** |
| **Simulated Quantum Annealing (SQA)** | Legacy README (*"simulated quantum annealing via OpenJij"*) | Path-Integral Monte Carlo over Trotter slices (`oj.SQASampler()` in OpenJij) | No (`SQASampler` is never imported or called) |
| **Hardware Quantum Annealing (QA)** | Comments, print labels, plot legends (*"Quantum Annealing"*) | Physical superconducting flux qubits (e.g., D-Wave QPU) executing $H(s) = A(s) H_0 + B(s) H_P$ | No (runs entirely on CPU via OpenJij) |
| **QAOA** | Function name `solve_tsp_qaoa(dist)` and `qaoa_*` list names | Gate-model variational quantum circuit alternating $e^{-i\gamma_k H_P}$ and $e^{-i\beta_k H_0}$ with a classical optimizer | No (pure QUBO annealing interface, no quantum circuits) |

### Exact OpenJij `SASampler` Configuration in the Notebook

Cell 1 invokes OpenJij `0.9.2` with minimal explicit parameters:

```python
sampler = oj.SASampler()
num_reads = 1000
max_resamples = 5
# Inside while attempts < max_resamples:
response = sampler.sample_qubo(Q, num_reads=num_reads)
```

- **Explicitly set:** `num_reads = 1000` per `sample_qubo` call, repeated across `max_resamples = 5` calls (**5,000 total SA reads** per city count $n$).
- **Left at OpenJij `0.9.2` defaults:** `beta_min` (auto-estimated from maximum energy change), `beta_max` (auto-estimated from minimum non-zero energy change), `num_sweeps`, `schedule` (geometric cooling schedule in $\beta$), `step_num`, `reinitialize_state`, and `seed` (random per run, making OpenJij outputs non-deterministic across executions).

---

## 3. Classical Baselines Benchmarked in the Notebook

### 3.1 Exact Exhaustive Enumeration (`solve_tsp_bruteforce`)

Enumerates every tuple `perm` in `itertools.permutations(range(n))` and computes the closed tour length:

$$
L_{\text{closed}}(\text{perm}) = \sum_{i=0}^{n-2} d_{\text{perm}[i],\,\text{perm}[i+1]} + d_{\text{perm}[n-1],\,\text{perm}[0]}
$$

- **Guarantee:** Always finds the **global optimum** of the asymmetric closed TSP.
- **Time Complexity:** $O(n \cdot n!)$ — sums $n$ edges across all $n!$ permutations.
- **Space Complexity:** $O(n)$ — `itertools.permutations` yields tuples lazily as a generator; only `best_tour` is stored.
- **Redundant $n\times$ Cyclic Symmetry:** Every directed cycle of length $n$ has $n$ equivalent cyclic shifts (e.g., `(0, 3, 7, ...)` and `(3, 7, ..., 0)` have identical closed cost). Because `solve_tsp_bruteforce` does not fix `perm[0] = 0`, it evaluates every distinct directed cycle **$n$ times**. Fixing start city `0` would reduce evaluations from $n!$ to $(n - 1)!$ (an $11\times$ reduction at $n = 11$: $3{,}628{,}800$ vs. $39{,}916{,}800$ permutations).
- **Deterministic Canonical Start City:** Because `itertools.permutations(range(n))` generates permutations in lexicographic order and updates `best_tour` only on strict `<`, the winning tuple is always the cyclic shift starting with city `0`.

### 3.2 Greedy Nearest-Neighbor Heuristic (`solve_tsp_serial`)

Named `solve_tsp_serial` (commented `# TSP (simple traversal)` and labeled `"Serial Traversal"` in plots; referred to as *"Greedy (Nearest Neighbor)"* in [`archived/README.md`](../archived/README.md)):

1. Initializes `current_city = 0`, `visited[0] = True`, `tour = [0]`.
2. Repeats $n - 1$ times: evaluates `[dist[current_city, i] if not visited[i] else np.inf for i in range(n)]`, picks `next_city = np.argmin(...)` (breaking ties by smallest city index), appends to `tour`, and adds `dist[current_city, next_city]`.
3. Closes the tour by adding `dist[current_city, tour[0]]`.

- **Time Complexity:** $O(n^2)$ ($n - 1$ steps, each scanning $n$ cities).
- **Space Complexity:** $O(n)$.
- **Failure Mode (Myopic Horizon Trap):** Choosing locally cheap outgoing edges early often leaves only high-cost edges at the end of the tour or for the forced return to city `0`. For example, at $n = 10$, `solve_tsp_serial` picks cheap early edges (`2, 4, 13, 2, 12, 18, 3`) before getting trapped on edge `8 -> 2` of weight **`95`** followed by `2 -> 7` (`48`) and return `7 -> 0` (`28`).

---

## 4. Mechanics of `solve_tsp_qaoa` & Greedy Graph-Walk Decoder

### 4.1 Hybrid Sampling + Decoding Flow

```mermaid
flowchart LR
    Q["QUBO Matrix Q (n^2 x n^2, E = sum 2*d_ij*x_ij*x_ji)"] --> SA["oj.SASampler().sample_qubo(Q, num_reads=1000)"]
    SA --> SAMP["Sample Binary Vector solution (length n^2)"]
    SAMP --> WALK["Start current_city = 0, tour starts with 0"]
    WALK --> SCAN["Scan j = 0..n-1: pick FIRST unvisited j with solution(cur*n + j) == 1"]
    SCAN -->|"Found j"| STEP["Append j, add dist(cur, j), set cur = j"]
    STEP -->|"len(tour) < n"| SCAN
    SCAN -->|"No outgoing edge"| DROP["Discard incomplete path (len < n)"]
    STEP -->|"len(tour) == n"| EVAL["Compare open-path sum vs best_distance (NO return edge)"]
```

For each of the `5` resampling attempts (`1,000` samples each):
1. `sampler.sample_qubo(Q, num_reads=1000)` returns a `dimod.SampleSet` iterated via `response.data()`.
2. Each `sample[0]` is a dict mapping variable index `0 .. n^2 - 1` to `0` or `1`.
3. Starting at `current_city = 0`, the decoder scans `j` in ascending order `0, 1, ..., n - 1` and takes the **first** unvisited city `j` with `solution[current_city * n + j] == 1` (`break` immediately on first match).
4. If the walk stalls before visiting all `n` cities (`not found_next_city`), the sample is discarded.
5. If `len(tour) == n`, it checks `total_distance < best_distance` (summing only the $n - 1$ traversed edges) and records `best_tour`, `best_distance`, and `best_time = attempt_time`.

### 4.2 Analytical Valid-Path Yield of the Greedy Decoder

Why does `solve_tsp_qaoa` **never** trigger `"Attempt X failed. Resampling..."` in the saved notebook run even though $Q$ contains no TSP path constraints?

As derived in [`docs/problem-formulation.md`](problem-formulation.md#3-exact-qubo-to-ising-mapping--physical-interpretation), $Q$ decouples into $\binom{n}{2}$ independent 2-spin dimers whose three zero-energy ground states $(0,0), (1,0), (0,1)$ are energetically degenerate. At the end of SA cooling, each independent directed edge variable satisfies $P(x_{u, v} = 1) \approx 1/3$ independently across all unordered pairs $\{u, v\}$.

During the greedy walk from city `0`, when $k$ cities have been visited and $m = n - k$ unvisited cities remain, none of the pairs between `current_city` and those $m$ unvisited cities have been queried before. Thus the probability that **at least one** unvisited city `j` has `solution[current_city * n + j] == 1` is:

$$
P(\text{step succeeds with } m \text{ unvisited}) \approx 1 - \left(\frac{2}{3}\right)^m
$$

Multiplying over $m = n - 1, n - 2, \dots, 1$, the probability that a single SA sample yields a complete length-$n$ Hamiltonian path is:

$$
P_{\text{valid}}(n) \approx \prod_{m=1}^{n-1} \left(1 - \left(\frac{2}{3}\right)^m\right)
$$

| Cities ($n$) | Theoretical $P_{\text{valid}}(n)$ | Expected Valid Paths per 1,000 Reads | Expected Valid Paths Across 5 Attempts (5,000 Reads) | Probability of 0 Valid Paths in Attempt 1 |
| :---: | :---: | :---: | :---: | :---: |
| **8** | `0.0780` (7.80%) | ~78.0 | ~390 | $< 10^{-35}$ |
| **9** | `0.0749` (7.49%) | ~74.9 | ~375 | $< 10^{-33}$ |
| **10** | `0.0730` (7.30%) | ~73.0 | ~365 | $< 10^{-32}$ |
| **11** | `0.0717` (7.17%) | ~71.7 | ~359 | $< 10^{-32}$ |

This analytical model explains both observed behaviors in the notebook:
1. **100% Attempt-1 Success:** With ~72–78 valid paths per 1,000 reads, Attempt 1 virtually always succeeds.
2. **Moderate Heuristic Quality:** Taking the minimum over ~360–390 essentially random lexicographic-first paths from city `0` beats an average random tour (~450–500 total weight) by extreme-value sampling, landing in the ~232–277 closed-tour range (comparable to Greedy Nearest Neighbor, but far from Brute Force's 145–197 global optimum).

---

## 5. Side-by-Side Complexity Summary

| Algorithm | Function | Time Complexity | Space Complexity | Deterministic? | Scaling on $n = 8 \to 11$ |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Brute Force** | `solve_tsp_bruteforce` | $O(n \cdot n!)$ | $O(n)$ | Yes | Factorial blow-up (`0.27 s` $\to$ `169.05 s`) |
| **OpenJij SA + Decoder** | `solve_tsp_qaoa` | $O(n^4 + R \cdot A \cdot S \cdot n^2)$ | $O(n^4)$ dense `Q` + $O(R \cdot n^2)$ response | No (unseeded SA) | Mild polynomial growth (`2.45 s` $\to$ `7.53 s` per attempt) |
| **Nearest Neighbor** | `solve_tsp_serial` | $O(n^2)$ | $O(n)$ | Yes | Nearly flat sub-ms (`0.00015–0.00020 s`) |

*(Where $A = 5$ is `max_resamples`, $R = 1{,}000$ is `num_reads`, and $S$ is OpenJij's default sweep count per read.)*
