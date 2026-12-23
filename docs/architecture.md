# Architecture & Repository Overview

This document provides a complete structural map of the **`quantum-annealing-tsp-benchmark`** repository: its file layout, Jupyter notebook composition, execution architecture, runtime dependency snapshot, and Git history.

---

## 1. Repository Layout

The entire executable implementation lives inside a single Google Colab notebook ([`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb)), accompanied by its MIT license and this documentation suite:

```text
quantum-annealing-tsp-benchmark/
├── README.md                         # High-level project showcase and documentation index
├── LICENSE                           # MIT License (Copyright 2024 Manish Gayen)
├── QCS_Project_Manish_Yash.ipynb     # Self-contained Colab notebook (156,422 bytes; 3 code cells)
├── archived/
│   └── README.md                     # Exact byte-for-byte archive of the original README.md
└── docs/
    ├── architecture.md               # This file: layout, pipeline, call flow, environment & git log
    ├── problem-formulation.md        # Asymmetric TSP instances, implemented QUBO/Ising & Lucas (2014)
    ├── theory-and-algorithms.md      # QA/SA/SQA/QAOA foundations & algorithmic complexity
    ├── code-walkthrough.md           # Complete cell/line walkthrough & forensic quirks catalogue
    └── experiments-and-results.md    # Full n=8..11 numerical archive, closed-tour audit & plots
```

---

## 2. Notebook Structure & Metadata

Inspecting [`QCS_Project_Manish_Yash.ipynb`](../QCS_Project_Manish_Yash.ipynb) as JSON (`nbformat 4.0`) reveals a compact 3-cell Google Colab notebook with saved stdout and embedded PNG plot outputs:

| Attribute | Value |
| :--- | :--- |
| **File Size** | `156,422` bytes (includes two base64-encoded Matplotlib PNGs totaling `103,153` decoded bytes) |
| **Format** | Jupyter Notebook Format `4.0` (`nbformat: 4`, `nbformat_minor: 0`) |
| **Kernel** | `python3` (`Python 3`) |
| **Environment Provenance** | Google Colab (`metadata.colab.provenance: []`, base URI `https://localhost:8080/`) |
| **Project Attribution** | Filename `QCS_Project_Manish_Yash.ipynb` — Quantum Computing Systems (QCS) project by **Manish Gayen** and **Yash** |
| **Total Cells** | **3 cells** (`0` Markdown cells, `3` Code cells) |

### Cell-by-Cell Inventory

| Cell Index | Cell Type | Execution Count | Source Lines | Saved Outputs | Role |
| :---: | :---: | :---: | :---: | :---: | :--- |
| **Cell 0** | `code` | `1` | `1` | `1` (`stream:stdout`) | Installs `openjij` (`!pip install openjij`) in Colab |
| **Cell 1** | `code` | `4` | `200` | `3` (`1` stdout + `2` `image/png`) | Imports, all 6 functions, `compare_methods()` run over $n \in \{8,9,10,11\}$, and 2 plots |
| **Cell 2** | `code` | `None` | `0` | `0` | Empty trailing code cell |

> **Session History Note:** Cell 1 has `execution_count = 4`, indicating the main benchmark cell was refined and re-executed three times inside the Colab runtime before the notebook was downloaded and committed.

---

## 3. System Pipeline & Function Call Architecture

Cell 1 is structured as a single flat Python module containing **6 functions** orchestrated by `compare_methods()`. There are no external data files, classes, or helper modules—every problem instance is generated synthetically in memory on each loop iteration.

### High-Level Dataflow

```mermaid
flowchart TD
    START["compare_methods() — Loop n in range(8, 12)"] --> GEN["generate_distance_matrix(n, seed=99) -> n x n int matrix"]

    GEN --> BF["solve_tsp_bruteforce(dist)"]
    GEN --> QA["solve_tsp_qaoa(dist)"]
    GEN --> SER["solve_tsp_serial(dist)"]

    subgraph QA_SUB["OpenJij QUBO + SA Sub-Pipeline (solve_tsp_qaoa)"]
        direction TB
        QM["create_qubo_matrix(dist) -> n^2 x n^2 float64 Q"] --> LOOP["While attempts < 5"]
        LOOP --> SAMPLER["oj.SASampler().sample_qubo(Q, num_reads=1000)"]
        SAMPLER --> DECODE["Iterate 1,000 samples -> greedy path walk from city 0"]
        DECODE --> BEST["Keep min open-path distance + that attempt's sample_qubo time"]
    end

    QA --> QA_SUB

    BF --> STORE["Collect routes, distances, times into 9 lists"]
    BEST --> STORE
    SER --> STORE

    STORE --> PRINT["Print formatted summary block per n (8, 9, 10, 11)"]
    STORE --> PLOT1["Figure 1 (10x6): Total Distance vs Number of Cities"]
    STORE --> PLOT2["Figure 2 (10x6): Time Taken (seconds) vs Number of Cities"]
```

### Runtime Execution Sequence (`compare_methods`)

```mermaid
sequenceDiagram
    participant Main as compare_methods()
    participant Gen as generate_distance_matrix()
    participant BF as solve_tsp_bruteforce()
    participant QAOA as solve_tsp_qaoa()
    participant QUBO as create_qubo_matrix()
    participant OJ as oj.SASampler()
    participant Ser as solve_tsp_serial()
    participant Plt as matplotlib.pyplot

    loop For n in 8, 9, 10, 11
        Main->>Gen: generate_distance_matrix(n, seed=99)
        Gen-->>Main: dist (n x n asymmetric integer array)

        Note over Main,BF: Timed externally with time.time()
        Main->>BF: solve_tsp_bruteforce(dist)
        BF-->>Main: (best_tour, min_distance)

        Main->>QAOA: solve_tsp_qaoa(dist)
        QAOA->>QUBO: create_qubo_matrix(dist)
        QUBO-->>QAOA: Q (n^2 x n^2 float64 matrix)
        loop attempts = 0 .. 4 (always 5 calls)
            Note over QAOA,OJ: Only sample_qubo() is timed internally
            QAOA->>OJ: sample_qubo(Q, num_reads=1000)
            OJ-->>QAOA: Response (1,000 binary samples)
            QAOA->>QAOA: Decode each sample greedily from city 0
        end
        QAOA-->>Main: (best_tour, best_distance, best_time)

        Note over Main,Ser: Timed externally with time.time()
        Main->>Ser: solve_tsp_serial(dist)
        Ser-->>Main: (tour, total_distance)
    end

    Main->>Main: Print all 4 city-count blocks to stdout
    Main->>Plt: Render Distance Comparison (10x6 figure)
    Main->>Plt: Render Time Comparison (10x6 figure)
```

---

## 4. Runtime Environment & Dependency Footprint

Cell 0 (`!pip install openjij`) captured the exact package installation graph inside Google Colab (`Python 3.10`, `manylinux_2_28_x86_64`):

| Package | Resolved Version | Role in Notebook | Installation Notes from Cell 0 Output |
| :--- | :---: | :--- | :--- |
| `openjij` | `0.9.2` | Provides `oj.SASampler()` QUBO solver | Installed (`11.8 MB` wheel) |
| `dimod` | `0.12.18` | D-Wave Ocean BQM/Response container used by OpenJij | Installed as `openjij` dependency (`dimod<0.13.0`) |
| `jij-cimod` | `1.6.2` | C++ Binary Quadratic Model backend for OpenJij | Installed as `openjij` dependency (`>=1.6.0,<1.7.0`) |
| `numpy` | `1.26.4` | RNG distance matrices, QUBO matrix `Q`, `np.argmin` | Pre-satisfied in Colab (`numpy<1.27.0,>=1.17.3`) |
| `scipy` | `1.11.4` | Transitive dependency of `openjij` | Downgraded from Colab's pre-installed `1.13.1` (`scipy<1.12.0`) |
| `requests` | `2.31.0` | Transitive dependency of `openjij` | Downgraded from Colab's `2.32.3` (`<2.32.0`), emitting a non-fatal `google-colab 1.0.0` resolver warning |
| `matplotlib` | *(Colab default)* | Renders the 2 comparison line plots (`plt.figure`, `plt.plot`, `plt.show`) | Pre-installed in Colab |
| `time`, `itertools` | *(Python 3.10 stdlib)* | Wall-clock benchmarking (`time.time`) & exact enumeration (`permutations`) | Standard library |

---

## 5. Key Architectural Design Choices & Trade-offs

1. **Zero External Datasets (Deterministic Synthetic Benchmarks):** Generating integer distance matrices on the fly via `np.random.seed(99)` makes the notebook completely portable without needing TSPLIB files. However, resetting `seed=99` independently for each $n$ causes the first row/prefix entries of successive matrices to repeat (detailed in [`docs/problem-formulation.md`](problem-formulation.md)).
2. **Self-Contained Single-Cell Script:** Placing all imports, helper functions, execution, and plotting inside Cell 1 makes running the entire experiment a one-click Colab action, at the cost of coupling solver definitions with the ~3.5-minute benchmark execution.
3. **Dense NumPy QUBO Interface (`n^2 x n^2`):** Passing a dense NumPy array directly to `sampler.sample_qubo(Q)` keeps `create_qubo_matrix` to 8 lines of code, though at $n = 11$ only $110$ of the $14{,}641$ matrix entries (`0.75%`) are non-zero—a sparse dictionary `{(u, v): weight}` would scale far better for larger $n$.
4. **Decoupled Solver vs. Tour Decoder:** Rather than enforcing TSP feasibility inside the QUBO via quadratic penalty terms, the notebook delegates tour construction to a post-processing Python walk over each sampled binary vector. This guarantees valid paths are easily extracted without tuning Lagrange penalty weights, but breaks the alignment between QUBO energy minimization and actual TSP tour length (analyzed in [`docs/problem-formulation.md`](problem-formulation.md) and [`docs/code-walkthrough.md`](code-walkthrough.md)).

---

## 6. Repository Git History

Prior to this documentation upgrade, the repository had **5 commits** on `main`:

| Commit | Date (`+0530`) | Author | Message | Summary of Change |
| :---: | :---: | :--- | :--- | :--- |
| `0efeea6` | `2024-11-17 13:40:30` | Manish Gayen | `Create LICENSE` | Added MIT License (`21` lines) |
| `91e6af7` | `2024-11-17 13:41:40` | Manish Gayen | `Create README.md` | Initial 3-line stub README |
| `371a23f` | `2024-11-18 02:39:06` | Manish Gayen | `uploaded changes` | Uploaded executed Colab notebook `QCS_Project_Manish_Yash.ipynb` (`374` JSON lines) |
| `a2fc1c4` | `2026-03-19 12:05:40` | Manish Gayen | `readme updated` | Expanded README with overview, methods, implementation summary, $n=11$ key result, and `pip install openjij` |
| `4a8ccb2` | `2026-03-19 12:06:19` | Manish Gayen | `Update README.md` | Removed the 5-line `Installation` section (preserved verbatim in [`archived/README.md`](../archived/README.md)) |
