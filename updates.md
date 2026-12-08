**Researcher:** Arthur Santos (DCOMP - UFSJ)  
**Repository:** [Modular Evaluation and Enhancement of VillageNet for Unsupervised Clustering](https://github.com/ArthurHMS/VillageNet-Modular-Clustering)

---

## Week 1 — November 7, 2026

### 1. Progress Summary
* **Scope Definition and Initial Documentation:** Prepared the 5-minute presentation slides and formal LaTeX research proposal, defining the bottlenecks in Steps 1, 3, and 4 of the original VillageNet algorithm (Ballal et al., 2026).
* **Environment and Repository Setup:** Created the GitHub repository and configured the local Python (`venv`) environment integrated with VS Code (`villagenet_experiments.ipynb`).
* **`ModularVillageNet` Class Implementation:** Implemented all 5 steps of VillageNet in a modular, decoupled design:
  * **Step 1 (Village Creation / Voronoi):** Implemented `kmeans_random` (paper default with 1 random initialization), `kmeans++`, `minibatch`, and alternate `kmedoids` updates. The current medoid helper is not the full PAM swap algorithm.
  * **Steps 2 and 3 (Boundary $\eta$ and Inter-Village Graph):** Vectorized geometric projection onto the line connecting centroids, selection of the $\eta = 30$ nearest external points via `np.argpartition`, and two weighting options for the adjacency matrix $A_{UV}$: `discrete` (original simple count) and `continuous` (Gaussian decay by distance to the boundary).
  * **Step 4 (Community Detection):** Integrated `leiden`, `louvain_igraph`, `infomap`, and `spectral` (with automatic cluster count $k$ estimation via the Laplacian *eigengap* heuristic).
* **First Benchmark Battery (Public Datasets):** Ran a comparative evaluation of the 8 initial configurations (Experiments 1 and 2) on *Wine* ($m^*=3$), *Breast Cancer* ($m^*=2$), and scikit-learn `load_digits` ($m^*=10$), recording NMI, ARI, Silhouette, cluster count error $|m - m^*|$, and runtime.

---

### 2. Preliminary Results and Key Findings

These are single-seed results from the initial modular implementation, which did not yet include a WLCF reference baseline. They are exploratory and should not be interpreted as a direct comparison with the original paper.

| Dataset | Best Tested Configuration | NMI (Original Paper) | NMI (Our Test) | ARI (Original Paper) | ARI (Our Test) | Inferred $m$ (True $m^*$) | Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Wine** ($m^*=3$) | `KMeans-Random + Discrete + Leiden/Infomap` | $0.8400$ | **$0.8920$** | $0.8600$ | **$0.9134$** | $3$ ($3$) | $0.0023\text{s}$ |
| **Breast Cancer** ($m^*=2$) | `KMeans-Random + Discrete + Infomap` | $0.5300$ | **$0.6225$** | $0.5400$ | **$0.6971$** | $3$ ($2$) | $0.0461\text{s}$ |
| **Breast Cancer** ($m^*=2$) | `KMeans-Random + Discrete + Spectral` | $0.5300$ | $0.5662$ | $0.5400$ | $0.6892$ | **$2$ ($2$)** | $0.0631\text{s}$ |
| **Breast Cancer** ($m^*=2$) | `KMeans++ + Continuous + Leiden` | $0.5300$ | $0.5313$ | $0.5400$ | **$0.6447$** | $3$ ($2$) | $0.0954\text{s}$ |
| **Pen Digits** ($m^*=10$) | `KMeans-Random + Discrete + Infomap` | $0.8300$ | **$0.8450$** | $0.7300$ | **$0.8099$** | $12$ ($10$) | $0.1248\text{s}$ |

1. **Infomap in Step 4 (Experiment 1):** *Infomap* had the highest NMI/ARI among the tested Breast Cancer configurations in this run. A WLCF reference was not yet present, so this is not evidence that Infomap outperforms original VillageNet.
2. **Continuous Weighting and K-Means++ (Experiment 2):** On *Breast Cancer*, `K-Means++` with continuous weighting had higher ARI than the tested Leiden/discrete configuration in this run. Repeated seeds and a controlled comparison are needed before attributing the difference to the weighting change.
3. **Exact $k$ Recovery by Spectral Clustering:** *Spectral Clustering* paired with the *eigengap* heuristic was the only method to recover the exact number of true classes ($m=2$, zero error) on *Breast Cancer*.

---

## December 1, 2026 — Repeated benchmark and project organization

### Baseline and experiment setup

* Implemented a paper-based VillageNet baseline using random-initialized K-Means, discrete boundary weights, and WLCF.
* Implemented WLA/WLCF independently from the CC BY 4.0 algorithm paper; this is not copied from the authors' GitHub source.
* Kept a reference-equivalent configuration in the modular implementation so changes to other steps can be compared while holding the remaining steps fixed.
* Moved the algorithm modules into the `villagenet/` Python package. The notebook remains the experiment runner; `tests/` contains focused regression checks.
* The notebook now evaluates Wine, Breast Cancer, and scikit-learn `load_digits` with the Original method, the matching Modular reference, and eight modular variants.
* Ran 10 paired seeds (13–22) per configuration. Within every dataset and seed, the Original and reference-equivalent Modular partitions matched.

### Ten-seed reference results

| Dataset | NMI (mean ± SD) | ARI (mean ± SD) | Inferred clusters (mean ± SD) |
| :--- | ---: | ---: | ---: |
| Wine | 0.7647 ± 0.0696 | 0.7718 ± 0.1062 | 2.9 ± 0.3162 |
| Breast Cancer | 0.5075 ± 0.0314 | 0.5255 ± 0.0425 | 3.1 ± 0.3162 |
| Digits (`load_digits`) | 0.7749 ± 0.0162 | 0.6591 ± 0.0298 | 8.0 ± 0.4714 |

The notebook saves individual runs to `results/initial_benchmark.csv` and aggregated metrics to `results/initial_benchmark_summary.csv`. These are preliminary estimates from 10 seeds, not a definitive ranking or a claim of exact reproduction of every result in the VillageNet paper. `load_digits` is used consistently across methods for a fair comparison, without claiming it is the paper's verified source dataset.

## December 8, 2026 — AMI Model A run and cluster profiles

### Model A setup

* Restricted the current AMI experiment to `X_completo_I21.csv`, a patient-level table with summary features from all visits. Shared setup code is in its own notebook cell so Model A can run without executing the public benchmark.
* Aligned the feature candidates with the proposed Model A profile: demographics, clinical counts/code frequencies, utilization, temporal summaries, specialty frequencies/proportions, and facility frequencies/proportions. CNS and CEP are excluded; first/last dates are converted to relative day offsets. CRS region and facility-use features are included in the current configuration; confirm approval under the study's data-use rules before using or sharing results.
* Left AMI labels unset because no ground-truth outcome was confirmed. NMI, ARI, and cluster-count error therefore remain blank.

### Run results and profiles

* Completed 10 paired seeds (13–22) for the Original VillageNet and modular configurations. The Original and modular reference-equivalent partitions matched across seeds.
* K-Means++ + continuous weights + WLCF had the strongest average internal metrics among tested modular configurations (mean silhouette 0.0273; mean pairwise stability ARI 0.4709). The silhouette remains close to zero, so this is a provisional comparison, not clinical validation.
* Added optional notebook cells to generate aggregate cluster profiles for that modular configuration and the Original VillageNet baseline. Each selects the most representative seed by mean pairwise ARI and writes a separate CSV under the ignored `data/ami/results/` directory. The modular profile used seed 17 and produced six clusters; the Original profile used seed 21 and produced five. The profiles omit patient assignments and identifiers and suppress specialty/diagnosis categories represented by fewer than 20 patients per cluster.

The current AMI tables are patient-level summaries and cannot recover visit order or the specialty/facility at a particular encounter. Model B trajectory analysis needs an approved encounter-level input with one row per visit; it cannot be derived from the current summaries. All four existing unit tests passed, and all seven notebook code cells compiled after the profile cells were added.
