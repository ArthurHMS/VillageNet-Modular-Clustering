# VillageNet: Original and Modular Comparisons

This project compares a paper-based VillageNet baseline with modular alternatives, first on common benchmark datasets and later on a São Paulo AMI study dataset, subject to data access and required approvals.

## Project layout

- `villagenet/original.py`: baseline pipeline using random-initialized K-Means, discrete boundary weights, and WLCF.
- `villagenet/walk_likelihood.py`: independent WLA/WLCF implementation based on the CC BY 4.0 article cited in its module docstring.
- `villagenet/modular.py`: alternative village creation, edge weighting, and community detection methods.
- `villagenet_experiments.ipynb`: benchmark runner and results summary.
- `tests/`: focused regression tests.
- `Base Papers/`: VillageNet and WLA/WLCF reference papers.
- `TCC/`: thesis source and supporting files.
- `results/`: generated CSV outputs (ignored by Git).
- `updates.md`: research progress log.

The K-Medoids option currently uses alternating medoid updates, not the full PAM swap algorithm. The original implementation is an independent implementation of the paper's method, not the authors' official source code.

## Current benchmark

The notebook uses scikit-learn Wine, Breast Cancer, and `load_digits`. Each dataset is standardized once and then passed unchanged to every configuration. Using the same dataset makes the implementation comparison fair; the `load_digits` benchmark should not be presented as a verified copy of the exact “Pen Digits” source used in the paper.

For each dataset, the notebook runs the Original method, a reference-equivalent Modular configuration, and eight modular variants across 10 paired seeds (13–22). Step 1 and Step 3 experiments keep WLCF fixed; Step 4 experiments change the community detector. It reports per-run NMI, ARI, silhouette, inferred cluster count, cluster-count error, and runtime, plus mean and standard deviation.

The baseline parameters are `ν = max(2, min(N // 10, 500))`, `η = 30`, one random K-Means initialization, and `max_iter=20`. Each seed is used consistently across configurations.

## Run locally

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

Open `villagenet_experiments.ipynb` in VS Code, select the `venv` kernel, and run all cells once. The notebook writes:

- `results/initial_benchmark.csv`: metrics for every run and configuration.
- `results/initial_benchmark_summary.csv`: mean and standard deviation by dataset and configuration.

Run the regression tests with:

```bash
venv/bin/python -m unittest discover -s tests -v
```

## Interpretation

The benchmark currently uses 10 seeds and is an initial stability check, not a definitive ranking. Ground-truth labels are used only for post-hoc evaluation, never as clustering inputs. The current notebook expects labels to compute NMI and ARI; adapt its metrics if adding an unlabeled dataset. Before using the AMI dataset, define each row and feature, handle missing/categorical values, exclude identifiers and leakage, and follow the study's data-access, ethics, and de-identification requirements.
