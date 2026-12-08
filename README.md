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

Open `villagenet_experiments.ipynb` in VS Code and select the `venv` kernel. Run the imports and shared experiment setup first. Then run either the public benchmark cell or, if working only on the AMI study, the AMI header-inspection and experiment cells. The optional profile cells must run after the AMI experiment in the same kernel. The notebook writes:

- `results/initial_benchmark.csv`: metrics for every run and configuration.
- `results/initial_benchmark_summary.csv`: mean and standard deviation by dataset and configuration.
- `data/ami/results/ami_benchmark_model_a_complete.csv` and `ami_benchmark_summary_model_a_complete.csv`: AMI Model A run-level and summary metrics.
- `data/ami/results/ami_model_a_cluster_profile_kmeanspp_continuous_wlcf.csv`: aggregate profile for the leading modular configuration.
- `data/ami/results/ami_model_a_cluster_profile_original_wlcf.csv`: aggregate profile for the Original VillageNet baseline.

Run the regression tests with:

```bash
venv/bin/python -m unittest discover -s tests -v
```

## Prepare the local AMI files

The current AMI experiment is **Model A only** and uses `X_completo_I21.csv`, a patient-level table containing summaries of all visits. Other AMI tables may be present in `data/ami/`, but they are not included in the current run.

1. Keep the CSV on a computer and storage approved for the study. `data/ami/` is ignored by Git, but may still be included in cloud sync or backups.
2. The loader expects semicolon-separated fields and decimal points. Check `AMI_CSV_SEPARATOR` and `AMI_DECIMAL_SEPARATOR` against the local file.
3. Run the AMI header-inspection cell to review the selected columns locally. The complete-file features include demographic, clinical, utilization, temporal, specialty, and facility summaries. `codigo_cns` and CEP are excluded; first/last dates are converted to relative day offsets. CRS region and facility-use features are included in the current clustering configuration; confirm their approval under the study protocol/data-custodian rules before using or sharing results.
4. `AMI_LABEL_COLUMNS` is unset. Without a confirmed ground-truth label, NMI, ARI, and cluster-count error are blank; do not set a label just to fill those metrics.
5. Run the AMI experiment cell with seeds 13–22. It uses 10 seeds for both the Original VillageNet and modular configurations. To create profiles, run either or both optional profile cells afterward, in the same kernel.

The optional profile cells select the most representative seed partition by mean pairwise ARI across seeds. The modular profile uses K-Means++ + continuous weights + WLCF; the second uses the Original paper pipeline. They write aggregate-only cluster summaries, omit patient assignments and direct identifiers, and suppress specialty/diagnosis categories represented by fewer than 20 patients in a cluster. Named facility and CRS-region details are not included in those profile files. The clustering itself does include the configured region/facility features, so interpret profiles in light of the approved feature set.

The current `data/ami/` tables are patient-level summaries, not encounter-level visit histories. They cannot reconstruct the ordered specialty/facility pathway for Model B; that requires an approved encounter-level extract with one row per visit. Keep patient-level data local and share only outputs allowed by the study agreement.

## Interpretation

The public benchmark uses 10 seeds and is an initial stability check, not a definitive ranking. On the current AMI Model A run, K-Means++ + continuous weights + WLCF had the strongest average internal metrics among tested configurations, but its mean silhouette was close to zero. Treat this as a provisional candidate, not evidence of clinically distinct or validated groups. Ground-truth labels are used only for post-hoc evaluation, never as clustering inputs. Without a confirmed AMI evaluation label, NMI, ARI, and cluster-count error are unavailable. Follow the study's data-access, ethics, and de-identification requirements.
