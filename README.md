# Mechanism-guided machine learning for an open urban dengue system

**Ecological Modelling — ECOMOD-26-1863, revision R1**

Dissanayake S., Rajakaruna M., Sriprathapan K., Rajakaruna R.S., de Silva W.A.P.P., Rajakaruna H.

This repository contains the climate-forced SEIRS–SEI model with gravity-weighted regional coupling, negative-binomial calibration, XGBoost residual learning and pure-ML comparison, recursive forecasting, uncertainty analyses and intervention scenarios for Colombo Municipal Council, Sri Lanka.

## Contents

- `dengue_cmc_R1_MANUSCRIPT_ALL_FIGURES.py`: main analysis and publication report generator, with documented packaging fixes.
- `manuscript_figures_extension.py`: legacy manuscript-matched plotting extension.
- `data/`: original and imputed monthly CSV inputs (unchanged uploaded bytes), plus nine subsequent evaluation counts transcribed from the main script. No external data download required.
- `requirements.txt`: proposed reproducibility environment for Python 3.11.
- `verify_results.py`: checks newly computed outputs against historical reference values and the manuscript training LR target.
- `reference/execution_log.txt`: historical execution log, not a new run.
- `archive/original_uploaded_pipeline.py.txt`: unmodified uploaded script for provenance.
- `REPRODUCIBILITY.md`: changes, limitations and checks.
- `SHA256SUMS.txt`: hashes of the packaged files.

## Run the analysis

Extract the ZIP, open a terminal in the extracted directory and use Python 3.11. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the model (20 optimizer starts; XGBoost 3.0.5):

```bash
python dengue_cmc_R1_MANUSCRIPT_ALL_FIGURES.py --learner xgboost --no-latex --no-show-plots
```

Then check the numerical outputs:

```bash
python verify_results.py
```

In Spyder, open the main script and run it with the same command-line arguments, or run the above command in a terminal. Paths are relative to the script location by default. `--no-latex` skips PDF manuscript compilation, not figure exports. Numba provides a fast fallback if GCC is unavailable. The original and imputed CSVs must remain distinct.

## Evaluation design

Training: Jan 2015–Aug 2019 (56 months); validation: Sep 2019–Dec 2023 (52); test: Jan 2024–Oct 2025 (22). The nine-month retrospective origin-restricted evaluation covers Nov 2025–Jul 2026. Observed-covariate test predictions are conditional, not operational forecasts. The reconstructed entomological indices are retrospective proxies.

| Model | Conditional test R² | RMSE (cases/month) |
|---|---:|---:|
| Mechanistic | -0.646651 | 200.106701 |
| Hybrid | 0.719301 | 82.619208 |
| Pure ML | 0.282046 | 132.132321 |

These values are reference targets from the supplied historical log, not results newly computed in this package.

## Outputs

`outputs_R1/` contains numerical tables, predictions, diagnostic plots, revision analyses, post-processing and manuscript-matched figures. `paper/` receives generated tables, result macros and figure assets. Final manuscript LaTeX sources and two premise-level archival figure inputs are not supplied. See the audit for known limitations, including legacy plot numbering and a non-profile sensitivity plot.

## Data access and citation

See `data/README.md` for column definitions and provenance. Cite the manuscript title and authors above; publication DOI is not supplied. Obtain author and data-provider approval for public redistribution and choose a license before release. No new license is asserted by this package.

## Verification status

The files were packaged and statically checked; the complete fit was not rerun in the packaging session. Run the verifier before tagging a definitive release.
