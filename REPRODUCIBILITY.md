# Reproducibility audit

## Changes from supplied source

1. Set portable data and output paths, distinguish the original and imputed CSVs, and default to XGBoost.
2. Add the 56-month training likelihood-ratio test, retain 68 months as sensitivity, and point primary report macros to 56 months. The resulting 56-month statistic must be checked against the manuscript (6.36; p approximately 0.006).
3. Ensure report assets are generated even when `--no-latex` is used. No core model equations, priors, optimizer, learner hyperparameters or partition dates were changed.

## Outstanding issues

- Both monthly CSV files are included byte-for-byte from the latest user uploads. SHA-256 hashes are recorded in SHA256SUMS.txt. Both have 130 rows and 16 columns.
- The recovered plotting extension produces legacy figure numbering and a one-at-a-time MAP sensitivity figure, not a profile likelihood. Use the genuine reoptimized profiles in `outputs_R1/revision/D_profiles_all.csv` and the main publication report instead. The final manuscript's specific figure layouts have not been reproduced here.
- Premise/container archival panels A1/A2, optional figure collection extension, final manuscript/supplement LaTeX sources and bibliography are not included. Add these only when permitted. The optional collection is skipped by the analysis code if unavailable.
- The historical run log includes a 68-month LR test and does not establish the new 56-month result. The verifier checks it separately.
- The code's psi optimization bound permits values above one; the fitted estimate is below one. The LR postprocessing uses an unconstrained Nelder–Mead polishing step and a near-zero null outside the ordinary lower bound. These inherited methodological issues are disclosed rather than silently changing the model. Review before a final scientific release.
- Only syntax compilation and static packaging checks were performed in this environment; no fresh model fit or exact figure reproduction was performed. The environment pins are proposed, not recovered from the author's full software manifest.
- Confirm all manuscript cross-references, author permissions, and final GitHub release contents before submission.
