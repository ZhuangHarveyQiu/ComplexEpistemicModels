# Reported analyses: complex epistemic expressions

This release accompanies the main body and pruned Appendices A–B of **ManuscriptForRevision.docx**, version 2 December 2026. It includes only the analyses reported or explicitly referred to there. Full earlier supplementary releases remain separate and are not part of this package.

## Reproduce the reported results

Use Python 3.12 and install `requirements.txt` in a fresh environment. From this folder run:

```
python reproduce.py --bootstrap
python verify_reported_tables.py
```

The first command rebuilds retained data, both crossed bootstrap analyses (10,000 resamples), saved-posterior contrasts, Bayes factors, combination comparisons and Figures 1–3/S1–S2. It reuses archived posterior draws; it does not launch new MCMC fits. The second checks the numerical contents of all retained Appendix tables against these results and the sampling/predictive records. Table CSVs in `manuscript_tables/` preserve the manuscript's display precision. Machine-readable estimates retain more precision.

The tested run used the pinned requirements. Rerunning MCMC on another platform or with different software versions will produce different Monte Carlo draws; the saved draws support reconstruction of the reported estimates.

## Included analyses

| Main-body anchor | Analyses and files | Appendix |
|---|---|---|
| 2.4–2.5; 3.3–3.4; Figures 1–2 | `Experiments_1_2/scripts/00_prepare.py`, `02_bootstrap.py`, `03_outputs.py`, `05_descriptives.py`; full-sample means, 12 reported contrasts per experiment, individual-modal and four-arrangement combination means | A1–A6 |
| 2.4; 2.5.2; 3.4.2 | `Experiments_1_2/focused/`; six focused Gaussian logit-rating fits, alternative slope SDs .5/1/2, Savage–Dickey BF01 reconstruction | A4, A10 |
| 2.4; 2.5.3; 3.4.3; Figure S1 | `Experiments_1_2/pair_analysis/`, `scripts/04_pair_summaries.py`; raw, wider-order-prior and logit combination models; all eight order effects and 28 differences per experiment | A7a–A8b |
| 2.4; 3.3 | Four full-design raw/logit fits and six combination fits; retained full-parameter diagnostic CSVs and conditional predictive summaries | A9, A11–A12 |
| 4.4–4.5.2; Figure 3 | `Experiment_3/main_text/`; four observed choice rates, two bootstrap contrasts, separate primary simple/complex Bernoulli models and marginal/log-odds contrasts | B1–B2, B7–B8 |
| 4.4 (“model comparison”) | `Experiment_3/supplementary/data/original_brms_*.csv`, `scripts/original_brms_E3.R`; archived original coefficients compared with the primary model | B3 |
| 4.5.3 | `Experiment_3/supplementary/scripts/01_sensitivity_models.py`; only the complex-expression model excluding probably | B4, B7 |
| 4.5.3; Figure S2 | `Experiment_3/supplementary/scripts/02_pair_models.py`, `03_summarize.py`, `05_figures.py`; all six combination effects and 15 differences, primary and wider priors | B5–B7 |

The two rating experiments are analyzed separately. Positive order contrasts are **Low–High minus High–Low** for Experiments 1–2 and **High–Low minus Low–High** for Experiment 3. CIs are percentile crossed-bootstrap intervals; CrIs are equal-tailed posterior intervals. All are pointwise 95% intervals.

## Optional model refitting

The archived fits suffice for the default reproduction. Optional refit specifications are supplied only for retained models:

- Full-design rating models: `Experiments_1_2/scripts/01_models.py` (writes a separate `refit_full/` folder).
- Focused rating models: `Experiments_1_2/focused/scripts/refit_focused.py` (requires JAX and NumPyro; writes `refit_focused/`).
- Rating combination models: `Experiments_1_2/pair_analysis/scripts/02_models.py --force`.
- Experiment 3 primary/subset/combination models: the corresponding `01_models.py`, `01_sensitivity_models.py`, `02_pair_models.py --force`.
- Original brms comparison: optional R specification `Experiment_3/supplementary/scripts/original_brms_E3.R`; requires brms/Stan.

Make a copy of the package before using `--force`: those entry points replace local model archives. The original brms fits and optional MCMC refits were not rerun for this selection release. Focused-model original seeds are preserved. The original focused archives contain flattened draws and diagnostic summaries; complete chain/unit draws and divergence/energy records are unavailable. The E2 alternative-SD-2 focused fit has archived maximum R-hat 1.0116. Its BF is retained with this caveat in A10.

For full-design and combination rating models, compact posterior archives omit unit-level latent draws. Their original full-parameter diagnostic records and predictive summaries are supplied. Predictive checks for those models are reconstructed from these summaries; new trial-level predictive simulation requires a refit. Experiment 3 primary models retain unit-level posterior draws and trial-aligned predictive replicates.

## Data, materials and limits

See `DATA_DICTIONARY.md`. The retained target data contain 2,816 E1 ratings (88 participants), 2,560 E2 ratings (80 participants), and 4,608 E3 choices (96 participants). Excluded participants' trial records and Experiment 2 audio recordings are not available here. The recorded exclusions cannot be independently reconstructed. The text materials and retained target observations support the analyses actually reported.

Diagnostics and predictive checks for reported models are included as methodological support. No censored-rating fits, E3 focused Bayes factors, pooled E3 preference analysis, item-48 or going-to exclusion fits, cohort comparisons, omission-29/32 analyses, integration indices, participant subgroups, effect rankings, or unreported heterogeneity analyses are supplied or run.

Data and materials remain the authors' work. This release does not assign a new reuse licence on their behalf. The author can add the chosen repository licence before public upload. No external upload has been made.
