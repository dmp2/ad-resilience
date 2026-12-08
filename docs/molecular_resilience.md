# Notebook 07 — molecular and neuropathological substrates of cognitive resilience (interface)

Notebook 07 asks whether measured biology explains cognition beyond pathological progression.
Part I (2026-12-02) is the broad analysis; Part II (2026-12-03) adds the neuronal-data audit, a
prespecified hypothesis registry with focused models, a detectability simulation, feature
reliability, and the donor x region integrity table for notebooks 08-09. The broad model is
`Y_d = s_d(P) + X γ + Q β_Q + C β_C + T β_T (+ Q Γ T)`, fitted per cognitive outcome with
block-penalized ridge and validated with donor-disjoint cross-validation. Its outputs are
designed to be consumed by notebooks 08 (morphology) and 09 (joint models) without rerunning any
transcriptomic computation.

## Documents and render order

1. Molecular features (python, env `wsi-pipeline`, from `src/seaad`):
   `PYTHONPATH=. python -m cli.omics_molecular_features` (~15 min; `--only-refinement` writes just the
   library-level scores and MERFISH fractions). Writes `data/derivatives/sea-ad/molecular/`.
2. `R/notebooks/07s_seaad_molecular_supplement.qmd` — computational record; fits every model and
   writes every export and `nb07_report_bundle.rds` (cache: `results/analysis/cache/07_molecular/`).
3. `R/notebooks/07_seaad_molecular_resilience.qmd` — main report (four figures); refuses a stale bundle.

Render from `R/notebooks/` with `~/.local/bin/quarto render <file>.qmd`, then move the HTML to
`results/analysis/notebooks/`.

Code: `R/seaad_molecular_focus.R` (Part II: registry, focused models, detectability, reliability,
integrity table), `R/seaad_molecular.R` (assembly, fold-safe preprocessing, generalized ridge with REML block
penalties, CV engine, sparing, screens, interaction contrasts), `src/seaad/omics/molecular_features.py`
(pseudobulk aggregation, TMM/log-CPM, pathway competitive scores, gene export, spatial panels).
Notebook 06 estimators (`rs_fit_reference()`, `rs_score()`, `rs_fit_spline()`) are reused unchanged;
the notebook 06 foundation is pinned in `results/frozen/nb06_foundation_20261202/`.

## Blocks

| Block | Content | Notes |
|---|---|---|
| P / X0 | intercept, age, sex, education (+ CASI-to-death interval), reference function of Global pTau PS (M2 primary; `K_ptau_ns3`, `K_glob_ns3`, `C_glob_quad`) | unpenalized |
| Q_prot | AT8, 6E10, pTDP-43, αSyn positive area in DFC/HIP/MEC/MTG/STG/V1C + 5 donor-level co-pathology indicators | exposure block |
| Q_all | every QNP grey-matter variable (all roles) | predictive only: includes possible consequences of disease |
| Q_ps | Local pTau / Aβ PS of the six core regions + co-pathology | alternative to direct QNP |
| C | CLR of subclass shares within neuronal / non-neuronal nuclei, and of supertype shares within each glial population (MTG, DFC, MEC) | captured-nucleus proportions, not densities |
| T | pathway competitive scores of the reference (homeostatic) supertype of Micro-PVM, astrocytes, oligodendrocytes, OPC + MG4/MG8/astrocyte baselines (MTG, DFC, MEC) | within-cell-type state; glia only |
| Tpool | the same at the pooled population grain | composition + state |
| tech | log nuclei, log UMI per nucleus, multiome share per population x region | technical |

Feature ids are `prefix|region|...` (e.g. `T|MEC|Astrocyte|oxphos`, `C|MTG|neu|Sst`,
`Q|HIP|at8_area`); `molecular_feature_dictionary.csv` maps each to block, region, population,
variable and biological role.

## Fold-safe rules (notebooks 08 and 09)

- Fit everything data-dependent inside the training donors: outcome construction
  (`mr_fold_outcomes()`), block standardization (`mr_scale_block()`), spline knots, gene selection,
  PCA, interaction axes, penalties (`mr_gr_fit_predict()`), regional expectations.
- Domain-level outcomes come from the notebook 06 trajectory model *without pathology* (`M0`), so
  the dependent variable never contains s(P).
- The descriptive screens and `nb07_fitted_models.rds` use all donors: never use them as
  held-out evidence or to select features for a new held-out analysis.
- NeuN and morphology QNP measurements sit only in `Q_all`; when morphology is the outcome
  (notebook 08) they must not be predictors.

## Outputs (`data/derivatives/sea-ad/molecular_resilience/`)

| File | Contents |
|---|---|
| `biological_coverage_manifest.csv` | donor x modality / region availability |
| `cohort_definitions.csv` | every analysis cohort and its donor ids |
| `qnp_role_dictionary.csv` | QNP variable -> stain, biological role, transform, block membership |
| `molecular_feature_dictionary.csv` | every feature -> block, region, population, variable, role |
| `donor_region_features.csv.gz` | long donor x feature values, with donor-wide and regional-deviation components for T |
| `donor_molecular_features.csv.gz` | donor-wide molecular components (mean of region-standardized values) |
| `model_specification_registry.csv` | model ids, blocks, reference, question |
| `donor_fold_assignments.csv` | the 5-fold x 10 repeat scheme (main cohort) |
| `heldout_predictions.csv.gz` | per donor x model x outcome x repeat held-out predictions and errors |
| `block_comparison_performance.csv`, `block_comparison_paired.csv` | held-out R², RMSE, MAE; paired ΔR² with donor-bootstrap intervals |
| `regional_sparing_results.csv`, `regional_sparing_feature_associations.csv` | sparing models and feature screens |
| `candidate_molecular_program_annotations.csv` | per feature x outcome associations, adjustments, stability, pathway annotation |
| `interaction_summaries.csv` | finite-contrast interaction screen |
| `representation_benchmark_results.csv`, `pretrained_benchmark_manifest.csv` | Stage C |
| `pathway_spatial_panel_coverage.csv` | pathway genes on the MERFISH MTG/MEC/HPF and Xenium panels |
| `nb07_fitted_models.rds` | full-cohort M1-M3 coefficients and scaling (descriptive reuse) |
| `nb07_provenance.json`, `nb07_report_bundle.rds` | provenance; report bundle |

Molecular features (`data/derivatives/sea-ad/molecular/`): `pathway_scores.csv.gz`,
`gene_logcpm/logcpm_<population>_<grain>.csv.gz`, `pathway_definitions.csv` (gene membership and
detectability), `pathway_panel.csv`, `normalization_factors.csv` (TMM), `molecular_coverage.csv`,
`spatial_gene_panels.csv`, `molecular_features_provenance.json`.

## Part II additions

**Neuronal data.** No neuronal gene-level expression is local (audit: `neuronal_data_audit.csv`).
Neuronal composition (released abundances) and MTG MERFISH cell typing (27 donors, 140-gene typing
panel; `molecular/merfish_mtg_donor_subclass_fractions.csv`) are. The minimal neuronal pseudobulk
set is prepared, unexecuted, in `src/seaad/acquisition/selections/neuronal_pseudobulk_nb07_multiregion_2026.json`.

**Nomenclature.** "Global pTau PS reference" = notebook 06 M2 (covariates + Global pTau PS + square).
"NB07 M0-M4" = the broad block models. "C1/C2/C3" = focused conditioning sets (reference; + regional
proteinopathy; + the population's disease-associated supertype shares).

| File | Contents |
|---|---|
| `hypothesis_registry.csv` | the prespecified hypotheses (families F1-F4), feature, conditioning, direction, prior exposure |
| `focused_hypothesis_estimates.csv` | effect, std effect, CI, bootstrap CI, partial R², LOO influence, BH q (primary tests) |
| `focused_hypothesis_heldout.csv` | held-out ΔR² of each hypothesis (OLS, fold-built outcomes) |
| `molecular_feature_reliability.csv` | library-replicate ICC, aggregate reliability, share explained by progression, residual reliability |
| `detectability_simulation_{summary,replicates}.csv` | oracle / focused / broad detection on the real covariance |
| `focused_regional_associations.csv` | hypothesis features vs absolute Local pTau PS, excess regional tau (D), direct AT8 |
| `figure4a_column_definitions.csv` | exact definition of every Figure 4A column |
| `donor_region_integrity_table.csv`, `..._dictionary.csv` | donor x core region: progression, QNP proteinopathy, NeuN/nuclei density, soma/nucleus size, neuronal composition, glial state, MRI ROI volume (L+R; no ICV released) |
| `focus_extra_features.csv` | MERFISH fractions, donor-wide MG4, six-region AT8/6E10 summaries |
| `molecular/library_pathway_scores.csv.gz` | per-library pathway scores of the reference supertype (reliability) |

## Part III additions (neuronal extension, 2026-12-03)

**Acquisition.** The seven neuronal pseudobulk objects of
`src/seaad/acquisition/selections/neuronal_pseudobulk_nb07_multiregion_2026.json` (EC IT, L2/3 IT, Sub-CA1,
CA2-4, DG, Sst, Pvalb; 1.1 GB; Multiregion 2026) were downloaded on the user's authorization with
`python -m cli.omics_download` (size-verified; SHA-256 recorded in `molecular/neuronal_features_provenance.json`).
Features: `PYTHONPATH=. python -m cli.omics_molecular_features --only-neuronal` (from `src/seaad`).

**Neuronal features** (`data/derivatives/sea-ad/molecular/`): `neuronal_pathway_scores.csv.gz` (canonical
grain = population supertypes minus `-SEAAD` and, for EC IT, ParaS; pooled = all supertypes),
`neuronal_per_nucleus_expression.csv.gz` (log2 UMI and programme UMI per captured nucleus, programme share of
library, library sequencing metrics), `neuronal_library_pathway_scores.csv.gz` (reliability),
`neuronal_supertype_mix.csv`, `neuronal_coverage.csv`, `neuronal_pathway_panel.csv`,
`gene_logcpm/logcpm_<population>_canonical.csv.gz`. In R the canonical scores are features `N|region|population|pathway`
(block `TN`), pooled `Npool|...`.

**Registry.** The neuronal registry was frozen before any neuronal-outcome association:
`results/frozen/nb07_neuronal_registry_20261203T113053.csv` (MD5 checked by 07s §26). Families F5 (MTL neuronal
state / memory, primary), F6 (interactions), F7 (neocortical / inhibitory), F8 (circuit aggregates).

**Estimator note.** NB07 M4 floors the interaction penalty at the main-effect penalty; it cannot recover a pure
interaction when REML shrinks the main effects out. `M4_free` (no floor) is the audit model; use an unfloored
interaction block when interactions are the question (07s §32).

| File (`molecular_resilience/`) | Contents |
|---|---|
| `neuronal_hypothesis_registry.csv`, `neuronal_focused_estimates.csv`, `neuronal_focused_heldout.csv` | neuronal hypotheses, estimates (C1-C3, interactions), held-out increments |
| `neuronal_reference_sensitivity.csv`, `neuronal_per_nucleus_sensitivity.csv`, `neuronal_transcript_yield_vs_progression.csv` | Kavli spline / overall Global PS; per-nucleus normalization sensitivity; yield vs progression |
| `neuronal_vs_glial_broad_benchmark.csv`, `interaction_floor_audit.csv` | broad TN vs T vs combined; M4 vs M4_free |
| `circuit_aggregate_estimates.csv`, `circuit_aggregate_heldout.csv` | F8 circuit aggregates (matched donors) |
| `cognitive_domain_specificity.csv` | memory - mean(executive, language) contrasts, paired bootstrap |
| `population_share_denominators.csv`, `subca1_alternative_explanations.csv` | Sub-CA1 / EC IT denominators and alternative explanations |
| `detectability_calibrated_{summary,replicates}.csv`, `detectability_null_thresholds.csv` | null-calibrated detection |
| `neuronal_feature_reliability.csv`, `nested_discovery_heldout.csv` | library-replicate reliability; nested evaluation of the v1 discovery procedure |
| `neuronal_acquisition_provenance.csv`, `neuronal_coverage_summary.csv` | acquisition and coverage |

`donor_region_integrity_table.csv` now includes `neuronal_state_<population>_<programme>` columns (relative
expression; canonical grain). Snapshot of the pre-extension state: `results/frozen/nb07_v2_20261203/`.
