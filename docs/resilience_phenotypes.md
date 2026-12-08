# Notebook 06 — cognitive resilience phenotypes (frozen interface)

Frozen 2026-12-01; final validation and hierarchy 2026-12-02 (supplement Section 12; regional references §12.6). Notebook 06 defines the reference cognitive phenotype that later notebooks
(07 onward: molecular, neuropathological, morphological substrates) try to explain. It does not
identify a mechanism: a positive score means cognition better than expected given measured
terminal pathology and covariates, nothing more.

## Documents and render order

Render from `R/notebooks/` with `~/.local/bin/quarto render <file>.qmd`, in this order, then move
each HTML to `results/analysis/notebooks/`:

1. `06s_seaad_resilience_supplement.qmd`: the complete computational record. Fits every model,
   writes every export and `nb06_report_bundle.rds`. About 7 minutes uncached, under 2 minutes
   cached (`results/analysis/cache/06_resilience/`).
2. `06_seaad_resilience_phenotyping.qmd`: the main report (four figures). Reads the bundle and
   refuses a stale one.
3. `06g_seaad_resilience_donor_gallery.qmd`: one record per priority donor.

Code: `R/seaad_resilience.R` (estimators, phenotype specification),
`R/seaad_resilience_temporal.R` (clinical events, time course), `R/seaad_resilience_plots.R`
(figures).

## Progression scores (terminology)

| Provider column | Term | Note |
|---|---|---|
| `CPS_Global` | Global PS | overall progression (Travaglini et al. 2026) |
| `CPS_Global_pTau` | Global pTau PS | **primary reference (M2)** |
| `CPS_Global_ABeta` | Global Aβ PS | |
| `CPS_Local*` | Local PS / pTau PS / Aβ PS | regional; never beside a global score |
| `Continuous Pseudo-progression Score` | original MTG CPS | Gabitto et al. 2024; its model includes cellular measurements |

Source release: `Global_and_Local_CPS.20260105.csv` (frozen). In it, `CPS_Global` equals
`(CPS_Global_pTau + CPS_Global_ABeta)/2` numerically in every row (likewise Local). Never enter
the overall score and both components in one model as independent predictors. The portal's newer
`sea-ad_global_and_local_cps_050126.xlsx` is not in the repository and has not been compared with
the January release. Progression scores are cross-sectional orderings, not time or onset ages.

## Phenotype hierarchy

The fundamental cognitive resilience profile is
`R_i = [R_CASI, R_memory, R_executive, R_language, R_visuospatial]`. Each component is modelled
independently and keeps its own pathology-conditioned interpretation. The common and selective
components are secondary summaries of that profile.

Machine-readable: `data/derivatives/sea-ad/resilience/resilience_phenotype_spec.json` (and
`.csv`). In R, `rs_phenotype_spec()`, `rs_phenotype_status()` and
`rs_downstream_phenotypes(status)` return the same definitions. The default of
`rs_downstream_phenotypes()` is `RS_TARGET_STATUS`: foundational through secondary.

| Status | Phenotype ids |
|---|---|
| foundational | `global_casi_terminal`, `mem_level_lmm`, `exf_level_lmm`, `lan_level_lmm` |
| foundational_limited | `vsp_level_lmm` (coarse, ceiling-limited scale; not explained by any pathology reference) |
| derived | `common3_level_mv`, `contrast_{mem,exf,lan}_level_mv` |
| derived_sensitivity | `common_level_mv` (four domains) |
| secondary | `{mem,exf,lan}_level_5y_lmm` (alternative temporal reference) |
| exploratory | `*_rate_lmm`, `common_rate_mv`, `*_rate_released`; temporal patterns and clinical timing (registry) |
| descriptive only | visuospatial rates, `vsp_level_5y_lmm`, `contrast_vsp_level_mv` |

The statuses changed on 2026-12-02; ids, values and estimators did not. The superseded mapping
was:

- primary: CASI, memory level and the four-domain common level;
- primary companion: the three-domain common level;
- secondary: the executive and language levels, the contrasts and the 5-year levels.

All phenotypes are oriented so that higher means more preserved than expected. Levels are read 3
years before death (t = years relative to death + 3 = 0); the `_5y_` versions read the same fitted
trajectories 5 years before death, on the same scale.

**Contrasts are relative, not absolute.** A positive contrast means a domain is preserved
relative to the donor's own profile. For example, memory −1.5 with executive 0 and language 0
gives positive executive and language contrasts without any above-expected performance. Read a
contrast with the domain's own level: 9 of the 49 registry selective labels are relative only.

**References.**

- **M2** (Global pTau PS + PS²) is primary.
- **`C_glob_quad`** (overall Global PS) is the required companion.
- **Sensitivities:** `C_both_quad` (separate tau and amyloid terms), M3 (co-pathology) and M4
  (tau pattern). `C_mtg_quad` is a historical comparator.
- **Kavli natural-spline companions:** `K_ptau_ns3` and `K_glob_ns3`. Their level is a natural
  cubic spline (3 df) of the score, with knots at the training terciles and boundary knots at the
  training range; their expected slope is linear in the score. `K_*_ns2` are the 2-df restricted
  versions; `K_ptau_quad_ls` is a control.
- **Exploratory only:** the anatomically informed references `L_{ptau,glob}_{mtl,dfc,ltc}`
  (global spline + regional Local PS deviations). They are not carried forward.

## Final validation (2026-12-02): what was decided

Supplement Section 12 holds the full table (`results/analysis/tables/06_resilience/resilience_final_robustness.csv`).

- **Functional form.**
  - **Finding.** The 3-df spline gives practically the same phenotypes as M2 (level ρ ≥ 0.97;
    every priority donor keeps its category). It is slightly worse for held-out terminal CASI
    (−0.017) and equivalent elsewhere; the 2-df spline equals the quadratic. The spline removes
    the quadratic's low-PS memory upturn.
  - **Decision.** M2 stays primary. The splines are the reference-function companions.
- **Heteroscedasticity.**
  - **Finding.** The residual SD roughly doubles from low to high progression, for CASI and for
    memory. A logit-CASI reference removes it for CASI.
  - **Consequence.** Two A+ donors, H20.33.039 and H21.33.010, then fall below +0.5 (H21.33.025
    sits at +0.52); A− donors are unaffected. Treat them as CASI-scale-sensitive, and add a
    logit-CASI sensitivity to CASI models.
- **Regional pathology.**
  - **Finding.** No domain-matched Local PS set improves held-out prediction of its domain:
    memory with HIP and MEC, executive with DFC, language with MTG and STG. A six-region ridge does
    not improve terminal CASI. Phenotypes move modestly.
  - **What the release cannot resolve.** LEC is not released. TEC is only a QNP annotation inside
    the MEC block, and EC only a HIP-section compartment.
  - **Pair P3** (H21.33.035 / H21.33.039) is matched on global and hippocampal tau, not on
    entorhinal tau (the vulnerable member is +1.0 SD on MEC).
  - **Decision.** Regional pathology enters notebook 07 as a substrate (Q), not as part of the
    reference.
- **Standalone regional references** (supplement §12.6–12.7).
  - **Design.** Each core region's Local PS, Local pTau PS and Local Aβ PS (DFC, HIP, MEC, MTG,
    STG, V1C; AnG, FI and ITG cover only 34 ACT donors) was used alone as a 3-df spline reference.
    It was compared with the global score of the same type and the original MTG CPS, on 68 matched
    donors. Ids: `R_{lo,lp,la}_<region>` (alone) and `L1_{lo,lp,la}_<region>` (global + that
    region's deviation).
  - **Finding.** No regional score beats Global pTau PS for terminal CASI. For the domains,
    regional and global scores are within noise of each other, and no matched global + local model
    improves prediction. They are characterised, not adopted.
  - **Donors with MEC sparing.** Several memory-resilient donors have MEC tau below the level
    their global score implies (e.g. H21.33.010, H21.33.036). Their memory resilience given MEC tau
    alone largely disappears; given global + MEC it remains. Report both.
  - **Three scores never interchanged:** the original MTG CPS (`cps_mtg`), MTG Local PS
    (`CPS_Local`, MTG rows) and donor-level Global PS (`CPS_Global`). The last is constant across a
    donor's rows, so reading it from MTG rows is still Global PS.
  - **Implementation checks.** The 2-df natural spline is numerically, not algebraically, the
    quadratic: x² is outside its span, and the two are linear vs curved beyond the knots. The
    spline-vs-M2 comparison also changed the expected-slope form. Holding the slope fixed, the level
    form alone changes trajectory R² by at most 0.01 and no priority category; M2's low-PS memory
    upturn is a slope-form effect.
- **Shrinkage.**
  - **Finding.** Univariate and multivariate domain levels agree (ρ 0.95–0.98), and every selective
    label is visible in the univariate contrasts. The multivariate model assumes independent
    (diagonal) estimation errors across domains; correlated measurement error could inflate the
    common component.
- **CASI overlap.**
  - **Finding.** At matched times (±1 y; 53 donors) the four domain scores explain held-out R²
    0.80 of last CASI, 0.77 from memory alone. The pathology-adjusted phenotypes overlap far less
    (CASI resilience vs memory level ρ 0.47).
  - **Decision.** Keep both, but never count their agreement as independent confirmation.
- **Timing.**
  - **Finding.** Restricting to donors observed at the 3-year reference excludes mostly donors
    with dementia (76% vs 37%). Tier C findings do not rest on extrapolation. 3-y vs 5-y agreement
    is by construction.

**Tiers** (A+, A−, B, C, D in `donor_resilience_registry.csv`) select donors for targeted
investigation. They are not subtypes and are not learning targets.

## Fold-safe use (notebook 07)

```r
source("R/seaad_resilience.R")
fit <- rs_fit_reference(train_donors, train_visits, train_slopes, model = "M2")  # training donors only
ph  <- rs_score(fit, donors, visits, slopes)                                     # train or held-out donors
```

- `rs_fit_reference()` estimates everything data-driven from the training donors: reference
  coefficients, trajectory fixed effects, variance components, M4 pattern features, spline knots,
  regional expectations, every scale, and the multivariate Σ for the four- and three-domain
  common levels and the contrasts.
- `rs_expected_curve(fit, x, var)` returns the outcome-specific reference function of a fitted
  reference: expected last CASI, and each domain's expected level (3 and 5 years before death)
  and slope, along one progression score. This is `s_d(P)` in
  `Y_d = s_d(P) + covariates + Q beta_Q + T beta_T + Q Gamma T`.
- `rs_score()` estimates a held-out donor's deviation from that donor's own cognitive visits with
  the training-fitted population model fixed. This is retrospective outcome estimation, not
  prospective prediction.
- `resilience_fold_phenotypes.csv` serves one 5-fold × 10 scheme only. Never reuse it, or the
  global phenotype table, as supervision in another (for example nested) scheme: refit inside
  each training set.
- Prefer joint adjusted outcome models (cognitive outcome ~ pathology reference + covariates +
  candidate substrate). The raw outcomes come from `rs_donor_table()` and `rs_visits()`.
- Join registry fields only through their roles in `donor_resilience_registry_columns.csv`.
  Diagnosis, symptom onset, temporal patterns, tier labels and modality flags are descriptive and
  must never become predictors; only `allowed_as_adjustment_term` columns may adjust a model.

## Outputs (`data/derivatives/sea-ad/resilience/`)

| File | Contents |
|---|---|
| `donor_resilience_phenotypes.csv` | every phenotype × reference × estimate type (in-sample, LOO, ADRC transport) |
| `donor_resilience_registry.csv` | one row per donor: classifications, tiers, clinical timing, modalities |
| `donor_resilience_registry_columns.csv` | role and permitted downstream use of each registry column |
| `resilience_fold_phenotypes.csv` | fold-specific phenotypes (M2, M3) for the exported scheme |
| `resilience_phenotype_spec.json`, `.csv` | phenotype specification and status |
| `resilience_reference_spec.json` | reference models, constants, hierarchy, terminology |
| `donor_resilience_phenotypes_cps_alternatives.csv` | phenotypes under every progression-score reference |
| `donor_resilience_phenotypes_kavli.csv` | in-sample phenotypes under `K_ptau_ns3` and `K_glob_ns3`, and `global_casi_terminal_logit` (M2, logit CASI; sensitivity, not in the fold export) |
| `resilience_regional_reference_curves.csv` | reference functions of the standalone regional references (Local PS, Local pTau PS, Local Aβ PS per core region), the global scores and the original MTG CPS (68 matched donors) |
| `resilience_reference_curves.csv` | reference functions (expected outcome along the score, covariates at training means) for M2, `C_glob_quad`, `K_ptau_ns3`, `K_glob_ns3` |
| `donor_clinical_events.csv`, `donor_temporal_resilience.csv` | clinical events; time course of resilience |
| `resilience_reference_fits_all_ACT.rds`, `nb06_report_bundle.rds` | fitted references; report bundle |

Empirical statements in the text are registered in
`results/analysis/tables/06_resilience/resilience_stated_findings.csv`. After a data update,
check that table rather than relying on the prose.

## Known limitations

- CASI measurement error is not released, so terminal-CASI intervals are too narrow.
- Level is far better resolved than rate. Agreement across evaluation times is largely implied by
  the intercept–slope model. No individual change point or pathological onset time is estimable.
- Visits at or after dementia diagnosis are sparse, so the record may be informatively truncated.
- Two A+ donors (H20.33.039, H21.33.025) are sensitive to the overall-PS reference, and two A±
  donors (H21.33.010, H21.33.027) lose common-level concordance without visuospatial cognition.
  H20.33.039 and H21.33.010 are also sensitive to the CASI scale.
- Residual spread grows with progression (heteroscedastic), so pooled-SD z values overstate
  deviations at high progression relative to low progression.
- The multivariate model assumes independent estimation errors across domains.
- Hippocampal sclerosis is not released; unmeasured pathology sits inside every residual.
