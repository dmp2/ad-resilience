# Notebook 09: anatomically guided biological reverse translation (interface)

Notebook 08 described the anatomical phenotypes that accompany cognition at comparable measured
pathology. Notebook 09 takes those phenotypes as outcomes and asks two questions:

- Which pathological, cellular and molecular properties accompany each phenotype?
- Does anatomy keep any cognitive information once the measured biology is in the model?

It reuses the notebook 07 data assembly and the notebook 08 measurement interface. It adds no new data,
no registration, no shape estimation and no change-point model.

## Model

```
A = s(P) + Xβ + Qγ + Tθ + (Q×T)η + ε
```

| Term | Contents |
|---|---|
| A | absolute anatomy: ln cm³ (MRI label), ln g (fresh brain weight) or log10 per mm² / µm² (QNP) |
| s(P) | ns(Global pTau PS, 3 df), with knots from the donors analysed |
| X | age, sex and, for MRI, the imaged hemisphere |
| Q | measured proteinopathy and co-pathology |
| T | captured composition, molecular programme scores and depth-adjusted transcript yield |

- Effects are reported per SD of the predictor, both as % change in the absolute measurement and as
  SD per SD.
- Intervals come from a 2,000-draw donor bootstrap. The distributed regional models use
  random-intercept REML with a 500-draw donor cluster bootstrap.

## Registration

The hypotheses (58 in families F-A, F-B, F-Bx, F-C, F-D and F-M) were frozen to
`results/frozen/nb09_hypothesis_registry_20261203.txt` before any notebook 09 association was computed.
The supplement checks that file against the notebook 08 snapshot (`results/frozen/nb08_final_20261203/`)
on every render.

- BH correction applies within each of F-A to F-D and F-Bx.
- F-M (the matched held-out comparison) is judged by bootstrap intervals only.

**Analysis choice made after seeing results.** The tissue-quality sensitivity (RIN, post-mortem
interval, brain pH) was added after the first registered estimates were known. It is labelled as
such in every export and changes no registered test.

## Documents and render order

1. `R/notebooks/09s_seaad_biological_anatomical_supplement.qmd` is the computational record.
   - It verifies the notebook 06, 07 and 08 frozen snapshots.
   - It assembles the data, runs every investigation, sensitivity, ladder and held-out comparison, and
     writes every export and `nb09_report_bundle.rds`.
   - Its cache is `results/analysis/cache/09_biological_anatomical/`, keyed on input MD5s, helper
     MD5s, parameters and the chunk's code.
   - It stops unless all 57 stated `claim()`s hold: 33 from the registered analyses and 24 from the
     subsequent verification (§17).
2. `R/notebooks/09_seaad_biological_anatomical_resilience.qmd` is the main report: four figures, the
   synthesis and the verification section (§6). It refuses a bundle built from different inputs or
   helpers, including the verification inputs and helper.

The verification needs one local derivative, built once from the project root (`wsi-pipeline` env). It
reads only the obs tables and per-row UMI sums of the local pseudobulk objects, and downloads nothing:

```
PYTHONPATH=src/seaad python -m cli.omics_library_obs
```

It writes `data/derivatives/sea-ad/omics_inventory/library_obs_audit.csv.gz` (50,988 rows),
`library_obs_audit_provenance.json` (input SHA-256) and `local_spatial_inventory.json`.

```
cd R/notebooks
export PATH=~/miniconda3/envs/r-quarto/bin:$PATH
~/.local/bin/quarto render 09s_seaad_biological_anatomical_supplement.qmd   # ~30 s cached, ~2 min cold
~/.local/bin/quarto render 09_seaad_biological_anatomical_resilience.qmd
mv 09s_seaad_biological_anatomical_supplement.html 09_seaad_biological_anatomical_resilience.html ../../results/analysis/notebooks/
```

The code lives in `R/seaad_biology_anatomy.R` (prefix `ba_`). It reuses these earlier functions
unchanged:

- notebook 07: `mr_assemble()`, `mr_folds()`, `mr_gr_fit_predict()`, `mr_paired()`, `mr_block()`;
- notebook 08: `an_read_integrity()`, `an_assert_interface()`, `an_nb09_targets()`.

`seaad_resilience_plots.R` defines a formatting function `qr()` that masks `base::qr`, so helpers call
`base::qr` explicitly.

The verification helpers are in `R/seaad_biology_verification.R` (prefix `bv_`, seed 20261206). Their
chunks use a separate cache (`vcached()`, files `ver_*.rds`). Its key extends the registered key with the
verification inputs and helper, so the registered caches and numbers are untouched.

## Investigations and cohorts

Each investigation uses every donor that has both the anatomy and the biology, so the cohorts differ.

| Investigation | Anatomical outcomes | Biology | Donors (ACT) |
|---|---|---|---|
| A: global | fresh brain weight; sampled cerebral hemisphere | donor-wide mean over MEC, MTG and DFC excitatory IT-type state | 83 (68); 79 |
| B: entorhinal | MEC NeuN, nucleus density and profile area; EC (HIP section) and TEC NeuN; entorhinal volume | EC IT share, yield and four programmes; MEC MG4 | 77 (62) NeuN; 76 (61) volume |
| C: hippocampal | CA1, Sub and DG NeuN; hippocampal volume | Sub-CA1, DG and CA2-4 captured shares; Sub-CA1 yield | 40 (31) NeuN; 38 (29) volume |
| D: distributed | MTG, STG, ITG, DFC and MEC volumes (IT-matched); temporal pole and fusiform as a related system only | L2/3 IT (MTG, STG, ITG, DFC) and EC IT (MEC) | 79 donors, 308 donor-region rows |
| Matched comparison | cognition (CASI, the four domains, common level) | M0–M4 blocks | 61 ACT donors, 5-fold × 10 |

Correspondence caveats:

- EC IT is not layer II or transentorhinal neurons.
- The QNP "TEC" annotation is not the anatomically defined transentorhinal cortex.
- Sub-CA1 is a taxonomy, not a subfield.
- MTG biology is never assigned to the temporal pole or the fusiform gyrus.

## Derived microscopic measures (compatibility-gated)

- **NeuN representation** = NeuN-positive density / nucleus density, from the same block and
  compartment.
  - The analysed areas of the two stains agree (median ratio 1.009, MTG).
  - Values above 1 are set missing as incompatible (11 of 1,813 pairs).
- **NeuN-positive area fraction** = density × mean profile area, from the same segmentation.
  - It equals the released "% NeuN area" in ITG and CaH.
  - In MTG the released value is measured separately; the product is 0.60 × released, r = 0.89.
- No product or ratio is formed across sections, tissue fields or object definitions.

## Held-out comparison (F-M)

| Model | Blocks |
|---|---|
| M0 | notebook 06 M2 reference (X0) |
| M1 | X0 + Q (29 protein and co-pathology features) |
| M2 | M1 + molecular (24 MEC, MTG and HIP features + 3 fold-residualized yield parts) |
| M3 | M1 + anatomy (15 macro and micro features) |
| M4 | M2 + anatomy |
| M3_macro, M3_micro, M4_macro | anatomy subsets |

- Every model is fitted to the same 61 donors with the same folds. Folds are stratified by Global
  pTau PS tertile, seed 20261205.
- Each block gets one REML ridge penalty.
- Hemisphere adjustment, system means, yield depth residualization and scaling are refitted inside
  each training fold (`ba_fold_blocks()`).

## Outputs (`data/derivatives/sea-ad/biological_anatomical_resilience/`)

| File | Contents |
|---|---|
| `nb09_cohorts.csv` | donors per investigation (all, ACT with cognition) |
| `qnp_role_tags.csv` | role of each QNP variable (proteinopathy, co-pathology, glial response, neuronal integrity, cellular morphology) and its notebook 09 use |
| `microscopic_compatibility.csv`, `microscopic_derived_measures.csv.gz` | compatibility checks; long derived measures (representation, area fraction) |
| `registered_associations.csv` | F-A, F-B and F-C estimates with BH q |
| `association_sensitivity.csv` | quad, C2, C3, influential-donor, NeuN-floor and tissue-quality variants |
| `secondary_associations.csv` | further outcomes, inhibitory populations, glial programmes |
| `entorhinal_pathology_associations.csv` | pathology terms one at a time against entorhinal outcomes |
| `hippocampal_competing_explanations.csv`, `hippocampal_correlation_matrix.csv` | F-C competing explanations on common donors; Spearman matrix |
| `distributed_regional_models.csv` | F-D between and within components, region-specific slopes, heterogeneity, tissue quality, focused interactions, related temporal system |
| `conditioning_ladder.csv`, `state_composition_attenuation.csv` | five-step ladder (in-sample and leave-one-out ΔR²); state coefficients before and after composition |
| `representation_vs_capture.csv`, `yield_vs_morphology.csv` | histological representation vs captured proportions; yield vs profile morphology |
| `matched_heldout_performance.csv`, `matched_heldout_paired.csv`, `matched_heldout_predictions.csv.gz`, `matched_fold_assignments.csv`, `matched_model_registry.csv`, `matched_full_cohort_coefficients.csv` | F-M |
| `phenotype_cognition_relevance.csv` | anatomy → cognition with and without the molecular counterpart, on the same donors |
| `informative_donor_biology.csv`, `discordant_donors.csv` | fixed-rule donor profiles; anatomy–molecular and cognition–anatomy discordance |
| `computational_anatomy_interface_spec.json` | how shape, thickness, Jacobian, spatial omics, longitudinal and connectivity phenotypes would enter the model (nothing computed) |
| `nb09_provenance.json`, `nb09_report_bundle.rds` | provenance (git HEAD, input MD5s, verification inputs); report bundle |
| `nb09_verification_summary.csv` | the consolidated verification table (subsequent; §17.8) |
| `verification_hippocampal.csv` | Sub-CA1 / DG under both representations; F-C.3 by representation; focused vs broad held out |
| `verification_severe_donor_audit.csv`, `verification_severe_donor_sensitivity.csv` | the 11 severely affected donors (recovery, sort plans); principal associations in six donor sets |
| `verification_entorhinal_heldout.csv`, `verification_entorhinal_associations.csv` | fold-safe decomposition (P, yield, synaptic, both, molecular block, ± tissue quality); joint estimates; relative normalization; MG4 |
| `verification_shared_component.csv` | fixed region sets; glial yield; yield correlation structure |
| `verification_nb08_benchmark.csv` | step-by-step reconciliation of the notebook 08 40-label CASI increment |
| `cellular_spatial_readiness_inventory.csv` | local vs candidate data for the cellular / spatial investigation |

Other locations:

- **Claims:** `results/analysis/tables/09_biological_anatomical/nb09_stated_findings.csv`.
- **Figures:** `results/analysis/figures/09_biological_anatomical/` (figures 1–4) and `supplement/`
  (S1 ladder, S2 region-specific slopes, S3 verification diagnostics).
- **Snapshots:**
  - `results/frozen/nb09_pre_verification_20261204/` is the state before verification;
  - `results/frozen/nb09_final_20261204/` is the frozen final state.

## Main findings (2026-12-03)

**Microscopic anatomy**

| Association with MEC NeuN density, per SD | Estimate | q | + tissue quality |
|---|---|---|---|
| EC IT transcript yield (F-B.7) | +33% [15, 54] | 0.002 | +23%, p 0.007 |
| EC IT synaptic maintenance (F-B.5) | −21% [−32, −8] | 0.019 | −17%, p 0.014 |
| MEC MG4 (F-B.6) | +21% [3, 42] | 0.091 | +19%, p 0.016 |

- The yield pattern is shared with MEC Sst and Pvalb neurons.
- Neither the EC IT captured share nor MEC nucleus density is related.
- The OXPHOS association is not robust to tissue quality.

**Macroscopic anatomy**

- **Hippocampal volume ← Sub-CA1 (CLR) (F-C.3):** +14.9% [4.8, 26.1], q 0.027, n 38. It holds under
  every competing explanation but is not mirrored in subfield NeuN density.
- **IT-matched regional volume ← shared (donor-mean) yield (F-D.12):** 0.28 SD/SD [0.09, 0.47],
  q 0.061. The local component and the region heterogeneity are null.
- **Entorhinal volume and brain weight:** no registered molecular correlate. Entorhinal volume falls
  with Global pTau PS (−11.5%/SD).

**Interactions and held-out results**

- No AT8 × state interaction survives BH.
- No F-M contrast has an interval above zero (M3 vs M1 common level +0.060 [−0.073, 0.169]).
- In sample, entorhinal volume → CASI is 0.31, and 0.24 with the EC IT counterpart.

## Subsequent verification (2026-12-04; not registered)

The registered estimates are unchanged: all 25 registered data exports are byte-identical to the
pre-verification snapshot. Only the readings below change.

| Issue | Finding |
|---|---|
| Sub-CA1 / DG ρ −0.88 (NB07) vs −0.15 (NB09) | Different denominators on the same counts, not an error. Notebook 07 used the log share of neuronal nuclei; Sub-CA1 and DG are 73% of those nuclei, so the shares mirror each other. Notebook 09 uses the CLR over 16 subclasses. Notebook 07's value is reproduced exactly. F-C.3 holds under both (+11.1% with notebook 07's representation), but not for the Sub-CA1 / DG ratio or for DG. The "share" label is corrected to CLR. |
| Severely affected donors (11) | Kept in every 2026 object and never excluded. In MEC they recovered a median of 307 EC IT nuclei (vs 2,621 for other high-pathology donors) under the same sort plans. F-B.7 without them is +19.6% [3.7, 37.9]; within the other high-pathology donors it is +22.8% [−2.7, 54.8]. MG4 and F-C.3 are unaffected. |
| MEC +0.34 LOO ΔR² | Exact but in-sample. Fold-safe (5×20, ns knots and yield refitted in the folds), the molecular block adds +0.21 [−0.02, 0.42], positive in every repeat; the baseline held-out R² is −0.29. With tissue quality, every increment has an interval including 0. |
| Synaptic maintenance (F-B.5) | Relative normalization of yield. Programme UMIs per captured nucleus rise with NeuN density for every programme. Jointly with yield, synaptic maintenance is −8.1% (p 0.38). |
| MG4 (F-B.6) | Registered, q 0.091. It was omitted from the 2026-12-03 summary. Stable under C2, C3, tissue quality and without severely affected donors. Not evidence of protection. |
| Shared yield ↔ volume (F-D.12) | Unchanged on a fixed MTG + DFC + MEC set (+0.285, 73 donors). Yield is sample-level: median r across populations within a region sample is 0.43–0.82, and within a population across regions 0.17–0.28. Donor-wide glial yield does not track volume (+0.016). |
| NB08 40-label CASI increment | Reproduced on the 61 NB09 donors and folds (+0.112), and with Q (+0.133). Notebook 09's anatomy representation gives −0.028. The F-M null is representation-specific. |

**Interpretation.** NeuN histology and NeuN-based nucleus sorting share their dependencies, so the
yield–NeuN link is consistent with a shared current condition, not two independent readouts. NeuN density
mixes preservation and condition. Cellular hypertrophy is restored as a hypothesis. No neuronal condition
score is constructed.

## Limitations to carry forward

- **Small cohorts.** Investigations have 38–83 donors and the matched comparison has 61.
- **No replication.** The registered hypotheses were motivated by notebooks 07–08 on the same donors.
- **Transcript yield is uncalibrated.** It is depth-adjusted but depends on tissue condition.
- **Captured shares are relative** and are fixed in part by FACS sorting.
- **Hippocampal sclerosis is not released.**
- **Coverage.** MRI covers one hemisphere per donor; snRNA dissections carry no hemisphere.
- **Morphology's cognitive information has other possible sources.** Any information it carries beyond
  biology may reflect premorbid size, historical injury or unmeasured pathology. It is not evidence of
  protective biology.
