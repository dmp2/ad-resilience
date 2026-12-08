# Notebook 08 — anatomical and cellular substrates of cognitive resilience (interface)

Notebook 08 asks which anatomical and cellular properties distinguish donors whose cognition differs at
comparable measured pathology. It combines terminal postmortem MRI volumetrics, fresh brain weight and 2-D QNP
morphometry with the frozen notebook 06 outcomes and the notebook 07 data assembly. It does not rerun any
transcriptomic computation, and it adds no new data.

## Scientific hierarchy (revised 2026-12-03)

After the first build, the research strategy was revised. This is a subsequent decision, not an
originally prespecified analysis; every earlier number and export is preserved byte-for-byte.

- **Primary:** absolute regional MRI volumes (ln cm³, imaged hemisphere as a covariate), fresh brain
  weight, the provider hemisphere totals and the sampled cerebral hemisphere volume, QNP NeuN density,
  nucleus density, NeuN-positive cell profile area, laminar and subfield morphometry, and the
  prespecified absolute combinations (the four systems, the 40-label profile mean).
- **Supplementary sensitivity:** the allometric relative profile (Representation C), regional
  volumes adjusted for current brain weight, and brain weight + relative system. No new allometric
  models are to be developed.
- **Descriptive / secondary targets:** the pathology-conditioned deviations. Joint adjusted
  regressions use the actual anatomical measurement as the outcome.

`anatomical_measurement_hierarchy.csv` defines the tiers; `anatomical_result_hierarchy.csv` maps every
existing export row (file, column, pattern) to its tier. The four registered systems and the eight
primary tests and their BH families are unchanged. The systems are anatomically motivated feature
sets, not physiological circuit models; fitted weights are not circuit weights.

## Documents and render order

1. `R/notebooks/08s_seaad_anatomical_supplement.qmd` is the computational record:
   - it runs the measurement audit, the correspondence, every model, the sensitivity analyses and the
     held-out evaluation;
   - it writes every export and `nb08_report_bundle.rds`;
   - its cache is `results/analysis/cache/08_anatomical/`, keyed on input and helper MD5s;
   - it stops unless every registered `claim()` holds.
2. `R/notebooks/08_seaad_anatomical_resilience.qmd` is the main report, with four figures. It refuses a stale
   bundle.

```
cd R/notebooks
~/.local/bin/quarto render 08s_seaad_anatomical_supplement.qmd   # ~1 min cached, ~4 min cold
~/.local/bin/quarto render 08_seaad_anatomical_resilience.qmd
mv 08s_seaad_anatomical_supplement.html 08_seaad_anatomical_resilience.html ../../results/analysis/notebooks/
```

The code lives in `R/seaad_anatomy.R` (prefix `an_`). It reuses the notebook 06/07 estimators unchanged:
`mr_assemble()`, `mr_fold_outcomes()`, `mr_folds()`, `mr_paired()` and `rs_fit_spline()`. The supplement
checks the notebook 06 and 07 frozen snapshots before running.

## Data facts that shape every analysis

- **MRI release (`paths$mri_volumetrics`).**
  - One hemisphere per donor: 79 donors (64 ACT); 33 left, 46 right.
  - 75 labels per hemisphere: 33 Desikan–Killiany cortical parcels (banks of the STS absent), 33 WM parcels,
    7 subcortical labels, hemisphere cortex and hemisphere cerebral WM.
  - Units are cm³.
  - No intracranial, total-brain, ventricle or CSF volume is released.
  - A 0 cm³ value is a segmentation failure. The QC flag is |robust z| > 4 or 0 cm³; flagged values are
    excluded from the primary analyses and re-included as a sensitivity.
- **Notebook 07 integrity table.**
  - `mri_volume_mm3` is NA in every row: it sums L + R, and only one hemisphere is released. It is also cm³,
    not mm³.
  - `morph_neun_log10_soma_area` is the NeuN-positive *cell profile* area, not a soma measure.
  - The table is frozen. Use `an_mri_long()` instead.
- **QNP morphometry.**
  - Densities are released per µm² (count / area analysed). They are reported per mm² and are 2-D profile
    densities.
  - Hip-MEC subfields (CA1–4, DG, Sub, EC; TEC in the MEC block) are released per L/R hemisphere.
  - MTG and DFC are released by layer.
  - NeuN density has low outliers beyond the two NeuN-floor donors. Primary models exclude values with
    |robust z| > 4.
- **No count products.** A density is never multiplied by a volume.

## Representations

| | Definition | Helper |
|---|---|---|
| A absolute | ln label volume; adjusted for age, sex, imaged hemisphere | `an_habs_fit()` / `an_habs_apply()` (hemisphere-adjusted z) |
| B global | fresh brain weight; sampled cerebral hemisphere = cortex + cerebral WM + 7 subcortical labels | `an_global_magnitude()` |
| C relative | ln label ~ ln(rest of hemisphere) + hemisphere; the allometric exponent is estimated | `an_relative_fit()` / `an_relative_apply()`, `an_log_rest()` |
| deviation | observed − expected given age + sex (+ hemisphere) + ns(Global pTau PS, 3 df) [+ local AT8 / rest of hemisphere] | `an_expected_fit()` / `an_expected_apply()` |

Systems and primary tests are defined in `an_systems()`. They were frozen to
`results/frozen/nb08_anatomical_registry_20261203.txt` before any anatomy–cognition association. The
supplement checks the frozen file on every render.

## Reusing the helpers for new donor imaging

New volumes should enter in the long format of `an_mri_long()`: donor_id, hemisphere, key, volume_cm3,
log_volume and qc_flag. Use the same keys (`ctx_*`, `sub_*`, `tot_cortex`, `tot_cerebral_wm`). Then:

1. Fit on the reference donors: `an_expected_fit()`, `an_relative_fit()`, `an_habs_fit()`.
2. Apply to new donors with the matching `*_apply()`.

This gives deviations on the published scale without refitting. Bilateral or antemortem imaging needs
an extra hemisphere or time index, not a new architecture. Longitudinal change and ICV adjustment are out
of scope until those data exist.

## Outputs (`data/derivatives/sea-ad/anatomical_resilience/`)

| File | Contents |
|---|---|
| `anatomical_measurement_dictionary.csv` | every MRI label and QNP measure: unit, scale, grain, nomenclature, lobe / parent |
| `anatomical_coverage_manifest.csv` | donor × modality availability |
| `anatomical_roi_correspondence.csv` | QNP unit → MRI label → snRNA taxon → cognitive system, with correspondence level 1–5 and donor counts |
| `anatomical_phenotype_spec.json` | representations, references, QC, units, missingness |
| `donor_morphology_features.csv` | donor-level global magnitudes, system scores (absolute, relative), profile mean |
| `donor_region_morphology.csv.gz` | long donor × region × measure (MRI and QNP), raw and analysis scale, QC flag |
| `anatomical_deviations.csv` | pathology-conditioned deviations (A, B, C, microscopic) with the reference model per row |
| `pathology_anatomy_associations.csv` | Analysis A: global, regional (A / C), local terms, microscopic |
| `micro_macro_associations.csv`, `micro_macro_remote_specificity.csv`, `micro_macro_subfield_laterality.csv` | Analysis B |
| `anatomy_cognition_associations.csv`, `anatomy_cognition_sensitivity.csv` | Analysis C, in-sample (sensitivity rows carry OLS intervals only; `boot_lo/boot_hi` are NA) |
| `anatomy_resilience_deviation_correlations.csv` | NB06 z vs anatomical deviations (descriptive) |
| `anatomy_heldout_increments.csv`, `anatomy_heldout_predictions.csv.gz`, `anatomy_fold_assignments.csv`, `anatomy_model_registry.csv` | held-out evaluation: 63 donors, 5-fold × 10, identical folds |
| `anatomy_domain_specificity.csv` | Analysis D: own − others contrasts (paired bootstrap) |
| `functional_system_models.csv` | Analysis E |
| `informative_donor_anatomy.csv` | fixed-rule donor profiles |
| `nb09_hypothesis_registry.csv`, `nb09_investigations.csv` | original reverse-translational hypotheses (kept as written) |
| `nb09_target_priorities.csv`, `nb09_registered_hypotheses.csv` | revised notebook 09 targets (five 0–2 criteria; no allometric criterion) and registered hypotheses with BH families; frozen to `results/frozen/nb09_hypothesis_registry_20261203.txt` before any notebook 09 association |
| `anatomical_measurement_hierarchy.csv`, `anatomical_result_hierarchy.csv` | the revised hierarchy and the tier of every existing result |
| `language_hemisphere_sensitivity.csv` | restricted sensitivity: lateral temporal volume → language by imaged hemisphere |
| `anatomical_measurement_interface.csv.gz` | **authoritative** long interface: one row per released observation with donor, region, hemisphere, compartment, layer, definition, unit, assay, source, MRI / QNP / snRNA counterpart, correspondence level, QC flag, tier |
| `anatomical_measurement_missingness.csv` | donor × primary measure status: measured, QC excluded, 0 cm³ segmentation failure, not imaged, not released |
| `donor_region_integrity_corrected.csv` (+ `_dictionary.csv`) | the notebook 07 integrity table without its invalid MRI columns, with `mri_volume_cm3` (imaged hemisphere), `mri_key`, `mri_hemisphere`, `mri_qc_flag`, `mri_correspondence_level`, and `neun_profile_log10_area_um2` (formerly "soma area") |
| `nb08_provenance.json`, `nb08_report_bundle.rds` | provenance; report bundle |

Tables: `results/analysis/tables/08_anatomical/`. Figures: `results/analysis/figures/08_anatomical/`.

## Reading the interface (notebook 09 onwards)

- Read donor × region tables only with `an_read_integrity()`. It returns the corrected table after
  checking that no invalid column is present; given the frozen notebook 07 table it drops
  `mri_volume_mm3` / `mri_roi` and renames the profile-area column, with a warning.
- `an_assert_interface(names(x))` stops on any column containing `mm3` or `soma`.
- QNP densities in the interface are per mm²; the notebook 07 table keeps log10 per µm².

## Fold-safe rules (notebook 09)

- Full-cohort estimates (Analyses A, B, C in-sample, D, E, the deviations) are descriptive. Do not use them to
  select features for a new held-out analysis.
- In held-out work, refit inside the training donors: outcome construction, hemisphere adjustment,
  standardization, allometric residualization, penalties and selection.
- Anatomy-as-outcome models (notebook 09) must not use morphology as a predictor of itself; the QNP NeuN and
  morphology variables in NB07 `Q_all` are consequences.
