# Notebook 10: cellular specialization, condition and morphological maintenance (interface)

Notebooks 06–09 closed the regional investigation. Notebook 10 turns to the neuronal populations
themselves and asks three questions along measured pathological challenge:

- How do specialized populations differ in their molecular machinery?
- How do they differ in their current condition (transcript yield)?
- How does the morphology of the tissue they sit in differ?

It adds no new data and downloads nothing. It trains no model and builds no neuronal health score,
deterioration coordinate or latent manifold.

**Status: frozen 2026-12-08** (`results/frozen/nb10_final_20261208/`). Notebook 10 has four stages:

| Stage | Document | Kind |
|---|---|---|
| Registered | `10s` supplement + `10` main report | registered tests (frozen registry) |
| 10A–10B | `10r` review | verification and integrated review (post hoc) |
| 10C | `10c` investigation | integrated investigation (post hoc, exploratory) |
| 10D | `10d` final | bounded final investigation, record reconciliation, Notebook 11 handoff (post hoc) |

The registered results (sections "Registration" to "Main findings") are reported as computed. Later stages
reinterpret some of them; they never change a registered computation. See "Stages 10A–10D".

## Quantities kept apart

| Quantity | Observed as | Not identifiable from it |
|---|---|---|
| Pathological challenge | Global pTau PS; local AT8 area | — |
| Molecular response engagement | relative programme expression (matched-background competitive score) | whether the response helps |
| Current cellular condition | yield = log2 UMI per nucleus; programme UMIs per nucleus | calibrated transcription; condition before death |
| Population preservation | QNP NeuN+ density; captured composition (sort-dependent) | absolute neuron number |
| Maintenance capacity; future susceptibility | not observed | — |

**Yield representations.** Yield is decomposed per region by a two-way additive library model:

```
y_lp = μ_p + L_l + S_lp
```

- **Absolute yield** is y.
- **Shared yield** is L, the library-wide component (donor, dissection, preparation and tissue).
- **Selective yield** is S, what remains for one population once the shared component is removed.

## Registration

The registry was frozen before any notebook 10 association was computed:
`results/frozen/nb10_hypothesis_registry_20261205.txt` (MD5 `19ca2c9772295cda49fc4215c5a346fe`).

| Family | Tests | Content |
|---|---|---|
| F-A0 | 7 | supertype-differential measurability: are the logistic slopes equal? |
| F-A | 42 | supertype-differential PS slopes of yield and relative programmes |
| F-B | 20 | selective and shared yield vs PS; shared yield vs RIN, PMI, pH |
| F-C | 26 | yield and programmes vs QNP NeuN+ profile area and nuclear area |
| F-D | 20 | MEC joint intrinsic + extrinsic model (MG4 prioritized) and three product terms |
| F-R | 8 | held-out ΔR²: supertype representations vs subclass |
| F-G | 16 | entorhinal volume and cognition (secondary) |

- BH correction applies within each family. F-R is judged by bootstrap intervals only.
- **Analyses added after seeing results.** Four descriptive analyses are labelled in the supplement,
  and none changes a registered test:
  - supertype measurability against the yield slope;
  - absolute against shared against selective yield, with and without the severely affected donors;
  - simple slopes by AT8 tertile;
  - the per-supertype associations that locate the F-R gain in MTG.

## Documents and render order

1. **Programme extraction** (once; `wsi-pipeline` env, from the project root).
   - It reads the 11 local pseudobulk objects in 512-row blocks and downloads nothing.
   - It sums per library × supertype the total, mitochondrial and 17 programme UMIs.
   - It scores relative programmes at supertype grain and at the canonical subclass grain.

   ```bash
   PYTHONPATH=src/seaad python -m cli.omics_supertype_programs
   ```

   Code: `src/seaad/omics/supertype_programs.py`, `src/seaad/cli/omics_supertype_programs.py`.
   - The programme panel is notebook 07's neuronal pathways plus a structural programme,
     GOBP_AXO_DENDRITIC_TRANSPORT (86 genes).
   - The re-read reproduces notebook 07's subclass yield exactly. The supplement checks this.
2. **Supplement** — `R/notebooks/10s_seaad_cellular_specialization_supplement.qmd`, the computational
   record.
   - It verifies the notebook 06–09 frozen snapshots and the frozen registry.
   - It fits every model and writes every export plus `nb10_report_bundle.rds`.
   - Its cache is `results/analysis/cache/10_cellular_specialization/`, keyed on input MD5s, helper
     MD5s and the chunk's code.
   - It stops unless all 36 stated `claim()`s hold. They are listed in
     `results/analysis/tables/10_cellular_specialization/nb10_stated_findings.csv`.
3. **Main report** — `R/notebooks/10_seaad_cellular_specialization.qmd`: four figures, the synthesis,
   the handoff registry and the limitations. It refuses a bundle built from other inputs, other helpers
   or another registry.

```bash
cd R/notebooks
export PATH=~/miniconda3/envs/r-quarto/bin:$PATH
~/.local/bin/quarto render 10s_seaad_cellular_specialization_supplement.qmd
~/.local/bin/quarto render 10_seaad_cellular_specialization.qmd
mv 10_seaad_cellular_specialization.html 10s_seaad_cellular_specialization_supplement.html ../../results/analysis/notebooks/
```

Helpers: `R/seaad_cellular_specialization.R` (prefix `cs_`). It reuses the `ba_`, `an_` and `mr_`
estimators of notebooks 07–09.

4. **Review (Stages 10A–10B)** — `R/notebooks/10r_seaad_cellular_review.qmd`, helpers
   `R/seaad_cellular_review.R`. It rebuilds the registered objects read-only from the `10s`/`10` code and
   writes `review_10ab/`.
5. **Investigation (Stage 10C)** — `R/notebooks/10c_seaad_cellular_investigation.qmd`, helpers
   `R/seaad_cellular_10c.R`. It rebuilds `10r` read-only and writes `investigation_10c/`.
6. **Focal-programme gene extraction (Stage 10D input; once, `wsi-pipeline` env).** It re-reads the local
   pseudobulk objects for L2/3 IT (MTG), EC IT (MEC) and Sub-CA1 (HIP) only. It writes gene-level UMIs and
   relative scores (released, without MT-encoded genes, nuclear-encoded normalization) for the
   respiratory-chain assembly and chaperone-folding sets. It reproduces notebook 10's library UMIs exactly and
   its raw scores to about 1e-15.

   ```bash
   PYTHONPATH=src/seaad ~/miniconda3/envs/wsi-pipeline/bin/python -m cli.omics_focal_programme_genes
   ```

   Code: `src/seaad/omics/focal_programme_genes.py`, `src/seaad/cli/omics_focal_programme_genes.py`.
7. **Final (Stage 10D)** — `R/notebooks/10d_seaad_cellular_final.qmd`, helpers `R/seaad_cellular_10d.R`
   (prefix `cf_`, seed 20261210). It rebuilds `10c` read-only, with every figure write masked. It writes
   `final_10d/` and `handoff_nb11/`. It halts unless every non-hypothesis statement holds and the registered
   snapshot is unchanged.

Each later stage re-executes the earlier code inside its own session; it never rewrites an earlier stage's
exports. `10s` and `10` are not re-rendered after the registered freeze, so that their HTML stays byte-identical
to `results/frozen/nb10_registered_20261207/`.

```bash
cd R/notebooks
export PATH=~/miniconda3/envs/r-quarto/bin:$PATH
for q in 10r_seaad_cellular_review 10c_seaad_cellular_investigation 10d_seaad_cellular_final; do
  ~/.local/bin/quarto render $q.qmd && mv $q.html ../../results/analysis/notebooks/
done
cd ../.. && md5sum -c --quiet results/frozen/nb10_final_20261208/MD5SUMS.txt
```

Caches: `results/analysis/cache/{10r_cellular_review,10c_cellular_investigation,10d_cellular_final}/`.

## Cohort and grain

- **Donors.** 84 donors, 11 of them severely affected and kept throughout.
- **Sampling.** 532 donor × region dissections and 907 libraries.
- **Grain.** donor × region × supertype × library. Canonical supertypes only: `-SEAAD` and ParaS
  are excluded. Micro-PVM comes from the Immune object only.
- **Adequate measurement.** ≥ 20 nuclei. Model supertypes also need ≥ 20 donors.
- **Measurement status.** Each row is one of *adequate*, *insufficient*, *not recovered* or
  *region not sampled*. *Not recovered* is not neuronal loss.
- **Focus populations.** EC IT (MEC), L2/3 IT (MTG, DFC), Sub-CA1 / CA2-4 / DG (HIP), Sst and Pvalb
  (MEC, MTG), and the MEC glia.
  - The hippocampal populations come from the 40-donor subset, with one library per dissection.

## Models

| Experiment | Model |
|---|---|
| Specialization (A) | REML random-intercept LMM per population × property with supertype-specific PS slopes; Wald test of equal slopes; profiles at the median Global pTau PS |
| Redistribution | exact shift-share: subclass yield (nucleus-weighted) or share (UMI-weighted) = within + redistribution + joint, in % of the cohort reference |
| Measurability (A0) | donor-clustered sandwich logistic; a supertype needs ≥ 3 adequate and ≥ 3 inadequate donors |
| Variance (B) | pairwise-covariance method of moments over donor / dissection / library / donor × population / dissection × population / residual; donor cluster bootstrap |
| Shared / selective (B) | OLS per SD PS (age, sex), donor bootstrap; tissue quality via random-intercept REML over four regions |
| Morphology (C) | OLS per SD (age, sex, ns(PS, 3)), outcome log10 absolute; sensitivity to depth, tissue quality, no severe donors, M2 PS, local AT8 |
| Intrinsic / extrinsic (D) | joint OLS with s(PS) + AT8 + EC IT selective yield, MEC shared yield, EC IT OXPHOS and transport, MG4, astrocyte, oligodendrocyte; product terms added one at a time |
| Representation (R) | ridge, X0 unpenalized; R1 subclass, R2 supertype-resolved, R3 R1 + supertype composition; 5-fold × 10, stratified by PS tertile, seed 20261207; all transformations inside the training folds |

## Outputs (`data/derivatives/sea-ad/cellular_specialization/`)

| File | Content |
|---|---|
| `supertype_library_programs.csv.gz` | library × supertype UMI sums (total, mt, 17 programmes) |
| `supertype_relative_scores.csv.gz`, `subclass_relative_scores.csv.gz` | relative programme scores |
| `sampling_hierarchy.csv`, `population_inventory.csv`, `supertype_inventory.csv` | measurement support |
| `population_measurement_status.csv.gz`, `supertype_measurement_status.csv.gz`, `measurability.csv` | status per donor; F-A0 |
| `population_specialization.csv`, `supertype_profiles_and_slopes.csv`, `registered_fa_supertype_heterogeneity.csv` | Experiment A |
| `shift_share_decomposition.csv`, `supertype_measurability_vs_yield.csv` | redistribution; descriptive follow-up |
| `yield_variance_components.csv`, `library_yield_decomposition.csv.gz`, `donor_region_yield_components.csv` | Experiment B: components and per-library L / S |
| `registered_fb_yield.csv`, `yield_component_sensitivity.csv` | F-B; absolute / shared / selective; severe offsets; class-specific shared yield |
| `mec_molecular_morphology_correlations.csv`, `registered_fc_morphology.csv`, `fc_sensitivity.csv`, `mec_configurations.csv` | Experiment C |
| `registered_fd_intrinsic_extrinsic.csv`, `fd_ladder_sensitivity.csv` | Experiment D |
| `registered_fr_representation.csv`, `representation_heldout_performance.csv`, `representation_heldout_predictions.csv.gz`, `representation_mtg_supertype_descriptive.csv` | F-R |
| `registered_fg_anatomy_cognition.csv` | F-G |
| `cellular_hypothesis_registry.csv`, `cellular_readiness_mapping.csv` | handoff |
| `nb10_provenance.json`, `nb10_report_bundle.rds`, `supertype_programs_provenance.json` | provenance |

Figures: `results/analysis/figures/10_cellular_specialization/` (fig1–fig4, plus `supplement/S1`).

Later stages write to subdirectories. Each one has its own provenance JSON and input manifest.

| Directory | Stage | Content |
|---|---|---|
| `review_10ab/` | 10A–10B | verification of the registered results (`verification_*.csv`, `verification_summary.csv`), integrated donor profiles, observations O1–O10, `review_provenance.json` |
| `investigation_10c/` | 10C | reference conditioning, specificity simulation, hippocampal processes, MTG specialization challenge, coordination; observations O-C1 to O-C14, `revisions_to_10ab.csv`, `c_provenance.json` |
| `final_10d/` | 10D | focal-programme genes (`focal_*`), respiratory-chain and chaperone representations (`rca_*`, `chaperone_representations.csv`), transfer (`transfer_*`), sampling hierarchy (`hierarchy_*`), three-term reference decomposition, measurement constructs, hippocampal ratio; the record (`stated_findings_earlier_stages_by_kind.csv`, `posthoc_statement_changes.csv`, `corrections.csv`, `revised_claims.csv`, `cellular_hypothesis_status_final.csv`); `frozen_snapshot_verification.csv`, `d_provenance.json` |
| `handoff_nb11/` | 10D | the Notebook 11 handoff (see "Handoff"), with `README.md` and `MD5SUMS.txt` |

Figures of the later stages are in `review/` (R1–R6), `investigation_10c/` (C1–C5) and `final_10d/` (D1–D3).
Stated findings are in `results/analysis/tables/10_cellular_specialization/{review,investigation_10c,final_10d}/`.

## Main findings (2026-12-05)

These are the registered results as computed. For their status after the later stages, see "Stages 10A–10D"
and `final_10d/cellular_hypothesis_status_final.csv`.

- **Measurement support.**
  - Coverage of the cortical populations is near complete.
  - The severely affected donors are measured, but with few nuclei (EC IT median 106 against 1,729).
  - No supertype-differential measurability survives BH. A donor's share of unmeasured supertype
    features nevertheless rises with PS (ρ 0.27–0.38).
- **Specialization.**
  - Supertype-differential slopes are found only in L2/3 IT (MTG): yield (q < 0.001) and relative
    axo-dendritic transport (q 0.009).
  - Every L2/3 IT supertype's yield falls with PS. The highest-yield supertypes fall most (ρ −0.87).
  - The subclass slope is mostly within-supertype: total −12.5%, within −10.9%, redistribution
    −3.1% [−4.4, −1.5] per SD. EC IT redistribution is −2.0% [−3.5, −0.5].
- **Shared and selective yield.**
  - Neuronal yield variance:

    | Component | Share |
    |---|---|
    | Library | 33% |
    | Donor | 22% |
    | Dissection | 17% |
    | Donor × population | 8% |
  - Pooled with glia, the donor share is 3%: the donor-wide component is class-specific.
  - Shared yield falls with PS in MEC and MTG and tracks RIN, PMI and pH. Its neuronal part falls; its
    glial part does not.
  - Selective declines appear in Sst and Pvalb (MEC) and in Pvalb and L2/3 IT (MTG), not in EC IT.
  - The MEC slopes vanish without the severely affected donors. The MTG L2/3 IT slope keeps about half.
- **Morphology.**
  - Sub_1 yield accompanies subicular NeuN+ profile area: +15.9%/SD, q 0.032, robust to every variant.
  - DFC L2/3 IT yield accompanies profile area (+7.7%, q 0.004), but only through the severely affected
    donors.
  - Nuclear area and relative programmes are unrelated to profile area.
- **MEC density.**
  - Shared yield (+29%) and MG4 (+26%) are additive, both q 0.035. MG4 is robust without the severely
    affected donors; shared yield is not.
  - The AT8 × EC IT selective yield product term is +24.7% per SD × SD (q 0.039). It holds without
    the severely affected donors, with tissue quality and with the pair alone. The slope is +58% in the
    highest AT8 tertile.
- **Representation.**
  - In MTG, supertype resolution improves held-out profile area (ΔR² +0.19 [+0.02, +0.31]) and
    composition improves density (+0.19 [+0.06, +0.30]).
  - In MEC, neither improves on the subclass.
  - Absolute held-out R² is at most 0.13.
- **Anatomy and cognition.** Nothing survives BH. The nearest is MEC shared yield → memory, +0.22 SD,
  p 0.052.

## Stages 10A–10D (post hoc; 2026-12-06 to 2026-12-08)

All of this is post hoc and exploratory. It reinterprets the registered results; it does not replace them.

**Stages 10A–10B (review).**

- The registered F-A ordering holds without the severely affected donors and in split halves.
- "Selective" yield (F-B) is a donor-wide neuron–glia balance shared across neuronal populations.
- The AT8 × EC IT product term (F-D) rests on one donor-wide NeuN-low donor and the severely affected subgroup.
- The MTG F-R gains shrink and become uncertain without the severely affected donors.
- Global pTau PS is an affine function of the mean Local pTau PS (r > 0.998), so "local | global" is a
  region-versus-rest contrast.

**Stage 10C (investigation).**

- The original MTG CPS (M1) encodes tissue integrity; conditioning on it absorbs NeuN+ and neuron–glia
  associations with cognition.
- Donor-wide NeuN+ density is partly tissue preservation. The 10B finding "LATE goes with higher NeuN+ density"
  is a preservation confound.
- The severely affected donors are a low-RIN, low-pH, demented tissue-state subgroup.
- The MTG L2/3 IT supertype ordering is a donor-level profile compression shared with interneurons.
- At fixed progression, cellular programme state and composition do not track the cognitive profile.

**Stage 10D (final).**

- **D1: respiratory-chain assembly (Observation 10a resolved).**
  - The deviation belongs to the five MT-encoded genes (MT-ND1/2/4/5/6). They are 16% (L2/3 IT) to 45%
    (Sub-CA1) of the programme's UMIs.
  - Nuclear-encoded members follow recovered nuclear yield (γ ≈ 1). They have no pathology slope at fixed
    nuclear yield (|slope| ≤ 0.013, all ns).
  - MT-encoded UMIs per nucleus rise with Global pTau PS at fixed nuclear yield, about +0.46 log2/SD, in all
    three populations. This survives PMI, pH and RIN.
  - Attenuation on removing the MT genes does not establish contamination. Their rise does not establish
    mitochondrial dysfunction or adaptation.
  - Chaperone folding in L2/3 IT is the comparison: +0.076 ± 0.025 at fixed yield, persisting under every
    reference and representation. EC IT and Sub-CA1 are ns.
- **D2: what transfers.**
  - The r 0.85 of 10C equals the reference-yield ordering of the registered slopes (|r| 0.88). Any
    pathology-linked compression reproduces it.
  - Donor-held-out (77 donors), a donor's own interneurons predict the general L2/3 IT yield level:
    - r 0.70, calibration slope 0.96;
    - covariates alone: r 0.28;
    - paired |level error| −0.10 [−0.16, −0.05] log2 against covariates, and −0.17 against the five most
      similar donors.
  - For the centred profile and for compression κ they add nothing beyond pathology, preservation and
    preparation (κ r 0.51 for both).
  - General compression is real in MTG. Transfer across populations is strong for the level and modest for κ.
    Donor-specific transfer is established for the level only.
- **D3: compression across the sampling hierarchy.**
  - κ falls with Global pTau PS in MTG and FI, rises in MEC, and is flat elsewhere. It is not brain-wide.
  - At fixed pathology, κ is a repeatable donor property: ICC 0.32 across regions (0.41 without V1C), and ICC
    0.70 between libraries of one dissection.
  - Pooled over regions with preservation and preparation covariates, neither κ nor the level keeps a
    pathology association.
  - The level falls with PMI and severe status and rises with RIN.
  - Between dissections, κ is higher with more multiome libraries; within dissections it is not.
  - The release has one dissection per donor × region.
  - Compression is not shown to be technical, and not shown to be biological.
- **D4: hippocampal nuclei versus NeuN+.**
  - In a joint model, nucleus density rises with AT8 and pTDP-43 in CA1, Sub and EC.
  - No NeuN+ − nucleus slope difference excludes 0. The NeuN+ intervals are about six times wider.
  - "Nuclei up, NeuN+ flat" is a difference in precision, not a demonstrated discordance.
- **Consolidation.**
  - **Pathology references.** M2 is primary; M1 and M3 are complementary. The three-term decomposition
    var(M2) = var(absorbed) + var(remaining) + 2cov is exact. A Figure C1 ratio is a variance share only when
    the covariance is 0. For example, M1 and CASI give 0.51, 1.35 and −0.87.
  - **Partial rank correlations** are not additive.
  - **PMI, pH and RIN** are sensitivity variables, not causal adjustments.
  - **Measurement constructs** are kept apart: preservation, immunoreactivity, abundance, geometry, recovery
    and condition (`measurement_constructs.csv`).
  - **Tau and TDP-43** remain a convergent-response hypothesis, without claims of equivalence or independence.
  - **Molecular–cognitive results.** The negative results are retained as results.
  - **The specificity simulation** concerns only its implemented representations and effect sizes.
- **Registered hypotheses.** `final_10d/cellular_hypothesis_status_final.csv` gives C10-1 to C10-8:
  - every registered computation stands;
  - C10-1, C10-2 and C10-7 are reinterpreted;
  - C10-3 is preservation-sensitive;
  - C10-5 is qualified;
  - C10-8 is representation-dependent;
  - C10-4 and the MEC part of C10-6 were not re-examined.

**Principal conclusion.** Notebook 10 distinguishes three things:

- **Biological organization.**
  - Neuronal populations of a dissection share a specimen-specific yield level and a donor-level profile
    compression.
  - Composition shifts with progression.
- **Biological observability.**
  - NeuN+ density mixes preservation with neuronal number.
  - Yield and compression are partly specimen properties.
  - MT-encoded transcripts rise at fixed nuclear yield.
  - Programme deviations can be products of the representation.
- **Functional consequences.** At fixed progression, none of the cellular summaries explains the cognitive
  phenotypes beyond chance.

The notebook advanced the first two. It showed that the third cannot be explained from the currently available
molecular summaries. That limits the summaries; it is not evidence that cellular organization is irrelevant to
function.

## Kinds of statement and the record

Every checked statement of Stage 10D has a kind (`nb10d_stated_findings.csv`; 48 statements: 4 assertion,
8 reproduction, 36 description).

| Kind | Meaning | Halts the render when false |
|---|---|---|
| assertion | a computational invariant (e.g. extraction matches notebook 10) | yes |
| reproduction | an earlier number is reproduced | yes |
| description | a statement of what this run's data show | yes |
| hypothesis | a prospective scientific hypothesis | never |

- A negative scientific result is not a computational failure. Registered nulls are results.
- Passing the checks establishes consistency with the checked outputs. It is not independent scientific
  confirmation.
- The earlier stages' statements were classified retrospectively by wording
  (`stated_findings_earlier_stages_by_kind.csv`).
- **Post hoc changes** (`posthoc_statement_changes.csv`): three 10C statements.
  - Two (§4.2, §5.3) were contradicted by the data and rewritten to the observed result.
  - In one (§6.1) the threshold was changed after seeing the value (0.3 → 0.25).
- **Corrections** (`corrections.csv`): presentation and computational errors, none of which changed a reported
  number.
  - 10C data masking in two claims.
  - Figure C4B: one critical value for every bar; now per-bar `qf(0.95, df1, df2)`.
  - Figure C4B: the all-rows baseline was compared with same-rows tests.
  - The Figure C1 legend.
- **F reconciliation.** The C4B "registered" F is F-A.24: all 692 rows, 84 donors, F 5.47 on (9, 60). The
  transformation comparisons use the 678 rows (77 donors) with an interneuron transformation, F 4.56 on (9, 53).
  The two differ in analysis population, not in model.

## Handoff

**Registered handoff.** `cellular_hypothesis_registry.csv` lists hypotheses C10-1 to C10-8. Each gives
population and region, molecular property, challenge, phenotype, shared versus population-specific, evidence,
limitations, required observations and suitability for nucleus-level or spatial work. It is unchanged; their
status after Stage 10D is in `final_10d/cellular_hypothesis_status_final.csv`.

`cellular_readiness_mapping.csv` maps each hypothesis to what it requires:

- within-supertype distributions;
- pretrained representations;
- NeuN-independent identification;
- direct morphology;
- pathology-associated neighbourhoods;
- donor-specific anatomical correspondence;
- sample-level tissue annotation.

**Notebook 11 handoff** (`handoff_nb11/`, written by `10d`). It is scientific context, not a mandatory testing
registry. Notebook 10 does not modify Notebook 11 or any shared upstream product.

| File | Content |
|---|---|
| `donors.csv` | Global pTau PS, preservation, severe status, donor-wide NeuN+ / nucleus / neuronal-fraction factors, neuron–glia balance, MRI, hippocampal AT8 / pTDP-43, MG4, M2 phenotypes, MTG level and κ (L2/3 IT; Sst + Pvalb) |
| `profile_components.csv` | donor × region level and κ (SE) |
| `supertype_profiles.csv` | absolute, depth-adjusted yield, leave-donor-out and centred reference, departure |
| `population_yields.csv` | absolute yields (neuronal and glial), nuclei, MT UMIs |
| `mtg_composition.csv` | MTG L2/3 IT, Sst, Pvalb supertype composition (CLR within subclass) |
| `hippocampal_discordance.csv`, `hippocampal_joint_model.csv` | subfield NeuN+ and nucleus densities, ratio, AT8, pTDP-43; the D4 model |
| `reference_definitions.csv`, `measurement_constructs.csv`, `observation_processes.csv` | what each reference and measurement observes |
| `hypotheses_context.csv` | H11-1 to H11-6, unresolved, with the observations that would identify them |

Locally available today:

- MERFISH MTG: 27 donors, none severely affected, 180 genes.
- WSI for 2 donors.

Nucleus-level objects and MEC/HIP spatial data are candidate acquisitions only.

## Final snapshot

`results/frozen/nb10_final_20261208/` holds:

- copies of the code (R helpers, the five qmds, the focal-gene extraction) and this document;
- the five HTML reports;
- the figures and tables of all stages;
- the `review_10ab/`, `investigation_10c/`, `final_10d/` and `handoff_nb11/` exports.

`MD5SUMS.txt` lists the live paths relative to the project root. The registered snapshot
`results/frozen/nb10_registered_20261207/` is kept unchanged beside it.

Its MD5 list includes this interface document. This document was extended for Stages 10A–10D, so a plain
`md5sum -c` of the registered snapshot now reports it, and only it, as changed. The notebooks verify that entry
against the stored registered copy (`nb10_registered_20261207/docs/cellular_specialization.md`) and every other
entry against the live file (`corrections.csv`).

## Limitations to carry forward

- **Pseudobulk means.** They cannot separate a shift of all nuclei from the loss or gain of a subset.
- **Uncalibrated yield.** The shared/selective split does not remove differences between populations in
  sensitivity to tissue condition.
- **Shared NeuN dependency.** NeuN histology and NeuN-based sorting share dependencies.
- **Regional morphology.** NeuN+ profile area is a 2-D profile of the labelled compartment, not soma
  volume.
- **Severely affected donors.** They carry the MEC and DFC results.
- **Not replication.** Notebooks 07–10 analyse the same donors in succession.
- **Post hoc stages.** Stages 10A–10D were planned after seeing the registered results. Their findings are
  descriptive and hypothesis-generating.
- **Specimen properties.**
  - The yield level and compression are partly properties of the library and specimen.
  - Distinct dissections of one donor × region cannot be compared, because the release has one per pair.
  - Sort-plan contrasts within dissections are too few.
- **MT-encoded transcripts.** Their source in single-nucleus data (nuclear, ambient or cytoplasmic carry-over)
  is unresolved.
