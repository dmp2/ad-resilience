---
name: section-to-template-mapping
description: Map 2-D tissue sections (QNP histology now, spatial-omics sections later) onto a 3-D template atlas such as AHRAv2. Covers the particle/varifold representation, locating each section's stacking coordinate, tie and prior rules, GPU scoring, and the hand-off to deformable xIV. Use when registering a new donor's sections to the atlas or estimating where sections sit in it.
---

# Section → template mapping

**Do no harm.** Add a parameter, feature or decision only when the data justify it. Otherwise
keep the simpler model and report a range.

| need | read |
|---|---|
| Method: math, conventions, decision rules | `docs/section_mapping.md` §1 |
| Commands, stages, outputs, QC | `docs/section_mapping.md` §2 |
| Where each operation lives in the code | `docs/section_mapping.md` §3 |
| Calibration numbers, donor results, regression references | `docs/section_mapping_findings.md` |
| xIV runtime, precision, kernel tuning, pial correspondence | `docs/software/xiv_lddmm_upstream.md` |
| Acquisition model, topologies, candidate acceptance, explicit-path composition | `docs/transform_graph.md` |
| Regional routine (config, review JSON, stages, anatomical QC figures) | `docs/qnp_regional_workflow.md` |
| Donor-native postmortem MRI reference | `docs/qnp_donor_native.md` |
| Historical reports (old file names) | `docs/archive/section_mapping/` |

## Run it

Use the consolidated entry points; do not write region-, donor- or reference-specific scripts.
Regions, references and jobs are entries in `configs/qnp_regions.yaml`.

```bash
export PYTHONPATH=src:src/config_setup:src/preprocess:src/scripts:src/seaad
map=src/scripts/map_qnp_region.py
# AHRAv2 (default reference): specimen preparation + localization, then reviewed fit/compose
python $map --job H20.33.034_MTG --run-dir RUN --stage run
python $map --job H20.33.034_MTG --run-dir RUN --stage compose --review reference.json
python $map --job H20.33.034_MTG --run-dir RUN --stage graph
# donor-native MRI: reference preparation once per scan, then mapping (exploratory, no review)
python $map --job H20.33.034_MTG --reference donor_flair --stage reference
python $map --job H20.33.034_hip_R --reference donor_flair --run-dir results/analysis/qnp_donor_native/H20.33.034/A12_R --stage locate
python $map --job H20.33.034_hip_R --reference donor_flair --run-dir results/analysis/qnp_donor_native/H20.33.034/A12_R --stage compose
# multiscale anatomical QC from saved transformations
python -m visualization.cli anatomy --figure linked          # complete-ROI montages (atlas)
python -m visualization.cli anatomy --figure native          # donor-MRI sheets
python -m visualization.cli anatomy --figure compare-paths --donor H20.33.034
```

In a notebook, call the same functions:

```python
from visualization import figures_anatomy, figures_native, qnp_cases
manifest = qnp_cases.read(qnp_cases.DEFAULT_INPUT / "anatomical/selected_paths.json")
figures_anatomy.render_linked(out_dir, manifest, only=["H20.33.034_A12_L"])
figures_native.compare_paths(qnp_cases.NATIVE_ROOT, "H20.33.034", qnp_cases.DEFAULT_INPUT,
                             qnp_cases.DEFAULT_INPUT / "anatomical/selected_paths.json")
```

Follow the [regional QNP routine](../../../docs/qnp_regional_workflow.md) for configuration,
the localization review, optional native fitting, composition and QC. A new cortical region is
a `regions:` block with the `mtg` adapter and its own `atlas_scan` (see `dlpfc`); a new
reference is a `references:` block. The donor FLAIR scans cover the right hemisphere only:
left-hemisphere jobs are refused there, and cortical fits are likely contralateral comparisons.
ANTsPyX is optional (`configs/requirements-ants.txt`): only donor-MRI registration, transfer QC,
`compose` and `compare-paths` need it; localization, graphs and the other figures do not.

- **Oblique planes.** The stacking search is coronal. `--stage locate --plane-scan` adds the global
  pitch × yaw × y scan (`<run>/atlas_scan`, then `--plane-scan dense`); a fit review with `"plane"`
  and `scan_sha256` fits a scanned plane. Fit only: composition stays on the stacking coordinate.
- **Post-fit evaluation.** `--stage qc` writes `anatomical_evaluation.json` and
  `atlas_correspondence.png` for every fit: the independent NeuN HALO ribbon on the atlas labels,
  rigid vs after xIV, by depth. Report it with the fit; it tests label consistency, not truth.

### Historical commands

The per-stage CLIs of the November 2026 runs (`map_qnp_sections.py`,
`prepare_qnp_section_particles.py`, `align_qnp_multistain.py`, the hippocampal stage scripts)
are at tag `qnp_anatomy_preconsolidation_20261216`. Their stages now run inside
`map_qnp_region.py` (`locate` = roles → compress → slabs → profiles → passengers → report, plus
landmark and candidates for configured priors; `fit`/`compose` = the gated hand-off). Do not
restore them as scripts; call `qnp_mapping` functions instead.

**Hand-off gate.** The stacking hand-off (`fit`/`compose`) exports automatically only an *eligible* placement. A
placement is not eligible when it has:

- a search-boundary flag;
- a non-contiguous window;
- anchors whose windows do not intersect;
- any `candidates.json` verdict other than "supported by image geometry";
- a prior run without its own `candidates.json`.

Otherwise the export refuses and lists why.

Eligibility only means nothing recorded contests the placement. It is **not** an established
anatomical correspondence. Report the record's `anatomical_correspondence` field alongside any fit.

Never work around a refusal silently. Name `"candidate": report|unconstrained|admissible|admissible-refined`
in the review only as a stated decision, and report it.

- A passenger exports with its host anchor's pose. It is not warped on its own evidence: carry
  it through the anchor's map, or fit it rigid.
- Every export re-scores its pose and records the slide → local → plane composition and the
  mass scaling (`stacking_handoff` in the record).

Library code is in `src/section_mapping/` (general, no dataset knowledge):

- `measures`: representation;
- `atlas`: labels, planes, landmark and slab;
- `alignment` and `alignment_gpu`: score and search;
- `stacking`: profiles, δ, windows, decision rules;
- `transform_graph`, `regional_records`: graphs, run identity;
- `donor_mri`: donor-MRI reference preparation, transport, cut faces;
- `ants_registration`: the only module that imports the optional ANTsPyX.

QNP-specific steps are in `src/qnp_mapping/` (adapters, particles, multistain, stacking workflow,
hippocampal modules); figures in `src/visualization/`. Never reimplement these in a script, and
keep ANTs behind `ants_registration` and `donor_mri.transform_points`.

## Defaults that matter (change only with evidence)

- **Roles:**
  - template (source, moved, censored) = atlas;
  - target (fixed, defines the support) = section;
  - section ↔ section: target = the anchor.
  - Never swap them.
- **Features:**
  - gray/white areas with an a-priori identity correspondence;
  - one-hot anatomical channels (`nu_Anat`) for xIV;
  - learned π only for arbitrarily indexed channels (OD bins, clusters, omics types).
- **Score:**
  - support-censored multiscale varifold, SDs 2/1/0.5 mm, normalised by the target self-term;
  - drop SDs < h/2 for compressed particles;
  - the support censors absent tissue, not wrong tissue.
- **Search:**
  - coronal planes (tilt 0), similarity + flip, scale 0.8–1.5;
  - fresh global search at every depth;
  - particles ~200 → ~450 → full 500 µm;
  - stop when the window stops shrinking.
- **Passengers** (dirty gray/white maps or flat profiles) inherit an anchor's pose; they are
  never placed on their own evidence.
- **xIV:**
  - one stage `affine+diffeo`, RKHS 8/4/2, varifold 8/4/2/1, `dens_sigma_mm` 0.5, float32;
  - source uncompressed;
  - run the driver's `--stage support-check` before `single`.

## Decision rules

- **δ:** the across-anchor spread of relative scores, re-estimated per case and level.
  Candidates within δ tie.
- **Distant candidates:** decide only at full resolution, never on compressed scores.
- **Model changes** (tilt, scale, features): rerun the global search. Never warm-start.
  Check both flips before inheriting a saved pose.
- **Priors** (region prior, landmark slab; `priors:` in the region config) are reported as priors:
  - always follow them with the data-only candidates comparison (`locate` does);
  - read `windows_at_prior_bound`;
  - keep ITG in the region support.
- **HALO MTG supervision** fixes the gyrus, not the depth. Do not use it to pick depth.
- **Rank xIV fits** with `scores.json` or the common score (`alignment.CommonScore`), never the
  native loss. Judge `registration_t1.00.png` visually first.
- **H20.33.043 is unresolved** (prior-driven MTG at y −24.5 vs a data-preferred superior
  temporal plane). Do not try to resolve it without donor MRI.

## Transformation graph

- Write the run's graph with `map_qnp_region.py --stage graph`, or read an archive with
  `python -m section_mapping.transform_graph import-run <run>`; neither recomputes anything.
- Keep competing candidates as separate edges. Compose only along a named path; a path that is not
  all `accepted` is exploratory (`established: false`), never a correspondence.
- Physical sections, not stains, carry depths. Spacing, order and cutting direction stay `unknown`
  unless a source establishes them; Allen stain order is only a hypothesis.
- Joint-specimen and donor-MRI operations are prospective: declare them, do not claim them.

## Required multiscale anatomical QC

Use the same Google Earth–style progression for every anatomical reference, including population atlases, Allen Ding ex vivo anatomy, and donor-native postmortem MRI.

**Whole brain or hemisphere → complete, unclipped ROI with mapped specimen → local 3D cutaway → reference cut face with mapped tissue → complete native histology → linked local biological and computational views.**

Judge placement first against the full ROI. Include hippocampal head, body and tail, or the full extent of the relevant cortical gyri and adjacent context. On donor MRI, identify atlas-transferred labels separately from directly observed image contrast. Link views with projected camera windows and native regions transported through explicit saved graph paths. Use matched scales for detail panels, label changes in view, coordinate frame or display depth, and preserve review states and competing hypotheses. Compare alternate routes in one reference frame with the same section observations wherever possible.

Use the [complete-ROI montages](../../../results/analysis/qnp_checkpoint_placements/multiscale_montage/linked/refined/complete_roi/README.md) as the visual and scientific standard. Produce them with `python -m visualization.cli anatomy`; the shared surface, camera, cut-face and native-section functions live in `visualization.anatomy3d` and `visualization.panels`, parameterized by reference and labels (`visualization.qnp_cases`). Extend those functions rather than copying them into a script. Include this visualization in anatomical review.

## Report per section

- role (anchor or passenger);
- stacking coordinate and window;
- deciding level;
- in-plane transform;
- score;
- flags;
- landing fractions (QC only);
- priors used and their status.

For xIV, also report the model or stages, the dtype, `scores.json` and the stop reason.
