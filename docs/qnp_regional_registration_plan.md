# Regional QNP-to-atlas registration plan

> **Historical record.** The script names below are those at tag `qnp_anatomy_preconsolidation_20261216`, where they can be recovered and rerun. Current work uses `src/scripts/map_qnp_region.py` ([regional workflow](qnp_regional_workflow.md)), `python -m section_mapping.transform_graph` and `python -m visualization.cli anatomy`. The retained stage functions live in `src/qnp_mapping/` (see its module docstring for the old → new names).

Unify the orchestration after the [hippocampal scientific baseline](qnp_hippocampus_pr.md) and its native runtime have been approved. The MTG and hippocampus differ in tissue acquisition, feature meaning, atlas support and how anatomical placement is reviewed. The shared scientific contracts are physical millimeter geometry, measured support, explicit coordinate transforms and the existing native xIV loss.

## Current execution paths

| Stage | MTG path | Hippocampal path | Shared boundary and current debt |
| --- | --- | --- | --- |
| Acquisition and tissue | `qnp.download`, `qnp_jobs.resolve_qnp_job`, `prepare_qnp_section_particles` | Same bucket, `prepare_qnp_hippocampus.inventory/process_slide`, WSI components and bilateral cropped masks | `preprocess.qnp_particles` reads Aperio and makes tissue/appearance maps. MTG runs a whole-slide representation. Hippocampus retains two crop frames and review anchors. Donor blocks and slide aliases are embedded in two styles of config. |
| HALO | MTG layer contours, ribbon samples and target annotations in `align_qnp_multistain` and `section_mapping.measures` | Crop-local polygon/raster transforms, side-suffixed fields, positive formation/EC and separately reviewed TEC in `preprocess.qnp_hippocampus` | Common polygon evidence is distinct from measured tissue. Release identity, native pixel orientation, and transform provenance need one schema. Keep regional parsing/projection where vocabularies differ. |
| Appearance and particles | Structural classes and a separate OD export via `prepare_qnp_section_particles`, `align_qnp_multistain.export_od_local`, `map_qnp_sections.run_compress` | `reconcile_qnp_hippocampus.indexed_reference/joint` and `MatchedJob.section` reusing cluster IDs under matched support | Same physical-area conventions and particle approximation primitives in `section_mapping.measures` and `preprocess.particle_approximation`. Archive naming, aggregation wrappers and compression defaults differ. Keep structural identity and learned section-local OD as separate configured representations. |
| Template and crosswalk | `qnp_atlas_planes.atlas_setup/plane_particles` and `StackContext`, including landmark/region prior | `qnp_hippocampus_atlas.build_atlas/fixed_projection`, `MappingJob.restrict/plane`, measured Brodmann context | `section_mapping.atlas` already defines plane embedding, voxel lookup and mass geometry. Regional extent, hemisphere and allowed labels should be inputs. Fitting columns and display context are different. |
| Inter-stain frames | `align_qnp_multistain.fit_registration_stages/homogeneous` and consensus artifacts | `qnp_hippocampus_rigid.prepare_pair/matrix/warped` and `qnp_hippocampus_stage2_qc.outline_poses` | Both use `section_mapping.alignment`. There is duplicate pose serialization and resampling orchestration. Keep per-case choice of reference and similarity/outline policy. |
| Search and initialization | `StackContext`; `run_slabs/profile/candidates`, `select_placement`, `run_export_stacking` | Stage 2 `scan`; Stage 3 `rank/scan` with calibrated scale and orientation branch | Both use `stacking.search_depths/distinct_minima/noise_delta/window`, `alignment_gpu` and `Similarity2D`. Centralize candidate/result building and evidence checks. Preserve MTG landmark competing search and hippocampal independent/fixed/narrow comparisons. |
| Native fit and optional nonlinear | `framework_script_AtlasToSectionCrossModalBoundary.load_inputs/build_model/run_stages/fit_initialization`; experimental `estimate_qnp_stacking_xiv.py` | `NativeFit.fit` calls the same driver helpers with regional input, keeps staged fit archives and exact inverse samples | The actual native Hamiltonian, loss, feature-law estimation and partial-volume behavior are already shared. The two drivers duplicate packaging, pose summary, trajectory/inverse and QC wiring. Extract construction/export boundaries after capturing fixtures. Keep structural loss, anatomical terms, normalization and kernel parameters exactly as resolved today. |
| Review, composition and export | MTG automatic gate plus explicit candidate override, host/passenger in `select_placement` and registration export | Decision JSON and `consolidate/write_graph`; scan anchors and native inverse reuse; missing HALO permitted for passengers | One review record format with dependency hashes and allowed outcomes. Composition should consume an ordered named transform chain and never promote a passenger to independent evidence. |
| QC and replay | `visualization.scene`, `render_mtg_multimodal_3d`, native trajectory viewer | `AtlasFigures/ReviewAtlas`, Stage 4 audit, `render_qnp_hippocampus_stage3` | Shared PyVista parallel camera and section outline are already practiced. Common native image/contour, plane context, and mapped geometry inputs can feed both display paths. Keep palette, label keys and region context in config. |

## Proposed interface

One script, `src/scripts/map_qnp_region.py --job <id> --stage <name>`, with `--config` to overlay a regional definition and `--review` for an explicit decision. Use plain functions and existing loader utilities. Store one resolved job record per run. Start with these stage names and preserve staged access for diagnostics.

1. **prepare** resolves acquisitions, native crops, physical pixel dimensions and distinct tissue and annotation support.
2. **particles** constructs configured features and compresses at declared physical spacings. Save native and compressed support/area diagnostics and channel ordering.
3. **align** records per-stain crop-to-reference poses and the optional consensus, keeping missing data explicit.
4. **locate** emits the full depth profiles, candidate transforms, competing basins and eligibility concerns for anatomical review.
5. **fit** dispatches the existing native model and ordered stages using explicit model settings and an approved candidate or documented override. Nonlinear remains optional after review of the simpler reference.
6. **compose** accepts a reviewed scan pose, approved fit or withheld decision. It exports full-section observations and provenance through the chosen chain.
7. **qc** renders from stored records. It uses shared physical view conventions without changing state from the scientific stages.

Example minimal configuration shape. Preserve the current configurations through adapters before migrating new jobs to this form.

```yaml
regions:
  hippocampus:
    atlas: {volume_key: ahrav2_brodmann, plane_axes: [x, z], stack_axis: y}
    labels: {formation: [60, 62, 63], entorhinal: [749, 750, 751, 752, 753, 755, 756, 757, 758]}
    halo_groups: {formation: [CA1, CA2, CA3, CA4, DG, SB], entorhinal: [EC]}
    features: {appearance: rgb_od, classes: 4, compression_mm: [1, 0.5, 0.25]}
    observations: {support: observed_positive_halo, allow_missing_halo_passengers: true}
    defaults: {search: native_coronal, fitting: hippocampal_xiv_rigid}
jobs:
  034_hip_left:
    region: hippocampus
    donor: H20.33.034
    hemisphere: L
    input: {block: A12, crop: bilateral_wsi_reviewed_components}
    labels: {fit: [formation], context: [entorhinal]}
    alignment: {reference: NEUN, mode: tissue_outline}
    locate: {anchors: [GFAP, AT, ASYN], branch_from: reviewed_outline_chain}
```

Dataset-specific sections may override available stains, slide correction, atlas labels, search domain and scale calibration. A job can have no HALO, accept a structural identity map, or use a different observed-support policy. Do not force a single global reference stain, transform type, or tissue classification. A name like `hippocampal_xiv_rigid` resolves to existing parameter values already captured in the fit records. Region context and fitting support are independent settings.

**Frames and outputs.** Use named WSI level-0 px, original HALO px, native crop px, crop mm (x right, y down), optional multistain reference mm, atlas plane mm and world MNI mm frames. Save transform direction, units, affine, orientation branch, scale, stage and source provenance. Store nonlinear trajectory and inverse diagnostics using existing native exports. Keep observed tissue masks, positive label masks and fit support as separate fields. Record compressed particle masses in mm² for native planar observations and the scale-area conversion used on export. Use `data/derivatives/sea-ad/qnp/<region>/<case>` for named scientific artifacts, `results/qc/qnp/<region>/<case>` for review, and a resolved config and graph in each case. Adapt historical locations without rewriting them.

**Review records.** Include evidence version, candidate ID/depth, competing windows, orientation, calibrated scale, directed coverage, inverse criteria, selected decision and reason. Review before the native hand-off where the region requires it and before choosing a shared reference. Preserve the MTG automatic gate and explicit overrides, and allow a hippocampal reviewed scan or retained Stage 2 reference. Mark withheld when a common interpretation remains unresolved. Keep independent and common maps distinguishable.

## Implementation and regression sequence

1. Freeze the accepted runtime and scientific patch. Capture exact archive hashes and tolerant semantic fixtures for deterministic input metadata, selected poses, coverage and scores. [Baseline index](archive/section_mapping/qnp_regional_baseline.json)
2. Add adapters over existing MTG and hippocampal loaders. Define common resolved config, frames and stage outputs. Keep wrapper commands and output locations intact, including replay of historical experimental inputs.
3. Extract library functions only where the two adapters demonstrate duplicate behavior. Start with particle metadata, affine composition and candidate results. Next share driver packaging/QC around `build_model`, `run_stages` and their existing inverse operations. Keep the fitted objective and candidate order unchanged. Preserve region-specific ranking and priors at their configured boundaries.
4. Route exports and views through named transforms and explicit fit/display roles. Reuse the MTG camera, mapped perimeters and label rendering conventions. Maintain one 2D overlay and one 3D scene API with regional adornments. Keep legacy render commands as adapters.
5. Run synthetic and artifact-backed gates for both regions. Only then try a third ROI using a new config and minimal reader differences. Report any new scientific question separately from the refactor.

Run the existing synthetic suites and `test_mapping_regression.py` on the frozen MTG profiles. They check the two-donor reports, handed-off pose scores, LGN/slab and explicit prior verdicts. Test the hippocampal four-case decisions, all three scan profiles per selected stain, approved scale/reflection, anatomical feature identity, observed support, all six passenger compositions and unchanged withheld 043-R status. Use saved archival hashes to detect accidental mutation, exact replay for purely deterministic geometry and frame metadata, and declared absolute/relative tolerances for CUDA scores, placements and inverses. Compare anatomy annotations, graph edges and physical geometry as QC inputs. Test representative rendered views without pixel-exact GPU image assertions. Validate joint particle masses, the zero-support behavior, inactive anatomy parity and Stage 4 asymmetric landmark, texture and border checks. A clean-data-absent run may skip these archive-backed tests. Require a data-present replay on both regions for the compatibility claim.

No solver or objective migration belongs in this refactor. Any changes to anatomical support, normalization, kernel scaling, which localizations are reviewed or which cases may export should be evaluated as separate scientific work.
