# Hippocampal QNP Stage 2

> **Historical record.** The script names below are those at tag `qnp_anatomy_preconsolidation_20261216`, where they can be recovered and rerun. Current work uses `src/scripts/map_qnp_region.py` ([regional workflow](qnp_regional_workflow.md)), `python -m section_mapping.transform_graph` and `python -m visualization.cli anatomy`. The retained stage functions live in `src/qnp_mapping/` (see its module docstring for the old → new names).

The anatomically matched follow-up is documented in [Stage 3](qnp_hippocampus_stage3.md).

Stage 2 uses the reviewed A12 crop coordinates and OD/HALO products from [Stage 1](qnp_hippocampus_stage1.md). The atlas is the moving source and each stain is a separate fixed target. Every fitted candidate retains its MNI plane, initial similarity, learned cross-modal feature law and a native xIV forward and inverse map. The coronal depth is a template localization hypothesis. The A12 stains have no verified physical order, spacing or common-cell correspondence.

## Atlas and initialization

The native Brodmann occupancy codes 60, 62 and 63 (head, body and tail) remain distinct. H20.33.034 uses the unilateral hippocampal formation initially. H20.33.043 adds the locally occupied entorhinal subdivisions, area 35/36 subdivisions, TH/TL/TF, caudal parasubiculum, alveus and fimbria within 8 mm of the hippocampal formation, plus Brodmann white-matter code 220 within 2 mm of those retained structures. The NIfTI mask is defined before any particle approximation. Stage 2 preserves the MNI affine, retains the hippocampus over its full native AP span and stores the context mask through a 5 mm AP pad. The joint 1 mm initialization uses the Stage 1 solver on the restricted atlas. The native 0.5 mm one-hot atlas atoms supply the final refinement source, following the successful MTG source-resolution choice. The opposite hemisphere and distant tissue are excluded from the moving measure. The complete Brodmann plane supplies the QC context.

The search reuses `section_mapping.stacking.search_depths` with the MTG orientation, scale grid, both reflections, FFT correlation and multiscale footprint scorer. It starts at 3 mm intervals across the supported hippocampal extent and re-searches the two distinct basins in ±3 mm windows at the native 0.5 mm increment. LFB uses tissue occupancy. On the annotated stains, the start uses the approximate CA1–4/DG/SB to hippocampal formation union. The second donor adds a separate approximate EC union in this search. This geometric projection is separate from the canonical atlas and QNP labels. The native appearance objective uses the four RGB OD features and learns π independently for every fit. Two distinct final depths per stain proceed to native similarity fits. Depth is chosen at the scan stage and stays fixed for each candidate's in-plane fit. Any reflection sits in the explicit crop-to-plane pose, and the WSI crops retain their native frame. Fine scan windows and the MTG-style replicate tolerance remain visible, including disjoint and search-boundary cases. The HALO starts share annotation conventions and may share upstream correspondence, so a cluster of estimates can be evidence of block localization without being statistically independent histological replication.

## Native fitting and QC

The native stages call `build_model`, `support_check`, `run_stages`, `save_trajectory` and `pull_back` from the MTG xIV driver. The source and the placed target share their center. The target mass is multiplied by the squared initial similarity scale in the plane frame. The model is inherited from the successful H20.33.034 MTG configuration. The smaller crop dimensions motivate halving its spatial widths to deformation sigmas 4/2/1 mm and native data sigmas 4/2/1/0.5 mm; the 0.5 mm density support and optimizer settings are retained. Similarity uses the driver’s `affine` parameterization (rotation, translation and isotropic scale in 2D) with 30 steps. Reviewed nonlinear candidates use the same `affine+diffeo` stage with a 150-step limit. Stage 2 keeps the native partial-volume density term and evaluates it at the actual transported atlas sites. Support weights are relative model weights.

Appearance-only fits can improve outline correspondence by expanding a single hippocampal atlas component into surrounding target tissue. A single occupied atlas label also has only one row in the learned law at that depth. Where that failure was observed, a bounded follow-up uses the existing MTG anatomical supervision at weight 1 with target normalization and the benchmark uncensored anatomical distance. The supervision uses the positive HALO formation measure at its own optimized coordinates. Structural partial-volume censoring remains active. This adds the existing identifying evidence to the geometry shared by both terms. No subfield-to-atlas labels are invented. EC and TEC stay separate from this supervised term, and individual CA and DG boundary shapes are inspected with due regard for the coarser atlas vocabulary.

For each candidate, the output includes the initialization and fitted global pose, native loss components, row-wise feature coefficients, support, geometrical scores, anatomical landing, forward particles, inverse target sampling, inverse-transported HALO geometry, a native trajectory and a regular-grid deformation and determinant. The trajectory is in centered plane coordinates. Add `center_mm` from `fit.json` to recover MNI x and z at the recorded y. The particle and HALO mapping files already record their physical frames. Inverse round-trip error is checked on the grid. The Jacobian is the determinant of the in-plane native flow, before undoing the start similarity. Scores use the MTG physical-frame footprint and record appearance and anatomy separately. Atlas color keys stay fixed across slices. Figure rows include broad coronal context and local unilateral x/z views. See each hemisphere's transform graph for candidate paths and any selected provisional reference composition.

## H20.33.034 left pilot

The anatomy-informed starts for GFAP, AT and ASYN gave their best scan value at y = −36.5 mm. The tolerance windows for GFAP and ASYN were contiguous and intersected near that plane; AT's was disjoint. NeuN's best at −32.5 mm had a disjoint window with competing more posterior placements, and I6 had poor depth contrast. LFB's independent outline starts at −36 and −12.5 mm remained almost tied after similarity refinement (common score about 0.04 for each). This favors a provisional posterior localization of the group with three concordant HALO-supported placements. The evidence is weaker for an independent appearance-only localization.

All five annotated stains lost formation correspondence in the appearance-only similarity fits. For example, NeuN's common formation score at −32.5 rose from 0.107 to 0.389 although its whole-outline score fell from 0.190 to 0.079. With the benchmark MTG anatomical supervision, the posterior GFAP, AT and ASYN candidates retained substantially better formation scores of 0.045, 0.060 and 0.061 at scales 1.43, 1.45 and 1.42 (atlas mm per crop mm). The analogous NeuN and I6 candidates had scales above 1.6. This supports using the posterior annotated group as the provisional anchor set and keeping the other independent results visible. The single occupied tail code provides just a 1×4 OD law at this depth and does not constrain the fine CA and DG organization.

GFAP was the nonlinear pilot and the provisional reference. Starting from its supervised similarity, the native data loss decreased from 39.33 to 22.50 and the anatomical term from 4.21 to 3.92. The common physical outline score improved from 0.191 to 0.137 while the common formation score moved from 0.045 to 0.055. Mean per-label CA/DG/SB mass landing in the atlas formation rose from 78% to 95%. Landing is a one-way check that can also favor a fit that encloses the annotations within an oversized atlas formation. The forward coverage and physical formation score were used alongside it. The final in-plane global scale summary was 1.36. The sampled flow Jacobians ranged from 0.24 to 2.14 with no nonpositive samples, the inverse grid round trip stayed within 0.0017 mm, and 94% of atlas particles had native relative support above 0.5. The native line search stopped early, so the fit has no verified optimizer convergence.

The reference map gives all six stains a common template depth. The reference stain's exported inverse reproduced the fitted inverse samples within 0.000004 mm. Mean per-label formation landing after composition was 94% for NeuN, 95% for GFAP, 98% for AT, 95% for I6 and 96% for ASYN. Relative to their better-supported posterior independent placements, the transported AT and ASYN weighted centers agreed within 1.4 mm. The LFB center was 2.5 mm from its posterior outline candidate and 30.9 mm from its competing anterior candidate. Its image and particles can be inspected in the common map, with no slide-local HALO correspondence measure. The shared depth comes from composition by construction. In particular, it does not turn the widely separated independent I6 alternatives into evidence for accurate physical section offsets.

## H20.33.043 left

The AT, I6 and ASYN best starts are −16, −15 and −17 mm, with contiguous tolerance windows that intersect at −16 to −18 mm. GFAP has a disjoint window and a best start at −13 mm. NeuN's best start at −7.5 mm is 0.5 mm from the anterior search boundary and leads to poor formation correspondence. LFB has competing starts at −9 and −20 mm. The appearance-only AT, I6 and ASYN fits degrade the joint formation/EC score. The existing formation-supervised term recovered much of that geometry. AT had a scale of 1.54, an outline score of 0.039, a combined formation/EC score of 0.181 and 76% source support above 0.5. About 96% of its positive EC particle mass landed in the atlas EC codes. EC informed the start and was outside the supervised native term. Its correspondence checks the fit against a second coarse structure. TEC has only an approximate relationship to atlas area 35/36. AT's TEC mass occupied mainly caudal area 35, with substantial mass in nearby EC and white matter.

The nonlinear AT candidate improved the combined physical formation/EC score to 0.110. Mean per-label formation landing fell from 77% to 63% and the grid inverse round-trip error rose to 3.51 mm. The minimum sampled Jacobian reached 0.013. The provisional reference therefore uses the AT similarity at −16 mm. The additional atlas labels allow a separate anatomical check of EC and fitting of distinct OD feature laws across the occupied atlas classes. Their effect on localization accuracy cannot be isolated from specimen differences in this series.

After composition, the five annotated stains have 77–87% mean per-label formation landing and 83–96% EC mass in atlas EC codes. The I6 and ASYN weighted centers lie within 1.4 mm of their supervised independent candidates and the nearer LFB candidate center is 4.1 mm away. The AT reference provides coherent coarse shape and anatomical context across the six stains. The uncertainty across the independent depth windows is still several native atlas voxels.

## H20.33.034 right

GFAP, AT and I6 have a shared contiguous window of −40.5 to −41 mm. NeuN has weak depth contrast, ASYN favors −21 mm and LFB favors −36.5 mm over an alternative at −21.5 mm. Formation supervision keeps the posterior fits of GFAP, AT and I6 close to their starting geometry. Right AT at −40.5 mm had the strongest supported source coverage of this group (88% above 0.5) and about 80% mean formation landing across the annotated subfields. The initial review showed that some of the atlas tail was outside the sampled footprint on all three stains. AT retains the strongest coverage across the small annotated formation and is the nonlinear pilot for this group.

AT nonlinear refinement improved the outline score from 0.101 to 0.038 and gave a similar formation score of 0.066. It also compressed the tail locally (minimum sampled determinant 0.015) and produced 2.60 mm maximum grid inverse round-trip disagreement. The inverse overlays and the numerical error favor the supervised AT similarity as the provisional multistain reference. The nonlinear result remains available for comparison.

Under the AT similarity composition, the GFAP and I6 weighted centers agree with their supervised independent posterior placements within 0.6 mm. Mean per-label formation landing is 74–80% across the annotated stains. LFB's nearest independent candidate center is 8.3 mm away. This reference reconciles the concordant AT/GFAP/I6 group and provides an anatomical candidate for the other stains with greater uncertainty.

## H20.33.043 right

GFAP and ASYN prefer −14.5 mm and AT and I6 prefer −12.5 mm in the scan. All five annotated stains have flat depth profiles under the within-specimen MTG tolerance rule. The GFAP, AT, I6 and ASYN windows each span at least 9 mm. NeuN's best is −18.5 mm with a disjoint window. LFB's best scan is at −37 mm, while the independent similarity at −19.5 mm gives a slightly better outline score than the posterior fit (0.056 versus 0.063). Several individual minima in the anterior region therefore offer weak discrimination of a common plane. The leading GFAP appearance fit attains only 22% source support above 0.5 and a poor formation/EC score of 0.687. Adding formation supervision recovers much of that shape and support, to 0.211 and 67%. EC mass landing in atlas EC falls from 98% to 51%. The apparently strong EC landing under appearance alone occurs at a poor formation mapping with low source coverage.

The analogous I6 follow-up raised source support from 29% to 65% while EC landing fell from 82% to 40% and the combined formation/EC score worsened from 0.270 to 0.292. These tradeoffs and the scan uncertainty do not support a common reference or nonlinear refinement. All six independent fits and both depth alternatives per stain remain available.

## Mapping decisions

| Specimen | Stains that support the approximate region | Provisional common map | Anatomical QC |
| --- | --- | --- | --- |
| H20.33.034-L | GFAP, AT, ASYN | GFAP nonlinear, MNI y −36.5 mm | [Profiles](../results/qc/qnp/hippocampus/stage2/H20.33.034_L/localization_profiles.png) · [Common vs independent](../results/qc/qnp/hippocampus/stage2/H20.33.034_L/reference_vs_independent.png) |
| H20.33.043-L | AT, I6, ASYN | AT supervised similarity, MNI y −16 mm | [Profiles](../results/qc/qnp/hippocampus/stage2/H20.33.043_L/localization_profiles.png) · [Common vs independent](../results/qc/qnp/hippocampus/stage2/H20.33.043_L/reference_vs_independent.png) |
| H20.33.034-R | GFAP, AT, I6 | AT supervised similarity, MNI y −40.5 mm | [Profiles](../results/qc/qnp/hippocampus/stage2/H20.33.034_R/localization_profiles.png) · [Common vs independent](../results/qc/qnp/hippocampus/stage2/H20.33.034_R/reference_vs_independent.png) |
| H20.33.043-R | Flat depth profiles and inconsistent formation/EC coverage | Withheld | [Profiles](../results/qc/qnp/hippocampus/stage2/H20.33.043_R/localization_profiles.png) |

The independent experiments provide a coarse localization for three hemispheres when interpreted with HALO, tissue support and the inverse overlays. Appearance similarity alone often expands the effective source footprint and weakens formation correspondence. The cohort supports using RGB OD particles as a structural term alongside the existing positive-only HALO term and evaluating both against the native atlas and the inverse. The atlas can support formation and regional EC comparisons. The transported CA, DG and other fine HALO labels remain useful for multistain review at their original level of detail. The Brodmann volume does not contain spatial masks for those fine subfields, and physical A12 section spacing remains unresolved.

## Anatomical review of saved mappings

The paired panels compare the original scan initialization, supervised similarity and nonlinear endpoint in the original RGB frames, with black acquired-tissue outlines and colored HALO boundaries. The inverse row uses one 30 × 28 mm unilateral field per hemisphere and includes the full Brodmann context separately. The neighboring-plane sheets follow the MTG wide-to-local coronal review convention, with offsets of −2, −0.5, 0, +0.5 and +2 mm on the native atlas grid. Only the center panel in each row denotes a saved mapping. The full Brodmann color vocabulary is in each hemisphere's Stage 2 color key.

| Specimen | Paired anatomy | Localization context | Six-stain common coordinates |
| --- | --- | --- | --- |
| H20.33.034-L | [GFAP](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.034_L_GFAP_mapping.png) | [Coronal neighbors](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.034_L_neighboring_planes.png) | [Common and independent](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.034_L_multistain.png) |
| H20.33.034-R | [AT](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.034_R_AT_mapping.png) | [Coronal neighbors](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.034_R_neighboring_planes.png) | [Common and independent](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.034_R_multistain.png) |
| H20.33.043-L | [AT](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.043_L_AT_mapping.png) | [Coronal neighbors](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.043_L_neighboring_planes.png) | [Common and independent](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.043_L_multistain.png) |
| H20.33.043-R | [GFAP](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.043_R_GFAP_mapping.png), [I6](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.043_R_I6_mapping.png) | [Coronal neighbors](../results/qc/qnp/hippocampus/stage2/anatomical_review/H20.33.043_R_neighboring_planes.png) | Withheld |

### Physical sizes and scale

Dimensions are axis-aligned extents in each native frame (QNP crop x/y and atlas MNI x/z) and therefore depend on orientation. QNP areas are measured on native crop pixels and the positive HALO union is intersected with observed tissue. Atlas dimensions and areas use every ipsilateral formation voxel in the selected 0.5 mm coronal plane. The nonlinear scale is a global similarity summary of the fitted flow. All scales convert section mm to atlas mm.

| Candidate | QNP formation width × height (mm) | Areas (QNP formation / acquired, mm²) | Atlas formation width × height (mm), area (mm²) | Scan → similarity → nonlinear scale |
| --- | --- | --- | --- | --- |
| 034-L GFAP, −36.5 | 10.5 × 6.6 | 42.9 / 70.0 | 17.5 × 15.5, 102.8 | 1.50 → 1.43 → 1.36 |
| 034-R AT, −40.5 | 9.4 × 7.9 | 34.8 / 48.0 | 18.5 × 9.0, 80.3 | 1.40 → 1.40 → 1.32 |
| 043-L AT, −16 | 8.5 × 12.9 | 55.7 / 135.2 | 19.5 × 13.0, 170.5 | 1.50 → 1.54 → 1.49 |
| 043-R GFAP, −14.5 | 10.0 × 12.5 | 64.9 / 171.3 | 20.0 × 14.0, 177.8 | 1.29 → 1.39 |
| 043-R I6, −12.5 | 10.0 × 11.8 | 63.3 / 157.1 | 21.0 × 15.0, 180.8 | 1.29 → 1.45 |

The reviewed hippocampal similarities (1.39–1.54) are larger than the historical MTG baseline fits (1.02–1.19 at the reported donor/stain optima). They are close to the supervised MTG H20.33.043 optima (1.39–1.45) that had disputed anatomy. The historical scan span was 0.8–1.5. Hippocampal H20.33.043-L AT starts at its upper edge and the soft fit moves to 1.54. Broader atlas formation extent and partial histological sampling complicate the biological interpretation of those scales. The matched EC areas in H20.33.043-L are 16.1 mm² in QNP and 58.8 mm² in the ipsilateral atlas plane. See the [full physical dimensions](../results/qc/qnp/hippocampus/stage2/anatomical_review/physical_dimensions.csv) and [MTG benchmark](archive/section_mapping/qnp_stacking_xiv_anatomical.md).

### Inverse review and decisions

| Nonlinear endpoint | Sampled Jacobian min / p5 / median / p95 / max | Maximum inverse round trip |
| --- | --- | --- |
| 034-L GFAP | 0.24 / 0.50 / 0.94 / 1.60 / 2.14 | 0.0017 mm |
| 034-R AT | 0.015 / 0.063 / 0.87 / 1.75 / 2.88 | 2.60 mm |
| 043-L AT | 0.013 / 0.085 / 0.97 / 2.39 / 4.24 | 3.51 mm |

The Jacobians are sampled in the native planar flow. All three grids have positive sampled determinants. Very small determinants and multi-millimeter inverse errors in the AT fits make those deformations unsuitable as common maps. The paired panels and the [deformation review](../results/qc/qnp/hippocampus/stage2/anatomical_review/nonlinear_deformation.png) retain those fits as comparisons.

For H20.33.034-L GFAP, the nonlinear endpoint gives a meaningful improvement in **one direction**. Mean per-label inverse landing in the Brodmann tail rises from 78% to 95%, driven mainly by HALO CA2 (27% to 91%) and CA3 (50% to 91%). The subiculum decreases from 98% to 92%. The atlas provides only a tail mask here, so these percentages measure containment in the tail. In the forward direction, the fraction of atlas formation mass whose centers fall in acquired tissue rises from 91% to 96%, while the fraction whose centers fall in the positive HALO formation is essentially flat (79% to 78%). The common outline score improves (0.191 to 0.137) and the common formation score worsens (0.045 to 0.055). The nonlinear fit is a numerically stable provisional map with better inverse tail containment and whole-tissue fit. The supervised similarity remains the anatomical comparison baseline because the nonlinear fit shows no clear improvement in two-way formation correspondence. This review leaves the archived six-stain composition in place.

H20.33.043-R remains unresolved. The two saved supervised poses place portions of EC and the formation differently, and the scan windows span 9–10 mm for these candidates. Relative to the original scan poses, supervision lowers the inverse EC landing from 71% to 51% for GFAP and from 73% to 40% for I6. The separate posterior LFB outline basin and the broad alternative anterior placements offer insufficient evidence for a common coordinate map.

The multistain sheets compare saved common mappings to supervised independent poses for the stains supporting each location. Other rows use the nearest saved appearance-only depth as a comparator. This is a visual comparison of placement and context. The paired images preserve HALO labels as slide-local evidence, and LFB has no HALO boundaries.

The review regenerated figures and measurements only. To reproduce it in the project environment, run `python src/scripts/review_qnp_hippocampus_stage2.py` with the `PYTHONPATH` below. [Machine-readable review metrics](../results/qc/qnp/hippocampus/stage2/anatomical_review/review_metrics.json) include the initial and fitted landing data.

## Reproduction

```bash
export PYTHONPATH=src:src/config_setup:src/preprocess:src/scripts:src/seaad
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python src/scripts/map_qnp_hippocampus.py --donor H20.33.034 --side L --stage scan
python src/scripts/map_qnp_hippocampus.py --donor H20.33.034 --side L --stage similarity
python src/scripts/map_qnp_hippocampus.py --donor H20.33.034 --side L --stage supervised
python src/scripts/map_qnp_hippocampus.py --donor H20.33.034 --side L --stage qc
```

Run in `ad-resilience-xiv` with CUDA. `--stage nonlinear --review path.json` uses reviewed per-stain `similarity_directory` entries. `--stage consolidate --review path.json` uses a reviewed `reference` and `directory` if the group supports a common anatomical location. It composes each crop-to-NeuN outline pose with the inverse of the reference stain's crop-to-NeuN pose, then applies the reference xIV inverse map. Other hemispheres use the same MTG outline procedure when a Stage 1 outline pose is unavailable. The reference space inherits one candidate template plane and keeps independent maps separately. Passing a decision without a reference records that consolidation was withheld.

The experiment directories retain the `review_nonlinear.json` and `review_reference.json` decisions. For example, the completed H20.33.034-L path is reproduced after the scan and similarity stages with the following commands.

```bash
case_dir=data/derivatives/sea-ad/qnp/hippocampus/stage2/H20.33.034_L
python src/scripts/map_qnp_hippocampus.py --donor H20.33.034 --side L --stage nonlinear \
    --review "$case_dir/review_nonlinear.json"
python src/scripts/map_qnp_hippocampus.py --donor H20.33.034 --side L --stage consolidate \
    --review "$case_dir/review_reference.json"
```

Products live under `data/derivatives/sea-ad/qnp/hippocampus/stage2/<donor>_<side>` and figures under `results/qc/qnp/hippocampus/stage2/<donor>_<side>`. The key files are `regional_source.json`, `restricted_brodmann.nii.gz`, each stain's `scan.json`, `fit_comparison.json`, `transform_graph.json`, and `consolidation.json`. Each candidate directory stores `fit.json`, `resolved.json`, `optimizer.log`, `mappings.npz`, `trajectory.pt`, `optimized_variables.pt` and, for annotated stains, `mapped_halo.json`. Early `supervised_y*` outputs from the pilot remain exploratory. `supervised_full_y*` identifies the benchmark positive-only supervised fits.

The figure directory includes `localization_profiles.png`, `independent_3d.png`, a complete `brodmann_color_key.csv`, and per-stain figures. For consolidated hemispheres, `reference_based.png` shows the common mapping and `reference_vs_independent.png` pairs each common mapping with the nearest independently fitted depth. The plotted OD colors refer to within-slide appearance classes.
