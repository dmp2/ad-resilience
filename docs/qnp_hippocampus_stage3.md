# Hippocampal QNP Stage 3

> **Historical record.** The script names below are those at tag `qnp_anatomy_preconsolidation_20261216`, where they can be recovered and rerun. Current work uses `src/scripts/map_qnp_region.py` ([regional workflow](qnp_regional_workflow.md)), `python -m section_mapping.transform_graph` and `python -m visualization.cli anatomy`. The retained stage functions live in `src/qnp_mapping/` (see its module docstring for the old → new names).

The [Stage 4 coordinate audit](qnp_hippocampus_stage4.md) documents the original native-panel contour reflection, corrected figures, and why the saved numerical mappings remain usable.

Stage 3 compares anatomically matched QNP and Brodmann measures, tests whether one scale and orientation branch per block change the coronal localization, and standardizes physical-frame visual QC. The [Stage 2 record](qnp_hippocampus_stage2.md) retains the full-target fits, rejected deformations, and historical multistain maps. Stage 3 uses separate derivative and figure directories.

## Matching support and native fitting

The acquired crop mask remains the observation record. For H20.33.034 the restricted target is the union of positive CA1–4, DG and subiculum masks intersected with observed tissue. H20.33.043 adds positive EC, with formation and EC separate in the anatomy scan and native positive-only HALO terms. The selected Brodmann source keeps native head, body and tail identity and the voxel-supported EC subdivisions for H20.33.043. TEC and areas 35/36 are useful contextual comparisons with different anatomical extents. They remain outside the matched measure. No anatomy is assigned to unannotated tissue. LFB has no slide-local HALO and is eligible for full-section passenger transport.

The four original per-section OD cluster assignments are intersected with positive support before the MTG block-center mass aggregation and joint space/feature compression. The restricted OD products use the existing 1 and 0.5 mm approximation levels. The native source at finalist depths remains the 0.5 mm Brodmann label measure. The established native xIV rigid stage estimates residual rotation, translation and learned OD law at the calibrated scale. Its structural partial-volume censor is evaluated on the restricted target. The positive HALO terms use the existing smoothed annotation censor and target normalization. With two observed regions the unit anatomical weight is divided across two existing terms. All six complete sections can still be transported using their archived crop and outline poses. The QC panels distinguish acquired tissue, positive formation/EC, selected atlas source, matched OD support, and the relative native censoring weights.

The halo containment and footprint scores measure correspondence to the formation/EC evidence used by the scan or fit. They are correlated directional checks. The complete tissue outline is available as a separate observation and was outside the restricted Stage 3 objective. TEC, where available, is a held-out coarse contextual check. The atlas has no separate CA, DG or subiculum masks. Those labels retain their biological identity for review without direct atlas validation.

## Orientation and scale

Native crop y increases downward. MNI z increases superiorly. Crop-facing and anterior-facing views have different handedness, and a slide reflection or half-turn can be part of the recorded crop-to-reference chain. The orientation audit compares each independently fitted crop-to-atlas matrix with the expected matrix obtained by composing the existing stain-to-NeuN pose, inverse anchor-to-NeuN pose, and reviewed anchor-to-atlas pose. A residual half-turn or change of determinant after this composition is a genuine difference between candidate mappings. A raw flip flag across two native crops is insufficient evidence by itself.

The reference branches follow the coarse anatomy reviewed in Stage 2. The H20.33.034 tail views show the curved CA/DG arrangement and subiculum within the atlas tail, with alveus/fimbria as contextual landmarks where visible. The atlas cannot distinguish their internal labelling orientation directly. H20.33.043 includes the ventral EC relationship to the formation. Its right side remains a candidate frame for sensitivity analysis. The locked scans use the propagated parity, FFT angle seeds within ±45° of the branch, and reject refined rotations farther than 60° from it. This leaves residual in-plane rotation and translation free. The unconstrained comparator still considers both parities.

Among 12 archived appearance candidates per hemisphere, parity differs from the outline-propagated branch in 7 on 034-L, 5 on 034-R, 2 on 043-L and 0 on 043-R. The angular difference exceeds 90° for 2 on 034-L and 6 on 034-R. These counts overlap and are comparisons to the reviewed branch. They show that some apparent reversals are genuine fit differences after accounting for crop axes and pose composition. They do not independently establish every correct orientation. The selected left 043 AT scan places the HALO EC centroid about 8.5 mm inferior to the HALO subiculum centroid, consistent with ventral EC in the local Brodmann context.

Each informative stain was scanned with the native MTG FFT and footprint code under free independent scale, calibrated fixed scale, and a narrow common-block scale band. Calibration uses the reviewed Stage 2 supervised reference and respects the historical 0.8–1.5 scan range. The narrow band is a ±5% sensitivity interval around that calibration, truncated to the historical bounds. It is wider than the left 034 supervised anchor spread and is not a physical section-size measurement. For H20.33.043-L the historical cap clips the 1.54 Stage 2 AT estimate to 1.50. The search spans the occupied hippocampal AP extent at coarse resolution and refines the two distinct basins plus the reviewed neighborhood on native 0.5 mm planes. A targeted locked-parity wide-scale comparison at the left finalists separates scale from branch choice there. All placements are coronal candidate block coordinates. Physical section offsets, order and a donor-specific shrinkage model remain unresolved.

## Results

### H20.33.034-L GFAP pilot

The free and narrow best depths are −36.5 mm, while the fixed 1.434 search places the GFAP minimum at −36.0 mm. The fixed-scale AT and ASYN minima also fall at −36.0 mm, and their narrow minima are −36.5 mm. AT and ASYN have opposite best free-search parity relative to the outline-propagated reference even at the same depth. The small score difference between parity branches shows why anatomy and the section chain matter. The posterior region is stable within one native voxel under calibration.

At −36.5 mm the Stage 2 full-target OD endpoint has a common formation score of 0.152. The matched OD-only rigid fit reaches 0.074 and adding the native censored anatomy term gives 0.044, close to the Stage 2 supervised similarity (0.045). The calibrated scan itself reaches 0.040. The Stage 2 unconstrained scan, with scale 1.50, reaches 0.034 and remains a valid comparison. The matched −36.0 mm rigid endpoint also worsens its calibrated scan score (0.035 to 0.042). A single occupied atlas tail code only learns a 1×4 OD law at these depths, so the OD representation supplies no independently localized internal atlas feature.

The calibrated −36.5 mm scan places 81% of the forward atlas formation mass in the positive HALO union and 93% in acquired tissue. Inverse per-label landing averages 80%. The original scan has 83% forward and 72% inverse, and the archived nonlinear endpoint gives 78% forward and 95% inverse. These are different coverage tradeoffs. The calibrated scan was selected as the provisional Stage 3 common pose because it keeps the reviewed posterior depth, preserves the common scale and branch, and retains more balanced coverage without adding a nonlinear flow. It is not validated above the neighboring −36.0 mm plane. The Stage 2 nonlinear composition remains available.

The locked-parity control shows scale compensation directly for GFAP. With free scale on that branch, −36.5 mm (scale 1.50, score 0.0320) outranks −36.0 mm (scale 1.47, score 0.0342). At fixed scale 1.434 the order reverses (0.0398 and 0.0353). This changes the ranking by a single native voxel. The three fixed minima agree at −36.0 mm while the narrow-scale minima agree at −36.5 mm. Treat both as viable posterior planes.

### Other specimens

| Specimen | Independent best depths among reviewed stains | Fixed-scale minima | Stage 3 decision |
| --- | --- | --- | --- |
| H20.33.034-L | GFAP, AT, ASYN all −36.5 | All −36.0 at 1.434 | Provisional fixed GFAP scan at −36.5, with −36.0 retained |
| H20.33.034-R | AT −40.5, GFAP and I6 −41.0 | All −40.5 at 1.398 | Retain the Stage 2 supervised AT similarity at −40.5 |
| H20.33.043-L | AT −16, I6 −15, ASYN −17 | AT −14, I6 and ASYN −15 at 1.50 | Provisional fixed AT scan at −15 with a common fixed tolerance interval of −13 to −16 |
| H20.33.043-R | GFAP and ASYN −14.5, I6 −12.5 | All −14.5 at 1.391 | Keep anterior candidates and withhold a common map |

On 034-R, the free GFAP and I6 minima use scales about 1.15 at −41.0 mm, while the calibrated sources agree at −40.5 mm. The closest matched AT rigid endpoint does not improve the score (0.059 to 0.070). Its forward HALO and inverse formation coverage are 73% and 75%, compared with 75% and 80% for the archived supervised similarity. The stable Stage 2 composition remains preferable.

On 043-L, the AT calibrated scan at −15 mm has a formation/EC footprint score of 0.173, close to AT's −14 mm minimum of 0.171. Its forward formation coverage is 61%, inverse formation landing is 80%, and inverse EC landing is 97%. The archived supervised similarity at −16 mm gives 62%, 77% and 96%, respectively. The single shared-depth selection favors agreement with I6 and ASYN, with very similar anatomical coverage. At −14 mm the native AT rigid endpoint improved inverse formation landing while losing forward acquired tissue coverage and worsening the common formation/EC score (0.171 to 0.262). With the branch fixed, the wide and fixed AT scale controls both settle at the historical upper scale 1.50 at −14 and −16 mm. The depth change in that comparison does not establish a scale-only effect. The ±5% sensitivity interval for this case cannot establish the preferred scale beyond the scan bound.

On 043-R, the shared calibrated minimum at −14.5 mm remains a candidate. GFAP, I6 and ASYN all have flat profiles under the same within-block tolerance. Their fixed tolerance windows overlap from −14.5 to −16 mm, and the narrow-scale windows extend farther. The matched GFAP and ASYN native fits worsen their scan scores and I6 changes little. About 64–66% of the annotated EC lands in the atlas EC for the matched GFAP and I6 endpoints at −14.5 mm. The calibration comes from a provisional GFAP branch on this side. Agreement after supplying that branch and scale is conditional, and the data still do not support a unique localization or consolidated map.

Across the matched native trials, the archived inverse consistency checks remain subvoxel. The acquisition-aware scan geometry is often superior to the fitted endpoint. The evidence supports retaining the simple scan or earlier similarity, so Stage 3 stops at rigid placement without another nonlinear fit. Both new scan-based common maps transport all six original appearance measures, including LFB. The common depth reflects the composition and does not estimate physical stain offsets.

## Standard 3D and 2D QC

The 3D renderer follows the [MTG composition source](../src/visualization/figures_multimodal.py) (formerly `render_mtg_multimodal_3d.py`) for PyVista rendering and its physical parallel-camera fit. The envelope uses the complete AHRAv2 Brodmann volume and is closed and smoothed for display. The highlighted hippocampal and medial temporal surfaces retain native MNI coordinates. Each RGB texture is attached to a tissue-masked grid carried through the saved inverse or calibrated scan matrix. For a nonlinear endpoint the rendered surface interpolates between the mapped grid samples. Native RGB and HALO are shown beside the template and local 3D views. The stain depth, stage, scale, axes and physical bars are explicit.

The fixed Stage 3 palette distinguishes head, body, tail and relevant EC/area subdivisions, with subdued surrounding context. HALO uses its own labels and boundary styles. OD has a separate within-slide legend. The [protan/deutan swatches](../results/qc/qnp/hippocampus/stage3/palette_cvd_check.png) and numerical checks preserve the same key at all stages. Closely spaced EC colors require their label codes or boundaries. The archived Stage 2 figures retain their original palette.

- [Standard 3D compositions and common-template comparisons](../results/qc/qnp/hippocampus/stage3/3d)
- [Physical support and anatomy QC](../results/qc/qnp/hippocampus/stage3)
- [Matched measures, fitted candidates, profiles and transform records](../data/derivatives/sea-ad/qnp/hippocampus/stage3)

## Reproduction

Run in `ad-resilience-xiv` with the repository at its root.

```bash
export PYTHONPATH=src:src/config_setup:src/preprocess:src/scripts:src/seaad
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python src/scripts/map_qnp_hippocampus_stage3.py --donor H20.33.034 --side L --stage scan
python src/scripts/map_qnp_hippocampus_stage3.py --donor H20.33.034 --side L --stage fit
python src/scripts/map_qnp_hippocampus_stage3.py --donor H20.33.034 --side L --stage scale-control
python src/scripts/map_qnp_hippocampus_stage3.py --donor H20.33.034 --side L --stage consolidate \
    --review data/derivatives/sea-ad/qnp/hippocampus/stage3/H20.33.034_L/review_reference.json
python src/scripts/review_qnp_hippocampus_stage3.py
python src/scripts/render_qnp_hippocampus_stage3.py
```
