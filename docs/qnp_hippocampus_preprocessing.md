# Hippocampus QNP preprocessing and feature QC

> **Historical record.** The script names below are those at tag `qnp_anatomy_preconsolidation_20261216`, where they can be recovered and rerun. Current work uses `src/scripts/map_qnp_region.py` ([regional workflow](qnp_regional_workflow.md)), `python -m section_mapping.transform_graph` and `python -m visualization.cli anatomy`. The retained stage functions live in `src/qnp_mapping/` (see its module docstring for the old → new names).

The [Stage 1 decision record](qnp_hippocampus_stage1.md) documents the subsequent reconciliation with MTG, joint RGB OD and HALO particle approximation, the Brodmann reference, and the local rigid pilot. The particle outputs described below are the historical grid-based QC products.

This workflow prepares native Aperio sections from SEA-AD H20.33.034 and H20.33.043 and independent coronal examples from the 2025 AHRAv2 atlas. Atlas planes span the atlas hippocampal extent and are selected from atlas anatomy alone. This stage ends at representation and visual QC.

## Review files

| Deliverable | Location |
| --- | --- |
| Public object inventory, file sizes and provenance | [inventory.json](../data/derivatives/sea-ad/qnp/hippocampus/inventory.json) |
| Unified slide and hemisphere manifest | [section_manifest.json](../data/derivatives/sea-ad/qnp/hippocampus/section_manifest.json) |
| Label availability, geometry and tissue overlap | [annotation_qc.csv](../data/derivatives/sea-ad/qnp/hippocampus/annotation_qc.csv) |
| Donor images, cropped HALO geometry, masks, particle archives | [QNP derivatives](../data/derivatives/sea-ad/qnp/hippocampus/) |
| WSI overviews, separated images and feature panels | [H20.33.034](../results/qc/qnp/hippocampus/H20.33.034/) · [H20.33.043](../results/qc/qnp/hippocampus/H20.33.043/) |
| Original WSI contact sheet | [Whole-slide overviews](../results/qc/qnp/hippocampus/original_wsi_overviews.png) |
| Corrected HALO coordinate frames for H20.33.034 ASYN and AT | [Native-frame overlay check](../results/qc/qnp/hippocampus/halo_coordinate_frames.png) |
| Native scan and HALO contact sheets | [H20.33.034](../results/qc/qnp/hippocampus/H20.33.034_hemispheres.png) · [H20.33.043](../results/qc/qnp/hippocampus/H20.33.043_hemispheres.png) |
| Dense and compressed NeuN resolution comparison | [Resolution comparison](../results/qc/qnp/hippocampus/neun_resolution_comparison.png) |
| Bilateral 3D and five coronal figures per atlas | [Atlas QC](../results/qc/qnp/hippocampus/atlas/) |
| QNP and atlas in independent coordinates | [Side-by-side QC](../results/qc/qnp/hippocampus/qnp_atlas_comparison.png) |
| Original atlas IDs, bilateral extents, fixed projections and particle archives | [Atlas derivatives](../data/derivatives/sea-ad/qnp/hippocampus/atlas/) |

PNG crops use the Aperio level-2 image at about 8 µm/pixel. The source SVS retains the native baseline and all its pyramid levels. The manifest records exact dimensions, scanner metadata, per-axis physical spacing, source URLs in the linked object inventory, and both directions of the baseline-to-crop map.

## SEA-AD inventory and slide review

The bucket uses `hippocampus-medial-entorhinal-cortex/<donor>/<donor>-A12-<stain>/`. All 12 source SVSs use block `A12`. The object keys and Aperio descriptions sampled here give no independent section number or serial order. `LFB` is the public name for the available H&E–Luxol fast blue WSI. No separate H&E image occurs in this selection. NeuN and LFB are the structural examples. The existing QNP stain lookup identifies `AT` as AT8 + pTDP-43, `ASYN` as α-synuclein, `I6` as Iba1 + 6E10, and `GFAP` as GFAP. [SEA-AD QNP AWS documentation](https://brainmapportal-live-4cc80a57cd6e400d854-f7fdcae.divio-media.net/filer_public/6c/c2/6cc253af-509c-4d21-a88a-b2c3fe013b99/sea-ad_quantitativeneuropathology_awsdocumentationtutorial.pdf)

| Donor | Stains with slide-local HALO vectors | Explicit labels | LFB evidence |
| --- | --- | --- | --- |
| H20.33.034 | ASYN, AT, GFAP, I6, NEUN | CA1, CA2, CA3, CA4, DG, SB, each `-L` and `-R` | Gross morphology cross-check against this donor’s HALO-labeled NeuN, using the elongated hooked R profile and broad L profile with its diagonal cleft. The two sections touch in the LFB scan. |
| H20.33.043 | ASYN, AT, GFAP, I6, NEUN | Same bilateral core labels plus `EC-L`, `EC-R`, `TEC-L` | Gross morphology cross-check against this donor’s HALO-labeled NeuN, using the tall torn R profile and short L profile with its diagonal fissure. |

The public vectors are under `analysis_masks/*_analysis.annotations`. The slide root has no conventional MTG-style `.annotations` file for these WSIs. Both LFBs lack HALO vectors, and the H20.33.043 annotated stains have no `TEC-R` file in the cached object inventory. XML vertices use level-0 `(x,y)` pixels, with a documented half-turn relative to the native WSI for two H20.33.034 slides. Both scanners recorded square baseline MPP, either 0.5016 or 0.5049 µm. The actual pyramid scale is calculated separately along each axis from level dimensions. The manifests retain separate transforms from native level-0 WSI pixels and from original HALO pixels to the crop.

HALO traces are two-dimensional sampling ROIs. They include broad subfield regions, a narrow dentate contour, and variable exclusions (`NegativeROA` polygons). Subfield names and apparent coverage cannot establish whole-subfield completeness or identical anatomical extents across stains. Annotations remain associated with their original slides. The manifest reports total annotation area, cross-label overlap, within-section support and per-label area on tissue. It also reports the area left unobserved through the tissue and annotation support totals. Overlaps remain visible in the original masks and vectors. The anatomical particles use the unique label at each observed tissue pixel and record conflicted mass separately. Off-tissue geometry is visible in the QC plots and cannot supply positive area mass.

The existing QNP montage defines a 180° frame difference for H20.33.034 ASYN and AT. The workflow converts the HALO vertices to native WSI pixels with `(W − 1 − x, H − 1 − y)` before separation and feature construction. The least-aligned label on each slide rises from 0.0% and 5.4% on tissue to 96.4% and 97.9%, respectively. The rotated-frame correction also reverses the apparent side assignment compared with using the raw vectors over the native WSI. The crops, millimetre axes and WSI images retain their native scan orientation. The individual manifests preserve the original frame, exact transforms, and per-label before/after fit. The paired QC figure shows how the corrected contours follow the internal folds.

Across all ten annotated WSIs, cross-label geometric overlap is 0.13–0.31 mm² per slide. Uniquely labeled annotation support covers 52.9–72.2% of the retained tissue per hemisphere. These measurements check spatial fit to the tissue mask and complement inspection of the internal folds in the overlays.

H20.33.034 GFAP required a slide-specific minimum total OD of 0.375 because pale scanner background connected both bodies at the default threshold. H20.33.034 LFB required a seeded watershed at the visible contact. The crop manifest records the seed positions and morphology references for both LFBs. These side labels are indirect and should be rechecked if a source side crosswalk becomes available.

The extraction reuses QNP optical-density tissue segmentation and `wsi-tissue-pipeline` component labeling. A 0.025 mm² object floor and 0.045 mm opening radius keep smaller tissue fragments eligible for review. The known side of a tissue component comes from a single-side HALO overlap or the reviewed LFB landmarks. A detached fragment is grouped only if its edge is within 0.35 mm of anchored tissue and the opposite side is farther than twice that gap plus 0.35 mm. Mixed or ambiguous components remain explicitly unassigned. The retained unassigned material and its scan positions are inspectable by component ID. Some are scanner or coverslip debris. Crops retain the scan orientation and surrounding tissue. Within a hemisphere crop, pixels assigned to the opposite side are shown in white, including at the touching LFB boundary.

## Particle features and resolution

QNP archives share one set of local planar particle coordinates per resolution. `X[:, :2]` is in crop millimetres, with scan x right and y down. `nu_Tissue` is observed tissue area, `nu_Sub` is the legacy soft GM/WM reference, and `nu_All` is the eight-category histogram of robustly scaled total optical density. The OD transform is fit once per WSI, so categories are comparable between sides of that WSI. Its categories have no validated tissue-class or atlas-label names. `nu_Annot` preserves CA1, CA2, CA3, CA4, DG, SB, EC and TEC as side-qualified feature names, with annotation availability, union, conflict and positive support recorded separately. Tissue outside usable annotation coverage stays anatomically unknown.

The 0.5 mm baseline uses the same block-center particle convention as MTG. The 0.25 mm representation uses the same aggregation at finer spacing for narrow contours. The 1 mm version uses the existing grid compression with shared tissue-weighted centroids and exact sums for each feature. A single panel keeps the same mass-to-marker-area scale across resolutions. The focused NeuN comparison shows CA2, DG and high OD bins separately because a color mixture can obscure small high-OD masses.

In H20.33.034 NeuN L, the histology and high-OD raster show an arcuate densely stained band. A similarly curved band is visible in H20.33.043 NeuN R alongside a broad EC sampling region. The soft GM/WM map emphasizes a broad rim/interior contrast and assigns high apparent WM values in parts of the labeled hippocampal formation. For example, its mean WM membership over CA2-R and SB-R on H20.33.034 NeuN is about 0.98 and 0.96. On the same donor's LFB L, the reference map captures the prominent blue basal band, and total OD also traces a finer arc through the interior. Tissue occupancy captures the profile and large tears in both stains. The 0.5 mm particle panel still shows the large CA1 and SB regions but samples the small CA2 cap sparsely and mixes more of the DG and CA4 boundary. Across the four NeuN hemispheres, 7–13% of observed HALO mass lies on particles carrying multiple subfield labels at 0.25 mm, compared with 13–24% at 0.5 mm and 23–50% after 1 mm grid compression. Use 0.25 mm QNP particles for fine anatomical QC and 1 mm for a coarse outline. The AHRAv2 native 0.5 mm labels impose a separate anatomical resolution limit.

## Atlas vocabulary and correspondence

Both 500 µm AHRAv2 volumes use the same MNI RAS grid. World x below zero is left and x above zero is right. Laterality is spatial because the same integer codes occur on both sides. Each canonical archive keeps original atlas label IDs. A lossless indexed volume plus the one-hot lookup supplies the 3D representation, and coronal particle files materialize code-specific area masses. The fixed projection groups hippocampal head/body/tail, Brodmann EC where present, and all other context. It preserves total atlas mass. The QNP projection has two positive-only unions, with TEC retained in the canonical QNP representation.

The hippocampal labels are 60 head (`HOMBA:12171`), 62 body (`HOMBA:12173`) and 63 tail (`HOMBA:12174`). In both atlases and on both sides their anterior–posterior MNI y extents are −20.5 to −7.0, −30.5 to −20.0 and −43.0 to −31.0 mm, respectively. The five illustrative planes are y = −39.5, −32.0, −25.0, −18.0 and −10.5 mm. The AHRAv2 terminology includes distinct CA, dentate and subiculum entries, but these codes have zero voxels in both local segmentations. Brodmann represents nine entorhinal subdivisions and caudal parasubiculum (763). Gyral represents anterior and posterior parahippocampal gyri (52 and 53) and ambiens gyrus (55). Both retain alveus (1829), fimbria (231), fornix components (233–235), forebrain white matter (220), amygdalohippocampal area and transition (105, 111), and adjacent cortex. The atlas manifests provide original IDs, full-volume voxel counts and bilateral MNI bounding boxes. The slice files retain the full coronal label grids and include particles from the bilateral medial temporal context crop with a 12 mm margin around atlas hippocampus in x and z.

| Original HALO label | Meaning | AHRAv2 correspondence | Status and candidate feature treatment |
| --- | --- | --- | --- |
| `CA1-L/R` | Cornu Ammonis 1 | 60/62/63 as a union | Many-to-one and approximate. Preserve CA1 in QNP and use only in the coarse positive union for atlas comparison. |
| `CA2-L/R` | Cornu Ammonis 2 | 60/62/63 as a union | Many-to-one and approximate. Preserve CA2 for QNP QC. |
| `CA3-L/R` | Cornu Ammonis 3 | 60/62/63 as a union | Many-to-one and approximate. Preserve CA3 for QNP QC. |
| `CA4-L/R` | Cornu Ammonis 4 / hilar region | 60/62/63 as a union | Many-to-one and approximate. The atlas lacks the observed internal subdivision. |
| `DG-L/R` | Dentate gyrus sampling ROI | 60/62/63 as a union | Many-to-one and approximate. The thin sampling geometry is valuable for histological QC. |
| `SB-L/R` | Subiculum sampling ROI | 60/62/63 as a union | Many-to-one and approximate. No voxel label identifies subiculum proper in these volumes. |
| `EC-L/R` | Entorhinal cortex sampling ROI | Brodmann 749–753 and 755–758 | Approximate. A fixed atlas EC union preserves explicit correspondence at a coarser level. |
| `TEC-L` | Presumed transentorhinal cortex sampling ROI | No direct occupied atlas label established | Unavailable. Preserve the original label, outside the fixed projection. |

## Candidate representations for a later stacking study

- **Direct subfield matching.** The current AHRAv2 volumes support an approximate positive-only hippocampal formation union and, for Brodmann, an EC union. Individual CA, DG and SB matches would require an atlas with those labels materially represented. Keep intact HALO channels to support review and any later subfield-resolving atlas.
- **Learned cross-modal mapping.** NeuN and LFB encode complementary stain-dependent structure. Consider a rectangular atlas-code-to-OD mapping as a separate experiment, with tissue geometry as a baseline. The same OD category can respond to multiple structures and preparation effects. AHRAv2 lacks labels for the internal folds visible at histogram resolution.
- **Separate structural and anatomical terms.** Prioritize this candidate for later evaluation, using structural support and NeuN OD features together with positive-only HALO unions where the overlay passes QC. A coarse anatomy term could constrain which anatomical complex is involved while the structural observations retain surrounding shape. Compare it against occupancy-only and GM/WM reference runs before interpreting any candidate depth. No objective or match was evaluated in this workflow.

## Reproduce

Run from the repository root in the `wsi-pipeline` environment with its sibling source checkout. This command reuses the cached SEA-AD S3 object manifest and only fetches missing SVSs and vectors when `--acquire` is supplied. Optional bitmap HALO analysis masks are inventoried and remain outside the extraction inputs. The `inventory`, `sections`, `atlas` and `comparison` stages can run independently, with `--slide` to restrict the section stage. Run comparison after section and atlas generation.

```bash
export PYTHONPATH=src:src/preprocess:src/scripts:src/seaad:../wsi-tissue-pipeline/src
export MPLBACKEND=Agg
python src/scripts/prepare_qnp_hippocampus.py --stage all --acquire
python -m pytest -q src/tests/test_qnp_hippocampus.py
```
