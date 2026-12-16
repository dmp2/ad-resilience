# Hippocampal QNP Stage 4

> **Historical record.** The script names below are those at tag `qnp_anatomy_preconsolidation_20261216`, where they can be recovered and rerun. Current work uses `src/scripts/map_qnp_region.py` ([regional workflow](qnp_regional_workflow.md)), `python -m section_mapping.transform_graph` and `python -m visualization.cli anatomy`. The retained stage functions live in `src/qnp_mapping/` (see its module docstring for the old → new names).

Stage 4 corrects a display-only reflection in the native RGB/HALO panel and audits the saved specimen and atlas coordinates. The numerical mappings in [Stage 2](qnp_hippocampus_stage2.md) and [Stage 3](qnp_hippocampus_stage3.md) stay in their original frames. Corrected figures are in the separate Stage 4 directory.

## Cause and coordinate chain

The Stage 3 3D composition had a separate native-panel code path. It drew RGB with a downward crop-y axis and drew the rasterized HALO masks using `contour(mask, origin="upper", extent=(0, width, 0, height))`. The contoured row positions therefore decreased in physical y as array row increased. Against the already inverted crop-y axis, the contours were reflected top-to-bottom, with a half-sample origin difference from the RGB pixel centers. The Stage 2 overlay used explicit increasing row coordinates. The [controlled GFAP comparison](../results/qc/qnp/hippocampus/stage4/GFAP_coordinate_root_cause.png) uses the same RGB and same masks in both panels and reproduces the issue.

The renderer now uses the shared native-coordinate contour function. It plots pixel centers at `x = column × dx` and `y = row × dy`, including any display decimation. The RGB image extent gives the same pixel-center coordinates. No additional correction of HALO coordinates is applied in the renderer.

1. The selected Aperio pyramid defines raw RGB at native scanner orientation. For H20.33.034 AT and ASYN, the known provider HALO frame is rotated 180° at level 0. The existing correction applies `(W−1−x, H−1−y)` once. The other slides use the native level-0 axes. Legacy manifests without an explicit rotation field use the identity.
2. The measured pyramid ratios and recorded half-open hemisphere crop offsets transform the level-0 vertices to crop pixels. The cropped RGB pixels match the decoded WSI except for intentional whitening of opposite-side tissue outside the retained mask. Saved HALO raster masks match the rasterization of the original vertices on the full native pyramid before slicing. The crop frame is x right and y down.
3. Stage 1 uses the same anisotropic pixel-to-mm matrix for observed tissue, native HALO labels and OD classes. The audit reproduced the archived native exclusive labels and the area totals entering joint particle compression. It also reproduced the archived Stage 3 restricted OD reference masses from the original OD assignments and observed positive masks.
4. The outline pose maps each stain crop into the NeuN crop. Passenger placement composes that pose with the inverse anchor-to-NeuN pose and the saved anchor-to-atlas map. Stage 2 and Stage 3 HALO transports start from those crop-mm vertices. The audit checked 99 mapped polygon archives against the original crop vertices. The corrected 3D renderer maps both texture vertices and HALO vertices with the same saved inverse or scan placement, then checks the HALO result against the saved MNI coordinates. The corrected native and atlas panels use the same specimen-specific annotation key.
5. The embedded texture follows the MTG/PyVista convention in which texture v = 1 represents the original top row. An asymmetric colored-pixel regression checks the texture row order, physical grid vertices, crop correction and mapped HALO position. These checks use known noncentral coordinates and do not rely on a forward/inverse round trip.

The pathology workbook measurements used in this review are ROI summaries keyed by donor, brain region, analysis region and stain. The existing HALO labels establish the slide-local ROI geometry, including workbook `Sub-L/R` corresponding to HALO `SB-L/R`. The workbook values carry no cell or pixel coordinates. Coordinate transformations apply to the linked ROI geometry. No point-level pathology locations were assigned from the aggregate values.

### Scope of the discrepancy

| Product | Stage 4 finding |
| --- | --- |
| Native WSI crop, tissue support, HALO polygons and raster masks | The raw-to-crop audit passed for all 24 sections. |
| Stage 1 HALO and OD particles and outline alignment | The audited native frames and particle inputs agree. The faulty contour code is downstream of these products. |
| Stage 2 anatomy depth search and supervised similarity/nonlinear fits | The fits used the verified numeric inputs. |
| Stage 3 matched OD, locked depth search and six-stain maps | The matched OD inputs and saved polygon origin coordinates agree. |
| Stage 3 composition plots | The old native side panel had the reflected contours. The atlas view and embedded mapping are regenerated with a shared transform and an explicit mapped-depth coronal panel. |

The native contact sheets were reviewed for the folded CA/dentate arrangement, the bright GFAP fissure and the NeuN cellular ribbon. On H20.33.034-L the corrected CA2–4 loops sit on the upper, curved GFAP architecture and the DG contour follows the inner ribbon. The original AT/ASYN scan orientations remain different from GFAP/NeuN and their verified level-0 HALO corrections account for that difference. The four LFB crops were checked against their WSI and tissue masks. Their slide-local HALO is unavailable. These checks establish frame concordance and plausible placement of the released annotations at review resolution. They do not re-delineate individual histological boundaries.

- [Native slides and raster QC](../results/qc/qnp/hippocampus/stage4/native)
- [Coordinate report](../data/derivatives/sea-ad/qnp/hippocampus/stage4/coordinate_integrity.json)
- [Numeric frame checks](../data/derivatives/sea-ad/qnp/hippocampus/stage4/numeric_frame_checks.json) reconstruct 156 physical particle grids and verify 30 archived stain-to-reference compositions.
- [Per-section HALO inventory](../data/derivatives/sea-ad/qnp/hippocampus/stage4/section_halo_inventory.csv)

## Specimen block evidence

The cached public QNP manifest lists 505 SVSs under the combined `hippocampus-medial-entorhinal-cortex` prefix and every listed WSI has an A12 block token. There is no separate public EC/TEC QNP WSI key among the audited cases. The twelve relevant SVSs resolve to A12 and the raw polygon keys are stain-specific under those same WSI stems. The [release manifest and workbook indices](../data/derivatives/sea-ad/qnp/hippocampus/stage4/specimen_block_evidence.json) record each result. The [local provider protocol](../data/raw/sea-ad/documentation/6a4584cb0e0018d98867f61c_sea-ad_quantitativeneuropathology_awsdocumentationtutorial_063026.pdf) distinguishes diagnostic anterior and mid-hippocampal sampling and defines HIP and MEC as quantitative region categories. The protocol does not link those diagnostic blocks or a separate MEC-grey-matter measurement to a second public A12 cut for these cases. The A12 identifier and transcriptomic specimen designations do not establish a cassette ledger. Any separately sourced MEC tissue identified later would be a separate registration target.

| Specimen | Polygon inventory across AT, ASYN, GFAP, I6 and NeuN |
| --- | --- |
| H20.33.034-L and R | CA1–4, DG and SB in all ten hemisphere crops. There are zero EC or TEC polygons. |
| H20.33.043-L | CA1–4, DG, SB, EC-L and TEC-L in all five annotated crops. Observed EC area is 14.8–18.3 mm² and TEC is 20.1–21.4 mm². |
| H20.33.043-R | CA1–4, DG, SB and EC-R in all five annotated crops. Observed EC is 33.2–33.7 mm². There are zero TEC-R polygons. |
| LFB, both donors and sides | No slide-local HALO polygons. |

In H20.33.043 all observed EC and TEC labels and all six formation subfields have the same dominant observed tissue component within each annotated crop. The left cortex continues along the native tissue beside the subicular/hippocampal structure. The right EC occupies the opposite end of the same acquired ribbon from the CA/DG loops. This is direct evidence that the EC and TEC polygons used here annotate the same physical sections as the formation. In the workbook H20.33.043 EC-L/R rows have the HIP category, while TEC-L and a grey-matter row have the MEC category. The TEC-L polygon nevertheless occurs on the same A12 WSI and component as its HIP anatomy. The workbook category alone cannot establish distinct tissue blocks.

## Atlas labels and localization

The atlas audit counts actual ipsilateral voxel centers in every native coronal plane. A figure shows AP co-occurrence and the CSVs contain all individual occupied codes, their extents and zero-voxel parent entries. At the reviewed depths the local coronal panel identifies actual labels separately from the restricted support used by the mapping. [AP occupancy](../results/qc/qnp/hippocampus/stage4/brodmann_ap_occupancy.png) · [Voxel extents](../data/derivatives/sea-ad/qnp/hippocampus/stage4/brodmann_label_extents.csv) · [Crosswalk](../data/derivatives/sea-ad/qnp/hippocampus/stage4/anatomical_crosswalk.csv)

- Formation codes 60, 62 and 63 are head (−20.5 to −7.0 mm), body (−30.5 to −20.0 mm) and tail (−43.0 to −31.0 mm). The native CA/DG/SB labels support a positive coarse formation crosswalk. Brodmann gives no occupied independent masks for these fine labels.
- Occupied EC codes are 749–753 and 755–758. Code 753 explicitly denotes medial intermediate EC / BA34 (−13 to −1 mm). The release has no separately delineated mask explicitly labeled BA28. The EC union gives a coarser anatomical comparator. The caudal EC divisions 756 and 758 span −17.5 to −10 mm and the caudal limit 757 spans −20 to −18 mm.
- BA35 codes 637/638 represent rostral and caudal parts. BA36 includes 640/641 and a small number of parent-coded 639 voxels. The corresponding caudal BA35 and BA36 territories extend posteriorly to −23.5 and −23 mm. HALO TEC is reviewed against approximate BA35 context. BA36 supplies neighboring perirhinal context. The audit preserves TEC separately and uses no exact TEC–BA35/36 projection.
- Parahippocampal codes 643–645 and 763, alveus 1829 and fimbria 231 are context. They remain visible when outside fitting support.

| Specimen | Decision after corrected review |
| --- | --- |
| H20.33.034-L | The −36.5 mm calibrated GFAP reference and the −36.0 mm alternative both correspond to a tail plane. At −36.5 mm the ipsilateral atlas contains 102.75 mm² of tail and no EC or BA35/36. EC/TEC absence in the HALO inventory imposes no localization constraint. Keep the posterior block hypothesis and both neighboring candidates. |
| H20.33.034-R | Retain the supervised AT similarity at −40.5 mm. The −40.5 and −41 mm atlas planes contain tail, parahippocampal context and alveus. The earlier inverse concerns for the nonlinear AT trial still apply. |
| H20.33.043-L | Retain the fixed AT reference at −15 mm within the existing anterior tolerance. The −14, −15 and −16 mm planes all contain head, caudal EC (756/758), caudal BA35 and caudal BA36. At −15 mm the three reviewed calibrated stains place 96.6–98.1% of the positive EC particle mass in the atlas EC. EC sits 7.9–8.5 mm inferior to the transported subiculum. Held-out TEC lands partly in BA35 (35–41% at −15 mm), with no consistently better neighboring plane across stains. The relative geometry supports anterior localization and the recorded orientation. It does not identify a single cut depth. |
| H20.33.043-R | Retain the unresolved anterior candidates. Head and EC coexist at −12.5, −14.5 and −16 mm. At −14.5 mm the positive EC landing of the three calibrated stains is about 66–68%, and neighboring planes are similar. The correctly oriented EC cue excludes a far-posterior tail interpretation, but does not disambiguate a common depth. |

These checks use the exact saved calibrated poses and full native atlas. Formation and EC were available to the Stage 3 fitting process. The TEC check is held out and approximate. Unknown cutting-plane tilt, cassette/cut spacing and population-atlas anatomy continue to limit unique localization. No numerical fit required repeating.

## Updated standard figures

The [corrected 3D compositions](../results/qc/qnp/hippocampus/stage4/3d) include full template context, localized Brodmann structures independent of fitting support, actual mapped section textures and HALO, native RGB/HALO and the mapped-depth coronal plane. Across 22 principal views, the maximum reconstructed HALO vertex discrepancy against its archive was 0.0000067 mm. Asterisks in the coronal key identify labels used by each mapping. The [2D overlays and neighboring planes](../results/qc/qnp/hippocampus/stage4/mapping_2d) use the same anatomical colors. The [global color key](../results/qc/qnp/hippocampus/stage4/3d/anatomical_color_key.json) records atlas fills, HALO colors and line styles. The [protan/deutan swatches](../results/qc/qnp/hippocampus/stage4/mapping_2d/palette_cvd_check.png) show the approximate appearance under red–green color deficiencies. Label codes and line styles provide additional contrast. Specimen legends contain only the released HALO labels in that specimen. OD classes retain a separate within-slide palette.

Run with the `ad-resilience-xiv` environment and the Stage 3 `PYTHONPATH` configuration.

### Reusable section-to-atlas display conventions

- Use the MTG closed line primitive and its display-only depth bias for the full image perimeter, including transparent background. In individual views the 3-pixel blue border shares the texture mesh's outer vertices. In multistain views each perimeter follows its independent or composed reference map and uses its stain's legend color. Sample the native perimeter before applying the saved transform so that nonlinear edges can curve. For spatial transcriptomic sections, retain the same coordinate rule for overlays and use the verified acquisition footprint as a separately keyed boundary when applicable.
- Use matched parallel cameras and physical scale bars for each comparison row. The standard left-hemisphere oblique and oblique-lateral directions are `(-0.65, 1.6, 0.55)` and `(-1, 0.22, 0.24)`, with the x sign mirrored for the right. Keep dorsal up and show the anatomical axes. Both local views use a 76 mm vertical field. Keep the template envelope subdued and the hippocampal surfaces stronger than the surrounding medial temporal surfaces.
- Put independent and common-reference views side by side at their recorded MNI coordinates. List the independent depths and label the plane shared through reference composition. Display common-reference sections at their actual shared depth so their overlap and the unknown physical section spacing remain apparent.
- Keep the corrected native RGB/HALO view and the mapped-depth coronal view with the specimen and atlas labels present in each. Use a light casing around transported HALO lines over the atlas. Keep line colors, dash patterns, and the notation identifying fitted atlas labels.

```bash
python src/scripts/audit_qnp_hippocampus_stage4.py
python src/scripts/review_qnp_hippocampus_stage3.py \
    --output-dir results/qc/qnp/hippocampus/stage4/mapping_2d
python src/scripts/render_qnp_hippocampus_stage3.py \
    --output-dir results/qc/qnp/hippocampus/stage4/3d
```
