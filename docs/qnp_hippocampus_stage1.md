# Hippocampal QNP Stage 1

> **Historical record.** The script names below are those at tag `qnp_anatomy_preconsolidation_20261216`, where they can be recovered and rerun. Current work uses `src/scripts/map_qnp_region.py` ([regional workflow](qnp_regional_workflow.md)), `python -m section_mapping.transform_graph` and `python -m visualization.cli anatomy`. The retained stage functions live in `src/qnp_mapping/` (see its module docstring for the old → new names).

The [Stage 2 decision record](qnp_hippocampus_stage2.md) continues from these outputs through restricted Brodmann mapping and atlas QC.

This stage reconciles the A12 preprocessing with the MTG image-varifold implementation and evaluates one local rigid pilot, H20.33.034-L with NeuN fixed. The [original preprocessing](qnp_hippocampus_preprocessing.md) supplies reviewed crop masks, source and HALO coordinate transforms, and provenance. The Stage 1 paths keep the original products available for historical comparisons.

| Product | Location |
| --- | --- |
| Indexed native features, joint particles and mass totals | [Stage 1 archives](../data/derivatives/sea-ad/qnp/hippocampus/stage1/) |
| Float64 approximation-error checks | [Compression audit](../data/derivatives/sea-ad/qnp/hippocampus/stage1/compression_audit.json) |
| Section-level features, initialization, displacement, joint particles and feature fractions | [Section QC](../results/qc/qnp/hippocampus/stage1/sections/) |
| NeuN and H&E-LFB comparison of the historical appearance index | [Anatomical QC](../results/qc/qnp/hippocampus/stage1/anatomy_review.png) |
| Standard reference series and shared complete label key | [Brodmann sequence](../results/qc/qnp/hippocampus/stage1/brodmann_coronal_sequence.png) · [Common legend](../results/qc/qnp/hippocampus/stage1/brodmann_legend.png) · [QNP comparison](../results/qc/qnp/hippocampus/stage1/qnp_brodmann_comparison.png) |
| Rigid alignment and independent anatomical QC | [Pilot metrics and transforms](../data/derivatives/sea-ad/qnp/hippocampus/stage1/rigid_H20.33.034_L/pilot.json) · [Pilot figures](../results/qc/qnp/hippocampus/stage1/rigid/) |
| Coordinate and decision graph | [Transform graph](../data/derivatives/sea-ad/qnp/hippocampus/stage1/transform_graph.json) · [Section provenance](../data/derivatives/sea-ad/qnp/hippocampus/stage1/section_provenance.json) |

## MTG reconciliation

| Step | Established implementation | Hippocampus Stage 1 |
| --- | --- | --- |
| Tissue and glass | `qnp_particles.optical_density` estimates the 99.5th-percentile background per WSI and channel, and computes `−log(clip(RGB / background, 0.001, 1))`. `tissue_mask` smooths summed OD, thresholds log OD by Otsu, removes scanner bands and does morphological cleanup. | Use the reviewed native crop masks and their slide-wide RGB background. The hippocampal fragment retention, GFAP scanner-background adjustment, touching-LFB watershed and two documented HALO half-turns carry forward from preprocessing. |
| Historical two-channel feature | `structural_feature` divides smoothed red OD by smoothed total OD, with approximately 100 µm Gaussian width. `gm_wm_membership` fits Otsu and a logistic transition with width 0.05 of the fitted 5th–95th-percentile range, using 0.3 mm edge exclusion where enough tissue remains. MTG used `wm_high: true` as the sign convention. | The original hippocampal run independently fit each stain-specific WSI before separating the hemispheres. Thus both sides of each WSI shared one appearance threshold. Stage 1 displays the result as a historical appearance index. |
| RGB OD k-means | The MTG feature-matching record reports per-stain k-means of three OD channels at K=2–6, with arbitrary cluster IDs and a nonnegative feature matrix profiled per pose. It reports similar anatomical Dice to tissue alone. No checked-in source or settings for that exploratory clustering were found. The vendored `makeBinsFromMultiChannelImage` uses independent equal-width intensity bins per channel, and the production scalar OD pilot used eight **soft** total-OD bins. | Use the documented MTG multichannel approach. Fit four clusters independently per hemisphere and stain using unstandardized RGB OD, sklearn Lloyd k-means, k-means++ with 10 restarts, seed 0, and a seeded uniform sample of up to 100,000 observed tissue pixels. Assign every retained pixel to its nearest fitted center. The selection of K and reproducibility settings are Stage 1 choices within the historical range. |
| Native pixel and optimized measures | Project `dense_image_utils._aggregate_by_block`, `section_mapping.measures.grid_initialization` and `preprocess.particle_approximation.optimize_particles`. MTG compression used 0.5 mm particles as the bounded input and optimized XY and squared feature amplitudes jointly for 30 outer L-BFGS steps. | Native reviewed pyramid pixels have position from their crop affine, area `px_x × px_y`, and exactly one appearance label. Archive the raster indices and affine losslessly. Use a bounded 0.125 mm mass-preserving block-center reference for the joint optimization, with an independent ~0.064 mm reference check on pilot NeuN. A direct fit to every ~8 µm pixel was outside this run. |
| Atlas labels | `section_mapping.atlas` preserves original atlas IDs through nearest-neighbor sampling and publishes fixed projections separately. Earlier MTG examples had canonical regional anatomical channels and generally used a native or binned atlas source. | Use full local Brodmann labels with one voxel-center atom per occupied native 0.5 mm texel and 0.25 mm² per atom. Preserve original codes and the separate approximate positive unions. The earlier gyral outputs remain a secondary reference. |
| Rigid matching | MTG `align_qnp_multistain` uses `section_mapping.alignment.search/refine`: FFT translation starts, 10° enumeration, both handednesses, fixed scale 1 and 2/1/0.5 mm footprint-censored scores. The native cross-modal path uses `framework_script_AtlasToSectionCrossModalBoundary.build_model` and `run_stages`, with nonnegative π via square parameterization, the structural varifold term and the native feature-law KL. | Use the same geometric initialization with OD collapsed to occupancy at 1/0.5 mm, then one 30-step native `rigid` stage with independent 0.5 mm OD distributions and learned π. Use the configured H20.33.034 MTG Stage A model, with its 8/4/2/1 mm data sigmas, 0.5 mm density support, and rigid Hamiltonian. Use both handednesses in the outline starts and carry the preferred discrete orientation into the native fit. |

References for the production and exploratory results are the [MTG workflow](section_mapping.md), [MTG findings](section_mapping_findings.md) and [native xIV notes](software/xiv_lddmm_upstream.md). The local IV-Particle checkout at `d24110fb83224f5ab5df83604ae71738b546a1e4`, `approxCode/approximateIntermediate.py`, shows GPU block-range Gaussian reductions, squared feature variables, a fixed-position warm-up and then joint optimization. The Stage 1 solver reproduces the repository's direct joint path rather than the published warm-up. The numerical extension is an optional CUDA implementation of the same dense Gaussian contractions. [Published xIV-LDDMM toolkit and scale-space method](https://pmc.ncbi.nlm.nih.gov/articles/PMC12484866/)

## Anatomical decision and support

The historical index confounds staining appearance and anatomy. In H20.33.034 NeuN-R, the nominal white memberships average about 0.98 over CA2 and 0.96 over subiculum. In the L image, NeuN and its RGB OD clusters retain a thin curved strongly stained band that the historical index embeds in a much broader signal. H&E-LFB provides complementary evidence for the prominent basal myelin-rich band and sharp boundaries on its own cut. It also shows that darker, bluer myelinated structures are locally distinct from the narrower arcuate pattern. This evidence supports keeping the historical two-channel outputs as appearance classes, with RGB OD as the primary structural representation.

The alveus is a thin myelinated sheet along the ventricular surface and gathers into the fimbria. It should be distinguished from surrounding temporal white matter and from the hippocampal sulcus or fissure, which is a boundary. The pyramidal layer and dentate granule cell layer are curved cellular bands within the gray formation. The adjacent oriens, radiatum, lacunosum-moleculare and dentate molecular strata include neuropil and can be sparsely cellular. A pale NeuN stratum therefore supplies little evidence for white matter. The coronal reference illustrations show these relationships and explain why a thin boundary or pale internal zone cannot be classified by an OD sign alone. [Human cytoarchitectonic reference, especially the annotated Nissl plates](https://www.frontiersin.org/journals/neuroanatomy/articles/10.3389/fnana.2023.1114757/full) · [Human ex vivo MRI–histology comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC7192771/) · [Human CA2 laminar illustration](https://onlinelibrary.wiley.com/doi/full/10.1002/hipo.23547)

Each section's native index is one-hot by construction. `0` in the appearance array is outside the selected tissue mask. `0` in the HALO index includes unknown tissue, conflicting annotations and locations outside tissue. The separate tissue, HALO union, conflict and per-label availability fields distinguish these states. The explicit polygon exclusions and original positive traces are available in the crop provenance. Both LFBs remain eligible structurally. HALO stays in its full ontology and independently optimized particles stay in the same physical coordinates as the OD particles. A given section's eventual rigid edge applies to its RGB, OD and HALO data together.

## Joint compression verification

The authoritative files are `joint_<h>mm.npz` in Stage 1. They save the initial centers and masses separately, followed by optimized XYZ, nonnegative masses `nu`, total mass `w`, conditional features `p = nu/w`, and displacement. Disc centers are actual physical coordinates and radius follows the native `xmodmap.plot.plot2d` convention of proportionality to `sqrt(w)`. Mixture colors are weighted by `p`. Per-channel plates show each conditional fraction at consistent axis limits, with physical discs sized by total mass.

The minimized quantity is the three-term squared distance between measures, with spatial kernel `exp(−d²/σ²)` and feature dot product. The grid spacing `h` is 1, 0.5 or 0.25 mm and initializes particle count and centers. All three use the MTG approximation rule `σ = max(1 mm, h)`, separate from registration kernel widths. The optimizer uses strong-Wolfe L-BFGS with `max_iter=10`, `max_eval=10`, history size 3 and 30 outer steps. Squared amplitudes keep feature masses nonnegative and lock zero-initialized entries. Global mass is free in the native objective. At the Brodmann native 0.5 mm pitch, the 0.5 and 0.25 mm grids both reproduce the exact same native measure and its zero objective. These ten files have status `exact_native_solution` and zero optimizer steps. The five 1 mm Brodmann measures are jointly fitted.

All 137 optimized section/atlas archives decreased the recomputed float64 error. The other ten are the exact native solutions. This recomputation separates true squared error from float32 cancellation in some traces. For H20.33.034-L NeuN OD, at 1/0.5/0.25 mm the initial grid of 87/310/1,165 points preserves the class counts of the 4,295-atom reference. Joint squared errors decrease from about 0.437/0.0202/0.000823 to 0.0389/0.000366/0.0000310. The independent ~0.064 mm check likewise decreases at every scale. Across all sections and scales, maximum absolute total-mass drift is 0.40% for OD and 0.56% for HALO. Rare individual channels changed more, up to 11.25% for OD and 4.47% for HALO. Canonical Brodmann 1 mm total-mass drift stays below 0.22%. The archives retain initial and final per-channel areas so small classes can be checked individually.

## Brodmann candidate anatomy

The five comparison planes run from anterior to posterior at MNI y = −10.5, −18, −25, −32 and −39.5 mm. They use one crop, anatomical x left negative/right positive, MNI x/z in mm, and one palette and legend applied to the union of all codes actually present. Candidate planes are atlas-only coordinate embeddings in the transform graph.

Hippocampal labels 60/62/63 represent head/body/tail. Anterior examples include entorhinal subdivisions (including 753/BA34) and caudal subdivisions of area 35 and 36 (638 and 641). More posterior examples show PHC TH/TL/TF (643–645), caudal parasubiculum (763), and the posterior hippocampal tail. The common legend enumerates neighboring neocortex, nonspecific white matter (220), alveus (1829), fimbria (231), fornix and adjacent amygdalar labels wherever present. Terminology CA1–4, DG and subiculum entries have zero occupied voxels in these AHRAv2 volumes. An approximate correspondence groups positive CA/DG/SB traces against the atlas hippocampal union and positive EC against represented EC subdivisions. Keep `TEC-L` distinct. Nearby areas 35/36 give anatomical context; they lack a verified HALO TEC boundary correspondence. The fixed aggregate correspondence and canonical areas are stored separately. [AHRAv2 correspondence table](../data/derivatives/sea-ad/qnp/hippocampus/atlas/halo_atlas_correspondence.csv)

## A12 physical section provenance

The provider manifest, SVS names and headers identify donor, A12 and stain. The scan headers include 7128 and 7144 for several slides and numeric image filenames for others. The embedded label thumbnails on the two AT and two GFAP slides confirm the case and A12 identifiers, with stain-like handwritten symbols and no legible cut number. Scan dates span 2021–2023 and establish scanning history only. The public June 2026 QNP workbook `Hip-MEC` tab gives donor, HIP region, analysis region and stain measurements. It supplies no cut ledger. The provider protocol describes nominal 5 µm microtome thickness for diagnostic blocks and lists anterior and mid-hippocampus sampling separately. The sampled anatomical level, exact orientation, mounting face, order, spacing, intervening or discarded cuts and re-facing depths are unresolved for these A12 slides. The section records store these as unknown. Their 2D arrays use a planar zero only for particle compatibility. A physical reconstruction would need the cassette/cut ledger and block-face landmarks or donor imaging to tie the sections to anatomy. [SEA-AD QNP protocol](https://brainmapportal-live-4cc80a57cd6e400d854-f7fdcae.divio-media.net/filer_public/6c/c2/6cc253af-509c-4d21-a88a-b2c3fe013b99/sea-ad_quantitativeneuropathology_awsdocumentationtutorial.pdf)

## H20.33.034-L rigid pilot

NeuN is the fixed reference. The native appearance fits reduce the learned-law objective for all five moving sections. The following independent Dice checks were made on the transformed RGB grid masks. The separate HALO diagnostic jointly compresses its training labels with DG and CA2 excluded **before** compression, then uses fixed label identity and the existing rigid search. The OD fits use appearance only and every HALO label is independent QC. Every native appearance fit stopped at line-search no decrease. Each pose is preserved with the full objective components, learned π, transform matrix, rotation/translation, unmatched area and annotation overlap scores.

The appearance panels apply the same learned OD-to-NeuN law at the outline, OD and HALO poses for a direct visual comparison of geometry. The outline and HALO-only objectives do not use that law.

| Moving stain | Outline tissue Dice | OD rigid tissue Dice | HALO-only tissue Dice | Held-out CA2, outline / OD / HALO | Held-out DG, outline / OD / HALO |
| --- | ---: | ---: | ---: | --- | --- |
| ASYN | 0.979 | 0.963 | 0.980 | 0.592 / 0.620 / 0.634 | 0.859 / 0.867 / 0.867 |
| AT | 0.970 | 0.961 | 0.911 | 0.337 / 0.399 / 0.343 | 0.808 / 0.839 / 0.783 |
| GFAP | 0.969 | 0.890 | 0.961 | 0.703 / 0.077 / 0.638 | 0.787 / 0.307 / 0.753 |
| I6 | 0.987 | 0.972 | 0.976 | 0.562 / 0.557 / 0.612 | 0.901 / 0.868 / 0.880 |
| H&E-LFB | 0.921 | 0.910 | — | — | — |

The outline poses are the provisional baseline. ASYN and AT improve some internal checks after OD fitting, but all stains trade away tissue overlap and GFAP loses both held-out boundaries sharply. The HALO-only diagnostic improves ASYN's CA2 and preserves its tissue outline, without a uniform benefit across the other stains. Retain these candidates for review. The measured direction of the improvements gives no basis for promoting a single appearance or HALO-only rigid pose across all stains.

## Reproduce

```bash
export PYTHONPATH=src:src/config_setup:src/preprocess:src/scripts:src/seaad
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python src/scripts/reconcile_qnp_hippocampus.py --stage sections
python src/scripts/reconcile_qnp_hippocampus.py --stage atlas
python src/scripts/reconcile_qnp_hippocampus.py --stage audit
python src/scripts/reconcile_qnp_hippocampus.py --stage qc
# Review the QC before the optional rigid-only stage.
python src/scripts/reconcile_qnp_hippocampus.py --stage rigid
python src/scripts/reconcile_qnp_hippocampus.py --stage graph
```

Run in `ad-resilience-xiv` with CUDA. `--section` restricts section preparation or QC to named crop IDs. Section and atlas charts and archives are separate from prior preprocessing results. Stage 1 ends with local rigid candidates and illustrative atlas comparisons.
