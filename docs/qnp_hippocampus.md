# Hippocampal QNP-to-atlas mapping

> **Historical record.** The script names below are those at tag `qnp_anatomy_preconsolidation_20261216`, where they can be recovered and rerun. Current work uses `src/scripts/map_qnp_region.py` ([regional workflow](qnp_regional_workflow.md)), `python -m section_mapping.transform_graph` and `python -m visualization.cli anatomy`. The retained stage functions live in `src/qnp_mapping/` (see its module docstring for the old → new names).

This entry point covers H20.33.034 and H20.33.043, both hemispheres, using the AHRAv2 Brodmann atlas. The recommended workflow uses observed positive HALO support, the original four per-section RGB optical-density classes and calibrated coronal placement. The archived fits remain the comparison baseline.

## Which mapping to use

| Specimen | Reviewed mapping | Localization caveat |
| --- | --- | --- |
| H20.33.034-L | Stage 3 GFAP fixed-scale scan and six-stain composition at MNI y −36.5 mm | Retain −36.0 mm as a credible alternative. |
| H20.33.034-R | Stage 2 HALO-supervised AT similarity and six-stain composition at −40.5 mm | The posterior candidates span neighboring planes. |
| H20.33.043-L | Stage 3 AT fixed-scale scan and six-stain composition at −15 mm | Formation and EC support an anterior region. Nearby planes remain plausible. |
| H20.33.043-R | Independently placed candidates | A common map was withheld. EC and flat depth profiles leave the depth unresolved. |

Depth describes approximate localization in the population atlas. Physical A12 ordering and spacing remain unresolved. The Brodmann atlas supplies coarse hippocampal formation and EC matches. CA, DG and subiculum remain visible as transported HALO labels. TEC is a contextual comparison to BA35, with BA36 shown as neighboring anatomy. LFB has no slide-local HALO and can be carried through the validated inter-stain chain.

## Inputs and runtime

Run from the project root. Replay commands write to the established derivative and QC paths. Use a separate checkout and separate writable derivative and QC directories for a fresh replay alongside the archived evidence. Use the repository’s existing SEA-AD acquisition and AHRAv2 downloads. The expected A12 bucket keys, native crop conventions, and atlas filenames are documented in [preprocessing](qnp_hippocampus_preprocessing.md) and [the hippocampus configuration](../configs/qnp_hippocampus.yaml).

The preparation stage uses the existing sibling `wsi-tissue-pipeline` source and level-2 Aperio reads with `tifffile` and `imagecodecs`. The fitting and CUDA joint-compression stages use the `ad-resilience-xiv` environment and the named-transform native xIV runtime. The project pins native xIV `049e56218d2a49d4625427479fd2447839b5dcbc`. Initialize the submodule with `git submodule update --init vendor/xIV-LDDMM-Particle`, then confirm the checkout matches `configs/xiv-lddmm-upstream-commit.txt`. [Native review](https://github.com/bcharlier/xIV-LDDMM-Particle/pull/3)

```bash
export PYTHONPATH=src:src/config_setup:src/preprocess:src/scripts:src/seaad:../wsi-tissue-pipeline/src
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
if [ ! -f data/raw/sea-ad/qnp/manifest.csv ]; then
    python -m qnp.download --region hippocampus-medial-entorhinal-cortex \
        --donor H20.33.034 --donor H20.33.043 --dry-run
fi
python src/scripts/prepare_qnp_hippocampus.py --stage inventory --acquire
python src/scripts/prepare_qnp_hippocampus.py --stage sections
python src/scripts/prepare_qnp_hippocampus.py --stage atlas
python src/scripts/prepare_qnp_hippocampus.py --stage comparison
for stage in sections atlas audit qc rigid graph; do
    python src/scripts/reconcile_qnp_hippocampus.py --stage "$stage"
done
```

The bounded downloader dry run writes the cached object manifest. The preparation inventory then fetches the selected missing slide, vector and CSV inputs. See `python -m qnp.download --help` for acquisition options. The [Stage 1 record](qnp_hippocampus_stage1.md) describes the annotated rigid pilot and how to interpret particle audits. Historical GM/WM outputs are retained as appearance classes.

## Replay the reviewed case

The example below replays 034-L. Use the other case folders in [the versioned review inputs](../configs/qnp_hippocampus_reviews) for the corresponding decisions. Review JSON is an explicit record of anatomical decisions, including a decision to withhold. It should be reconsidered when input data, frames, atlas or calibration change.

```bash
donor=H20.33.034
side=L
case_id="${donor}_${side}"
case_args=(--donor "$donor" --side "$side")
reviews=configs/qnp_hippocampus_reviews

# Preserve the Stage 2 comparisons and the Stage 3 calibration source.
for stage in scan similarity supervised; do
    python src/scripts/map_qnp_hippocampus.py "${case_args[@]}" --stage "$stage"
done
python src/scripts/map_qnp_hippocampus.py "${case_args[@]}" --stage nonlinear \
    --review "$reviews/stage2/$case_id/review_nonlinear.json"
python src/scripts/map_qnp_hippocampus.py "${case_args[@]}" --stage consolidate \
    --review "$reviews/stage2/$case_id/review_reference.json"
python src/scripts/map_qnp_hippocampus.py "${case_args[@]}" --stage qc

# Stage 3 is the preferred calibrated comparison and export.
for stage in scan fit scale-control; do
    python src/scripts/map_qnp_hippocampus_stage3.py "${case_args[@]}" --stage "$stage"
done
python src/scripts/map_qnp_hippocampus_stage3.py "${case_args[@]}" --stage consolidate \
    --review "$reviews/stage3/$case_id/review_reference.json"
```

For the released comparison set, run Stage 2 scan and appearance similarity for all four cases. Limit supervised replay to ASYN/AT/GFAP/I6/NEUN for 034-L, AT/GFAP/I6 for 034-R, ASYN/AT/I6 for 043-L, and GFAP/I6 for 043-R using repeated `--stain` options. Historical nonlinear review files exist for three cases. Run the Stage 3 scale-only control for the two left cases to reproduce the recorded comparison. Stage 3 anchor defaults live in `map_qnp_hippocampus_stage3.py`. The archived early permissive-censoring trials and rejected deformation outputs have evidentiary value even though they do not define the recommended export. [Stage 2 results](qnp_hippocampus_stage2.md) · [Stage 3 decisions](qnp_hippocampus_stage3.md)

Before exporting a new reference, inspect registered RGB and HALO geometry, the competing depth windows, orientation and scale, directed anatomical coverage, censoring, and inverse consistency. Keep the initial scan eligible for human selection. The hippocampal scan-side decision JSON records a reviewed override or selection. The MTG automatic export eligibility rules remain in the MTG entry point.

Generate the coordinate audit and current display suite after replaying the archived cases.

```bash
python src/scripts/audit_qnp_hippocampus_stage4.py
python src/scripts/review_qnp_hippocampus_stage3.py \
    --output-dir results/qc/qnp/hippocampus/stage4/mapping_2d
python src/scripts/render_qnp_hippocampus_stage3.py \
    --output-dir results/qc/qnp/hippocampus/stage4/3d
```

Numerical outputs live under `data/derivatives/sea-ad/qnp/hippocampus/{stage1,stage2,stage3,stage4}`. Look for each case's `review_reference.json`, `consolidation.json` and `transform_graph.json`. QC lives under `results/qc/qnp/hippocampus/`. The raw slides, derived particle and fit archives, and figures stay in project artifact storage. The [baseline index](archive/section_mapping/qnp_regional_baseline.json) records results and checksums without carrying binary artifacts in Git. [Stage 4 audit and rendering standards](qnp_hippocampus_stage4.md)
