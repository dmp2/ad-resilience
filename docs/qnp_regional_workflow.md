# Routine regional QNP registration

Use [`configs/qnp_regions.yaml`](../configs/qnp_regions.yaml) to run cortical (MTG, DLPFC) or hippocampal QNP registration with one command, `src/scripts/map_qnp_region.py`. Its stages call functions in `src/qnp_mapping/` (stacking, regional cortex, hippocampus, donor-native composition) and the numerical library in `src/section_mapping/`; figures come from `python -m visualization.cli anatomy`. The reference is a setting: AHRAv2 (default) or a donor-native postmortem MRI (`--reference donor_flair`, see [donor-native mapping](qnp_donor_native.md)). Each run stores its own artifacts and reviewed decisions. The [section mapping](section_mapping.md) and [hippocampal mapping](qnp_hippocampus.md) guides contain the historical replay commands and reviewed results.

## Set up inputs and a job

From the repository root, initialize the native dependency with `git submodule update --init vendor/xIV-LDDMM-Particle`. Its checkout should match [the runtime pin](../configs/xiv-lddmm-upstream-commit.txt). Use `ad-resilience-xiv` for MTG and for hippocampal stages after preparation. Hippocampal preparation uses `wsi-pipeline` and the sibling `wsi-tissue-pipeline` checkout.

Place the selected SEA-AD slides and available HALO exports in `data/raw/sea-ad/qnp/<acquisition-region>/<donor>/`. Hippocampal preparation also reads `data/raw/sea-ad/qnp/manifest.csv`. Use `python -m qnp.download --help` for the bounded region and donor acquisition options. Atlas inputs follow the paths in [the project configuration](../configs/project_config.yaml) and [hippocampal preparation configuration](../configs/qnp_hippocampus.yaml). The hippocampal adapter can reuse a compatible canonical Brodmann cache at `atlas_root`. Remove that setting to build the cache during `prepare`.

- For a new MTG donor, add a job with `region: mtg` and `donor`. The job inherits the project defaults and uses any project QNP override with the same job ID. Set `legacy_job` only to select an override with a different ID. Review the detected slides and annotation fit in `qc/inventory.json`.
- For a new hippocampal specimen, copy one hemisphere job and set the donor, hemisphere, exact WSI stems by stain and localization stains. Choose `fitting_support: formation` or `formation_and_ec` from the positive HALO anatomy. The outline reference defaults to NEUN. Include any slides without HALO in `slides` for alignment and transport.
- For another cortical region, add a `regions:` block with the `mtg` adapter and its own `input.atlas_scan` (fine regions, anatomical features, priors, figure ranges), as `dlpfc` does. A region's fine-region table replaces the temporal defaults. Add `roi`, `reference_labels` and `reference_fit` to map it into a donor MRI. First check atlas label support, coordinate origin and localization evidence. Add a new adapter only where the evidence or geometry calls for one; do not add region- or reference-specific scripts.

Keep a custom configuration beside `configs/project_config.yaml` or set an absolute `defaults.project_config` path. Use `--config` to select it. Use a fresh run directory for a different job or input configuration.

## Prepare and localize

```bash
export PYTHONPATH=src:src/config_setup:src/preprocess:src/scripts:src/seaad:../wsi-tissue-pipeline/src
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
job=H20.33.034_MTG
run=/tmp/qnp-mtg-034
qnp() { python src/scripts/map_qnp_region.py --job "$job" --run-dir "$run" "$@"; }
qnp --stage run
```

`run` executes `prepare`, `particles`, `align` and `locate`. For hippocampus, set `job=H20.33.034_hip_L` and a fresh `run`. Run `qnp --stage prepare` in `wsi-pipeline`, then switch to `ad-resilience-xiv` and run `qnp --stage run --start-at particles`. The same command with a different `--start-at` can resume from the corresponding stage. The run records its resolved settings and configuration hashes in `resolved_job.json`.

Review alignment and candidate figures before choosing a reference. Store decisions as separate JSON files. Use `sha256sum <path>` to obtain the hash of the named file, or copy the corresponding hash from the candidate record.

**MTG.** Inspect `localization/REPORT.md` and the prior-assisted `localization/region_prior__landmark_slab/{REPORT.md,candidates.json}`. Review the anchor roles, depth windows, flags and data-only prior verdict. A fit or composition review names the reference anchor in `stain`, the reviewed file hash in `profile_sha256` and optionally a `candidate`. Hash that branch's `report.json` for the default eligible placement or explicit `report`. Hash `candidates.json` for `unconstrained`, `admissible` or `admissible-refined`. The default branch uses the configured priors. Use `"priors": []` to review the plain report. The placement gate requires an explicit candidate when the record flags eligibility concerns. Passengers inherit the reviewed anchor's mapping.

**Oblique planes (MTG, optional).** The stacking search uses coronal planes. To test oblique cutting planes, run `qnp --stage locate --plane-scan` (the configured pitch × yaw × y grid, CPU, resumable), then optionally `--plane-scan dense` (the configured basin re-search). Read `atlas_scan/summary.json` and its profile figures: planes within the stain-replicate δ of the best tie. To fit a scanned plane, use a fit review with `"plane": "<plane_id>"` and `scan_sha256` (the hash of `atlas_scan/plane_scores.csv`) in place of `stain`/`profile_sha256`. Composition and the run graph stay on the coronal stacking coordinate, so a scanned plane is fitted and evaluated but not composed.

**Hippocampus.** Inspect the native RGB/HALO, coronal anatomy, depth and scale figures. Under `localization/<donor>_<hemisphere>/`, `candidates.json` lists each stain's depths, poses and profile hashes. Choose an independent candidate for anatomical calibration. Save a JSON review like the following, using the reviewed stain and depth, then run `qnp --stage locate --review calibrate.json`.

```json
{
  "decision": "calibrate",
  "stain": "GFAP",
  "mode": "independent",
  "y_mm": -36.5,
  "profile_sha256": "<hash of GFAP/independent.json>",
  "reason": "<reviewed anatomy, orientation and scale evidence>"
}
```

Calibration produces fixed and narrow searches with the reviewed orientation. An optional supervised similarity calibration uses the same independent selection with `decision` set to `calibration_fit` and `--stage fit`. To adopt that refinement, add `"refinement": "supervised_similarity"` and the new `fit.json` hash as `fit_sha256` to the calibration review.

## Fit, compose and inspect

| Stage | Review fields and output |
| --- | --- |
| `qnp --stage fit --review fit.json` | Use `"decision": "fit"` and the MTG or hippocampal selection above. For a regular hippocampal fit use `mode` of `fixed` or `narrow`, `y_mm` and the selected stain's `profiles.json` hash. Rigid is the default. |
| `qnp --stage compose --review reference.json` | Use the same selection with `"decision": "scan"` or `"decision": "fitted"`. For a fitted map add `fit_sha256` from the hippocampal result's `fit.json` or the MTG fit initialization's `COMPLETED.json`. Use `"decision": "withhold"` and an anatomical `reason` for unresolved cases. Use `"decision": "retain"` with the current consolidation's `mapping_sha256` to record retention. |
| `qnp --stage qc` | Regenerate the established regional QC. MTG renders profile and candidate reports, native fit QC and, for every completed fit, the post-fit anatomical evaluation: `anatomical_evaluation.json` and `atlas_correspondence.png` in the fit initialization, giving where the independent NeuN HALO ribbon lands on the atlas gyral labels at the rigid placement and after the xIV deformation, by depth from pia. Hippocampus renders coronal RGB/HALO overlays and, after a reference is composed, 3D reference and multistain views; its fits record `halo_landing` (HALO subfields on atlas labels after deformation) and its `align` stage records tissue and HALO-subfield Dice per stain (`alignment/outline_poses.json`, `independent_checks`). |

Read the MTG `reference_based/consolidation.json` or hippocampal `localization/<donor>_<hemisphere>/consolidation.json` for the outcome. The `reference_based/` archives hold source particle coordinates and masses plus mapped MNI RAS coordinates. MTG uses the recorded atlas plane origin and basis. Hippocampus uses MNI x,z at the selected coronal depth. Review mapped ribbons or HALO contours where available alongside the whole-section transport.

### Runs written before the `alignment/` layout

The saved DLPFC reviews (`results/review/qnp_dlpfc/H20.33.034`, `.../H20.33.043`, Dec 2026) predate the per-run `alignment/` folder: their `transforms.json` is at the run's top level. `--stage graph` reopens them and writes the same graph as before. `--stage qc` cannot, because the stacking report reads `<run>/alignment/transforms.json`; it stops with a missing-file error and writes nothing. Their saved reports and figures remain the record. To regenerate QC with current code, rerun the job in a new run directory from `prepare`. Do not move files inside the saved review.

Each run's identity includes the SHA-256 of `configs/project_config.yaml`, so any edit to that file, even to a comment, stops existing runs from reopening. Its comments therefore still name some retired scripts; the current names are in [section mapping §2](section_mapping.md).

## Anatomical QC figures

All anatomical figures come from saved transformations through one entry point, `python -m visualization.cli anatomy --figure <name>`:

| `--figure` | Product |
| --- | --- |
| `placements --output DIR` | Glass-brain overviews and per-placement virtual-section sheets of the saved AHRAv2 placements |
| `montage` | Multiscale montages composed from those sheets (project overview, specimens, alternatives) |
| `linked [--specimen SLUG ... --output DIR]` | Linked complete-ROI montages: whole brain → complete unclipped ROI → cutaway → cut face → native RGB/HALO → biological measurements, plus the bilateral A12 comparison |
| `native` | Donor-MRI overview and per-region sheets, atlas-transferred labels kept apart from observed FLAIR |
| `native-roi [--donor D --run-dir RUN]` | Linked complete right-A12 review in the donor MRI |
| `compare-paths --donor D` | Direct atlas route vs MRI route of the same section in one frame, FLAIR sampled along both transported surfaces |

The library functions behind them (`visualization.figures_anatomy`, `visualization.figures_native`) can be called from a notebook:

```python
from pathlib import Path
from visualization import figures_anatomy, figures_native, qnp_cases

manifest = qnp_cases.read(qnp_cases.DEFAULT_INPUT / "anatomical/selected_paths.json")
figures_anatomy.render_linked(Path("figures/linked"), manifest, only=["H20.33.034_MTG"])
figures_native.render_native_roi(qnp_cases.NATIVE_ROOT, ["H20.33.034"],
                                 qnp_cases.DEFAULT_INPUT / "anatomical/selected_paths.json")
```

## Record the transformation graph

`qnp --stage graph` writes `transform_graph.json` in the run directory from its saved records, without recomputation. It holds the acquisition implied by the slides, each alignment edge, the competing candidates and the review decision, with explicit acceptance. Compose along a named path only, and treat a path that is not accepted as exploratory. The [transformation graph guide](transform_graph.md) covers the independent, anchor-first and joint-specimen topologies and the prospective donor-MRI extension.
