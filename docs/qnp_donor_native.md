# SEA-AD QNP mapping in postmortem FLAIR

The study uses the two ACT `_99_FLAIR.nii` scans and the QNP software and saved alignments at `qnp_mapping_checkpoint_20261209` (`0c638940`). New artifacts live in `results/analysis/qnp_donor_native`. The [baseline complete-ROI review](../results/analysis/qnp_checkpoint_placements/multiscale_montage/linked/refined/complete_roi/README.md) remains the direct QNP-to-AHRAv2 reference.

Both scans cover one right cerebral hemisphere. The SEA-AD volumetrics workbook has right-hemisphere measurements and blank left-hemisphere fields for both donors. It supplies regional volumes. The ACT archive contains the FLAIR images and the inspected local inputs contain no spatial segmentation or surfaces for these scans. The volumes have 320 × 225 × 320 voxels at nominal 0.8 mm isotropic spacing, mm spatial units, and oblique SRA voxel axes. Scanner RAS zero refers to the acquisition frame. [SEA-AD MRI volumetrics and methods](https://brain-map.org/consortia/sea-ad/our-data)

The figures show high signal near the gray ribbon and pial margin, lower signal through much of the deep white matter, and varying contrast across the sample. The surrounding bath has appreciable signal. The container produces rows of regularly spaced voids and extended streaks near the medial tissue boundary. The local texture envelope uses donor-specific bounds and medial cutoffs read from the orthogonal views. It supplies broad cerebral support for registration and rendering. The [orthogonal MRI QC and complete headers](../results/analysis/qnp_donor_native/mri_qc) preserve the full fields of view.

## Reproduction

Run from the repository root with `ad-resilience-xiv` active. The section fits use the existing QNP GPU search. ANTs supplied the volumetric atlas → FLAIR registration and its point transport; it is an optional backend (see [Optional ANTsPyX](#optional-antspyx)). A volumetric xIV-LDDMM backend is planned and not implemented.

The donor scan is a `references.donor_flair` entry in `configs/qnp_regions.yaml`: scan path, output folder, support bounds, medial floor and initial pose per donor. Regions carry their transferred label groups (`reference_labels`) and native fitting policy (`reference_fit`: stains, anchor, features, prior, status). The same `map_qnp_region.py` job runs against AHRAv2 or against the donor scan with `--reference donor_flair`. Reference preparation is separate from specimen mapping and writes only the reference folder.

```bash
export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}src:src/scripts:src/config_setup:src/preprocess:src/seaad"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=6
out=results/analysis/qnp_donor_native
map="python src/scripts/map_qnp_region.py --reference donor_flair"

# 1. reference preparation, once per scan (any job of the donor names the scan)
for donor in H20.33.034 H20.33.043; do
    $map --job "${donor}_MTG" --stage reference      # inspect support register qc landmarks
    # or a subset, e.g. --steps qc landmarks
done

# 2. specimen mapping: locate (GPU) -> graph -> compose; run = <reference>/<MTG|DLPFC|A12_R>
run_case() { $map --job "$1" --run-dir "$out/$2" --stage locate
             $map --job "$1" --run-dir "$out/$2" --stage compose; }   # compose also writes the graph
run_case H20.33.034_MTG     H20.33.034/MTG
run_case H20.33.043_MTG     H20.33.043/MTG
for donor in H20.33.034 H20.33.043; do
    run_case "${donor}_hip_R"  "$donor/A12_R"
    run_case "${donor}_DLPFC"  "$donor/DLPFC"
done

# 3. multiscale anatomical QC
python -m visualization.cli anatomy --figure native                    # overview + one sheet per region
python -m visualization.cli anatomy --figure native-roi                # linked complete right-A12 review
python -m visualization.cli anatomy --figure compare-paths --donor H20.33.034   # atlas vs MRI path
```

Left hippocampal jobs are refused: the scans cover the right hemisphere only.

### Optional ANTsPyX

ANTsPyX is not part of the environment and nothing imports it at module load. Only
`section_mapping.ants_registration` imports `ants`, and only these operations need it:
`--stage reference --steps register` and `qc` (point round trip), `--stage compose`
(atlas-frame coordinates) and `visualization.cli anatomy --figure compare-paths`. Without it,
`inspect`, `support`, `landmarks`, `locate`, `graph` and the `native` / `native-roi` figures
run unchanged; the operations above stop before writing anything and print the install
command. Install the versions that produced the December 2026 registrations into a separate
prefix:

```bash
export ANTS_PREFIX="$HOME/.local/lib/ad-resilience-antspyx-0.6.3"
python -m pip install --no-deps --target "$ANTS_PREFIX" -r configs/requirements-ants.txt
export PYTHONPATH="$PYTHONPATH:$ANTS_PREFIX"
```

`--no-deps` keeps the environment's numpy, scipy and pandas. Saved registrations are applied
through `registration.json` (`backend`, transform lists); records without `backend` are ANTs.
Downstream code calls `donor_mri.transform_points` or `donor_mri.registration_resolver` and never
the backend, so another estimator only needs to write its own `registration.json` and transform
application. A run directory records its resolved job and reference (`resolved_job.json`) and refuses a different one. Native placements carry no review JSON; every one is exploratory and its acceptance stays `unresolved`.

Review each `atlas_transfer_qc.png` before interpreting its ROI and search domains. `point_transport_qc.json` records numerical inverse consistency and gross anatomical overlap with the FLAIR-derived support. The ANTs inverse image transform list implements forward native-to-MNI point mapping, with affine inversion as recorded in `section_mapping.donor_mri.transform_points`. The unmasked control is available under `failed_unmasked_registration`. Its temporal labels reached into the bath.

The section stage loads saved joint-compressed anchors and exact saved inter-stain alignments. In DLPFC the archived LFB area samples supply joint compression and the full-resolution fit, including H20.33.043 whose original DLPFC slides are absent locally. For cortex, propagated gyral and white-matter territories set search support. A local FLAIR contrast likelihood estimated from eroded gray and white seeds supplies two feature channels. Right A12 fits use the existing HALO formation union and, for H20.33.043, EC, with corresponding transported anatomy restricted to observed MRI support. This is a conditional shape comparison. The FLAIR representation supplies no independent CA, dentate gyrus, subiculum or EC labels.

MTG uses the transported LGN anterior-appearance rule and the same unknown-phase adjacent-slab envelope as the population workflow. The DLPFC search retains AC-centered diagnostic and anterior callosal hypotheses. The plotted landmarks are atlas-transferred proposals in native coordinates. The broad coarse search and local full-resolution searches preserve competing depth hypotheses. Candidate figures use a previously available anchor and remain exploratory. The evidence did not justify a new xIV deformation.

The graph records a physical plane per duplex stain, the illustrative LFB → NeuN → AT → I6 → ASYN → GFAP order, 5 µm thickness and center spacing, and a hypothetical caudal cutting direction. The specimen edge preserves the prescribed between-plane distances in native space. The MNI path can warp those distances. The two A12 crops share physical slide IDs within each donor. Their original relative mounting geometry is unverified. Left A12 has no ipsilateral MRI target. Cortical placements depend on a donor-specific A7/A02 block-side crosswalk.

The 2016 UW/Allen ACT diagnostic schedule assigns A7 to left STG/MTG, A2 to left MFG and A9 to left calcarine cortex. Both SEA-AD donors have all three tokens. This makes the cortical right-MRI fits likely contralateral comparisons while the donor-specific SEA-AD crosswalk remains unavailable. The same historical schedule associates A12 with hippocampal sampling at the LGN level, a comparison hypothesis for the right A12 fits. [UW/Allen ACT diagnostic schedule](https://cdck-file-uploads-canada1.s3.dualstack.ca-central-1.amazonaws.com/flex027/uploads/brainobservatory/original/2X/5/546293a98320784b0b6e6f716f8f29faba918a48.pdf#page=3)
