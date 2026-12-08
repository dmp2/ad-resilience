# Notebook 11: spatial tissue organization in SEA-AD MTG MERFISH (interface)

Notebook 11 is the project's first spatial investigation. It looks at the SEA-AD middle temporal
gyrus MERFISH release: 27 donors, 69 sections and 140 biological genes plus 40 blank barcodes. It
asks how cell populations and transcripts are laid out in cortex, which parts of the observed
variation are biological organization, and which parts reflect how the assay observes tissue.

It is exploratory throughout. No hypothesis was registered, no model was trained, and spatial–cognition
associations are listed as observations only.

**Status: frozen 2026-12-08** (`results/frozen/nb11_final_20261208/`). Notebook 11 is closed.

## Documents and render order

| Document | Role |
|---|---|
| `R/notebooks/11_seaad_spatial_exploration.qmd` | first look: inventory, lamination, densities vs pathology, deviations, neighbourhoods, repeated sections (amended after review) |
| `R/notebooks/11b_seaad_spatial_molecular.qmd` | extension: panel audit, molecular gallery, abundance decomposition, joint fields, anatomy, cases, MERFISH vs snRNA-seq, native-data pilot; **the evidence register (§9)** |
| `R/notebooks/11s_seaad_spatial_supplement.qmd` | final bounded continuation: native-data accounting (three sections), sampled geometry, within-supertype gradients, integrity checks |

All three use the Python engine (`jupyter: seaad-spatial`). Render 11 first: it writes
`nb11_layer_deviations.csv` and the neighbourhood tables that 11b reads. Then render 11b, then 11s.

## Code

- `src/seaad/spatial/`
  - `mtg_merfish.py`: h5ad access, the duplicate-copy rule (`transformed_copies`) and the
    cell-derived tissue mask.
  - `measures.py`: column geometry and layer-anchored depth.
  - `analysis.py`: QC flags, deviations and neighbourhoods.
  - `linkage.py`: donor phenotypes.
  - `molecular.py`: panel audit, decomposition and bounded-support smoothed fields.
  - `native.py`: bucket access, transcript acquisition, byte-range image windows and the image transform.
  - `manifest.py`: input manifest, and verification of the NB06–10 frozen snapshots.
  - `figures.py`: plotting helpers.
- `src/seaad/cli/`
  - `spatial_mtg_build`: cells, QC, geometry.
  - `spatial_mtg_atlas`: section atlas pages.
  - `spatial_mtg_molecular`: per-cell and per-layer gene tables.
  - `spatial_mtg_native_pilot`: native transcripts and image windows.

## Quantities kept apart

| Quantity | Observed as | Not identifiable from it |
|---|---|---|
| Molecular amount | transcripts per mm², per cell, per pial length | true RNA abundance in tissue |
| Molecular composition | a gene's share of a cell's or region's transcripts | amount |
| Cellular representation | retained cells (≥ 30 biological transcripts) per mm² | true cell number, identities of excluded objects |
| Spatial organization | laminar position, depth-conditioned fields, neighbour enrichment | function |
| Anatomical support | provider column polygon; NB11 cell-derived mask (detection-dependent) | physical tissue area (no defensible tissue mask) |

The register also keeps apart:

- broad yield and selective vulnerability;
- demonstrated depth-dependent inclusion and inferred population-dependent exclusion;
- observed-cell properties and population properties;
- cross-gene and interindividual cross-assay agreement;
- conserved lamination and its variable local realization;
- total-density and composition variation;
- weak absolute field correlations and departures from the null;
- biological organization and functional capability.

## Data and provenance

- **Cells.** These come from the merged release h5ad. Seven sections list every cell twice: the
  integer original and a rescaled, independently relabelled copy with the same Cell ID. An exact
  integer test removes all 234,737 copies, leaving **1,652,992 cells**. An earlier tolerance test
  (`np.isclose`) gave 1,653,046, because it kept 54 copies whose rescaled totals lie within float
  tolerance of an integer (11s §3.1).
- **Native data.** Transcript tables were acquired for three sections and byte-range DAPI/PolyT
  windows for two. Each acquisition has an `acquisition_manifest.json` with sha256, bytes received
  and byte ranges, under `data/raw/sea-ad/merfish/MTG_native/<donor>/<barcode>/`. The transcript
  tables themselves are raw data and are neither committed nor snapshotted.

  | Section | Barcode | Transcripts | Images |
  |---|---|---|---|
  | H21.33.031 1.01.02 | 1296510477 | 1.02 GB | windows |
  | H21.33.025 4.01.04 | 1218552020 | 0.62 GB | windows |
  | H21.33.013 1.06 | 1116997297 | 0.19 GB | none |

- **Masks.** No segmentation masks are published, so zero-transcript objects cannot be observed.
- **Inclusion rule.** The release keeps segmented objects with **≥ 30 biological transcripts**;
  blanks are not counted. This was read from the data; the methods do not state it.

## Findings register

The full register is `data/derivatives/sea-ad/spatial_exploration/nb11b_evidence_register.csv` (11b §9).
Every entry has a competing reading the data do not exclude; none is a conclusion in the strict sense.

**Biological organization (B)**

- **B1.** Canonical lamination of every subclass recurs in every section.
- **B2.** Sst and Pvalb peak at mid-depth.
- **B3.** L2/3 IT supertypes form three depth tiers. The between-tier order holds in every section,
  in µm as well as in anchored depth.
- **B4.** Endothelial–VLMC co-location survives depth conditioning (z 12.9).
- **B5.** After depth conditioning, populations co-vary only weakly (ρ ≈ 0.1–0.15), but they depart
  from the label-shuffle null (0.13 vs 0.31). Total density and excitatory share both vary
  tangentially.
- **B6.** Gene depth profiles recur across sections.
- **B7.** DCLK1 and GRIN2A rise with depth within four of five L2/3 IT supertypes; L2/3 IT_6 is the
  exception. This is conditional on the annotation, which uses these genes.
- **B8.** RBFOX3 sign reversal: its share of excitatory transcripts and its amount per mm² relate
  oppositely to NeuN histology.
- **B9.** Composition shifts with pathology (Pvalb and Chandelier shares fall, Sncg rises) and L6
  excitatory density is higher. There is no supported decline in observed areal density.

**Molecular amount (A)**

- **A1.** The signed decomposition of tissue abundance differs by gene.
- **A2.** Per-cell yield is shared across classes, and it is what tracks NB10's L2/3 IT κ.
- **A3.** MERFISH and snRNA-seq agree across genes (ρ 0.73) but weakly across donors (median 0.28).

**Measurement and support (M)**

- **M1.** Inclusion retains 30–57 % of objects but 81–97 % of assigned biological transcripts, and
  it is demonstrably depth-dependent.
- **M2.** H21.33.025 vs H21.33.031 per column mm²: 0.21× decoded and 0.16× represented. On the
  log-ratio scale, decoding is about 86 % of the difference. Inclusion amplifies an already lower
  segmented-object density (0.56× → 0.30×).
- **M3.** H21.33.013's superficial deficit is present before assignment. A laminar cause cannot be
  told apart from a positional one.
- **M4.** No defensible tissue mask exists; the cell-derived support depends on detection.
- **M5.** Transcripts per pial length: about ¼ of the variance is sampled two-dimensional geometry
  (anatomical and sectioning), and ⅓ is per-cell yield. A density–yield covariance is consistent
  with shared observability.
- **M6.** H21.33.040 3.03.01 shows a slice-level difference in observed representation, consistent
  with differential detection.
- **M7.** Panel coverage limits; inadequate coverage is not absence of a process.
- **M8.** Duplicate copies (see Data and provenance).

**Informative donors (C)**

- **C1.** H21.33.019: low NeuN histology, ordinary MERFISH.
- **C2.** H21.33.025: observed sparsity, not demonstrated loss.
- **C3.** H21.33.031: dense, but not a preserved reference (no cognitive data).

**Exploratory spatial–cognition observations (not findings; no further modelling)**

| Measure | Phenotype | ρ | Interval / p | n (donors) |
|---|---|---|---|---|
| L2/3 excitatory density | language | +0.36 | [−0.08, 0.65] | 23 |
| L2/3 excitatory density | memory | +0.25 | [−0.22, 0.64] | 23 |
| Per-cell yield | cognition or pathology | \|ρ\| ≤ 0.10 | — | — |
| L2/3 IT laminar range (max − min over layers of D_sd) | CASI | +0.60 | p 0.002 | 23 |

## Superseded first-look findings

The reviewed first look is preserved unchanged in `results/frozen/nb11_first_look_20261207/`. The
findings that changed are listed in `data/derivatives/sea-ad/spatial_exploration/nb11_superseded_findings.csv`:

- the panel terminology;
- the assets now acquired;
- the median-spots–NeuN correlation;
- the range of broad-component correlations;
- the depleted-share range and lowest donor (a duplicate artefact);
- the squidpy off-diagonal rounding;
- three qualifications;
- the cell count.

## Final snapshot

`results/frozen/nb11_final_20261208/` holds byte copies, at their live paths, of:

- the three qmds and their HTML reports;
- the spatial code and this document;
- every figure (fig01–29, figS1–S6, the section atlas);
- every product in `data/derivatives/sea-ad/spatial_exploration/`, including the evidence register,
  the superseded-findings register, the duplicate audit and `native_pilot/`;
- the three native acquisition manifests.

`MD5SUMS.txt` lists live paths relative to the project root. The README gives verification and
reproduction commands. Two review bundles (`results/analysis/figures/11_spatial/*.zip`) are
excluded as stale.

## Reproduction (from the project root, `seaad-spatial` env)

```bash
PYTHONPATH=src/seaad python -m cli.spatial_mtg_build            # refuses if NB06–10 snapshots fail
PYTHONPATH=src/seaad python -m cli.spatial_mtg_atlas
PYTHONPATH=src/seaad python -m cli.spatial_mtg_molecular
PYTHONPATH=src/seaad python -m cli.spatial_mtg_native_pilot --skip-fetch --tables-only  # from local transcript tables; drop --tables-only to re-read image windows by HTTP byte range
cd R/notebooks; export QUARTO_PYTHON=~/miniconda3/envs/seaad-spatial/bin/python
for q in 11_seaad_spatial_exploration 11b_seaad_spatial_molecular 11s_seaad_spatial_supplement; do
  ~/.local/bin/quarto render $q.qmd && mv $q.html ../../results/analysis/notebooks/; done
```

Re-rendering rewrites HTML, figures and provenance files, so the live files will then differ from
`MD5SUMS.txt`. The stored copies under `live/` remain the reference.

## Limitations to carry forward

- **Detection.** MERFISH density and yield depend on detection, and the inclusion threshold acts
  differently by depth. Composition comparisons across donors carry this dependence.
- **Tissue area.** There is no detection-independent tissue area beyond the provider column. A
  tissue mask needs full-resolution images or released masks.
- **Geometry.** Sections are oblique two-dimensional samples. Apparent depths and *A/P* are not
  three-dimensional quantities, and no registration was attempted.
- **Native coverage.** Native data cover three sections. The stage at which other flagged sections
  lose representation is unknown.
- **Annotation.** Supertype labels come from provider label transfer on this panel.
- **Panel coverage.** The panel cannot measure transport, OXPHOS, UPR/ISR, lysosomal or MG4
  programmes.
