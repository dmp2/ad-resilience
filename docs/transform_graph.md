# Transformation graph

The transformation graph describes the following in one JSON document:

- which physical specimens were measured;
- which mappings were requested;
- which transforms were calculated, and how far each one can be trusted.

It extends the `transform_graph.json` files that the workflow already writes. Those files came from the former `qnp_atlas_planes.run_graph` and from the hippocampal stages, and now from `map_qnp_region.py --stage graph`. The extension adds two optional layers, without a new workflow engine. The numerical methods are unchanged: every implemented operation is an existing stage of [`map_qnp_region.py`](qnp_regional_workflow.md).

Code: [`section_mapping/transform_graph.py`](../src/section_mapping/transform_graph.py) covers the schema, validation, composition, planning and rendering. [`regional_records.regional_run_graph`](../src/section_mapping/regional_records.py) imports a run's saved records. Examples are in [`configs/transform_graphs/`](../configs/transform_graphs/).

| Layer | Key | Contents |
| --- | --- | --- |
| Physical acquisition | `acquisition` | Donor, blocks, physical sections, measurement channels, relative geometry and measure semantics |
| Requested computation | `requested` | Topology, operations and their dependencies, shared parameters, desired mappings |
| Realized transforms | `nodes`, `edges`, `decisions` | Coordinate spaces, calculated transforms, candidate families, QC and review decisions |

## Coordinate spaces

Each node records its `kind`, `dim` and `units`, and the validator checks every edge against them. Existing node names keep their meaning. For example, `qnp_slide_mm:<slide>` is a `slide_2d` space in mm, and `mni_icbm2009b_symmetric` is the `reference_3d` space. A slide space names its physical `section`.

| Kind | Dim | Meaning |
| --- | --- | --- |
| `slide_2d` | 2 | Native frame of one physical section: slide pixels or mm, or crop mm |
| `section_common_2d` | 2 | Common 2-D frame of approximately coplanar sections (the QNP local frame) |
| `specimen_3d` | 3 | Reconstructed specimen with sections at relative depths |
| `atlas_plane_2d` | 2 | In-plane mm of a resliced reference plane |
| `donor_native_3d` | 3 | Donor ex vivo or antemortem MRI |
| `reference_3d` | 3 | Population reference: AHRAv2 on MNI ICBM 2009b symmetric, RAS mm |
| `photo_2d` | 2 | Slab or block photograph |

A node marked `"status": "prospective"` cannot carry a realized transform.

## Physical acquisition

A **physical section** is not a slide, a stain or a channel. Each channel names the one section it measures. Two channels of a duplex-stained section therefore share a section, a slide space and a depth, and never become two stacking planes. `physical_sections()` returns the distinct sections behind a set of channels.

Every acquisition quantity states how it is known: `known`, `inferred` or `assumed` (each with a `value`), `bounded` (with `bounds`), or `unknown`. Nominal section thickness (`nominal_thickness_um`) and inter-section spacing (`spacing_um`) are separate entries. Relative depths (`depth_mm`) are keyed by physical section.

A stain order taken from historical Allen practice is recorded under `order_hypotheses` with `"status": "hypothesis"` and its source. It is never recorded as the order.

For SEA-AD QNP the records establish none of the following:

- the inter-stain spacing;
- the physical stain order;
- the cutting direction.

Each is therefore `unknown`. Consider the two readings of the spacing for six sections:

- Consecutive 5 µm sections would span 25 µm, which is subvoxel at 200 µm MRI.
- Sections 400 µm apart would span 2 mm.

Neither reading is SEA-AD provenance. The common-plane approximation is recorded as `assumed`, because the workflow places every stain in the reference slide's 2-D frame. No microscopic offsets are invented.

Block membership has its own status. The shared slide token A02/A2 is `inferred` evidence for one block, and does not establish the physical cassette. A shared donor or reference never implies a common block: `align_sections_2d` is refused for sections without a common block of known or inferred membership.

**Measures.** Each channel's measure keeps the existing space–feature meaning. Its `mass` is one of the following:

- `sampled_section_area_mm2`;
- `physical_volume_mm3`;
- `volume_quadrature_mm3`.

Features that were not measured are `unobserved`, and `"unavailable": "zero"` is refused. When channels of several sections are combined, `combined_measures` names the single physical section that supplies the area (`mass_from`), so area is never multiplied by the number of stains. These are representation rules; no feature fusion is implemented.

```json
"sections": {"s1": {"block": "A7", "space": "qnp_slide_mm:s1", "nominal_thickness_um": {"status": "unknown"}}},
"channels": {"AT8": {"section": "s1"}, "PHF1": {"section": "s1"}},
"relative_geometry": {"spacing_um": {"status": "unknown"}, "depth_mm": {"s1": {"status": "bounded", "bounds": [0, 0.4]}}},
"combined_measures": {"duplex": {"channels": ["AT8", "PHF1"], "mass_from": "s1"}}
```

## Transforms

| Kind | Maps | Globally invertible | Composed here |
| --- | --- | --- | --- |
| `identity` | Equal dim and units | Yes | Yes |
| `affine_2d` (`matrix_3x3`) | 2-D → 2-D | Yes | Yes |
| `similarity_2d` (`pose`, `Similarity2D` convention: moving = A(section − τ)) | 2-D → 2-D | Yes | Yes |
| `plane_embedding` (`origin_mm`, `u_axis`, `v_axis`) | 2-D → 3-D | No: its inverse is reslicing | Yes |
| `stack_embedding` (`depth_mm`) | 2-D → 3-D | No | Only at a prescribed depth |
| `affine_3d` (`matrix_4x4`) | 3-D → 3-D | Yes | Yes |
| `xiv_plane_flow` | 2-D → 2-D | Separate forward and inverse edges | Only through a runtime resolver (`qnp_mapping.regional_cortex.native_inverse`) |
| `nonlinear_3d` | 3-D → 3-D | No | Prospective |
| `composite_record` | Stored composition | No | Read its record |

Every edge carries two fields:

- `provenance`: `computed`, `assumed` or `inherited`;
- `acceptance`: `accepted`, `conditional` (with a `condition`), `unresolved` or `rejected`.

Several candidate edges may join the same two spaces. Each keeps its `family`, `candidate`, `observation`, QC and the hash of its evidence.

Existing graphs keep their text `status`. `normalize()` maps that text as follows:

| Existing status | Provenance | Acceptance |
| --- | --- | --- |
| `verified`, `accepted`, `exact given the hypothesis` | computed | accepted |
| `reference` | assumed | accepted |
| `provisional_baseline`, `provisional reference based` | computed | conditional |
| `competing hypothesis`, `diagnostic_candidate`, `independent candidate` | computed | unresolved |
| `unreliable (not used)` | computed | rejected |

Any other status is `unresolved`.

`optimization: {template, target}` records the direction of the numerical fit. The atlas plane is the template (moved and censored), and the section is the fixed target. The edge itself points along point transport, from section to plane.

Compositions follow an explicit list of edge ids. A leading `~` traverses an invertible edge backwards. **No path is chosen automatically, and the shortest path is not assumed to be the most reliable.**

- `paths()` lists every alternative with its acceptance.
- `select_path(..., purpose="correspondence")` refuses any edge that is not accepted.
- `purpose="exploratory"` composes candidates and marks the result `established: false`.

A composition leaves masses unchanged. It reports `area_factor` (s² for a similarity), so a sampled section area remains a physical section area.

Coordinate correspondence does not establish common acquisition identity or same-cell correspondence.

## Requested computation: three topologies

A section reaches the reference through

    F_i = Phi ∘ E_zi ∘ g_i

- **g_i** (`align_sections_2d`) is the 2-D section alignment.
- **E_zi** is the embedding at relative depth z_i. It is `embed_common_plane` for the common-plane approximation, and `embed_stack` for a stack.
- **Phi** is the specimen-to-reference map.

Operations declare `depends_on`, which must be acyclic, and `initialized_from`. An operation binds parameters to observations with `estimates` and `uses`. The topologies differ only in which observations estimate the placement:

- **A. Independent** ([example](../configs/transform_graphs/independent_H20.33.034_MTG.json)). Every stain estimates its own `P_i` (`estimates: {"P_NEUN": ["NEUN"], ...}`), and no placement is shared. This is the existing regional workflow:
  - roles from feature QC;
  - priors as priors;
  - the export gate.

  It remains the source of candidates, stain informativeness and disagreement diagnostics.
- **B. Anchor-first** ([example](../configs/transform_graphs/anchor_first_H20.33.034_MTG.json)). A reviewed anchor estimates `P_ref` from one observation, and `inherit_placement` uses it for the other stains through their own alignment edges. The anchor need not be NeuN. Choosing the anchor's origin does not fix the physical stain order.
- **C. Joint specimen** ([example](../configs/transform_graphs/joint_specimen_H20.33.034_MTG.json)). `register_specimen` estimates one `Phi` from several observations, after `embed_stack` and `align_sections_2d`. Independent candidates initialize it and are used to evaluate it.
  - Closely and widely spaced stacks use this same topology; only the `depth_mm` status changes (prescribed, bounded or unknown).
  - A shared parameter of `kind: depth` is refused: a shared AP depth does not make different in-plane placements correspond.

The validator enforces these structures. It also refuses an operation that claims to be implemented when the repository has no implementation for it.

| Operation | Status | Workflow stage |
| --- | --- | --- |
| `prepare`, `particles`, `align_sections_2d`, `localize_planes`, `fit_plane_deformation`, `qc` | Implemented | Same name, `align`, `locate`, `fit` |
| `compose_reference`, `inherit_placement` | Implemented | `compose` (the passengers carried through the reviewed anchor) |
| `embed_plane`, `embed_common_plane` | Implemented | Composition only (atlas geometry; the local frame) |
| `embed_stack` | Implemented only for prescribed depths | Composition only |
| `reconstruct_specimen`, `register_specimen`, `register_volume`, `register_photo`, `register_section_to_volume` | Prospective | None |

| A | B | C |
| --- | --- | --- |
| ![independent](figures/transform_graph/independent.svg) | ![anchor-first](figures/transform_graph/anchor_first.svg) | ![joint](figures/transform_graph/joint_specimen.svg) |

## Commands

```bash
export PYTHONPATH=src:src/config_setup:src/preprocess:src/scripts
tg() { python -m section_mapping.transform_graph "$@"; }
tg validate configs/transform_graphs/*_H20.33.034_MTG.json
tg plan configs/transform_graphs/anchor_first_H20.33.034_MTG.json --run-dir /tmp/qnp-mtg-034   # add --execute to run
python src/scripts/map_qnp_region.py --job H20.33.034_MTG --run-dir /tmp/qnp-mtg-034 --stage graph
tg import-run results/review/qnp_dlpfc/H20.33.034 -o dlpfc_034.json            # archive: nothing recomputed
tg paths dlpfc_034.json --from qnp_slide_mm:H20.33.034-A2-LFB --to mni_icbm2009b_symmetric
tg compose dlpfc_034.json --purpose exploratory --points <npz> \
   --path align:LFB candidate:frontal_planes:LFB:+20.5 embed:mni_plane_local_uv_mm:y=20.5 -o mapped.npz
tg render dlpfc_034.json -o dlpfc_034.svg
```

**`plan`.** `plan` lists the operations in dependency order.

- Each implemented operation becomes its `map_qnp_region.py` stage.
- Repeated identical commands run once.
- An operation with `import` reads an existing run or archive with `import-run`.
- Prospective operations are listed and not run.
- The final step writes the realized graph.

**`--stage graph`.** For an MTG-adapter run, `--stage graph` writes the following to `<run>/transform_graph.json`:

- the acquisition implied by the records;
- the alignment edges and their QC;
- each anchor's report pose and any reviewed candidate set;
- the plane embeddings;
- the review decision.

A hippocampal run's existing graph is read as is.

**Alignment edges.** Alignment edges are `conditional`: the workflow uses them, but no acceptance is recorded. The `run_graph` consensus rule is kept as `qc.consensus_status`.

**Reviewed references.** After a reviewed `compose`, the reference stain's placement is `accepted`. The other stains' transport is `inherited` and `conditional` on their alignment edges.

## Demonstration: archived DLPFC review

`import-run` reads the two archived DLPFC runs in `results/review/qnp_dlpfc` (local review archive, not tracked) without recomputation. Both were withheld, and the graphs keep every candidate as `unresolved` with the withhold decision attached.

- **H20.33.034.** The graph has 15 edges:
  - 6 slide alignments;
  - 3 plane embeddings (+20.5, +26.0 and +33.5 mm);
  - 6 local → plane candidates.

  The 6 candidates hold 8 records: the report poses merge with the identical image optima. Two LFB candidates share +20.5 mm and disagree on the fold:
  - the image optimum (reflected, s = 1.32);
  - the frontal-support pose (not reflected, s = 1.06).

  The graph holds both. Sharing the depth does not make them one correspondence.
- **H20.33.043.** The graph has 16 edges:
  - NeuN favors +0.0/+0.5 mm;
  - LFB and AT favor +25.5 mm with different reflections;
  - a NeuN frontal-support pose lies at +25.5 mm.

Composing slide → local → plane → MNI along each reviewed candidate reproduces the ten archived `mapped_mni_xyz_mm` arrays to 7 × 10⁻¹⁵ mm, and `area_factor` equals s². `purpose="correspondence"` refuses all of them.

| H20.33.034 | H20.33.043 |
| --- | --- |
| ![H20.33.034](figures/transform_graph/realized_dlpfc_H20.33.034.svg) | ![H20.33.043](figures/transform_graph/realized_dlpfc_H20.33.043.svg) |

## Prospective multimodal graph

[This example](../configs/transform_graphs/prospective_donor_mri_H20.33.034_MTG.json) adds donor imaging, a slab photograph and a hypothetical MERFISH section to the same graph. It runs QNP section → reconstructed specimen → donor-native ex vivo MRI → MNI. The following stay prospective nodes and operations:

- the slab photograph constraining the block in the MRI;
- antemortem to ex vivo MRI;
- the MERFISH section to the MRI.

The MERFISH section has no block. It reaches the MRI on its own path, and the validator would refuse to align it with the QNP sections. The direct QNP → atlas mapping (`align`, `locate`, `embed`) remains as the alternative when donor imaging is unavailable.

![prospective](figures/transform_graph/prospective_donor_mri.svg)

### Realized donor-MRI runs

`map_qnp_region.py --reference donor_flair --stage graph|compose` writes a realized graph for the postmortem FLAIR route ([donor-native mapping](qnp_donor_native.md)). It records the saved inter-stain alignments, an illustrative stack embedding (assumed 5 µm spacing, hypothesis order), every native candidate as its own `placement` edge, `inherit_anchor` edges for passengers and the ANTs `register_mri_reference` edge to MNI. Every native path is exploratory; the direct atlas paths stay listed under `previous_direct_atlas_paths` so that `visualization.cli anatomy --figure compare-paths` can draw both routes of the same section in one frame. Slab photographs, antemortem-to-postmortem MRI and multimodal sections remain prospective.

## Limits

**Not implemented.** The graph does not implement joint optimization, stack reconstruction or volumetric registration. It does not select candidates.

**Fixed spacing.** For a reconstructed stack, the prescribed geometry holds in specimen space only. Relative spacing is not required to survive a later nonlinear anatomical transport.

**No morphology claim.** Known spacing does not establish the correct reconstructed curvature, and a thin-stack registration does not identify a unique volumetric deformation. Quantities derived from a deformation are not validated biological morphology.
