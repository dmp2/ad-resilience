# Hippocampal QNP pull request review

## Transferable PR description

**Title** — Add reviewed hippocampal QNP-to-AHRAv2 mapping for two SEA-AD donors

**Scientific contribution.** This adds a reproducible A12 mapping study in two donors and four hemispheres. It retains native tissue coordinates, applies the two established slide-specific HALO corrections once, and uses joint image-varifold compression of per-section RGB optical-density features. The preferred comparisons use observed positive formation and EC support, a hemisphere-consistent orientation branch, and calibrated coronal search. Reviewed multistain compositions exist for three hemispheres. H20.33.043-R remains unresolved.

**Implementation.** Includes A12 acquisition and crop audit, Brodmann label projections and context, staged independent search and native fits, reviewed reference decisions, whole-section passenger export, native-coordinate and inverse checks, and oblique/lateral QC on the same saved transforms. The Stage 4 display correction is covered by asymmetric landmark and texture/perimeter tests. The small review JSON inputs fix the historical decisions for replay. The archived alternatives include appearance-only registrations, exploratory supervised fits, and nonlinear endpoints that were unsuitable for reference use.

**Validation.** The regression baseline covers MTG reports, gates and pose scores for H20.33.034 and H20.33.043, plus hippocampal geometry, particle mass, native xIV terms, coordinate composition, and saved decisions. The baseline index records 167 archived reports and profiles with relative paths and SHA-256 hashes. Stage 4 checked 24 section crops, 156 physical particle grids, 99 HALO transport archives and 30 outline compositions. The final 3D replay preserved exact sampled perimeters for all 22 principal views. In the isolated review tree, 132 project tests and 26 native tests passed. All 167 indexed artifacts retained their hashes, and the 11 included decisions exactly match the saved JSON values.

**Limitations.** The coronal coordinate is approximate block localization in a population atlas. The source release supplies no verified serial spacing or cutting tilt. The atlas lacks independent CA, DG and subiculum masks. TEC-to-BA35 correspondence is approximate. Matched rigid endpoints often scored worse than their scan starts. The two rejected nonlinear AT fits had millimeter-scale inverse discrepancies. No valid shared map is claimed for 043-R.

**Reproduction and QC.** [Workflow entry point](qnp_hippocampus.md) · [Stage 4 coordinate and anatomical audit](qnp_hippocampus_stage4.md) · [Baseline index](archive/section_mapping/qnp_regional_baseline.json)

| Review question | Representative artifact in project storage |
| --- | --- |
| Is the native orientation traceable? | [GFAP controlled contour comparison](../results/qc/qnp/hippocampus/stage4/GFAP_coordinate_root_cause.png) |
| Do independent and common positions make sense? | [034-L multistain oblique and lateral views](../results/qc/qnp/hippocampus/stage4/3d/H20.33.034_L_stage3_multistain.png) |
| Is formation and EC context visible independently of fitting support? | [043-L AT template and coronal QC](../results/qc/qnp/hippocampus/stage4/3d/H20.33.043_L_AT_stage_3_scan_reference_-15.png) |
| Why was 043-R withheld? | [043-R depth and scale profiles](../results/qc/qnp/hippocampus/stage4/mapping_2d/H20.33.043_R/depth_and_scale.png) |

## Base and patch boundary

The intended base is `origin/main` at `28e2b3a38bd953706ed55596c81bed731621c1f8`. The remote default and `refs/heads/main` agree. PR #1 already merged `section-mapping-checkpoint` (`7202fb14`), so starting from the checkpoint branch would obscure the effective base. At review start, the active branch was `main` at the same commit, with 24 tracked change entries and many untracked files across Allen registration, SEA-AD analyses and visualization. The superproject tracking refs did not contain the hippocampal sources.

The scoped patch was assembled against the base in a private temporary checkout. Use separate review units for native runtime changes and hippocampal science. The active index, branch and unrelated work are outside both units.

| Review unit | Include |
| --- | --- |
| Shared runtime prerequisite | Exact vendor release plus named deformation stages, optional supervision/censoring, adapter and configuration, and trajectory/replay support. The shared working driver also contains MTG baseline configurations and existing native QC. Review it as a prerequisite so reviewers can distinguish shared numerical changes from the hippocampal study. |
| Hippocampal contribution | Hippocampal preparation, crosswalk, historical Stage 1–4 scripts and records, decision configurations, regression summary, tests, and small shared hooks for RGB backgrounds, CUDA joint compression, orientation seed grids and the MTG outline primitive. |
| Regional refactor | A later project PR based on the accepted hippocampal scope and runtime. The architecture proposal is [separate](qnp_regional_registration_plan.md). |

Exclude Allen/Nissl/EM-LDDMM experiments, unrelated R and spatial transcriptomic analyses, broad visualization edits, local logs, raw data, checkpoints, figures and standalone generated archives. The working-tree shared `project_config.yaml` changes included in the runtime patch are the QNP runtime and MTG fit records. Shared native high/low-field driver edits accompany the pinned API migration. They require review by its users because the hippocampal call sites borrow its helpers. The two legacy HIP rotation records in `src/seaad/qnp/montage.py` are the same records used by preparation and the audit. The scoped montage diff contains the two rotation records and their display hook. The separate individual-slide export stays outside the patch. Raw, derivative and figure paths remain local and Git-ignored.

### Published native runtime

The native branch `dmp2:qnp-multi-term-varifold` publishes `049e56218d2a49d4625427479fd2447839b5dcbc`, with the exact nine-file delta used in the reviewed experiments. A clean HTTPS clone matched the reviewed patch byte for byte. The project gitlink, configured submodule URL and `configs/xiv-lddmm-upstream-commit.txt` point to the same published revision. [Native draft PR](https://github.com/bcharlier/xIV-LDDMM-Particle/pull/3)

The local project review packet separates the shared runtime integration and the hippocampal scientific contribution into two patch layers. The project branch, commits, push and hosted PR require separate approval.
