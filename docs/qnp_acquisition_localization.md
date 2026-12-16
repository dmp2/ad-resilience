# Acquisition-informed SEA-AD QNP localization

This review applies anatomical sampling hypotheses to saved cortical registrations from the
[`qnp-regional-workflow` implementation](https://github.com/dmp2/ad-resilience/pull/3),
at `8e150e746881df5015485cf6df6350e160d9af02`. It uses both donors' existing DLPFC trials,
the left AHRAv2 MNI ICBM 2009b symmetric convention, and MNI RAS millimetres with positive
`y` anterior. The original [DLPFC review](../results/review/qnp_dlpfc/REVIEW.txt) preserves
the registration and both withhold decisions. This analysis reuses the scores and transforms.

## Acquisition evidence

| Hypothesis | Documented procedure and evidence for these slides |
| --- | --- |
| Molecular-protocol-adjacent rostrodorsal BA9/SFG | Gabitto et al. locate **frozen** tissue for single-nucleus isolation on slab photographs, rostral to the first appearance of the corpus callosum and within rostrodorsal SFG. The dissections span pia to white matter (about 5 mm), approximately 2–3 mm across and 4 mm thick. This gives a molecular sampling rule and a hypothesis for neighboring fixed tissue. The public rule supplies no donor-specific fixed cassette, side, slab number, or direction of adjacency. [Gabitto et al. 2024, Tissue processing for single-nucleus isolations](https://pmc.ncbi.nlm.nih.gov/articles/PMC11614693/) |
| Conventional diagnostic MFG at the AC | The SEA-AD QNP manual describes fixation of non-frozen slices, modular gross blocking and paraffin histology. Its diagnostic schedule lists bilateral MFG. Latimer et al. specify nominal 4 mm coronal fixed slabs cut anterior to posterior and photographed before and after taking blocks. Webster et al. describe traditional MFG sampling on the coronal slab with the clearest anterior-commissure crossing. Their virtual 38 × 32 × 4 mm rectangle represents the study's simulated cassette, whose precise placement was drawn per specimen. Webster's 2026 Figure 6 identifies UW **A01** as right diagnostic MFG near the AC. A02 as the contralateral diagnostic counterpart is a concrete possibility given bilateral sampling and the paired SEA-AD identifiers. Its correspondence still requires a crosswalk. [SEA-AD QNP manual](https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/6a4584cb0e0018d98867f61c_sea-ad_quantitativeneuropathology_awsdocumentationtutorial_063026.pdf) · [SEA-AD dissection white paper](https://cdn.prod.website-files.com/689cfbd308fa7373b604d290/6a457f51cdf4431cae35c90b_sea-ad_dissection_mri_neuropathanalysis_methods_063026.pdf) · [Latimer et al. 2023, §§3.5 and Fig. 3](https://pub.dzne.de/record/165568/files/DZNE-2022-01708_Restricted.pdf?subformat=pdfa#page=29) · [Webster et al. 2021](https://doi.org/10.3389/fnins.2021.693242) · [Webster et al. 2026, public Fig. 6 caption](https://pubmed.ncbi.nlm.nih.gov/42182262/#figures) |
| Dedicated connectivity-guided DLPFC | Latimer's modular figure lists a named DLPFC sample in the CTE module and medial PFC in the connectivity module. The fixed-tissue SAMPLES publication distinguishes diagnostic, CTE, and neuroimaging modules. Webster 2021's image-guided MFG placements are a virtual comparison with the diagnostic approach. The sources inspected supply no separate AP, gyral, and network-target definition for the QNP A02 slides under a connectivity-guided protocol. This hypothesis has no assigned atlas interval or footprint. [Latimer et al. 2023, Fig. 3](https://pub.dzne.de/record/165568/files/DZNE-2022-01708_Restricted.pdf?subformat=pdfa#page=30) · [Webster et al. 2021](https://doi.org/10.3389/fnins.2021.693242) · [Webster et al. 2026](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1887273/abstract) |

### What A02/A2 establishes

The public manifest groups the 504 DLPFC SVS records into 295 A02/A2 files across 50
donors and 209 A01/A1 files across 35 donors. One of the 84 donors has both tokens.
Across these same donors, 46 of 49 with DLPFC A2 alone have MTG A7 alone, and all 34
with DLPFC A1 alone have MTG A6 alone. Both study donors share the exact regional pattern
DLPFC A2, MTG A7, HIP–MEC A12 and V1C–ESOC A9. H20.33.034 uses A02 on NeuN and A2
on the other five DLPFC slides. H20.33.043 uses A2 on all six. The pattern is strong
evidence for a standardized identifier or sampling slot. It cannot distinguish the
physical parent cassette, side, module or slab in these two cases. The 2026 QNP
workbook labels the data DFC and carries no slide-to-cassette crosswalk. [Manifest
counts](../results/review/qnp_dlpfc/acquisition_localization/manifest_token_counts.csv) ·
[Exact donor filenames](../results/review/qnp_dlpfc/acquisition_localization/donor_slide_names.csv)

The HALO exports are laminar annotations. The QNP manual describes propagation from
NeuN across serial sections. Thus corresponding annotation outlines are evidence of the
analysis linkage, with dependence on the NeuN reference. The tissue-outline alignment
provides additional evidence for a shared local block. H20.33.034 has an LFB–NeuN tissue/
white-matter Dice of 0.943/0.877. For H20.33.043 the LFB–NeuN values are 0.871/0.717, and
AT–NeuN gives 0.962/0.752 even though the AT ribbon Dice after alignment is only 0.107.
The verified native NeuN ribbons supply the anatomical diagnostics for both donors. LFB
has no HALO layer export. GHAP is not used in this comparison. The shared token and
outline similarity support comparing the stains as sections of a likely common block.
Section sequence, spacing, remounting and tissue loss remain unverified. The reported
25 mm atlas-depth disagreement in H20.33.043 would exceed the native thickness of one
nominal 4 mm parent slab by a wide margin. It should not be read as measured section spacing.
[QNP documentation](https://brain-map.org/consortia/sea-ad/our-data) ·
[Archived native and inter-stain QC](../results/review/qnp_dlpfc/REVIEW.txt)

## AHRAv2 landmarks and conditional domains

The gyral and Brodmann annotations share a 0.5 mm voxel grid and affine. Label 223
(corpus callosum) occupies coronal voxel centres from **−45.5 to +35.0 mm** in both
volumes. On the exact midline it reaches **+34.0 mm**. The molecular rule uses the
whole-label anterior voxel face at **+35.25 mm**, with the midline reported as a
sensitivity check. Label 222 (anterior commissure) spans **−7.0 to +6.5 mm** when the
lateral extent is included. Its midline centres span **+2.0 to +3.5 mm**, with
centroid `(0, +2.72, −4.80)` mm. The largest midline crossings tie at **+2.5 and
+3.0 mm**. The full label's y centroid (+0.79 mm) reflects its lateral arms.

| Left atlas territory | Occupied y centres, mm |
| --- | --- |
| MFG (5) | −8.5 to +65.5 |
| SFG (4) | −15.5 to +73.0 |
| BA8 (516–518) | +13.0 to +53.5 |
| BA9 (520–521) | +24.5 to +73.0 |
| BA9/46 (523–524) | +25.0 to +53.5 |
| BA46 (525–527) | +30.5 to +65.5 |
| BA9 within SFG | +36.5 to +73.0 |

Ranges summarize the extreme occupied centres. Individual label support and area by
plane are in the [atlas JSON](../results/review/qnp_dlpfc/acquisition_localization/atlas_landmarks_and_domains.json)
and [AP profiles](../results/review/qnp_dlpfc/acquisition_localization/ap_support.csv).
Atlas labels 514, 519 and 522 are terminology parents without left Brodmann voxels.
The broad atlas BA9 intersection is a cortical envelope for the molecular rule. It
does not encode an individual 2–3 mm punch. The two conditional masks in the [NIfTI footprint](../results/review/qnp_dlpfc/acquisition_localization/conditional_left_sampling_footprints.nii.gz)
represent cortex. Their white-matter extent and punch or scalpel boundary require the
gross footprint or a traced photograph.

- **Molecular** uses SFG intersected with BA9 and the region strictly anterior to the
  callosal edge, with occupied voxel faces from **+36.25 to +73.25 mm**. The sources
  give no slab index. If the molecular sample came from the first wholly anterior
  slab, the unknown phase places the union of possible 4 mm sections in
  **+35.25 to +43.25 mm** before intersecting the tissue mask. An explicitly hypothetical
  immediately posterior fixed neighbor could lie in **+31.25 to +39.25 mm** before
  applying any cortical constraint. The adjacency case assumes the same parallel
  cutting series and has no donor confirmation.
- **Diagnostic** uses the MFG footprint on any nominal coronal 4 mm slab containing
  either peak midline AC crossing. For landmark `a`, a slab `[a − δ, a − δ + h]`,
  `δ ∈ [0,h)`, covers up to one slab thickness on either side as phase varies. The
  union for both peak planes is approximately **−1.5 to +7.0 mm**. Using every occupied
  midline AC plane gives **−2.0 to +7.5 mm**. These are phase envelopes, not estimates of
  biological variation. BA9 is not required for diagnostic MFG.

Cutting phase is the position of the landmark within a slab. Slab identity is which slab
was selected. A donor's slab normal and the histology cut face determine orientation,
including an oblique face and whether the slide is mounted in the reverse direction.
These are distinct from donor anatomy, fixation effects, and deformation into a
population template. In general, applying a gross landmark rule in the donor and
transporting the resulting tissue is different from applying that rule to the template.
Webster 2021 found the largest MFG discrepancies in its virtual assessment, with
placement differences across sampled ROIs reaching 20 mm. That observation supports
carrying anatomical uncertainty and supplies no numeric expansion for these donors.
Webster 2026's SAMPLES represents a normative fixed-tissue protocol in its own template
geometry. A corresponding SAMPLES label could clarify the rule and its intended
footprint. Its coordinates would still require a template-space correspondence and
a specimen-level link. [Webster et al. 2021](https://doi.org/10.3389/fnins.2021.693242) ·
[Webster et al. 2026](https://www.frontiersin.org/journals/neuroscience/articles/10.3389/fnins.2026.1887273/abstract)

## Candidate reassessment

The scores are the archived full-particle, full-atlas varifold scores. Frontal-support
poses were found using MFG/SFG support and were then scored against the full atlas.
Pial distances use the verified NeuN ribbon, with exposed and sulcal subsets defined
in the common NeuN frame. The gray–white check takes each stain's local-frame
membership boundary to the nearest template gray–white boundary. A short distance
can belong to a different fold. These diagnostics remain separate from specimen
provenance. Atlas ribbon percentages use the same NeuN points under all candidate
poses. The detailed [candidate table](../results/review/qnp_dlpfc/acquisition_localization/candidate_comparison.csv)
and [pairwise comparison](../results/review/qnp_dlpfc/acquisition_localization/common_neun_pose_agreement.csv)
record the transforms' orientation, scale, AP differences and median displacements.

### H20.33.034

| Saved candidate | Score | Scale, reflection | MFG / SFG | BA8 / BA9 / BA9–46 / BA46 | Pia exposed/sulcal, gray–white (mm) | Protocol assessment |
| --- | ---: | --- | --- | --- | --- | --- |
| +20.5 image NeuN / LFB | .1656 / .1448 | 1.38 / 1.32, yes | 6–7% / 0% | 6–7% / 0 / 0 / 0 | 6.3–7.1 / 2.5–2.8, 0.5–1.0 | Outside both AP envelopes, weak MFG landing |
| +20.5 frontal LFB | .1640 | 1.06, no | 87% / 0% | 57% / 0 / 0 / 0 | 4.7 / 1.4, 1.0 | Good local MFG alternative, 13.5 mm rostral to the diagnostic envelope |
| +26.0 frontal NeuN / LFB | .2035 / .1851 | 0.99 / 0.98, yes | 75–76% / 8–10% | 84–85% / 0 / 0 / 0 | 2.9–3.0 / 8.9, 0.5–1.0 | BA8-dominant alternative, weak sulcal fit, outside both AP envelopes |
| +33.5 image LFB near-tie | .1479 | 1.39, yes | 60% / 0% | 0 / 13% / 26% / 20% | 3.2 / 2.5, 1.0 | 1.75 mm caudal to the whole-callosum anterior edge. AP would fit the hypothetical posterior neighbor, with no mapped BA9 within SFG |

NeuN and LFB agree on the image optimum to 0.7 mm median displacement of the same
ribbon points. They agree to 0.2 mm at +26.0 under frontal support. The two LFB
orientations at +20.5 move the same points by 27.4 mm median. The +33.5 alternative
is within the archived full-resolution score tolerance and fits a different cortical
position. Neither the same-depth alternative nor the nearly tied image score
establishes a unique protocol-concordant pose.

### H20.33.043

| Saved candidate | Score | Scale, reflection | MFG / SFG | BA8 / BA9 / BA9–46 / BA46 | Pia exposed/sulcal, gray–white (mm) | Protocol assessment |
| --- | ---: | --- | --- | --- | --- | --- |
| +0.5 image NeuN | .1706 | 1.06, no | 45% / 0% | 0 / 0 / 0 / 0 | 3.8 / 7.1, 1.0 | Inside the diagnostic AP envelope, partial MFG fit |
| +25.5 image LFB | .1593 | 1.35, yes | 71% / 0% | 58% / 2% / 11% / 0 | 1.8 / 7.0, 0.7 | Frontal geometry, 18.5 mm rostral to diagnostic envelope, caudal to molecular rule |
| +25.5 image AT | .1771 | 1.50, no | 77% / 8% | 78% / 0 / 1% / 0 | 1.4 / 6.7, 0.7 | Same AP limits as LFB, scale at upper bound |
| +25.5 frontal NeuN | .3246 | 1.25, no | 69% / 3% | 73% / 0 / <1% / 0 | 3.8 / 6.6, 1.1 | Same AP limits as LFB, weak full-atlas image fit |

The +0.5 NeuN candidate is compatible with the conventional diagnostic AP rule.
The absence of BA9 is expected to be possible there and carries no penalty. Its
sulcal mismatch and modest MFG coverage leave it provisional. At +25.5, LFB and AT
move identical NeuN ribbon points apart by 16.6 mm median. The frontal-support NeuN
pose is closer to AT (2.2 mm) and scores substantially worse than the image-only
NeuN optimum. This is orientation and correspondence uncertainty in addition to
depth uncertainty. The full-particle comparison for this donor covers the archived
eight tested planes.

Assuming both A2 specimens follow the same diagnostic rule, only the +0.5 NeuN
candidate in these archives passes the narrow reference-space AP check. The 034
archive supplies no such candidate, and its archived planes therefore provide no
confirmation of that shared protocol. The left-atlas molecular rule accepts none of
the saved candidates as placed. Both donor transformations remain independent and
both common references remain withheld.

## Review files and minimum additional evidence

- [Sagittal overview](../results/review/qnp_dlpfc/acquisition_localization/sagittal.png) shows the midline landmarks, AP candidates and projections of the two conditional cortical footprints.
- [H20.33.034 coronal montage](../results/review/qnp_dlpfc/acquisition_localization/H20.33.034_coronal.png) and [H20.33.043 coronal montage](../results/review/qnp_dlpfc/acquisition_localization/H20.33.043_coronal.png) show the transformed tissue outline, gray–white contour, NeuN pial points and image border.
- [Localized 3D overview](../results/review/qnp_dlpfc/acquisition_localization/sampling_domains_3d.png) shows the footprints, commissures and selected archived borders. [Reassessment driver](../results/review/qnp_dlpfc/acquisition_localization/reassess.py) calls the regional visualization and QC functions on the frozen archive.

The minimum decisive record is the cassette or gross block key for the two A02/A2
series, the named module or dissection rule, hemisphere, and assigned parent slab.
A labeled slab photo with the punch outline and an AC or callosal reference view would
anchor the physical location. The sampled face and serial section order would resolve
whether the residual orientation disagreement can arise from mounting or sectioning.
For the molecular-adjacency hypothesis the needed entry links each frozen molecular
sample and each fixed cassette to their parent slabs. A matching normative UW label
would supplement that record. No private atlas access was required.

For HIP–MEC and V1C, first document the modality-specific gross procedure and link slide
stems to the donor's block, side and cut face. Measure each verified landmark on the
applicable atlas labels, carry explicit phase and slab hypotheses, and compare saved
maps in the common stain frame. Keep protocol correspondence, local stain alignment and
donor-to-template fit as separate evidence.
