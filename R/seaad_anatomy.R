# ---------------------------------------------------------------------------------------------------
# Notebook 08: anatomical and cellular substrates of cognitive resilience.
#
# Measurement assembly, anatomical correspondence, morphological representations and the small set of
# estimators used by R/notebooks/08s_seaad_anatomical_supplement.qmd (computational record) and
# R/notebooks/08_seaad_anatomical_resilience.qmd (main report).
#
# Conventions
#   * Every data-dependent transformation has a fit / apply pair (an_*_fit(), an_*_apply()) so that it can
#     be estimated in training donors and applied to held-out donors, or to new donors when the pending
#     project imaging arrives. The MRI reader accepts any long table with the same columns.
#   * Measurement names keep the release's meaning: "NeuN-positive cell profile area" is a 2-D segmented
#     NeuN+ object area (cytoplasm + nucleus), not soma volume; "nucleus area" is the mean 2-D area of every
#     hematoxylin-positive nucleus (all cell classes); densities are 2-D profile counts per section area.
#   * Postmortem MRI volumes are released for ONE hemisphere per donor, in cm3 (mL). There is no
#     intracranial volume. Notebook 07's `mri_volume_mm3` column (left + right) is therefore NA in every
#     row and its unit label is wrong; notebook 08 rebuilds the MRI table from the release.
#   * Builds on R/seaad_resilience.R (rs_*) and R/seaad_molecular.R (mr_*), which are reused unchanged.
# ---------------------------------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(tibble); library(dplyr); library(tidyr); library(purrr); library(stringr); library(readxl)
})

AN_SEED <- 20261204
AN_B_BOOT <- 2000
AN_SUBCORTICAL <- c("Thalamus Proper", "Caudate", "Putamen", "Pallidum", "Hippocampus", "Amygdala", "Accumbens Area")
AN_NEUN_FLOOR <- c("H21.33.020", "H20.33.028")   # notebook 05: near-zero NeuN immunoreactivity in every core ROI (both SA)
AN_CORE_REGIONS <- c("DFC", "HIP", "MEC", "MTG", "STG", "V1C")
AN_HIP_SUBFIELDS <- c("CA1", "CA2", "CA3", "CA4", "DG", "Sub", "EC", "TEC")

an_paths <- function(root) {
  list(out_dir = file.path(root, "data", "derivatives", "sea-ad", "anatomical_resilience"),
       frozen_dir = file.path(root, "results", "frozen"),
       nb06_dir = file.path(root, "data", "derivatives", "sea-ad", "resilience"),
       nb07_dir = file.path(root, "data", "derivatives", "sea-ad", "molecular_resilience"))
}

an_snake <- function(x) str_remove_all(str_replace_all(str_to_lower(x), "[^a-z0-9]+", "_"), "^_|_$")

# --- macroscopic anatomy: postmortem MRI volumetrics ----------------------------------------------------

#' Long MRI table from the released workbook: one row per donor x released label. Columns: donor_id,
#' hemisphere, provider_label, label, tissue, structure, key, volume_cm3, log_volume. Stops unless every
#' donor has exactly one hemisphere (the structure of the current release).
an_mri_long <- function(path) {
  m <- read_excel(path, guess_max = 1e5)
  stopifnot("one row per donor in the MRI release" = !anyDuplicated(m$`Donor ID`))
  long <- m %>% rename(donor_id = `Donor ID`) %>%
    mutate(across(-donor_id, ~ suppressWarnings(as.numeric(.x)))) %>%
    pivot_longer(-donor_id, names_to = "provider_label", values_to = "volume_cm3") %>%
    filter(!is.na(volume_cm3)) %>%
    mutate(hemisphere = str_extract(provider_label, "^(Left|Right)"),
           label = str_remove(str_remove(provider_label, "^(Left|Right) "), " Volume$"),
           tissue = case_when(label == "Hemisphere Cortex" ~ "hemisphere_cortex",
                              label == "Hemisphere Cortical White Matter" ~ "hemisphere_cerebral_wm",
                              label %in% AN_SUBCORTICAL ~ "subcortical_gm",
                              str_detect(label, " Cortex$") ~ "cortical_parcel",
                              str_detect(label, " White Matter$") ~ "wm_parcel"),
           structure = str_remove(label, " (Cortex|White Matter)$"),
           key = case_when(tissue == "hemisphere_cortex" ~ "tot_cortex",
                           tissue == "hemisphere_cerebral_wm" ~ "tot_cerebral_wm",
                           tissue == "subcortical_gm" ~ paste0("sub_", an_snake(structure)),
                           tissue == "cortical_parcel" ~ paste0("ctx_", an_snake(structure)),
                           tissue == "wm_parcel" ~ paste0("wm_", an_snake(structure))),
           log_volume = if_else(volume_cm3 > 0, log(volume_cm3), NA_real_))
  hemi <- long %>% distinct(donor_id, hemisphere)
  stopifnot("every label is classified" = !anyNA(long$tissue),
            "exactly one hemisphere per donor" = !anyDuplicated(hemi$donor_id),
            "one value per donor x key" = !anyDuplicated(long[c("donor_id", "key")]))
  # robust outlier flag within label (log scale): |median-centred / (1.4826 MAD)| > 4
  # A released volume of exactly 0 is a segmentation failure: log volume NA, flagged.
  long %>% group_by(key) %>%
    mutate(robust_z = (log_volume - median(log_volume, na.rm = TRUE)) / (1.4826 * mad(log_volume, constant = 1, na.rm = TRUE)),
           qc_flag = is.na(log_volume) | abs(robust_z) > 4) %>% ungroup()
}

#' Lobe / system membership of the released cortical parcels and subcortical labels (Desikan-Killiany
#' lobes; anatomical descriptors only, no functional claim).
AN_LOBES <- tribble(
  ~structure, ~lobe,
  "Superior Frontal", "frontal", "Rostral Middle Frontal", "frontal", "Caudal Middle Frontal", "frontal",
  "Parsopercularis", "frontal", "Parstriangularis", "frontal", "Parsorbitalis", "frontal",
  "Lateral Orbitofrontal", "frontal", "Medial Orbitofrontal", "frontal", "Precentral", "frontal",
  "Paracentral", "frontal", "Frontal Pole", "frontal",
  "Rostral Anterior Cingulate", "cingulate", "Caudal Anterior Cingulate", "cingulate",
  "Posterior Cingulate", "cingulate", "Isthmus Cingulate", "cingulate",
  "Superior Temporal", "lateral temporal", "Middle Temporal", "lateral temporal", "Inferior Temporal", "lateral temporal",
  "Transverse Temporal", "lateral temporal", "Temporal Pole", "lateral temporal",
  "Entorhinal", "medial temporal", "Parahippocampal", "medial temporal", "Fusiform", "ventral temporal",
  "Superior Parietal", "parietal", "Inferior Parietal", "parietal", "Supramarginal", "parietal",
  "Postcentral", "parietal", "Precuneus", "parietal",
  "Lateral Occipital", "occipital", "Cuneus", "occipital", "Lingual", "occipital", "Pericalcarine", "occipital",
  "Insula", "insula",
  "Hippocampus", "medial temporal", "Amygdala", "medial temporal",
  "Thalamus Proper", "subcortical", "Caudate", "subcortical", "Putamen", "subcortical", "Pallidum", "subcortical",
  "Accumbens Area", "subcortical"
)

#' One row per MRI key: label, tissue class, lobe, parent in the label hierarchy, membership of the fixed
#' grey-matter profile set (33 cortical parcels + 7 subcortical grey-matter labels; disjoint labels).
an_mri_dictionary <- function(long) {
  long %>% distinct(key, label, tissue, structure) %>%
    left_join(AN_LOBES, by = "structure") %>%
    mutate(lobe = case_when(tissue %in% c("hemisphere_cortex", "hemisphere_cerebral_wm") ~ "hemisphere total", TRUE ~ lobe),
           parent = case_when(tissue == "cortical_parcel" ~ "tot_cortex", tissue == "wm_parcel" ~ "tot_cerebral_wm",
                              TRUE ~ "sampled cerebral hemisphere"),
           profile_set = tissue %in% c("cortical_parcel", "subcortical_gm"),
           nomenclature = case_when(
             tissue == "cortical_parcel" ~ "Desikan-Killiany cortical parcel (FreeSurfer aparc naming; banks of STS not released)",
             tissue == "wm_parcel" ~ "juxtacortical white matter under the parcel (FreeSurfer wmparc naming)",
             tissue == "subcortical_gm" ~ "FreeSurfer aseg subcortical label",
             TRUE ~ "FreeSurfer hemisphere summary"),
           unit = "cm3 (mL; inferred from magnitude - release states no unit)",
           display = case_when(tissue == "cortical_parcel" ~ structure, tissue == "subcortical_gm" ~ structure,
                               tissue == "wm_parcel" ~ paste(structure, "WM"), key == "tot_cortex" ~ "Hemisphere cortex",
                               key == "tot_cerebral_wm" ~ "Hemisphere cerebral WM")) %>%
    arrange(factor(tissue, c("hemisphere_cortex", "hemisphere_cerebral_wm", "subcortical_gm", "cortical_parcel", "wm_parcel")), lobe, structure)
}

#' Donor-level global anatomical magnitudes (one row per donor in `donors`):
#'   brain_weight_g           provider fresh brain weight at removal (whole brain, g)
#'   cerebral_hemisphere_cm3  hemisphere cortex + hemisphere cerebral WM + 7 subcortical grey labels
#'                            (disjoint labels of the one imaged hemisphere; excludes ventricles, CSF,
#'                            cerebellum, brainstem, ventral diencephalon) - NOT total brain volume
#'   cortex_hemisphere_cm3, cerebral_wm_hemisphere_cm3, subcortical_gm_cm3
#'   mri_hemisphere           which hemisphere was released
an_global_magnitude <- function(long, donors, brain_weight) {
  w <- long %>% group_by(donor_id, hemisphere) %>%
    summarise(cortex_hemisphere_cm3 = sum(volume_cm3[key == "tot_cortex"]),
              cerebral_wm_hemisphere_cm3 = sum(volume_cm3[key == "tot_cerebral_wm"]),
              subcortical_gm_cm3 = sum(volume_cm3[tissue == "subcortical_gm"]),
              cortical_parcel_sum_cm3 = sum(volume_cm3[tissue == "cortical_parcel"]),
              n_labels = n(), .groups = "drop") %>%
    mutate(cerebral_hemisphere_cm3 = cortex_hemisphere_cm3 + cerebral_wm_hemisphere_cm3 + subcortical_gm_cm3)
  donors %>% select(donor_id) %>%
    left_join(brain_weight, by = "donor_id") %>%
    left_join(w %>% rename(mri_hemisphere = hemisphere), by = "donor_id")
}

#' Wide donor x key matrix of natural-log volumes (NA where not released).
an_mri_matrix <- function(long, ids, keys) {
  w <- long %>% filter(donor_id %in% ids, key %in% keys) %>% select(donor_id, key, log_volume) %>%
    pivot_wider(names_from = key, values_from = log_volume)
  m <- matrix(NA_real_, length(ids), length(keys), dimnames = list(ids, keys))
  mm <- as.matrix(w[, -1, drop = FALSE]); rownames(mm) <- w$donor_id
  ii <- intersect(ids, rownames(mm)); kk <- intersect(keys, colnames(mm))
  m[ii, kk] <- mm[ii, kk, drop = FALSE]
  m
}

# --- microscopic anatomy: QNP morphometry ------------------------------------------------------------

AN_MICRO_COLS <- c(neun_density = "number of NeuN positive cells per area",
                   neun_cell_area = "average NeuN positive cell area",
                   nuclei_density = "number of Hematoxylin positive nuclei per area",
                   nucleus_area = "average Hematoxylin positive nucleus area",
                   neun_pct_area = "percent NeuN positive area")

#' Dictionary of microscopic measures (release terminology preserved).
an_micro_dictionary <- function() {
  tribble(
    ~measure, ~release_column, ~term, ~unit_analysis, ~scale_factor, ~kind, ~favourable_direction,
    "neun_density", AN_MICRO_COLS[["neun_density"]], "NeuN-positive cell profile density", "profiles per mm2 of 5-um section", 1e6,
      "neuronal integrity (2-D density; not absolute neuron number)", "higher = more NeuN+ profiles per section area (direction of preservation not identified)",
    "neun_cell_area", AN_MICRO_COLS[["neun_cell_area"]], "mean NeuN-positive cell profile area", "um2 (2-D segmented NeuN+ object)", 1,
      "cellular morphology (NeuN+ object profile; not soma volume)", "neutral (signed; larger is not assumed favourable)",
    "nuclei_density", AN_MICRO_COLS[["nuclei_density"]], "hematoxylin-positive nucleus density (all cells)", "nuclei per mm2 of 5-um section", 1e6,
      "tissue cellularity (2-D density)", "neutral",
    "nucleus_area", AN_MICRO_COLS[["nucleus_area"]], "mean hematoxylin-positive nucleus area (all cells)", "um2", 1,
      "cellular morphology (all-cell nuclear profile)", "neutral",
    "neun_pct_area", AN_MICRO_COLS[["neun_pct_area"]], "NeuN-positive area fraction", "% of analysed area", 1,
      "neuronal immunoreactive area (not density)", "neutral",
    "layer_area_share", "NeuN area analyzed_Layer* / _Grey matter (deprecated MTG tab)", "cortical layer share of analysed grey-matter section area", "fraction", 1,
      "laminar geometry proxy of one sampled section (not thickness)", "neutral"
  )
}

#' Long microscopic table: donor x region x compartment x hemisphere x measure.
#'   grain "grey matter"  multi-region sheet (hemisphere not released)
#'   grain "subfield"     Hip-MEC sheet compartments (CA1-4, DG, Sub, EC inside HIP sections; TEC in the MEC block), L/R
#'   grain "layer"        MTG and DFC sheets, cortical layers (hemisphere not released)
#'   grain "layer share"  MTG layer share of analysed section area (deprecated Gabitto tab, NeuN slide)
#' `value` is on the analysis scale: log10(raw x scale_factor) for densities and areas (offset = half the
#' smallest positive value of that measure x grain, zero only for the NeuN floor); identity for shares.
an_micro_long <- function(qnp_path) {
  dict <- an_micro_dictionary()
  rd <- function(sheet) suppressMessages(read_excel(qnp_path, sheet = sheet, guess_max = 1e5)) %>% rename(any_of(AN_MICRO_COLS))
  keep <- function(d) d %>% select(donor_id, region, compartment, hemisphere, grain, source, any_of(names(AN_MICRO_COLS)))
  gm <- rd("Travaglini 2026 (multi-region)") %>%
    mutate(donor_id = `Donor ID`, region = `brain region`, compartment = "Grey matter", hemisphere = "not released",
           grain = "grey matter", source = "Travaglini 2026 (multi-region)") %>% keep()
  hm <- rd("Hip-MEC") %>% filter(`analysis region` != "Grey matter") %>%
    mutate(donor_id = `Donor ID`, region = `brain region`, compartment = str_remove(`analysis region`, "-[LR]$"),
           hemisphere = recode(str_extract(`analysis region`, "[LR]$"), L = "Left", R = "Right"),
           grain = "subfield", source = "Hip-MEC") %>% keep()
  lay <- map_dfr(c("MTG", "DFC"), function(s) rd(s) %>% filter(str_detect(`analysis region`, "^Layer")) %>%
    mutate(donor_id = `Donor ID`, region = `brain region`, compartment = `analysis region`, hemisphere = "not released",
           grain = "layer", source = s) %>% keep())
  g <- suppressMessages(read_excel(qnp_path, sheet = "Gabitto 2024 (deprecated; MTG)", guess_max = 1e5))
  la <- map_dfr(c("Layer1", "Layer2", "Layer3", "Layer4", "Layer5-6"), function(l)
    tibble(donor_id = g$`Donor ID`, region = "MTG", compartment = l, hemisphere = "not released", grain = "layer share",
           source = "Gabitto 2024 (deprecated; MTG)", measure = "layer_area_share",
           raw = g[[paste0("NeuN area analyzed_", l)]] / g[["NeuN area analyzed_Grey matter"]]))
  long <- bind_rows(gm, hm, lay) %>%
    pivot_longer(any_of(names(AN_MICRO_COLS)), names_to = "measure", values_to = "raw") %>%
    filter(!is.na(raw)) %>% bind_rows(la %>% filter(!is.na(raw))) %>%
    left_join(dict %>% select(measure, scale_factor, unit_analysis), by = "measure") %>%
    mutate(raw_scaled = raw * scale_factor) %>%
    group_by(measure, grain) %>%
    mutate(log_offset = if (measure[1] == "layer_area_share") 0 else if (any(raw_scaled <= 0)) min(raw_scaled[raw_scaled > 0]) / 2 else 0,
           value = if (measure[1] == "layer_area_share") raw_scaled else log10(raw_scaled + log_offset)) %>%
    ungroup() %>%
    group_by(measure, grain, region, compartment) %>%
    mutate(robust_z = (value - median(value)) / (1.4826 * mad(value, constant = 1)),
           qc_flag = is.finite(robust_z) & abs(robust_z) > 4,
           neun_floor_donor = donor_id %in% AN_NEUN_FLOOR) %>% ungroup()
  stopifnot("one value per donor x region x compartment x hemisphere x measure" =
              !anyDuplicated(long[c("donor_id", "region", "compartment", "hemisphere", "measure", "grain")]))
  long
}

#' Wide donor x feature matrix of microscopic measures at the grey-matter grain: columns "<region>|<measure>".
an_micro_wide <- function(micro, ids) {
  w <- micro %>% filter(grain == "grey matter") %>% transmute(donor_id, f = paste(region, measure, sep = "|"), value) %>%
    pivot_wider(names_from = f, values_from = value)
  w <- tibble(donor_id = ids) %>% left_join(w, by = "donor_id")
  m <- as.matrix(w[, -1]); rownames(m) <- w$donor_id; m
}

# --- anatomical correspondence -------------------------------------------------------------------------

AN_LEVELS <- c("close" = "1 closely corresponding region", "parent-child" = "2 parent-child (one measurement covers a larger structure)",
               "partial" = "3 partial anatomical overlap", "related" = "4 related functional system (not a direct anatomical match)",
               "unsupported" = "5 unsupported (no direct regional comparison)")

#' ROI crosswalk across MRI labels, QNP regions / compartments, snRNA-seq regions and cognitive systems.
#' Written from the release documentation (QNP brain-region vocabulary, Desikan-Killiany labels); the
#' level states what a direct comparison can claim.
an_correspondence <- function() {
  tribble(
    ~qnp_region, ~qnp_grain, ~histology_hemisphere, ~mri_key, ~snrna, ~cognitive_system, ~level, ~note,
    "HIP", "grey matter (section aggregate)", "not released", "sub_hippocampus", "HIP (AD-spectrum subset; Sub-CA1, CA2-4, DG)", "memory",
      "parent-child", "QNP samples one coronal hippocampal section; aseg hippocampus is the whole structure. The HIP grey-matter aggregate also contains the EC compartment of that section (undocumented weighting).",
    "HIP", "subfields CA1, CA2, CA3, CA4, DG, Sub (L/R)", "Left / Right", "sub_hippocampus", "Sub-CA1, CA2-4, DG taxonomies (not compartments)", "memory",
      "parent-child", "subfield of one section vs the whole hippocampus; the hemisphere can be matched to the imaged hemisphere (ipsilateral) or not (contralateral).",
    "HIP", "EC compartment of the HIP section (L/R)", "Left / Right", "ctx_entorhinal", "MEC, LEC (EC IT taxonomy)", "memory",
      "partial", "entorhinal tissue at the hippocampal-body level vs the whole Desikan-Killiany entorhinal label.",
    "MEC", "grey matter (MEC block)", "not released", "ctx_entorhinal", "MEC (EC IT)", "memory",
      "partial", "MEC block vs whole entorhinal label (medial + lateral). LEC QNP is not released.",
    "MEC", "TEC compartment (L/R)", "Left / Right", "ctx_entorhinal", "none (no TEC taxonomy)", "memory",
      "partial", "QNP 'TEC' is an annotation inside the MEC block; anatomically defined transentorhinal cortex straddles the entorhinal, perirhinal and fusiform labels (no perirhinal label released). Treated as partial overlap with entorhinal only.",
    "MTG", "grey matter, layers 1-6", "not released", "ctx_middle_temporal", "MTG (L2/3 IT, Sst, Pvalb)", "language; memory (temporal association)",
      "close", "one MTG block within the Desikan-Killiany middle temporal gyrus label.",
    "STG", "grey matter", "not released", "ctx_superior_temporal", "STG (L2/3 IT in the neuronal release)", "language",
      "close", "one STG block within the superior temporal label (transverse temporal / planum temporale separate).",
    "DFC", "grey matter, layers 1-6", "not released", "ctx_rostral_middle_frontal", "DFC", "executive",
      "partial", "Brodmann area 9 block. A9 spans the dorsolateral superior frontal and the rostral middle frontal gyri; neither label equals A9.",
    "DFC", "grey matter", "not released", "ctx_superior_frontal", "DFC", "executive",
      "partial", "second partial label of A9 (dorsolateral superior frontal gyrus).",
    "V1C", "grey matter", "not released", "ctx_pericalcarine", "none", "visuospatial",
      "partial", "primary visual cortex vs pericalcarine label; V1 extends into the cuneus and lingual labels.",
    "ESOC", "grey matter (NeuN density, nuclei)", "not released", "ctx_lateral_occipital", "none", "visuospatial",
      "related", "extrastriate occipital block; no single Desikan-Killiany label corresponds.",
    "ITG", "grey matter (43 donors)", "not released", "ctx_inferior_temporal", "none", "memory / visuospatial (ventral temporal)",
      "close", "only 43 donors have ITG QNP (29 with NeuN).",
    "AnG", "grey matter (proteinopathy only)", "not released", "ctx_inferior_parietal", "none", "visuospatial",
      "partial", "angular gyrus lies within the inferior parietal label; no morphometry released.",
    "FI", "grey matter (proteinopathy only)", "not released", "ctx_insula", "none", "related",
      "partial", "frontal insula vs whole insula label; no morphometry released.",
    "CaH", "grey matter (NeuN, 37 donors)", "not released", "sub_caudate", "CaH (Xenium, other notebooks)", "related",
      "parent-child", "head of caudate vs whole caudate.",
    "(none)", "-", "-", "sub_amygdala", "none", "memory (related)",
      "unsupported", "no histology or snRNA-seq of the amygdala in the release."
  ) %>% mutate(level_label = AN_LEVELS[level])
}

#' Prespecified functional systems (written before any anatomy-cognition association was computed; frozen
#' to results/frozen by 08s). Core members define the 1-df system summary; extended members enter only the
#' reverse-translational screen. Overlapping by design: these are not exclusive mappings.
an_systems <- function() {
  tribble(
    ~system, ~outcome, ~core, ~extended, ~rationale,
    "MTL", "mem_level", c("sub_hippocampus", "ctx_entorhinal", "ctx_parahippocampal"),
      c("sub_amygdala", "ctx_fusiform", "ctx_temporal_pole", "ctx_inferior_temporal", "ctx_middle_temporal"),
      "entorhinal-hippocampal system and its parahippocampal input; temporal association cortex as extension",
    "frontal", "exf_level", c("ctx_rostral_middle_frontal", "ctx_caudal_middle_frontal", "ctx_superior_frontal"),
      c("ctx_parsopercularis", "ctx_parstriangularis", "ctx_caudal_anterior_cingulate", "ctx_lateral_orbitofrontal"),
      "dorsolateral prefrontal cortex (A9/46 labels); ventrolateral and cingulate extension",
    "lateral_temporal", "lan_level", c("ctx_superior_temporal", "ctx_middle_temporal"),
      c("ctx_transverse_temporal", "ctx_inferior_temporal", "ctx_parsopercularis", "ctx_parstriangularis", "ctx_supramarginal"),
      "lateral temporal language cortex; inferior frontal and supramarginal extension",
    "posterior", "vsp_level", c("ctx_superior_parietal", "ctx_inferior_parietal", "ctx_lateral_occipital", "ctx_precuneus"),
      c("ctx_cuneus", "ctx_lingual", "ctx_pericalcarine", "ctx_fusiform", "ctx_supramarginal"),
      "dorsal parietal-occipital system; early visual and ventral extension (visuospatial scale is ceiling-limited)"
  )
}

# --- design and representations ----------------------------------------------------------------------

#' Pathology basis for a reference: "linear" (Global pTau PS), "quad" (+ square; notebook 06 M2), "ns3"
#' (natural spline, 3 df, knots from the fitting donors; the Kavli companion), "none". `sp` passes fitted
#' knots for application to new donors.
an_pbasis <- function(x, ref, sp = NULL) {
  switch(ref,
    linear = cbind(ps = x),
    quad = cbind(ps = x, ps2 = x^2),
    ns3 = { if (is.null(sp)) sp <- rs_fit_spline(x, 3); b <- rs_ns_eval(sp, x); colnames(b) <- paste0("ps_ns", 1:3); attr(b, "sp") <- sp; b },
    none = matrix(nrow = length(x), ncol = 0))
}

#' Fit the expected anatomy of one measure given pathology and covariates (for pathology-conditioned
#' deviations). `d` has columns y, the covariates and `pvar`. Returns an object usable by
#' an_expected_apply() on any donors (the training knots and coefficients are kept).
an_expected_fit <- function(d, covars, pvar = "gp", ref = "ns3", extra = character(0)) {
  d <- d[stats::complete.cases(d[c("y", covars, pvar, extra)]), ]
  P <- an_pbasis(d[[pvar]], ref)
  X <- cbind(1, as.matrix(d[c(covars, extra)]), P)
  f <- stats::lm.fit(X, d$y)
  list(coef = f$coefficients, sigma = sqrt(sum(f$residuals^2) / (nrow(X) - ncol(X))), covars = covars, extra = extra,
       pvar = pvar, ref = ref, sp = attr(P, "sp"), n = nrow(X), ids = d$donor_id)
}
an_expected_apply <- function(fit, d) {
  P <- an_pbasis(d[[fit$pvar]], fit$ref, fit$sp)
  X <- cbind(1, as.matrix(d[c(fit$covars, fit$extra)]), P)
  e <- drop(X %*% fit$coef)
  tibble(donor_id = d$donor_id, expected = e, deviation = d$y - e, deviation_std = (d$y - e) / fit$sigma)
}

#' Relative regional profile (Representation C): allometric residual of a region's log volume on the log
#' volume of the REST of the sampled cerebral hemisphere (part-whole removed) and the imaged hemisphere.
#' Fitted on training donors; returns slope (allometric exponent), residual SD and the apply function.
an_relative_fit <- function(logv, log_rest, right) {
  ok <- stats::complete.cases(logv, log_rest, right)
  f <- stats::lm.fit(cbind(1, log_rest[ok], right[ok]), logv[ok])
  list(coef = f$coefficients, sigma = sqrt(sum(f$residuals^2) / (sum(ok) - 3)), n = sum(ok))
}
an_relative_apply <- function(fit, logv, log_rest, right) logv - drop(cbind(1, log_rest, right) %*% fit$coef)

#' Hemisphere-adjusted standardization of a region's log volume (Representation A, standardized):
#' residual on the imaged-hemisphere indicator, divided by the training residual SD.
an_habs_fit <- function(logv, right) {
  ok <- stats::complete.cases(logv, right)
  f <- stats::lm.fit(cbind(1, right[ok]), logv[ok])
  list(coef = f$coefficients, sigma = sqrt(sum(f$residuals^2) / (sum(ok) - 2)))
}
an_habs_apply <- function(fit, logv, right) (logv - drop(cbind(1, right) %*% fit$coef)) / fit$sigma

#' Log volume of the rest of the sampled hemisphere for region key k: log(cerebral_hemisphere - V_k)
#' (V_k is a member of the hemisphere sum for cortical parcels and subcortical grey labels).
an_log_rest <- function(total_cm3, logv) log(total_cm3 - exp(logv))

# --- estimators ----------------------------------------------------------------------------------------

#' Effect of one standardized feature on an outcome, adjusting for X0 (data frame of adjustment columns).
#' Returns the coefficient per SD of the feature in outcome units and in outcome SD, OLS and donor-bootstrap
#' 95% intervals, partial R2, p and leave-one-donor-out influence (largest |change| in SE units, donor,
#' whether any deletion flips the sign). `feature_sd_raw` converts back to raw feature units.
an_effect <- function(y, X0, f, ids, B = AN_B_BOOT, seed = AN_SEED, boot = TRUE) {
  ok <- stats::complete.cases(y, X0, f)
  y <- y[ok]; X0 <- as.matrix(X0)[ok, , drop = FALSE]; f <- f[ok]; ids <- ids[ok]
  fsd <- stats::sd(f); z <- (f - mean(f)) / fsd
  X <- cbind(1, X0, z)
  qx <- base::qr(X)
  if (qx$rank < ncol(X)) return(tibble(n = length(y), estimate = NA_real_))
  b <- qr.coef(qx, y); j <- ncol(X)
  res <- y - X %*% b; df <- length(y) - ncol(X); s2 <- sum(res^2) / df
  XtXi <- solve(crossprod(X))
  se <- sqrt(s2 * XtXi[j, j]); t <- b[j] / se
  # leave-one-out coefficient changes (exact): db_i = (X'X)^-1 x_i e_i / (1 - h_i)
  h <- rowSums((X %*% XtXi) * X)
  dbj <- drop((X %*% XtXi[, j]) * res / (1 - h))
  bb <- if (boot) {
    set.seed(seed)
    vapply(seq_len(B), function(i) { k <- sample.int(length(y), replace = TRUE)
      q <- base::qr(X[k, ]); if (q$rank < ncol(X)) NA_real_ else qr.coef(q, y[k])[j] }, numeric(1))
  } else NA_real_
  tibble(n = length(y), estimate = b[j], se = se, lo = b[j] - stats::qt(0.975, df) * se, hi = b[j] + stats::qt(0.975, df) * se,
         boot_lo = if (boot) stats::quantile(bb, 0.025, na.rm = TRUE) else NA_real_,
         boot_hi = if (boot) stats::quantile(bb, 0.975, na.rm = TRUE) else NA_real_,
         p = 2 * stats::pt(-abs(t), df), partial_r2 = t^2 / (t^2 + df),
         std_estimate = b[j] / stats::sd(y), feature_sd_raw = fsd, outcome_sd = stats::sd(y),
         loo_max_shift_se = max(abs(dbj)) / se, loo_most_influential = ids[which.max(abs(dbj))],
         loo_sign_flip = any(sign(b[j] - dbj) != sign(b[j])), df_model = ncol(X))
}

#' F test of a block of columns added to X0 (OLS; numerator df = rank increase, so a block whose span
#' contains columns already in X0, e.g. a natural spline over a linear term, is tested correctly).
#' Returns delta R2, F, p and the leave-one-out (PRESS) delta R2 of the larger model.
an_block_test <- function(y, X0, Xb) {
  ok <- stats::complete.cases(y, X0, Xb)
  y <- y[ok]; X0 <- cbind(1, as.matrix(X0)[ok, , drop = FALSE]); X1 <- cbind(X0, as.matrix(Xb)[ok, , drop = FALSE])
  f0 <- stats::lm.fit(X0, y); f1 <- stats::lm.fit(X1, y)
  r0 <- sum(f0$residuals^2); r1 <- sum(f1$residuals^2)
  k0 <- f0$rank; k1 <- f1$rank; q <- k1 - k0; df <- length(y) - k1; sst <- sum((y - mean(y))^2)
  Fv <- ((r0 - r1) / q) / (r1 / df)
  tibble(n = length(y), q = q, delta_r2 = (r0 - r1) / sst, F = Fv, p = stats::pf(Fv, q, df, lower.tail = FALSE),
         loo_delta_r2 = (an_press(y, X0) - an_press(y, X1)) / sst)
}

#' Leave-one-out prediction error sum of squares of an OLS fit (closed form; rank-deficient columns dropped).
an_press <- function(y, X) {
  q <- base::qr(X); X <- X[, q$pivot[seq_len(q$rank)], drop = FALSE]
  H <- X %*% solve(crossprod(X), t(X)); e <- y - H %*% y
  sum((e / (1 - diag(H)))^2)
}

#' Cross-outcome comparison of one feature's standardized coefficient (all outcomes standardized, same
#' donors), with a paired donor bootstrap of the contrast  b[contrast[1]] - mean(b[contrast[-1]]).
an_specificity <- function(f, Yw, X0, outcomes, contrast, B = AN_B_BOOT, seed = AN_SEED) {
  d <- cbind(Yw[outcomes], X0, f = f)
  ok <- stats::complete.cases(d); d <- d[ok, ]
  for (o in outcomes) d[[o]] <- (d[[o]] - mean(d[[o]])) / stats::sd(d[[o]])
  d$f <- (d$f - mean(d$f)) / stats::sd(d$f)
  X <- cbind(1, as.matrix(d[colnames(X0)]), f = d$f); j <- ncol(X)
  est <- function(i) vapply(outcomes, function(o) qr.coef(base::qr(X[i, ]), d[[o]][i])[j], numeric(1))
  cf <- function(v) v[contrast[1]] - mean(v[contrast[-1]])
  b <- est(seq_len(nrow(d)))
  set.seed(seed); bs <- t(replicate(B, est(sample.int(nrow(d), replace = TRUE))))
  cs <- apply(bs, 1, cf)
  tibble(n = nrow(d), term = c(outcomes, sprintf("%s - mean(%s)", contrast[1], paste(contrast[-1], collapse = ", "))),
         estimate = c(b, cf(b)), lo = c(apply(bs, 2, stats::quantile, 0.025), stats::quantile(cs, 0.025)),
         hi = c(apply(bs, 2, stats::quantile, 0.975), stats::quantile(cs, 0.975)),
         p_boot = c(rep(NA_real_, length(outcomes)), 2 * min(mean(cs <= 0), mean(cs >= 0))))
}

#' Repeated K-fold CV of nested OLS / ridge models for one cognitive outcome with fold-built outcomes.
#' `models` is a named list of feature builders function(tr, te, ytr) -> list(train = matrix, test = matrix,
#' penalized = FALSE). Unpenalized features join the reference design; penalized ones form one ridge block
#' (REML penalty chosen on training donors, notebook 07 estimator). The reference design is covariates +
#' M2 (Global pTau PS + square) built on training donors. Every model sees identical donors and folds:
#' donors are restricted to `ids` that have the outcome.
an_cv <- function(A, ids, folds, outcome, models, Ycache, par = lapply) {
  covars <- c("age", "male", "education", if (str_detect(outcome, "^casi")) "casi_interval")
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  bind_rows(par(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    Y <- Ycache[[paste(tk, collapse = "_")]] %>% filter(outcome == !!outcome)
    y <- setNames(Y$y, Y$donor_id)
    tr <- intersect(tr, Y$donor_id[Y$set == "train"]); te <- intersect(te, Y$donor_id[Y$set == "test"])
    d_tr <- A$donors[match(tr, A$donors$donor_id), ]; d_te <- A$donors[match(te, A$donors$donor_id), ]
    x0 <- mr_x0(d_tr, d_te, ref = "M2", casi = str_detect(outcome, "^casi"))
    imap_dfr(models, function(fb, nm) {
      fx <- if (is.null(fb)) NULL else fb(tr, te, y[tr])
      if (is.null(fx) || isFALSE(fx$penalized)) {
        Xtr <- cbind(x0$train, if (!is.null(fx)) fx$train); Xte <- cbind(x0$test, if (!is.null(fx)) fx$test)
        fit <- mr_gr_fit_predict(unname(y[tr]), Xtr, Xte, list())
      } else {
        fit <- mr_gr_fit_predict(unname(y[tr]), x0$train, x0$test, list(B = list(train = fx$train, test = fx$test)))
      }
      ytr_mean <- mean(y[tr]); yte <- unname(y[te])   # computed outside tibble(): its columns shadow `y`
      tibble(outcome = outcome, model = nm, donor_id = te, y = yte, pred = fit$pred, ref_mean = ytr_mean,
             edf = fit$edf, rep = tk[1], fold = tk[2], selected = if (!is.null(fx$selected)) fx$selected else NA_character_)
    })
  }))
}

#' Benjamini-Hochberg within groups.
an_bh <- function(p) stats::p.adjust(p, "BH")

# --- scientific hierarchy of anatomical measurements (strategy decision 2026-12-03) ------------------
#
# Allometric adjustment (Representation C) was introduced in notebook 08 as an analytical choice because
# intracranial volume is not released. It is not part of the governing hypothesis. After notebook 08 was
# built, the research strategy was revised: absolute measurements are primary; the completed allometric
# analyses are kept, unchanged, as supplementary sensitivity analyses. This is a subsequent decision, not an
# originally prespecified analysis. Feature-wise standardization across donors and log transforms are not
# anatomical normalization and remain permitted.

AN_HIERARCHY <- tribble(
  ~family, ~tier, ~definition,
  "regional MRI volume (absolute)", "primary", "ln(cm3) of one released label of the imaged hemisphere; imaged hemisphere enters as a covariate (no normalization by any whole)",
  "fresh brain weight", "primary", "provider fresh brain weight at removal (g; whole brain incl. cerebellum and brainstem)",
  "provider hemisphere totals", "primary", "released 'Hemisphere Cortex' and 'Hemisphere Cortical White Matter' volumes (cm3)",
  "sampled cerebral hemisphere volume", "primary", "the release defines no total hemisphere volume; NB08 sums the disjoint provider labels Hemisphere Cortex + Hemisphere Cortical White Matter + 7 aseg subcortical grey labels (not total brain or intracranial volume)",
  "QNP NeuN-positive cell profile density", "primary", "2-D NeuN+ profiles per mm2 of section (grey matter, subfield, layer)",
  "QNP hematoxylin-positive nucleus density", "primary", "2-D nuclei (all cells) per mm2 of section",
  "QNP NeuN-positive cell profile area", "primary", "mean 2-D area of segmented NeuN+ objects (um2); not a soma volume",
  "QNP laminar and subfield morphometry", "primary", "the same measures by cortical layer (MTG, DFC) and hippocampal / entorhinal compartment (L/R)",
  "absolute anatomical combinations", "primary", "prespecified means of standardized absolute label volumes (the four registered systems; the 40-label profile mean)",
  "pathology-conditioned anatomical deviations", "descriptive / secondary target", "observed - expected given age + sex (+ hemisphere) + ns(Global pTau PS); not used to replace the outcome in joint regressions",
  "relative regional profile (Representation C, allometric)", "supplementary sensitivity", "ln V_r given ln(rest of sampled hemisphere) + hemisphere; completed in NB08, kept unchanged, not developed further",
  "regional volume adjusted for current brain weight", "supplementary sensitivity", "absolute feature + ln brain weight in the same model (NB08 §8.5 variant)",
  "brain weight + relative system profile", "supplementary sensitivity", "NB08 Analysis E / held-out companion")

#' Where each existing NB08 result sits in the revised hierarchy. Rows: export file, a selector (column and
#' value pattern) and the tier. The exports themselves are unchanged (numbers and columns preserved).
an_result_hierarchy <- function() tribble(
  ~file, ~column, ~pattern, ~tier,
  "pathology_anatomy_associations.csv", "representation", "^A absolute$", "primary",
  "pathology_anatomy_associations.csv", "representation", "^C relative$", "supplementary sensitivity (allometric)",
  "pathology_anatomy_associations.csv", "analysis", "^(global magnitude|microscopic)$", "primary",
  "anatomical_deviations.csv", "representation", "^(A absolute|B global|microscopic)$", "descriptive phenotype / secondary target",
  "anatomical_deviations.csv", "representation", "^C relative$", "supplementary sensitivity (allometric)",
  "micro_macro_associations.csv", "model", "^B[012] ", "primary",
  "micro_macro_associations.csv", "model", "^B3 ", "supplementary sensitivity (allometric)",
  "anatomy_cognition_associations.csv", "family", "^(B global|system A absolute|label A absolute|micro grey matter|micro compartment|micro system)$", "primary (registered tests) / discovery",
  "anatomy_cognition_associations.csv", "family", "^(system C relative|label C relative)$", "supplementary sensitivity (allometric)",
  "anatomy_cognition_sensitivity.csv", "variant", "^\\+ fresh brain weight$", "supplementary sensitivity (normalization by current brain weight)",
  "anatomy_heldout_increments.csv", "model_b", "relative", "supplementary sensitivity (allometric)",
  "anatomy_heldout_increments.csv", "model_b", "^\\+ (brain weight|cerebral hemisphere|ridge, 40 labels|nested best label|system [a-z_]+|system members|four system|hippocampus|entorhinal|parahippocampal|HIP NeuN|MEC NeuN)", "primary",
  "functional_system_models.csv", "model", "^brain weight \\+ relative system$", "supplementary sensitivity (allometric)",
  "functional_system_models.csv", "model", "^(single region|joint \\(free coefficients\\)|system summary \\(1 df\\))$", "primary",
  "anatomy_domain_specificity.csv", "feature", "^system_rel\\|", "supplementary sensitivity (allometric)",
  "anatomy_domain_specificity.csv", "feature", "^(global|system|mri|micro)\\|", "primary")

# --- corrected measurement interface (notebook 09 onwards) --------------------------------------------

#' Columns of the frozen notebook 07 integrity table that must never be consumed: the MRI column is NA in
#' every row (left + right summed; one hemisphere released) and its unit label (mm3) is wrong (cm3); the
#' "soma area" column is the NeuN-positive cell profile area.
AN_INVALID_NB07_COLUMNS <- c(mri_volume_mm3 = "empty and mislabeled (cm3, one hemisphere); use mri_volume_cm3 of the corrected table",
                             mri_roi = "belongs to the invalid MRI column; use mri_key",
                             morph_neun_log10_soma_area = "renamed neun_profile_log10_area_um2 (NeuN-positive cell profile area, not soma)")
AN_CORE_MRI <- c(DFC = "ctx_rostral_middle_frontal", HIP = "sub_hippocampus", MEC = "ctx_entorhinal",
                 MTG = "ctx_middle_temporal", STG = "ctx_superior_temporal", V1C = "ctx_pericalcarine")

#' Read a donor x region integrity table safely. The corrected table (notebook 08 export) is returned as is
#' after checking that no invalid column is present. The frozen notebook 07 table is returned with the invalid
#' MRI columns removed and the profile-area column renamed, so that downstream code cannot consume them.
an_read_integrity <- function(path) {
  x <- readr::read_csv(path, show_col_types = FALSE)
  if ("mri_volume_cm3" %in% names(x)) {
    stopifnot("the corrected integrity table carries none of the invalid notebook 07 columns" = !any(names(AN_INVALID_NB07_COLUMNS) %in% names(x)))
    return(x)
  }
  warning("reading the frozen notebook 07 integrity table: invalid MRI columns dropped; use the corrected notebook 08 table")
  x %>% select(-any_of(c("mri_volume_mm3", "mri_roi"))) %>% rename(any_of(c(neun_profile_log10_area_um2 = "morph_neun_log10_soma_area")))
}

#' Stop if a column set contains any invalid or misleading measurement name (mm3 MRI, "soma").
an_assert_interface <- function(cols) {
  bad <- cols[str_detect(cols, "mm3|soma")]
  if (length(bad)) stop("invalid measurement columns: ", paste(bad, collapse = ", "), " (see AN_INVALID_NB07_COLUMNS)")
  invisible(TRUE)
}

# --- notebook 09 registry (written before any notebook 09 biological-anatomical association) ---------
#
# Targets are prioritized on five criteria (biological motivation, observed cognitive relevance, measurement
# quality, anatomical correspondence, donor coverage); allometric significance plays no role. Cognitive
# relevance and coverage are filled from the notebook 08 results at render; the other three are graded here.
# Each criterion is scored 0-2; priority: >= 8 primary, 6-7 secondary, otherwise exploratory.

an_nb09_targets <- function() tribble(
  ~target_id, ~investigation, ~phenotype, ~scale, ~label, ~biological_motivation, ~measurement_quality, ~correspondence, ~molecular_counterpart,
  "TA1", "A global magnitude", "global|brain_weight_g", "macro", "fresh brain weight", 2, 2, 1, "donor-wide neuronal and glial summaries (MTG, DFC, MEC)",
  "TA2", "A global magnitude", "global|cerebral_hemisphere_cm3", "macro", "sampled cerebral hemisphere volume", 2, 2, 1, "donor-wide neuronal and glial summaries (MTG, DFC, MEC)",
  "TA3", "A global magnitude", "global|profile_mean", "macro", "distributed absolute regional magnitude (40-label mean)", 1, 2, 1, "donor-wide neuronal and glial summaries",
  "TB1", "B entorhinal", "micro|MEC|Grey matter|neun_density", "micro", "MEC NeuN-positive profile density", 2, 1, 2, "EC IT (MEC) share, state, yield; MEC Sst/Pvalb; MEC glia",
  "TB2", "B entorhinal", "micro|MEC|Grey matter|nuclei_density", "micro", "MEC nucleus density", 2, 2, 2, "MEC composition and glia",
  "TB3", "B entorhinal", "micro|MEC|Grey matter|neun_cell_area", "micro", "MEC NeuN-positive profile area", 2, 2, 2, "EC IT yield and biosynthetic state",
  "TB4", "B entorhinal", "micro|HIP|EC|neun_density", "micro", "EC compartment (HIP section) NeuN density", 2, 1, 1, "EC IT (MEC block; different section)",
  "TB5", "B entorhinal", "micro|MEC|TEC|neun_density", "micro", "TEC annotation NeuN density", 2, 1, 1, "EC IT (no TEC taxonomy)",
  "TB6", "B entorhinal", "mri|ctx_entorhinal", "macro", "entorhinal volume (absolute)", 2, 1, 1, "EC IT (MEC block; partial overlap with the label)",
  "TC1", "C hippocampal", "mri|sub_hippocampus", "macro", "hippocampal volume (absolute)", 2, 2, 1, "Sub-CA1, DG, CA2-4 shares and state (AD-spectrum subset)",
  "TC2", "C hippocampal", "micro|HIP|CA1|neun_density", "micro", "CA1 NeuN density", 2, 1, 1, "Sub-CA1 share (taxonomy, not compartment)",
  "TC3", "C hippocampal", "micro|HIP|Sub|neun_density", "micro", "subiculum NeuN density", 2, 1, 1, "Sub-CA1 share (taxonomy, not compartment)",
  "TC4", "C hippocampal", "micro|HIP|DG|neun_density", "micro", "DG NeuN density", 2, 1, 1, "DG share",
  "TC5", "C hippocampal", "micro|HIP|Grey matter|nuclei_density", "micro", "HIP nucleus density", 2, 2, 1, "HIP composition (all nuclei)",
  "TC6", "C hippocampal", "micro|HIP|CA1|nuclei_density", "micro", "CA1 nucleus density", 1, 2, 1, "HIP composition",
  "TD1", "D distributed regional", "mri|ctx_middle_temporal", "macro", "middle temporal volume", 2, 2, 2, "L2/3 IT, Sst, Pvalb (MTG); MTG glia",
  "TD2", "D distributed regional", "mri|ctx_superior_temporal", "macro", "superior temporal volume", 1, 2, 2, "L2/3 IT, Sst, Pvalb (STG)",
  "TD3", "D distributed regional", "mri|ctx_inferior_temporal", "macro", "inferior temporal volume", 2, 2, 2, "L2/3 IT, Sst, Pvalb (ITG, 43 donors)",
  "TD4", "D distributed regional", "mri|ctx_rostral_middle_frontal", "macro", "rostral middle frontal volume", 1, 2, 1, "L2/3 IT, Sst, Pvalb (DFC); DFC glia",
  "TD5", "D distributed regional", "mri|ctx_temporal_pole", "macro", "temporal pole volume", 1, 2, 0, "none direct (related temporal system only)",
  "TD6", "D distributed regional", "mri|ctx_fusiform", "macro", "fusiform volume", 1, 2, 0, "none direct (related temporal system only)",
  "TD7", "D distributed regional", "micro|MTG|Grey matter|neun_cell_area", "micro", "MTG NeuN-positive profile area", 1, 2, 2, "L2/3 IT yield and state (MTG)")

#' Registered notebook 09 hypotheses. `family` defines the BH family; `tier` primary / secondary.
#' Base adjustment ("base"): age + sex (+ imaged hemisphere for MRI) + ns(Global pTau PS, 3 df; fitting-donor
#' knots). C2 adds measured proteinopathy and co-pathology; C3 adds composition (for state features).
an_nb09_hypotheses <- function() {
  prog <- c("oxphos", "synapse_maintenance", "proteasome", "cyto_translation")
  fa <- tibble(predictor = c("dw|yield_exc", paste0("dw|prog_", prog), "dw|MG4", "dw|astro_cholesterol", "dw|share_exc_it"),
               predictor_label = c("donor-wide excitatory transcript yield", paste("donor-wide excitatory", prog), "donor-wide MG4 (microglia)",
                                   "donor-wide astrocyte cholesterol", "donor-wide IT-type excitatory captured share")) %>%
    mutate(family = "F-A global magnitude", outcome = "global|brain_weight_g", interaction = NA_character_)
  fb <- crossing(outcome = c("micro|MEC|Grey matter|neun_density", "mri|ctx_entorhinal"),
                 tibble(predictor = c("C|MEC|neu|EC IT", "yield|MEC|EC IT", paste0("N|MEC|EC IT|", prog), "T0|MEC|MG4"),
                        predictor_label = c("EC IT captured share", "EC IT transcript yield", paste("EC IT", prog), "MEC MG4"))) %>%
    mutate(family = "F-B entorhinal", interaction = NA_character_)
  fbx <- crossing(outcome = c("micro|MEC|Grey matter|neun_density", "mri|ctx_entorhinal"),
                  tibble(predictor = c("N|MEC|EC IT|oxphos", "N|MEC|EC IT|synapse_maintenance", "T0|MEC|MG4"),
                         predictor_label = c("EC IT oxphos", "EC IT synapse_maintenance", "MEC MG4"))) %>%
    mutate(family = "F-Bx entorhinal interactions", interaction = "Q|MEC|at8_area")
  fc <- tribble(~outcome, ~predictor, ~predictor_label,
                "micro|HIP|CA1|neun_density", "C|HIP|neu|Sub-CA1", "Sub-CA1 captured share",
                "micro|HIP|Sub|neun_density", "C|HIP|neu|Sub-CA1", "Sub-CA1 captured share",
                "mri|sub_hippocampus", "C|HIP|neu|Sub-CA1", "Sub-CA1 captured share",
                "micro|HIP|DG|neun_density", "C|HIP|neu|DG", "DG captured share",
                "mri|sub_hippocampus", "C|HIP|neu|DG", "DG captured share",
                "micro|HIP|CA1|neun_cell_area", "yield|HIP|Sub-CA1", "Sub-CA1 transcript yield") %>%
    mutate(family = "F-C hippocampal", interaction = NA_character_)
  fd <- crossing(component = c("shared (donor-wide)", "local (within-donor regional)"),
                 tibble(predictor = c("itx|yield", paste0("itx|", prog), "itx|share"),
                        predictor_label = c("IT-type excitatory yield", paste("IT-type excitatory", prog), "IT-type excitatory captured share"))) %>%
    mutate(family = "F-D distributed regional", outcome = "regional|IT-matched absolute volume (MTG, STG, ITG, DFC, MEC)",
           predictor = paste(predictor, if_else(str_starts(component, "shared"), "between", "within"), sep = "@"), interaction = NA_character_) %>% select(-component)
  fm <- crossing(outcome = c("casi", "mem_level", "common3_level"),
                 contrast = c("M2 vs M1", "M3 vs M1", "M4 vs M2", "M4 vs M3")) %>%
    transmute(family = "F-M matched multimodal cognition", outcome, predictor = contrast, predictor_label = contrast, interaction = NA_character_)
  bind_rows(fa, fb, fbx, fc, fd, fm) %>%
    mutate(tier = "primary",
           adjustment = case_when(str_starts(family, "F-M") ~ "M0 = notebook 06 M2 reference (age, sex, education, [CASI interval], Global pTau PS + square); blocks penalized (REML)",
                                  str_starts(family, "F-D") ~ "region + base + (1 | donor); between = donor mean, within = regional deviation of the region-standardized feature",
                                  TRUE ~ "base = age + sex (+ hemisphere) + ns(Global pTau PS, 3 df); C2 / C3 as sensitivities"),
           test = case_when(str_starts(family, "F-M") ~ "paired held-out delta R2, donor-bootstrap interval (no p / BH)",
                            !is.na(interaction) ~ "interaction coefficient with both main effects, unpenalized OLS",
                            TRUE ~ "per-SD coefficient, OLS t test; BH within family"),
           direction = "two-sided") %>%
    group_by(family) %>% mutate(hypothesis_id = paste0(str_extract(family, "^F-[A-Z]+x?"), ".", row_number())) %>% ungroup() %>%
    select(hypothesis_id, family, tier, outcome, predictor, predictor_label, interaction, adjustment, test, direction)
}
