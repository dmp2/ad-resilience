# ---------------------------------------------------------------------------
# Molecular and neuropathological substrates of cognitive resilience
# (R/notebooks/07s_seaad_molecular_supplement.qmd, 07_seaad_molecular_resilience.qmd).
#
# Scope: assemble the four biological information blocks (P progression, Q quantitative
# neuropathology, C cellular composition, T within-cell-type molecular state), fit the
# expanded Kavli models Y_d = s_d(P) + X g + Q b_Q + C b_C + T b_T (+ Q Gamma T) with
# block-penalized ridge, and validate them with donor-disjoint cross-validation in which
# every data-dependent step is refitted inside the training donors.
#
# Nothing here writes files or reads a phenotype export of notebook 06: cognitive
# outcomes are rebuilt inside each training fold with the notebook 06 estimators
# (rs_fit_reference / rs_score from R/seaad_resilience.R).
#
# Outcome construction (domain levels). The estimated level of a domain 3 years before
# death comes from the notebook 06 trajectory model fitted *without pathology* (reference
# "M0": age, sex, education only). Its BLUP is shrunk toward the covariate-expected level,
# never toward a pathology reference, so the dependent variable does not contain s(P) and
# cannot favour the progression-score models. Pathology enters only as a predictor.
#
# Penalized regression: ridge with an unpenalized adjustment model X0 (intercept,
# covariates, s(P)) and one penalty per biological block. Each block is standardized on
# the training donors and scaled to unit total variance per donor (1/sqrt(p)), so a block's
# feature count cannot by itself dominate the fit. Penalties are chosen by exact
# leave-one-out error (closed form) on the training donors. Written by hand because
# glmnet / Matrix / MASS are absent from the r-quarto environment.
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(purrr); library(tibble); library(readr)
  library(readxl); library(stringr)
})

MR_CORE_REGIONS  <- c("DFC", "HIP", "MEC", "MTG", "STG", "V1C")   # QNP + Local PS for all 84 donors
MR_BROAD_REGIONS <- c("MTG", "DFC", "MEC")                         # snRNA-seq for ~80 donors
MR_MTL_REGIONS   <- c("MEC", "HIP")
MR_POPULATIONS   <- c("Micro-PVM", "Astrocyte", "Oligodendrocyte", "OPC")
MR_MIN_NUCLEI    <- 20
MR_LAMBDA_GRID   <- 10^seq(0, 6, by = 0.25)   # lower bound 1: no block may carry more variance than the residual (see 07s §5.3)
MR_SEED          <- 20261202

mr_paths <- function(root) {
  der <- file.path(root, "data", "derivatives", "sea-ad")
  list(
    molecular_dir = file.path(der, "molecular"),
    pathway_scores = file.path(der, "molecular", "pathway_scores.csv.gz"),
    pathway_panel = file.path(der, "molecular", "pathway_panel.csv"),
    pathway_defs = file.path(der, "molecular", "pathway_definitions.csv"),
    coverage = file.path(der, "molecular", "molecular_coverage.csv"),
    gene_dir = file.path(der, "molecular", "gene_logcpm"),
    features_prov = file.path(der, "molecular", "molecular_features_provenance.json"),
    state_table = file.path(der, "omics_state", "molecular_state_analysis_table.csv"),
    abundances = file.path(der, "omics_inventory", "supertype_abundances_by_library.csv"),
    audit = file.path(der, "omics_prepared", "pseudobulk_aggregation_audit.csv"),
    taxonomy = file.path(root, "data", "raw", "sea-ad", "multiregion_2026", "cluster_colors_new.2026-06-22.csv"),
    out_dir = file.path(der, "molecular_resilience")
  )
}

# --- QNP biological-role dictionary --------------------------------------------------------

#' One row per QNP grey-matter variable of the Travaglini 2026 multi-region sheet: short id,
#' stain, biological role and transform. Roles follow the notebook 07 brief: proteinopathy,
#' co-pathology, glial response, neuronal integrity, cellular/tissue morphology. `q_prot`
#' marks the prespecified proteinopathy/co-pathology burden variables (one area measure per
#' stain); everything else enters only the expanded all-QNP block.
mr_qnp_dictionary <- function() {
  tribble(
    ~column, ~short, ~stain, ~role, ~transform, ~q_prot,
    "percent AT8 positive area", "at8_area", "AT8", "proteinopathy", "log", TRUE,
    "number of AT8 positive cells per area", "at8_cells", "AT8", "proteinopathy", "log", FALSE,
    "percent 6e10 positive area", "abeta_area", "6E10", "proteinopathy", "log", TRUE,
    "number of 6e10 positive objects per area", "abeta_objects", "6E10", "proteinopathy", "log", FALSE,
    "percent 6e10 dense core plaque area", "abeta_dense", "6E10", "proteinopathy", "log", FALSE,
    "percent 6e10 diffuse plaque area", "abeta_diffuse", "6E10", "proteinopathy", "log", FALSE,
    "percent 6e10 fibrilar plaque area", "abeta_fibrillar", "6E10", "proteinopathy", "log", FALSE,
    "average 6e10 positive object area", "abeta_objsize", "6E10", "proteinopathy", "log", FALSE,
    "average 6e10 positive object median diameter", "abeta_objdiam", "6E10", "proteinopathy", "log", FALSE,
    "percent pTDP43 positive area", "tdp_area", "pTDP43", "copathology", "log", TRUE,
    "number of pTDP43 positive cells per area", "tdp_cells", "pTDP43", "copathology", "log", FALSE,
    "percent aSyn positive area", "asyn_area", "aSyn", "copathology", "log", TRUE,
    "number of aSyn positive cells per area", "asyn_cells", "aSyn", "copathology", "log", FALSE,
    "percent Iba1 positive area", "iba1_area", "Iba1", "glial_response", "log", FALSE,
    "number of Iba1 positive cells per area", "iba1_cells", "Iba1", "glial_response", "log", FALSE,
    "number of activated Iba1 positive cells per area", "iba1_activated", "Iba1", "glial_response", "log", FALSE,
    "number of inactivated Iba1 positive cells per area", "iba1_inactivated", "Iba1", "glial_response", "log", FALSE,
    "average Iba1 positive process area per cell", "iba1_procarea", "Iba1", "glial_response", "log", FALSE,
    "average Iba1 positive process length per cell", "iba1_proclen", "Iba1", "glial_response", "log", FALSE,
    "number of 6e10 positive objects colocalized with Iba1 positive objects per area", "abeta_iba1_n", "6E10+Iba1", "glial_response", "log", FALSE,
    "percent of 6e10 positive objects colocalized with Iba1 positive objects", "abeta_iba1_pct", "6E10+Iba1", "glial_response", "identity", FALSE,
    "percent GFAP positive area", "gfap_area", "GFAP", "glial_response", "log", FALSE,
    "number of NeuN positive cells per area", "neun_cells", "NeuN", "neuronal_integrity", "log", FALSE,
    "percent NeuN positive area", "neun_area", "NeuN", "neuronal_integrity", "log", FALSE,
    "average NeuN positive cell area", "neun_cellsize", "NeuN", "cellular_morphology", "log", FALSE,
    "average AT8 positive cell area", "at8_cellsize", "AT8", "cellular_morphology", "log", FALSE,
    "average pTDP43 positive cell area", "tdp_cellsize", "pTDP43", "cellular_morphology", "log", FALSE,
    "average aSyn positive cell area", "asyn_cellsize", "aSyn", "cellular_morphology", "log", FALSE,
    "number of Hematoxylin positive nuclei per area", "hema_nuclei", "Hematoxylin", "cellular_morphology", "log", FALSE,
    "average Hematoxylin positive nucleus area", "hema_nucarea", "Hematoxylin", "cellular_morphology", "log", FALSE,
    "average Hematoxylin positive nucleus perimeter", "hema_nucperim", "Hematoxylin", "cellular_morphology", "log", FALSE,
    "average Hematoxylin positive nucleus roundness", "hema_nucround", "Hematoxylin", "cellular_morphology", "identity", FALSE
  ) %>% mutate(interpretation = recode(role,
    proteinopathy = "exposure: AD proteinopathy burden or plaque character",
    copathology = "exposure: non-AD proteinopathy",
    glial_response = "response: may be a consequence of pathology, a modifier, or both",
    neuronal_integrity = "state: manifestation of disease or of preservation; candidate outcome as well as predictor",
    cellular_morphology = "state: tissue / cell geometry; candidate outcome (notebook 08) as well as predictor"))
}

#' Donor-level categorical co-pathology (donor metadata), the established notebook 06 coding.
MR_COPATH <- c(late_2_3 = "LATE-NC stage 2-3", arteriolo_severe = "severe arteriolosclerosis",
               lbd_limbic_neo = "limbic/neocortical Lewy body disease", caa_modsev = "moderate/severe CAA",
               microinf_any = "any microinfarct")

#' QNP long table (donor x region x variable) on the analysis scale. `log` variables are
#' log10(x + c) with c = half the smallest positive value of that variable in the release
#' (an outcome-free fixed offset).
mr_qnp_long <- function(paths, dict = mr_qnp_dictionary()) {
  d <- suppressMessages(read_excel(paths$qnp_2026, sheet = "Travaglini 2026 (multi-region)", guess_max = 1e5))
  stopifnot("QNP multi-region sheet is grey matter only" = all(d$`analysis region` == "Grey matter"),
            "one row per donor x region" = !anyDuplicated(d[c("Donor ID", "brain region")]))
  d %>% select(donor_id = `Donor ID`, region = `brain region`, all_of(dict$column)) %>%
    pivot_longer(-c(donor_id, region), names_to = "column", values_to = "raw") %>%
    left_join(dict, by = "column") %>% filter(!is.na(raw)) %>%
    group_by(short) %>%
    mutate(offset = if (transform[1] == "log") min(raw[raw > 0]) / 2 else 0,
           value = if (transform[1] == "log") log10(raw + offset) else raw) %>% ungroup()
}

# --- composition --------------------------------------------------------------------------------

#' Released supertype abundances per library, mapped to donor x region through the prepared
#' pseudobulk audit (library preps are `|`-separated there). Returns nucleus counts per
#' donor x region x supertype with subclass and class labels.
mr_composition_counts <- function(mp) {
  ab <- read_csv(mp$abundances, show_col_types = FALSE)
  au <- read_csv(mp$audit, show_col_types = FALSE, col_select = c(donor_id, brain_region, source_library_preps))
  lib <- au %>% mutate(lp = str_split(source_library_preps, fixed("|"))) %>% select(donor_id, brain_region, lp) %>%
    unnest(lp) %>% distinct(library_prep = lp, donor_id, brain_region)
  stopifnot("each library maps to one donor x region" = !anyDuplicated(lib$library_prep))
  tx <- read_csv(mp$taxonomy, show_col_types = FALSE) %>%
    select(supertype = cluster_label, subclass = subclass_label, class = class_label)
  out <- ab %>% inner_join(lib, by = c("library_prep", "brain_region")) %>%
    group_by(donor_id, region = brain_region, supertype) %>% summarise(n = sum(n_nuclei), .groups = "drop") %>%
    left_join(tx, by = "supertype")
  attr(out, "n_libraries") <- c(released = n_distinct(ab$library_prep), mapped = n_distinct(lib$library_prep))
  stopifnot("every supertype has a subclass" = !anyNA(out$subclass))
  out
}

#' Composition features per donor x region: centred log-ratios (pseudocount 0.5) of
#'   neu: subclass proportions within neuronal nuclei;
#'   nn:  subclass proportions within non-neuronal nuclei;
#'   st:  supertype proportions within each glial population (the supertype mix that the
#'        reference-supertype molecular grain deliberately excludes).
#' Neuronal and non-neuronal nuclei are kept apart because their ratio is fixed by FACS
#' sorting (70% NeuN+ in most libraries): it is a technical design, not composition.
#' Captured-nucleus proportions are relative, not densities.
mr_composition_features <- function(cc, regions) {
  clr <- function(n) { l <- log(n + 0.5); l - mean(l) }
  neuronal <- str_detect(cc$class, "^Neuronal")
  cc <- cc %>% filter(region %in% regions) %>% mutate(group = if_else(str_detect(class, "^Neuronal"), "neu", "nn"))
  sub <- cc %>% group_by(donor_id, region, group, subclass) %>% summarise(n = sum(n), .groups = "drop") %>%
    group_by(region, group) %>% complete(donor_id, subclass, fill = list(n = 0)) %>%
    # subclasses never observed in a region (region-specific types) are dropped, not zero-filled
    group_by(region, group, subclass) %>% filter(sum(n) > 0) %>%
    group_by(donor_id, region, group) %>% filter(sum(n) > 0) %>% mutate(value = clr(n)) %>% ungroup() %>%
    transmute(donor_id, region, feature = paste("C", region, group, subclass, sep = "|"), value, kind = group,
              population = subclass)
  glia <- c(`Micro-PVM` = "^Micro-PVM", Astrocyte = "^Astro_", Oligodendrocyte = "^Oligo_", OPC = "^OPC_")
  st <- imap_dfr(glia, function(rx, pop) {
    cc %>% filter(str_detect(supertype, rx)) %>% group_by(region) %>% complete(donor_id, supertype, fill = list(n = 0)) %>%
      group_by(region, supertype) %>% filter(sum(n) > 0) %>%
      group_by(donor_id, region) %>% filter(sum(n) >= MR_MIN_NUCLEI) %>% mutate(value = clr(n)) %>% ungroup() %>%
      transmute(donor_id, region, feature = paste("C", region, "st", supertype, sep = "|"), value, kind = "st", population = pop)
  })
  bind_rows(sub, st)
}

# --- molecular state -------------------------------------------------------------------------------

#' Pathway competitive scores (python: omics.molecular_features) as long features.
#' grain "reference_supertype" -> block T; "pooled" -> block Tpool.
mr_pathway_features <- function(mp, regions) {
  read_csv(mp$pathway_scores, show_col_types = FALSE) %>% filter(brain_region %in% regions) %>%
    transmute(donor_id, region = brain_region, population, pathway, grain,
              feature = paste(if_else(grain == "pooled", "Tpool", "T"), region, population, pathway, sep = "|"),
              value = competitive_score)
}

#' Neuronal pathway competitive scores (python: omics.molecular_features.build_neuronal) as long features:
#' canonical grain -> prefix N (primary), pooled -> Npool. Absent file -> no features (pre-acquisition runs).
mr_neuronal_features <- function(mp, regions) {
  f <- file.path(mp$molecular_dir, "neuronal_pathway_scores.csv.gz")
  if (!file.exists(f)) return(tibble(donor_id = character(), feature = character(), value = numeric()))
  read_csv(f, show_col_types = FALSE) %>% filter(brain_region %in% regions) %>%
    transmute(donor_id, feature = paste(if_else(grain == "pooled", "Npool", "N"), brain_region, population, pathway, sep = "|"),
              value = competitive_score)
}

#' Established notebook 03 molecular baselines (competitive scores): MG4 lipid processing,
#' MG8 inflammatory II (Micro-PVM) and GO astrocyte activation, at donor x region x lineage
#' grain. Not recomputed here.
MR_T0 <- c(sun_2023_MG4_lipid_processing = "MG4", sun_2023_MG8_inflammatory_II = "MG8",
           astrocyte_activation_GOBP = "astro_activation")
mr_baseline_features <- function(mp, regions) {
  read_csv(mp$state_table, show_col_types = FALSE) %>%
    filter(signature %in% names(MR_T0), brain_region %in% regions, !is.na(competitive_score), n_nuclei >= MR_MIN_NUCLEI) %>%
    transmute(donor_id, region = brain_region, population = if_else(lineage == "Immune", "Micro-PVM", lineage),
              pathway = unname(MR_T0[signature]), feature = paste("T0", region, unname(MR_T0[signature]), sep = "|"),
              value = competitive_score)
}

#' Technical covariates per donor x region (pooled grain): log nuclei, log UMI per nucleus and
#' multiome share for each population.
mr_technical_features <- function(mp, regions) {
  read_csv(mp$coverage, show_col_types = FALSE) %>% filter(grain == "pooled", brain_region %in% regions) %>%
    transmute(donor_id, region = brain_region, population, log_nuclei = log10(n_nuclei),
              log_umi_per_nucleus = log10(umi_per_nucleus), frac_multiome) %>%
    pivot_longer(c(log_nuclei, log_umi_per_nucleus, frac_multiome), names_to = "var") %>%
    transmute(donor_id, region, population, feature = paste("tech", region, population, var, sep = "|"), value)
}

#' Gene-level log-CPM (outcome-free gene universe) for one population x grain, as a matrix with
#' rownames "donor|region".
mr_read_genes <- function(mp, population, grain = "reference_supertype") {
  f <- file.path(mp$gene_dir, sprintf("logcpm_%s_%s.csv.gz", population, grain))
  d <- data.table::fread(f, showProgress = FALSE)
  m <- as.matrix(d[, -(1:2)])
  rownames(m) <- paste(d$donor_id, d$brain_region, sep = "|")
  m
}

# --- the assembled design --------------------------------------------------------------------------

#' Assemble everything one donor-level design needs. Returns a list with the donor table
#' (notebook 06 rs_donor_table plus technical donor fields), visits, released slopes, a long
#' feature table (feature, donor, value) and the feature dictionary.
mr_assemble <- function(root, paths, omics) {
  mp <- mr_paths(root)
  donors <- rs_donor_table(paths, omics)
  dm <- read_excel(paths$donor_metadata, guess_max = 1e5)
  donors <- donors %>% left_join(dm %>% transmute(donor_id = `Donor ID`, pmi = PMI, brain_ph = `Brain pH`,
                                                  rin = suppressWarnings(as.numeric(RIN))), by = "donor_id")
  visits <- rs_visits(paths, donors)
  slopes <- rs_released_slopes(paths)
  dict_q <- mr_qnp_dictionary()
  ql <- mr_qnp_long(paths, dict_q) %>% filter(region %in% MR_CORE_REGIONS)
  q <- ql %>% transmute(donor_id, feature = paste("Q", region, short, sep = "|"), value)
  qd <- donors %>% select(donor_id, all_of(names(MR_COPATH))) %>%
    pivot_longer(-donor_id, names_to = "var") %>% transmute(donor_id, feature = paste("Qd", var, sep = "|"), value)
  ps <- read_csv(omics$cps_by_region, show_col_types = FALSE, name_repair = "unique_quiet") %>%
    filter(`Brain Region` %in% MR_CORE_REGIONS) %>%
    select(donor_id = `Donor ID`, region = `Brain Region`, lp = CPS_Local_pTau, la = CPS_Local_ABeta) %>%
    pivot_longer(c(lp, la), names_to = "var") %>% filter(!is.na(value)) %>%
    transmute(donor_id, feature = paste("PS", region, var, sep = "|"), value)
  cc <- mr_composition_counts(mp)
  comp <- mr_composition_features(cc, unique(c(MR_BROAD_REGIONS, "HIP")))
  tl <- mr_pathway_features(mp, unique(c(MR_BROAD_REGIONS, "HIP")))
  t0 <- mr_baseline_features(mp, unique(c(MR_BROAD_REGIONS, "HIP")))
  tech <- mr_technical_features(mp, unique(c(MR_BROAD_REGIONS, "HIP")))
  nl <- mr_neuronal_features(mp, unique(c(MR_BROAD_REGIONS, "HIP", "STG")))
  long <- bind_rows(q, qd, ps, comp %>% select(donor_id, feature, value), tl %>% select(donor_id, feature, value),
                    t0 %>% select(donor_id, feature, value), tech %>% select(donor_id, feature, value),
                    nl %>% select(donor_id, feature, value))
  stopifnot("one value per donor x feature" = !anyDuplicated(long[c("donor_id", "feature")]))
  # feature dictionary
  parts <- str_split_fixed(unique(long$feature), fixed("|"), 5)
  fd <- tibble(feature = unique(long$feature), prefix = parts[, 1]) %>%
    mutate(region = case_when(prefix %in% c("Q", "PS", "C", "T", "Tpool", "T0", "tech", "N", "Npool") ~ parts[, 2], TRUE ~ NA_character_),
           variable = case_when(prefix == "Q" ~ parts[, 3], prefix == "Qd" ~ parts[, 2], prefix == "PS" ~ parts[, 3],
                                prefix == "C" ~ parts[, 4], prefix %in% c("T", "Tpool", "N", "Npool") ~ parts[, 4],
                                prefix == "T0" ~ parts[, 3], prefix == "tech" ~ parts[, 4]),
           population = case_when(prefix %in% c("T", "Tpool", "tech", "N", "Npool") ~ parts[, 3], TRUE ~ NA_character_),
           comp_kind = if_else(prefix == "C", parts[, 3], NA_character_)) %>%
    left_join(dict_q %>% select(variable = short, qnp_role = role, stain, q_prot), by = "variable") %>%
    left_join(comp %>% distinct(feature, comp_population = population), by = "feature") %>%
    left_join(t0 %>% distinct(feature, t0_population = population), by = "feature") %>%
    mutate(population = coalesce(population, comp_population, t0_population),
           role = case_when(prefix == "Q" ~ qnp_role, prefix == "Qd" ~ "copathology",
                            prefix == "PS" ~ "progression_score", prefix == "C" ~ "composition",
                            prefix %in% c("T", "Tpool", "T0") ~ "molecular_state", prefix %in% c("N", "Npool") ~ "neuronal_state",
                            prefix == "tech" ~ "technical"),
           q_prot = (prefix == "Q" & coalesce(q_prot, FALSE)) | prefix == "Qd") %>%
    select(-comp_population, -t0_population, -qnp_role)
  list(donors = donors, visits = visits, slopes = slopes, long = long, dict = fd, qnp_long = ql,
       comp_counts = cc, mp = mp)
}

#' Feature ids of a named block. Regions default to the broad molecular regions for C/T.
mr_block <- function(dict, block, regions = MR_BROAD_REGIONS) {
  f <- switch(block,
    Q_prot = dict %>% filter(q_prot, is.na(region) | region %in% MR_CORE_REGIONS),
    Q_all  = dict %>% filter(prefix %in% c("Q", "Qd")),
    Q_ps   = dict %>% filter(prefix == "PS" | prefix == "Qd"),
    C      = dict %>% filter(prefix == "C", region %in% regions),
    T      = dict %>% filter(prefix %in% c("T", "T0"), region %in% regions),
    T_path = dict %>% filter(prefix == "T", region %in% regions),
    T0     = dict %>% filter(prefix == "T0", region %in% regions),
    TN     = dict %>% filter(prefix == "N", region %in% regions),
    Tpool  = dict %>% filter(prefix %in% c("Tpool", "T0"), region %in% regions),
    tech   = dict %>% filter(prefix == "tech", region %in% regions),
    stop("unknown block ", block))
  f$feature
}

#' Wide donor x feature matrix for a set of donors and features (NA = not measured).
mr_matrix <- function(long, ids, features) {
  w <- long %>% filter(donor_id %in% ids, feature %in% features) %>%
    pivot_wider(id_cols = donor_id, names_from = feature, values_from = value)
  m <- matrix(NA_real_, length(ids), length(features), dimnames = list(ids, features))
  if (nrow(w)) {
    mm <- as.matrix(w[, -1, drop = FALSE]); rownames(mm) <- w$donor_id
    m[intersect(ids, rownames(mm)), intersect(features, colnames(mm))] <- mm[intersect(ids, rownames(mm)), intersect(features, colnames(mm))]
  }
  m
}

# --- fold-safe preprocessing ---------------------------------------------------------------------

#' Standardize a block on training rows: drop features with > max_missing NA or no variance in
#' training; centre/scale by training mean/SD; impute missing as the training mean (0); scale
#' the block by 1/sqrt(p) so each block has unit total variance per donor.
mr_scale_block <- function(Xtr, Xte, max_missing = 0.34) {
  mu <- colMeans(Xtr, na.rm = TRUE); s <- apply(Xtr, 2, stats::sd, na.rm = TRUE)
  keep <- colMeans(is.na(Xtr)) <= max_missing & is.finite(s) & s > 1e-10
  f <- function(X) {
    Z <- sweep(sweep(X[, keep, drop = FALSE], 2, mu[keep], "-"), 2, s[keep], "/")
    Z[is.na(Z)] <- 0
    Z / sqrt(sum(keep))
  }
  list(train = f(Xtr), test = f(Xte), keep = colnames(Xtr)[keep], mu = mu[keep], sd = s[keep],
       imputed_train = mean(is.na(Xtr[, keep])), imputed_test = mean(is.na(Xte[, keep])),
       p = sum(keep), scale = 1 / sqrt(sum(keep)))
}

#' In-fold PCA of a standardized training matrix (rows donors); returns train/test scores
#' (unit variance on training) and loadings.
mr_pca <- function(Ztr, Zte, k) {
  sv <- svd(Ztr, nu = 0, nv = min(k, ncol(Ztr), nrow(Ztr) - 1))
  V <- sv$v
  Str <- Ztr %*% V; s <- apply(Str, 2, stats::sd)
  list(train = sweep(Str, 2, s, "/"), test = sweep(Zte %*% V, 2, s, "/"), loadings = V,
       var_share = sv$d[seq_len(ncol(V))]^2 / sum(sv$d^2))
}

# --- generalized (block-penalized) ridge ----------------------------------------------------------

#' Core quantities for penalties `lam` given Gram matrices of the scaled blocks.
#' Model: y = X0 a + sum_k Z_k b_k + e, penalty sum_k lam_k |b_k|^2 (X0 unpenalized).
#' Equivalent mixed-model form: V = I + sum_k G_k / lam_k, G_k = Z_k Z_k'.
#' Residual-maker P = V^-1 - V^-1 X0 (X0' V^-1 X0)^-1 X0' V^-1; exact LOO residual (Py)_i / P_ii.
mr_gr_core <- function(y, X0, Gs, lam) {
  n <- length(y)
  V <- diag(n)
  for (k in seq_along(Gs)) V <- V + Gs[[k]] / lam[k]
  Vi <- chol2inv(chol(V))
  ViX <- Vi %*% X0
  A <- crossprod(X0, ViX)
  a <- solve(A, crossprod(ViX, y))
  P <- Vi - ViX %*% solve(A, t(ViX))
  r <- drop(P %*% y)
  list(a = drop(a), alpha = drop(Vi %*% (y - X0 %*% a)), loo = r / diag(P), edf = n - sum(diag(P)), resid = r)
}

#' REML criterion (to minimize) of the equivalent mixed model y ~ N(X0 a, s2 (I + sum_k G_k / lam_k)),
#' with s2 profiled out: (n - p0) log(y'Py) + log|V| + log|X0' V^-1 X0|.
mr_gr_reml <- function(y, X0, Gs, lam) {
  n <- length(y)
  V <- diag(n)
  for (k in seq_along(Gs)) V <- V + Gs[[k]] / lam[k]
  R <- chol(V); Vi <- chol2inv(R)
  ViX <- Vi %*% X0; A <- crossprod(X0, ViX)
  P <- Vi - ViX %*% solve(A, t(ViX))
  (n - ncol(X0)) * log(drop(crossprod(y, P %*% y))) + 2 * sum(log(diag(R))) +
    as.numeric(determinant(A, logarithm = TRUE)$modulus)
}

#' Penalty selection criterion: "reml" (primary: marginal likelihood of the block variance
#' components; a block without signal is shrunk out) or "loo" (exact leave-one-out error;
#' reported as a sensitivity because it is optimistic when several penalties are searched in ~50
#' donors).
MR_SELECT <- "reml"

#' Choose block penalties on the training donors by coordinate search over the log grid
#' (`cycles` passes). `floor` gives a per-block minimum penalty (interaction / nonlinear blocks are
#' shrunk at least as strongly as their main-effect block).
mr_gr_select <- function(y, X0, Gs, grid = MR_LAMBDA_GRID, cycles = 3, floor = NULL, criterion = MR_SELECT) {
  K <- length(Gs)
  if (!K) {
    core <- mr_gr_core(y, X0, list(), numeric(0))
    return(list(lam = numeric(0), core = core, loo_mse = mean(core$loo^2)))
  }
  fl <- if (is.null(floor)) rep(-Inf, K) else floor
  lam <- rep(grid[ceiling(length(grid) / 2)], K)
  for (k in seq_len(K)) lam[k] <- max(lam[k], min(grid[grid >= fl[k]]))
  loss <- if (criterion == "reml") function(l) mr_gr_reml(y, X0, Gs, l) else function(l) mean(mr_gr_core(y, X0, Gs, l)$loo^2)
  best <- loss(lam)
  for (cyc in seq_len(cycles)) {
    changed <- FALSE
    for (k in seq_len(K)) {
      cand <- grid[grid >= fl[k]]
      vals <- vapply(cand, function(g) { l <- lam; l[k] <- g; loss(l) }, numeric(1))
      if (min(vals) < best - 1e-10) { lam[k] <- cand[which.min(vals)]; best <- min(vals); changed <- TRUE }
    }
    if (!changed) break
  }
  core <- mr_gr_core(y, X0, Gs, lam)
  list(lam = lam, core = core, loo_mse = mean(core$loo^2), criterion = criterion)
}

#' Fit on training rows and predict test rows. `blocks` is a named list of mr_scale_block()
#' outputs (or list(train, test) matrices). Returns predictions, penalties, effective df and the
#' per-block coefficients on the standardized (per-SD) feature scale.
mr_gr_fit_predict <- function(y, X0tr, X0te, blocks, floors = NULL) {
  Gs <- lapply(blocks, function(b) tcrossprod(b$train))
  fl <- if (is.null(floors)) NULL else unname(floors[names(blocks)] %>% replace(is.na(.), -Inf))
  sel <- mr_gr_select(y, X0tr, Gs, floor = fl)
  pred <- drop(X0te %*% sel$core$a)
  coefs <- list()
  for (k in seq_along(blocks)) {
    b <- drop(crossprod(blocks[[k]]$train, sel$core$alpha)) / sel$lam[k]
    pred <- pred + drop(blocks[[k]]$test %*% b)
    sc <- if (is.null(blocks[[k]]$scale)) 1 else blocks[[k]]$scale
    coefs[[names(blocks)[k]]] <- setNames(b * sc, colnames(blocks[[k]]$train))
  }
  list(pred = pred, lam = setNames(sel$lam, names(blocks)), edf = sel$core$edf, loo_mse = sel$loo_mse,
       coefs = coefs, a = sel$core$a)
}

# --- elastic net (limited sensitivity) ----------------------------------------------------------------

#' Elastic-net path by cyclic coordinate descent with active sets on X0-residualized data
#' (unpenalized X0 partialled out exactly). Z standardized. Returns coefficient matrix
#' (features x lambdas).
mr_enet_path <- function(y, Z, alpha = 0.5, nlambda = 30, ratio = 0.02, tol = 1e-6, maxit = 2000) {
  n <- nrow(Z); p <- ncol(Z)
  xs <- colSums(Z^2) / n
  lmax <- max(abs(crossprod(Z, y))) / n / max(alpha, 1e-3)
  lams <- exp(seq(log(lmax), log(lmax * ratio), length.out = nlambda))
  B <- matrix(0, p, nlambda, dimnames = list(colnames(Z), NULL))
  b <- numeric(p); r <- y
  soft <- function(z, g) sign(z) * pmax(abs(z) - g, 0)
  for (li in seq_along(lams)) {
    l <- lams[li]
    for (it in seq_len(maxit)) {
      # full sweep, then iterate on the active set until converged
      dmax <- 0
      for (j in seq_len(p)) {
        bj <- b[j]; zj <- sum(Z[, j] * r) / n + xs[j] * bj
        nb <- soft(zj, l * alpha) / (xs[j] + l * (1 - alpha))
        if (nb != bj) { r <- r - Z[, j] * (nb - bj); b[j] <- nb; dmax <- max(dmax, abs(nb - bj)) }
      }
      if (dmax < tol) break
      act <- which(b != 0)
      for (it2 in seq_len(maxit)) {
        d2 <- 0
        for (j in act) {
          bj <- b[j]; zj <- sum(Z[, j] * r) / n + xs[j] * bj
          nb <- soft(zj, l * alpha) / (xs[j] + l * (1 - alpha))
          if (nb != bj) { r <- r - Z[, j] * (nb - bj); b[j] <- nb; d2 <- max(d2, abs(nb - bj)) }
        }
        if (d2 < tol) break
      }
    }
    B[, li] <- b
  }
  list(B = B, lambda = lams)
}

#' Elastic net with an unpenalized adjustment X0: residualize y and Z on X0, choose lambda by
#' K-fold CV (folds given), refit on all rows. Returns selected coefficients.
mr_enet_cv <- function(y, X0, Z, folds, alpha = 0.5) {
  res <- function(M, X) M - X %*% qr.solve(X, M)
  yr <- drop(res(matrix(y), X0)); Zr <- res(Z, X0)
  s <- apply(Zr, 2, stats::sd); Zr <- sweep(Zr, 2, ifelse(s > 0, s, 1), "/")
  full <- mr_enet_path(yr, Zr, alpha)
  cvm <- sapply(sort(unique(folds)), function(f) {
    tr <- folds != f
    fit <- mr_enet_path(yr[tr], Zr[tr, , drop = FALSE], alpha)
    # evaluate the training-path at the full-data lambdas by nearest index
    colMeans((yr[!tr] - Zr[!tr, , drop = FALSE] %*% fit$B)^2)
  })
  k <- which.min(rowMeans(cvm))
  list(beta = full$B[, k] / ifelse(s > 0, s, 1), lambda = full$lambda[k], cv_mse = rowMeans(cvm)[k])
}

# --- cognitive outcomes inside a fold ------------------------------------------------------------

MR_LEVEL_OUTCOMES <- c(mem = "mem_level", exf = "exf_level", lan = "lan_level", vsp = "vsp_level")

#' Cognitive outcomes for training and held-out donors with the outcome-construction parameters
#' estimated on the training donors only. Returns one row per donor x outcome:
#'   casi             last CASI (observed; no construction)
#'   casi_logit       logit((CASI + 0.5) / 101) (bounded-scale sensitivity, as notebook 06)
#'   <k>_level        estimated total domain level 3 y before death from the covariate-only
#'                    (no pathology) notebook 06 trajectory model: fixed(covariates) + BLUP
#'   <k>_level_5y     the same read 5 y before death (secondary)
#'   <k>_level_obs    directly observed score at the visit nearest 3 y before death (+-1 y)
#'   common3_level    mean of the training-standardized mem/exf/lan levels (derived)
#'   contrast_<k>     standardized level minus common3 (derived; relative, not absolute)
mr_fold_outcomes <- function(A, tr_ids, te_ids) {
  d <- A$donors; v <- A$visits; s <- A$slopes
  fit <- rs_fit_reference(d %>% filter(donor_id %in% tr_ids), v %>% filter(donor_id %in% tr_ids),
                          s %>% filter(donor_id %in% tr_ids), model = "M0")
  stopifnot("outcome construction never sees held-out donors" = !any(te_ids %in% fit$train_ids))
  ids <- c(tr_ids, te_ids)
  sc <- rs_score(fit, d %>% filter(donor_id %in% ids), v %>% filter(donor_id %in% ids), s %>% filter(donor_id %in% ids))
  lv <- sc %>% filter(phenotype %in% c(paste0(names(MR_LEVEL_OUTCOMES), "_level_lmm"), paste0(names(MR_LEVEL_OUTCOMES), "_level_5y_lmm"))) %>%
    transmute(donor_id, outcome = str_replace(str_remove(phenotype, "_lmm$"), "_level_5y$", "_level_5y"), y = observed)
  obs <- attr(sc, "perf_level") %>% transmute(donor_id, outcome = str_replace(outcome, "_level3_observed$", "_level_obs"), y = observed)
  casi <- d %>% filter(donor_id %in% ids, !is.na(casi)) %>%
    transmute(donor_id, casi = casi, casi_logit = qlogis((casi + 0.5) / 101)) %>%
    pivot_longer(-donor_id, names_to = "outcome", values_to = "y")
  # derived: training-standardized mem/exf/lan levels
  w <- lv %>% filter(outcome %in% c("mem_level", "exf_level", "lan_level")) %>%
    pivot_wider(names_from = outcome, values_from = y)
  mu <- sapply(c("mem_level", "exf_level", "lan_level"), function(k) mean(w[[k]][w$donor_id %in% tr_ids], na.rm = TRUE))
  sdv <- sapply(c("mem_level", "exf_level", "lan_level"), function(k) stats::sd(w[[k]][w$donor_id %in% tr_ids], na.rm = TRUE))
  for (k in names(mu)) w[[k]] <- (w[[k]] - mu[k]) / sdv[k]
  w$common3_level <- rowMeans(w[c("mem_level", "exf_level", "lan_level")])
  der <- w %>% transmute(donor_id, common3_level,
                         contrast_mem = mem_level - common3_level, contrast_exf = exf_level - common3_level,
                         contrast_lan = lan_level - common3_level) %>%
    pivot_longer(-donor_id, names_to = "outcome", values_to = "y")
  bind_rows(casi, lv, obs, der) %>% filter(!is.na(y)) %>%
    mutate(set = if_else(donor_id %in% tr_ids, "train", "test"))
}

# --- design matrices for one fold --------------------------------------------------------------------

#' Unpenalized adjustment model X0: intercept, base covariates, outcome timing (CASI-to-death
#' interval for CASI outcomes) and the reference function of the progression score, with spline
#' knots from the training donors. refs: "M2" (Global pTau PS + square, primary), "K_ptau_ns3",
#' "K_glob_ns3", "C_glob_quad", "none" (covariates only).
mr_x0 <- function(d_tr, d_te, ref = "M2", casi = FALSE) {
  base <- c("age", "male", "education", if (casi) "casi_interval")
  mk <- function(d, sp) {
    X <- as.matrix(d[base])
    P <- switch(ref,
      M2 = cbind(gp = d$gp, gp2 = d$gp^2),
      C_glob_quad = cbind(cg = d$cg, cg2 = d$cg^2),
      K_ptau_ns3 = rs_ns_eval(sp, d$gp), K_glob_ns3 = rs_ns_eval(sp, d$cg),
      none = matrix(nrow = nrow(d), ncol = 0))
    cbind(1, X, P)
  }
  sp <- switch(ref, K_ptau_ns3 = rs_fit_spline(d_tr$gp, 3), K_glob_ns3 = rs_fit_spline(d_tr$cg, 3), NULL)
  Xtr <- mk(d_tr, sp); Xte <- mk(d_te, sp)
  # centre non-intercept columns on training means (numerical conditioning only)
  mu <- colMeans(Xtr); mu[1] <- 0
  list(train = sweep(Xtr, 2, mu, "-"), test = sweep(Xte, 2, mu, "-"))
}

#' Measurement-error counterexample (notebook 07 brief, Section 14): T carries no causal effect
#' but reflects true exposure P*; Q measures P* with error. Returns the expected held-out
#' increment of T over Q as a function of the reliability of Q.
mr_measurement_error_sim <- function(n = 70, reliab = c(0.5, 0.7, 0.8, 0.9, 0.95, 1), a = 0.6, b = 0.7,
                                     reps = 300, seed = MR_SEED) {
  set.seed(seed)
  map_dfr(reliab, function(rr) {
    out <- replicate(reps, {
      P <- rnorm(n); Q <- P + rnorm(n, sd = sqrt((1 - rr) / rr)); T <- a * P + rnorm(n, sd = sqrt(1 - a^2))
      Y <- -b * P + rnorm(n, sd = sqrt(1 - b^2))
      fold <- sample(rep(1:5, length.out = n))
      e <- sapply(1:5, function(f) {
        tr <- fold != f
        m1 <- lm.fit(cbind(1, Q[tr]), Y[tr]); m2 <- lm.fit(cbind(1, Q[tr], T[tr]), Y[tr])
        c(sum((Y[!tr] - cbind(1, Q[!tr]) %*% m1$coefficients)^2), sum((Y[!tr] - cbind(1, Q[!tr], T[!tr]) %*% m2$coefficients)^2),
          sum((Y[!tr] - mean(Y[tr]))^2))
      })
      c(r2_q = 1 - sum(e[1, ]) / sum(e[3, ]), r2_qt = 1 - sum(e[2, ]) / sum(e[3, ]),
        t_coef = coef(lm(Y ~ Q + T))[["T"]])
    })
    tibble(reliability_Q = rr, delta_r2_T = mean(out["r2_qt", ] - out["r2_q", ]),
           delta_r2_lo = quantile(out["r2_qt", ] - out["r2_q", ], 0.1), delta_r2_hi = quantile(out["r2_qt", ] - out["r2_q", ], 0.9),
           t_coefficient = mean(out["t_coef", ]), share_t_coef_negative = mean(out["t_coef", ] < 0))
  })
}

# --- cross-validation engine ------------------------------------------------------------------------

#' Model registry. Every model = unpenalized X0 (covariates + reference function `ref`) plus
#' penalized blocks. `floor_from` names the main-effect block whose fold-selected penalty is the
#' minimum penalty of the interaction / nonlinear blocks (at least as much shrinkage).
mr_model_registry <- function() {
  m <- function(id, blocks, ref = "M2", label, question, family, floor_from = NULL)
    list(id = id, blocks = blocks, ref = ref, label = label, question = question, family = family, floor_from = floor_from)
  L <- list(
    m("M0", character(0), label = "Progression score + covariates", question = "Expected cognition given Global pTau PS", family = "hierarchy"),
    m("M1", "Q_prot", label = "M0 + proteinopathy / co-pathology", question = "Pathology omitted by the progression score", family = "hierarchy"),
    m("M2", c("Q_prot", "C"), label = "M1 + cellular composition", question = "Does population composition add information?", family = "hierarchy"),
    m("M3", c("Q_prot", "C", "T"), label = "M2 + within-cell-type molecular state", question = "Molecular state beyond pathology and composition", family = "hierarchy"),
    m("M4", c("Q_prot", "C", "T", "TxP"), label = "M3 + pathology x molecular interactions", question = "Do molecular configurations modify pathology sensitivity?", family = "hierarchy", floor_from = "T"),
    m("M4_nl", c("Q_prot", "C", "T", "NL"), label = "M3 + additive nonlinear terms (comparator)", question = "Interaction vs omitted nonlinear main effects", family = "interaction", floor_from = "T"),
    m("M4_both", c("Q_prot", "C", "T", "NL", "TxP"), label = "M3 + nonlinear + interactions", question = "Interactions beyond nonlinear main effects", family = "interaction", floor_from = "T"),
    m("M4_free", c("Q_prot", "C", "T", "TxP"), label = "M3 + interactions, penalty not floored at the main-effect penalty", question = "Audit: does the hierarchical floor suppress interactions?", family = "interaction"),
    m("M1_all", "Q_all", label = "M0 + expanded all-QNP (all roles)", question = "Predictive: all QNP incl. glial/neuronal/morphology", family = "expanded"),
    m("M3_all", c("Q_all", "C", "T"), label = "M0 + all-QNP + composition + molecular", question = "Predictive: everything measured", family = "expanded"),
    m("M1_ps", "Q_ps", label = "M0 + Local pTau/Abeta PS + co-pathology", question = "Regional progression scores in place of direct QNP", family = "expanded"),
    m("M0_C", "C", label = "M0 + composition", question = "Ablation", family = "ablation"),
    m("M0_T", "T", label = "M0 + molecular state", question = "Molecular information given only the global reference", family = "ablation"),
    m("M0_CT", c("C", "T"), label = "M0 + composition + molecular (no QNP)", question = "Ablation: M3 without Q", family = "ablation"),
    m("M1_T", c("Q_prot", "T"), label = "M1 + molecular (no composition)", question = "Ablation: M3 without C", family = "ablation"),
    m("M3_tech", c("Q_prot", "C", "T", "tech"), label = "M3 + technical covariates", question = "Technical sensitivity", family = "sensitivity"),
    m("M2_T0", c("Q_prot", "C", "T0"), label = "M2 + MG4/MG8/astrocyte baselines only", question = "Conventional baselines", family = "representation"),
    m("M2_Tpath", c("Q_prot", "C", "T_path"), label = "M2 + pathway panel", question = "Representation: pathways", family = "representation"),
    m("M2_Tpool", c("Q_prot", "C", "Tpool"), label = "M2 + pooled (population-average) state", question = "Grain: pooled vs within-supertype", family = "representation"),
    m("M2_Tpca", c("Q_prot", "C", "T_pca"), label = "M2 + gene PCA (5 / population x region)", question = "Representation: PCA", family = "representation"),
    m("M2_Trp", c("Q_prot", "C", "T_rp"), label = "M2 + random projections (matched dimension)", question = "Representation: random control", family = "representation"),
    m("M2_Tgene", c("Q_prot", "C", "T_gene"), label = "M2 + gene-level ridge", question = "Representation: genes", family = "representation"),
    m("M0_Tres", "T_res", label = "M0 + molecular state residualized on progression (fold-fitted)", question = "Is shrinkage dominated by disease-associated variation?", family = "residualized"),
    m("M2_Tres", c("Q_prot", "C", "T_res"), label = "M2 + residualized molecular state", question = "Residualized representation beyond pathology and composition", family = "residualized"),
    m("M0_TN", "TN", label = "M0 + neuronal state", question = "Neuronal state given only the global reference", family = "neuronal"),
    m("M2_TN", c("Q_prot", "C", "TN"), label = "M2 + neuronal state", question = "Neuronal state beyond pathology and composition", family = "neuronal"),
    m("M2_TTN", c("Q_prot", "C", "T", "TN"), label = "M2 + glial + neuronal state (separate penalties)", question = "Combined glial and neuronal state", family = "neuronal")
  )
  for (r in c("K_ptau_ns3", "K_glob_ns3", "C_glob_quad")) for (b in c("M0", "M1", "M3")) {
    base <- L[[which(map_chr(L, "id") == b)]]
    L[[length(L) + 1]] <- m(paste0(b, "@", r), base$blocks, ref = r, label = paste0(base$label, " [", r, "]"),
                            question = "Alternative reference function", family = "reference")
  }
  setNames(L, map_chr(L, "id"))
}

MR_GENE_TOP <- 1000
MR_PCA_K <- 5

#' Gene-derived representations for one fold: per population x region, top-variance genes on the
#' training donors, standardized; in-fold PCA (k), Gaussian random projection (same k, fixed seed),
#' and the standardized genes themselves.
mr_gene_blocks <- function(G, tr, te, regions = MR_BROAD_REGIONS, k = MR_PCA_K, top = MR_GENE_TOP) {
  pca <- rp <- gene <- list(train = list(), test = list())
  for (pop in names(G)) for (r in regions) {
    M <- G[[pop]]
    rid <- function(ids) paste(ids, r, sep = "|")
    Xtr <- M[match(rid(tr), rownames(M)), , drop = FALSE]; Xte <- M[match(rid(te), rownames(M)), , drop = FALSE]
    v <- apply(Xtr, 2, stats::var, na.rm = TRUE)
    sel <- order(-v)[seq_len(min(top, sum(is.finite(v))))]
    mu <- colMeans(Xtr[, sel], na.rm = TRUE); s <- sqrt(v[sel])
    z <- function(X) { Z <- sweep(sweep(X[, sel, drop = FALSE], 2, mu, "-"), 2, s, "/"); Z[is.na(Z)] <- 0; Z }
    Ztr <- z(Xtr); Zte <- z(Xte)
    pc <- mr_pca(Ztr, Zte, k)
    nm <- paste(r, pop, sep = "|")
    pca$train[[nm]] <- pc$train; pca$test[[nm]] <- pc$test
    set.seed(MR_SEED + match(pop, names(G)) * 10 + match(r, regions))
    R <- matrix(stats::rnorm(ncol(Ztr) * k), ncol(Ztr), k) / sqrt(ncol(Ztr))
    rtr <- Ztr %*% R; s2 <- apply(rtr, 2, stats::sd)
    rp$train[[nm]] <- sweep(rtr, 2, s2, "/"); rp$test[[nm]] <- sweep(Zte %*% R, 2, s2, "/")
    gene$train[[nm]] <- Ztr; gene$test[[nm]] <- Zte
  }
  pack <- function(x, prefix) {
    tr_m <- do.call(cbind, x$train); te_m <- do.call(cbind, x$test)
    cn <- unlist(imap(x$train, ~ paste(prefix, .y, seq_len(ncol(.x)), sep = "|")))
    colnames(tr_m) <- colnames(te_m) <- cn
    p <- ncol(tr_m)
    list(train = tr_m / sqrt(p), test = te_m / sqrt(p), keep = cn, p = p, scale = 1 / sqrt(p))
  }
  list(T_pca = pack(pca, "PC"), T_rp = pack(rp, "RP"), T_gene = pack(gene, "gene"))
}

#' Low-dimensional molecular and pathology axes for the interaction investigation (fold-fitted):
#'   molecular: PC1-PC4 of the training-standardized T block, and the donor means (over the
#'              broad regions) of the MG4 and astrocyte-activation baselines;
#'   pathology: Global pTau PS and medial-temporal tau (mean of standardized log AT8 area in
#'              HIP and MEC), both standardized on training donors.
#' Interaction block TxP = all products (molecular x pathology). NL = squares of every axis.
mr_axes <- function(A, sT, d_tr, d_te, tr, te, tr_T = tr, te_T = te) {
  pc <- mr_pca(sT$train / sT$scale, sT$test / sT$scale, 4)
  colnames(pc$train) <- colnames(pc$test) <- paste0("Tpc", 1:4)
  t0 <- function(ids, sig) {
    f <- paste("T0", MR_BROAD_REGIONS, sig, sep = "|")
    rowMeans(mr_matrix(A$long, ids, f), na.rm = TRUE)
  }
  mol_tr <- cbind(pc$train, MG4 = t0(tr_T, "MG4"), astro = t0(tr_T, "astro_activation"))
  mol_te <- cbind(pc$test, MG4 = t0(te_T, "MG4"), astro = t0(te_T, "astro_activation"))
  q <- function(ids) mr_matrix(A$long, ids, c("Q|HIP|at8_area", "Q|MEC|at8_area"))
  qtr <- q(tr); qte <- q(te); qm <- colMeans(qtr, na.rm = TRUE); qs <- apply(qtr, 2, stats::sd, na.rm = TRUE)
  mtl <- function(Q) rowMeans(sweep(sweep(Q, 2, qm, "-"), 2, qs, "/"), na.rm = TRUE)
  pat_tr <- cbind(gp = d_tr$gp, mtl_tau = mtl(qtr)); pat_te <- cbind(gp = d_te$gp, mtl_tau = mtl(qte))
  std <- function(a, b) { m <- colMeans(a, na.rm = TRUE); s <- apply(a, 2, stats::sd, na.rm = TRUE)
    f <- function(x) { z <- sweep(sweep(x, 2, m, "-"), 2, s, "/"); z[is.na(z)] <- 0; z }; list(train = f(a), test = f(b)) }
  mol <- std(mol_tr, mol_te); pat <- std(pat_tr, pat_te)
  prod <- function(M, P) do.call(cbind, lapply(colnames(P), function(p) { x <- M * P[, p]; colnames(x) <- paste(colnames(M), p, sep = "x"); x }))
  txp_tr <- prod(mol$train, pat$train); txp_te <- prod(mol$test, pat$test)
  nl_tr <- cbind(mol$train^2, mtl_tau2 = pat$train[, "mtl_tau"]^2); nl_te <- cbind(mol$test^2, mtl_tau2 = pat$test[, "mtl_tau"]^2)
  colnames(nl_tr)[seq_len(ncol(mol$train))] <- colnames(nl_te)[seq_len(ncol(mol$train))] <- paste0(colnames(mol$train), "2")
  blk <- function(a, b) list(train = a / sqrt(ncol(a)), test = b / sqrt(ncol(b)), keep = colnames(a), p = ncol(a), scale = 1 / sqrt(ncol(a)))
  list(TxP = blk(txp_tr, txp_te), NL = blk(nl_tr, nl_te), mol = mol, pat = pat, t_loadings = pc$loadings,
       t_var_share = pc$var_share)
}

#' Every penalized block for one fold, scaled on the training donors. `permute_T` (named donor
#' vector) re-assigns molecular rows across donors (permutation null; same for train and test).
mr_fold_blocks <- function(A, tr, te, G = NULL, permute_T = NULL, needed = NULL) {
  ids <- c(tr, te)
  dict <- A$dict
  blocks <- list()
  names_all <- c("Q_prot", "Q_all", "Q_ps", "C", "T", "T_path", "T0", "Tpool", "tech", "TN")
  for (b in intersect(names_all, needed %||% names_all)) {
    f <- mr_block(dict, b)
    src_ids <- function(x) if (!is.null(permute_T) && b %in% c("T", "T_path", "T0", "Tpool", "TN")) unname(permute_T[x]) else x
    Xtr <- mr_matrix(A$long, src_ids(tr), f); Xte <- mr_matrix(A$long, src_ids(te), f)
    rownames(Xtr) <- tr; rownames(Xte) <- te
    blocks[[b]] <- mr_scale_block(Xtr, Xte)
  }
  if ("T_res" %in% (needed %||% "T_res")) {
    # T residualized on the progression reference and covariates, coefficients from training donors only
    # (07s Section 20): removes the disease-associated component before scaling and shrinkage.
    f <- mr_block(dict, "T")
    src <- function(x) if (!is.null(permute_T)) unname(permute_T[x]) else x
    Xtr <- mr_matrix(A$long, src(tr), f); Xte <- mr_matrix(A$long, src(te), f)
    mu <- colMeans(Xtr, na.rm = TRUE)
    for (j in seq_along(mu)) { Xtr[is.na(Xtr[, j]), j] <- mu[j]; Xte[is.na(Xte[, j]), j] <- mu[j] }
    zd <- function(ids) { d <- A$donors[match(ids, A$donors$donor_id), ]; cbind(1, d$age, d$male, d$gp, d$gp^2) }
    Ztr <- zd(tr); Zte <- zd(te)
    Bt <- qr.solve(Ztr, Xtr)
    Rtr <- Xtr - Ztr %*% Bt; Rte <- Xte - Zte %*% Bt
    dimnames(Rtr) <- list(tr, f); dimnames(Rte) <- list(te, f)
    blocks$T_res <- mr_scale_block(Rtr, Rte)
  }
  if (!is.null(G) && any(c("T_pca", "T_rp", "T_gene") %in% (needed %||% "T_pca"))) blocks <- c(blocks, mr_gene_blocks(G, tr, te))
  if (any(c("TxP", "NL") %in% (needed %||% "TxP"))) {
    d_tr <- A$donors[match(tr, A$donors$donor_id), ]; d_te <- A$donors[match(te, A$donors$donor_id), ]
    ax <- mr_axes(A, blocks$T, d_tr, d_te, tr, te, if (is.null(permute_T)) tr else unname(permute_T[tr]),
                  if (is.null(permute_T)) te else unname(permute_T[te]))
    blocks$TxP <- ax$TxP; blocks$NL <- ax$NL; attr(blocks, "axes") <- ax
  }
  blocks
}

#' Fit every requested model for every requested outcome on one fold.
mr_fit_fold <- function(A, tr, te, models, outcomes, blocks, Y, keep_coef = c("M1", "M3", "M4", "M3_all")) {
  reg <- mr_model_registry()
  d_all <- A$donors
  preds <- list(); info <- list(); coefs <- list()
  for (o in outcomes) {
    yo <- Y %>% filter(outcome == o)
    tr_o <- intersect(tr, yo$donor_id[yo$set == "train"]); te_o <- intersect(te, yo$donor_id[yo$set == "test"])
    if (length(tr_o) < 20 || !length(te_o)) next
    y_tr <- yo$y[match(tr_o, yo$donor_id)]; y_te <- yo$y[match(te_o, yo$donor_id)]
    d_tr <- d_all[match(tr_o, d_all$donor_id), ]; d_te <- d_all[match(te_o, d_all$donor_id), ]
    lam_T <- NA_real_
    for (mid in models) {
      spec <- reg[[mid]]
      if (!all(spec$blocks %in% names(blocks))) next
      x0 <- mr_x0(d_tr, d_te, spec$ref, casi = str_detect(o, "^casi"))
      bl <- lapply(spec$blocks, function(b) {
        bb <- blocks[[b]]; i_tr <- match(tr_o, tr); i_te <- match(te_o, te)
        list(train = bb$train[i_tr, , drop = FALSE], test = bb$test[i_te, , drop = FALSE], scale = bb$scale)
      })
      names(bl) <- spec$blocks
      floors <- NULL
      if (!is.null(spec$floor_from)) {
        if (is.na(lam_T)) {   # the main-effect penalty of the same fold and outcome (M3)
          b3 <- bl[c("Q_prot", "C", "T")]
          lam_T <- mr_gr_fit_predict(y_tr, x0$train, x0$test, b3)$lam[["T"]]
        }
        floors <- setNames(rep(lam_T, 2), c("TxP", "NL"))
      }
      fit <- mr_gr_fit_predict(y_tr, x0$train, x0$test, bl, floors)
      if (mid == "M3") lam_T <- fit$lam[["T"]]
      preds[[length(preds) + 1]] <- tibble(outcome = o, model = mid, donor_id = te_o, y = y_te, pred = fit$pred,
                                           ref_mean = mean(y_tr))
      info[[length(info) + 1]] <- tibble(outcome = o, model = mid, n_train = length(tr_o), edf = fit$edf,
                                         edf_x0 = ncol(x0$train), loo_mse = fit$loo_mse,
                                         lambda = list(fit$lam))
      if (mid %in% keep_coef) coefs[[length(coefs) + 1]] <- imap_dfr(fit$coefs, ~ tibble(outcome = o, model = mid, block = .y,
                                                                                          feature = names(.x), coef = unname(.x)))
    }
  }
  list(pred = bind_rows(preds), info = bind_rows(info), coef = bind_rows(coefs))
}

#' Repeated K-fold donor-disjoint CV over `ids` (the same folds for every model). Outcome
#' construction, block scaling, gene selection, PCA, interaction axes and penalties are all fitted
#' inside each training fold. Parallel over folds with `par` (an lapply-like function).
mr_cv <- function(A, ids, folds, models, outcomes, G = NULL, permute_T = NULL, par = lapply, needed = NULL,
                  Ycache = NULL, keep_coef = c("M1", "M3", "M4", "M3_all")) {
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  res <- par(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    Y <- if (!is.null(Ycache)) Ycache[[paste(tk, collapse = "_")]] else mr_fold_outcomes(A, tr, te)
    bl <- mr_fold_blocks(A, tr, te, G, permute_T, needed)
    out <- mr_fit_fold(A, tr, te, models, outcomes, bl, Y, keep_coef)
    ax <- attr(bl, "axes")
    out$axes <- if (is.null(ax)) NULL else tibble(rep = tk[1], fold = tk[2], component = paste0("Tpc", seq_along(ax$t_var_share)),
                                                   var_share = ax$t_var_share)
    out$imputed <- imap_dfr(bl[intersect(names(bl), c("Q_prot", "Q_all", "C", "T", "Tpool", "tech"))],
                            ~ tibble(block = .y, p = .x$p, imputed_train = .x$imputed_train %||% NA_real_,
                                     imputed_test = .x$imputed_test %||% NA_real_))
    lapply(out, function(x) if (is.null(x) || !nrow(x)) x else mutate(x, rep = tk[1], fold = tk[2]))
  })
  list(pred = bind_rows(map(res, "pred")), info = bind_rows(map(res, "info")), coef = bind_rows(map(res, "coef")),
       axes = bind_rows(map(res, "axes")), imputed = bind_rows(map(res, "imputed")))
}

#' Fold outcomes for every (repeat, fold), computed once and reused across model sets.
mr_outcome_cache <- function(A, folds, par = lapply) {
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  out <- par(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    mr_fold_outcomes(A, tr, te)
  })
  setNames(out, vapply(tasks, paste, character(1), collapse = "_"))
}

#' Held-out performance per model x outcome: R2 (1 - SSE/SST, SST around the training mean,
#' pooled over the folds of a repeat, then averaged over repeats), RMSE, MAE.
mr_perf <- function(pred) {
  pred %>% group_by(outcome, model, rep) %>%
    summarise(r2 = 1 - sum((y - pred)^2) / sum((y - ref_mean)^2), rmse = sqrt(mean((y - pred)^2)),
              mae = mean(abs(y - pred)), n = n(), .groups = "drop") %>%
    group_by(outcome, model) %>%
    summarise(r2_mean = mean(r2), r2_min = min(r2), r2_max = max(r2), rmse = mean(rmse), mae = mean(mae),
              n_donors = max(n), n_repeats = n(), .groups = "drop")
}

#' Paired donor-level comparison of model `b` against `a` for each outcome: per-donor squared
#' errors averaged over repeats, delta R2 = (SSE_a - SSE_b) / SST, donor-bootstrap 95% interval and
#' share of repeats in which b beats a. Positive = b predicts better.
mr_paired <- function(pred, a, b, B = 2000, seed = MR_SEED) {
  set.seed(seed)
  pd <- pred %>% filter(model %in% c(a, b)) %>%
    group_by(outcome, model, donor_id) %>%
    summarise(se = mean((y - pred)^2), st = mean((y - ref_mean)^2), .groups = "drop") %>%
    pivot_wider(names_from = model, values_from = se)
  rep_share <- pred %>% filter(model %in% c(a, b)) %>% group_by(outcome, model, rep) %>%
    summarise(sse = sum((y - pred)^2), .groups = "drop") %>% pivot_wider(names_from = model, values_from = sse) %>%
    group_by(outcome) %>% summarise(share_better = mean(.data[[b]] < .data[[a]]), .groups = "drop")
  pd %>% filter(!is.na(.data[[a]]), !is.na(.data[[b]])) %>% group_by(outcome) %>%
    summarise(n = n(), delta_r2 = (sum(.data[[a]]) - sum(.data[[b]])) / sum(st),
              boot = list({ d <- .data[[a]] - .data[[b]]; s <- st
                vapply(seq_len(B), function(i) { k <- sample.int(length(d), replace = TRUE); sum(d[k]) / sum(s[k]) }, numeric(1)) }),
              .groups = "drop") %>%
    mutate(lo = map_dbl(boot, ~ quantile(.x, 0.025)), hi = map_dbl(boot, ~ quantile(.x, 0.975)),
           p_le0 = map_dbl(boot, ~ mean(.x <= 0))) %>% select(-boot) %>%
    left_join(rep_share, by = "outcome") %>% mutate(model_a = a, model_b = b)
}

#' Donor folds: repeated K-fold, stratified by Global pTau PS tertile.
mr_folds <- function(ids, gp, k = 5, repeats = 10, seed = MR_SEED) {
  set.seed(seed)
  strat <- dplyr::ntile(gp, 3)
  map(seq_len(repeats), function(r) {
    f <- integer(length(ids))
    for (s in unique(strat)) { i <- which(strat == s); f[i] <- sample(rep(seq_len(k), length.out = length(i))) }
    setNames(f, ids)
  })
}

# --- regional pathological sparing (secondary analysis) ------------------------------------------------

#' Held-out explanation of a region's tau-specific progression beyond the global score.
#' Outcome: Local pTau PS of `region` (and, as a corroborating outcome, log AT8 % area there).
#' S0: ns(Global pTau PS, 3 df; training knots) + age + sex  ->  expected Local PS given global;
#' its residual is the disproportionate regional involvement D. S_C / S_T / S_CT add that region's
#' composition / molecular state. `global = "other"` replaces Global pTau PS by the mean of the
#' standardized Local pTau PS of the cortical regions that exclude the target region and the
#' medial temporal lobe (DFC, MTG, STG, V1C), a restricted check on part-whole coupling.
#' Performance: share of S0's held-out residual SSE explained (1 - SSE_model / SSE_S0).
mr_sparing_cv <- function(A, region, ids, folds, outcome = c("lp", "at8"), global = c("gp", "other"), par = lapply) {
  outcome <- match.arg(outcome); global <- match.arg(global)
  yf <- if (outcome == "lp") paste("PS", region, "lp", sep = "|") else paste("Q", region, "at8_area", sep = "|")
  other <- paste("PS", setdiff(c("DFC", "MTG", "STG", "V1C"), region), "lp", sep = "|")
  fC <- A$dict %>% filter(prefix == "C", .data$region == !!region) %>% pull(feature)
  fT <- A$dict %>% filter(prefix %in% c("T", "T0"), .data$region == !!region) %>% pull(feature)
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  res <- par(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    y_tr <- drop(mr_matrix(A$long, tr, yf)); y_te <- drop(mr_matrix(A$long, te, yf))
    d_tr <- A$donors[match(tr, A$donors$donor_id), ]; d_te <- A$donors[match(te, A$donors$donor_id), ]
    if (global == "gp") { g_tr <- d_tr$gp; g_te <- d_te$gp } else {
      Mtr <- mr_matrix(A$long, tr, other); Mte <- mr_matrix(A$long, te, other)
      mu <- colMeans(Mtr, na.rm = TRUE); s <- apply(Mtr, 2, stats::sd, na.rm = TRUE)
      g_tr <- rowMeans(sweep(sweep(Mtr, 2, mu, "-"), 2, s, "/"), na.rm = TRUE)
      g_te <- rowMeans(sweep(sweep(Mte, 2, mu, "-"), 2, s, "/"), na.rm = TRUE)
    }
    sp <- rs_fit_spline(g_tr, 3)
    X0 <- function(d, g) cbind(1, d$age, d$male, rs_ns_eval(sp, g))
    x0tr <- X0(d_tr, g_tr); x0te <- X0(d_te, g_te)
    bC <- mr_scale_block(mr_matrix(A$long, tr, fC), mr_matrix(A$long, te, fC))
    bT <- mr_scale_block(mr_matrix(A$long, tr, fT), mr_matrix(A$long, te, fT))
    specs <- list(S0 = list(), S_C = list(C = bC), S_T = list(T = bT), S_CT = list(C = bC, T = bT))
    imap_dfr(specs, function(bl, nm) {
      f <- mr_gr_fit_predict(y_tr, x0tr, x0te, bl)
      tibble(model = nm, donor_id = te, y = y_te, pred = f$pred, ref_mean = mean(y_tr), edf = f$edf, rep = tk[1], fold = tk[2])
    })
  })
  bind_rows(res) %>% mutate(region = region, outcome = outcome, global = global)
}

#' Summaries of mr_sparing_cv(): share of S0 residual explained, per repeat then averaged, and a
#' donor-bootstrap interval for the paired comparison with S0.
mr_sparing_summary <- function(sp, B = 2000, seed = MR_SEED) {
  set.seed(seed)
  keys <- c("region", "outcome", "global", "rep", "donor_id")
  base <- sp %>% filter(model == "S0") %>% transmute(across(all_of(keys)), se0 = (y - pred)^2)
  stopifnot("one baseline row per configuration x repeat x donor" = !anyDuplicated(base[keys]))
  sp %>% filter(model != "S0") %>% mutate(se = (y - pred)^2) %>% left_join(base, by = keys, relationship = "many-to-one") %>%
    group_by(region, outcome, global, model) %>%
    summarise(n = n_distinct(donor_id),
              share = 1 - sum(se) / sum(se0),
              by_rep = list(tapply(se, rep, sum) / tapply(se0, rep, sum)),
              boot = list({ dd <- tibble(donor_id, se, se0) %>% group_by(donor_id) %>% summarise(se = mean(se), se0 = mean(se0))
                vapply(seq_len(B), function(i) { k <- sample.int(nrow(dd), replace = TRUE); 1 - sum(dd$se[k]) / sum(dd$se0[k]) }, numeric(1)) }),
              r2_S0 = NA_real_, .groups = "drop") %>%
    mutate(lo = map_dbl(boot, ~ quantile(.x, 0.025)), hi = map_dbl(boot, ~ quantile(.x, 0.975)),
           share_rep_positive = map_dbl(by_rep, ~ mean(1 - .x > 0))) %>% select(-boot, -by_rep)
}

# --- descriptive feature-level screens (full cohort; not held-out) ------------------------------------

#' For each feature: coefficient of the standardized feature in lm(y ~ adjust + feature) on the
#' donors where both are present, with t-test p and BH q across the features screened.
mr_screen <- function(y, ids, Xadj, Fm) {
  map_dfr(colnames(Fm), function(f) {
    x <- Fm[, f]; ok <- !is.na(x) & !is.na(y) & stats::complete.cases(Xadj)
    if (sum(ok) < 20 || stats::sd(x[ok]) == 0) return(tibble(feature = f, n = sum(ok), beta = NA_real_, se = NA_real_, p = NA_real_))
    z <- (x[ok] - mean(x[ok])) / stats::sd(x[ok])
    X <- cbind(1, Xadj[ok, , drop = FALSE], z)
    fit <- stats::lm.fit(X, y[ok])
    df <- sum(ok) - fit$rank; s2 <- sum(fit$residuals^2) / df
    XtXi <- chol2inv(qr.R(fit$qr)); j <- ncol(X)
    b <- fit$coefficients[j]; se <- sqrt(s2 * XtXi[j, j])
    tibble(feature = f, n = sum(ok), beta = unname(b), se = se, p = 2 * stats::pt(-abs(b / se), df))
  }) %>% mutate(q = stats::p.adjust(p, "BH"))
}

#' Finite-contrast interaction screen (descriptive, full cohort): for molecular axis m and pathology
#' axis a, y ~ adjust + a + m + a:m (a, m standardized). The modelled pathology sensitivity at the
#' molecular P25 and P75 and their difference (= beta_int x IQR(m)), with a donor-bootstrap interval.
#' `support` = share of donors in the upper pathology tertile among the lower and the upper
#' molecular tertile (both must be populated for the contrast to be inside the joint support).
mr_interaction_contrast <- function(y, Xadj, a, m, B = 1000, seed = MR_SEED) {
  set.seed(seed)
  ok <- !is.na(y) & !is.na(a) & !is.na(m) & stats::complete.cases(Xadj)
  y <- y[ok]; Xa <- Xadj[ok, , drop = FALSE]; a <- as.numeric(scale(a[ok])); m <- as.numeric(scale(m[ok]))
  q <- stats::quantile(m, c(0.25, 0.75))
  est <- function(i) {
    X <- cbind(1, Xa[i, , drop = FALSE], a[i], m[i], a[i] * m[i])
    b <- stats::lm.fit(X, y[i])$coefficients; k <- length(b)
    c(slope_lo = b[k - 2] + b[k] * q[1], slope_hi = b[k - 2] + b[k] * q[2], diff = b[k] * (q[2] - q[1]))
  }
  e <- est(seq_along(y))
  bs <- t(replicate(B, est(sample.int(length(y), replace = TRUE))))
  mt <- dplyr::ntile(m, 3); at <- dplyr::ntile(a, 3)
  tibble(n = length(y), slope_at_m_p25 = unname(e[1]), slope_at_m_p75 = unname(e[2]), diff = unname(e[3]),
         lo = stats::quantile(bs[, 3], 0.025, na.rm = TRUE), hi = stats::quantile(bs[, 3], 0.975, na.rm = TRUE),
         p_boot = 2 * min(mean(bs[, 3] <= 0, na.rm = TRUE), mean(bs[, 3] >= 0, na.rm = TRUE)),
         support_low_m = mean(at[mt == 1] == 3), support_high_m = mean(at[mt == 3] == 3))
}

# --- generic held-out comparison (positive control, spike-in, focused cohorts) ---------------------------

#' Held-out comparison for an arbitrary donor-level outcome `y` (named by donor): X0 = intercept +
#' `covars` + optional reference function `ref` of Global pTau PS (M2 terms or none); `sets` is a
#' named list of feature-id vectors (each element one penalized block). REML penalties.
#' `y` may instead be an outcome name ("casi", "mem_level", ...): it is then rebuilt inside each
#' training fold by mr_fold_outcomes() (or taken from `Ycache`, keyed "repeat_fold").
mr_cv_simple <- function(A, y, folds, sets, covars = c("age", "male", "education"), ref = c("M2", "none"),
                         par = lapply, Ycache = NULL) {
  ref <- match.arg(ref)
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  yname <- if (is.character(y)) y else NULL
  if (!is.null(yname) && str_detect(yname, "^casi")) covars <- union(covars, "casi_interval")
  bind_rows(par(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    if (!is.null(yname)) {
      Y <- if (!is.null(Ycache)) Ycache[[paste(tk, collapse = "_")]] else mr_fold_outcomes(A, tr, te)
      Y <- Y %>% filter(outcome == yname)
      y <- setNames(Y$y, Y$donor_id)
      tr <- intersect(tr, Y$donor_id[Y$set == "train"]); te <- intersect(te, Y$donor_id[Y$set == "test"])
    }
    d_tr <- A$donors[match(tr, A$donors$donor_id), ]; d_te <- A$donors[match(te, A$donors$donor_id), ]
    X0 <- function(d) { X <- cbind(1, as.matrix(d[covars])); if (ref == "M2") X <- cbind(X, d$gp, d$gp^2); X }
    x0tr <- X0(d_tr); x0te <- X0(d_te)
    imap_dfr(sets, function(fs, nm) {
      bl <- lapply(fs, function(f) mr_scale_block(mr_matrix(A$long, tr, f), mr_matrix(A$long, te, f)))
      if (length(bl)) names(bl) <- if (is.null(names(fs))) paste0("B", seq_along(fs)) else names(fs)
      ytr <- unname(y[tr]); yte <- unname(y[te])
      fit <- mr_gr_fit_predict(ytr, x0tr, x0te, bl)
      tibble(model = nm, donor_id = te, y = yte, pred = fit$pred, ref_mean = mean(ytr), edf = fit$edf,
             rep = tk[1], fold = tk[2])
    })
  }))
}

# --- interfaces for later representations and notebooks ------------------------------------------------

#' Read an external molecular representation (e.g. a frozen pretrained encoder's cell embeddings
#' pooled to donor x region x population) into the long feature format, prefix "Temb". Expected CSV
#' columns: donor_id, brain_region, population, model, dim_1 ... dim_k. The block then enters any
#' model exactly as T_pca / T_rp do (add it to A$long and A$dict and to mr_block()).
mr_embedding_features <- function(path) {
  read_csv(path, show_col_types = FALSE) %>%
    pivot_longer(starts_with("dim_"), names_to = "dim", values_to = "value") %>%
    transmute(donor_id, feature = paste("Temb", brain_region, population, paste(model, dim, sep = "_"), sep = "|"), value)
}

#' Donor-wide and regional-deviation decomposition of molecular features: per feature family
#' (population x pathway), the donor mean over the available broad regions of the region-standardized
#' values (donor-wide component) and each region's deviation from it (regional component). The
#' donor-wide component is not removed from anything; both are exported.
mr_donor_region_decomposition <- function(long, dict, regions = MR_BROAD_REGIONS) {
  f <- dict %>% filter(prefix %in% c("T", "T0"), region %in% regions) %>% select(feature, prefix, region, population, variable)
  long %>% inner_join(f, by = "feature") %>%
    group_by(feature) %>% mutate(z = (value - mean(value)) / stats::sd(value)) %>% ungroup() %>%
    group_by(donor_id, prefix, population, variable) %>%
    mutate(donor_wide = mean(z), n_regions = n(), regional_deviation = z - donor_wide) %>% ungroup()
}
