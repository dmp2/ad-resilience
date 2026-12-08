# ---------------------------------------------------------------------------------------------------
# Notebook 10: cellular specialization, condition and morphological maintenance (prefix `cs_`, seed 20261207).
#
# Used by R/notebooks/10s_seaad_cellular_specialization_supplement.qmd (record) and
# R/notebooks/10_seaad_cellular_specialization.qmd (main report).
#
# Conventions
#   * Grain: every released pseudobulk row is donor x region x supertype x library (cli.omics_supertype_programs).
#     A "sample" is a donor x region dissection: the release identifies no tissue sample below it
#     (sample_name is 1:1 with library_prep). Libraries are nested in samples, samples in donors.
#   * Three molecular representations are kept side by side:
#       relative   - competitive programme score (TMM log-CPM, per-gene z, matched background), within population;
#       yield      - log2 total UMIs per captured nucleus (not calibrated transcription);
#       programme  - log2 programme UMIs per captured nucleus (yield x programme share).
#     Programme share of library UMIs (log2) is the cross-population comparable relative measure.
#   * Pathology slopes are cross-sectional associations with Global pTau PS, not deterioration rates.
#   * Measurement eligibility: >= 20 captured nuclei (MR_MIN_NUCLEI). Fewer nuclei is "insufficient recovery",
#     never neuronal loss.
#   * Reuses an_* (seaad_anatomy.R), ba_* (seaad_biology_anatomy.R), mr_* (seaad_molecular.R) unchanged.
# ---------------------------------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(tibble); library(dplyr); library(tidyr); library(purrr); library(stringr); library(readr)
})

CS_SEED <- 20261207
CS_MIN_NUCLEI <- 20
#: primary programmes: the four notebook 07 primary systems + the notebook 10 structural addition
CS_PROG <- c(oxphos = "energetic (OXPHOS)", cyto_translation = "biosynthetic (cytoplasmic translation)",
             proteasome = "proteostatic (proteasome)", synapse_maintenance = "synaptic maintenance",
             axodendritic_transport = "structural (axo-dendritic transport)")
#: focus subclass x region sets for the supertype analyses (Experiment A)
CS_FOCUS <- tribble(
  ~population, ~region, ~role,
  "EC IT", "MEC", "entorhinal excitatory IT-type",
  "L2/3 IT", "MTG", "neocortical superficial excitatory IT-type",
  "Sub-CA1", "HIP", "hippocampal CA1 / subicular excitatory",
  "CA2-4", "HIP", "hippocampal CA2-4 excitatory",
  "DG", "HIP", "dentate granule",
  "Sst", "MEC", "entorhinal Sst interneurons",
  "Pvalb", "MEC", "entorhinal Pvalb interneurons")
#: a supertype enters the supertype-resolved models if >= this many donors measure it adequately
CS_MIN_SUPERTYPE_DONORS <- 20
#: lineage (object stem) -> population label used throughout
CS_LINEAGE <- c("EC-IT" = "EC IT", "L23-IT" = "L2/3 IT", "Sub-CA1" = "Sub-CA1", "CA2-4" = "CA2-4", "DG" = "DG", "Sst" = "Sst",
                "Pvalb" = "Pvalb", "Astrocyte" = "Astrocyte", "Oligodendrocyte" = "Oligodendrocyte", "OPC" = "OPC", "Immune" = "Micro-PVM")
CS_NEURONAL <- c("EC IT", "L2/3 IT", "Sub-CA1", "CA2-4", "DG", "Sst", "Pvalb")
CS_GLIAL <- c("Astrocyte", "Oligodendrocyte", "OPC", "Micro-PVM")

cs_paths <- function(root) {
  list(out_dir = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization"),
       lib_programs = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization", "supertype_library_programs.csv.gz"),
       rel_scores = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization", "supertype_relative_scores.csv.gz"),
       prog_prov = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization", "supertype_programs_provenance.json"),
       panel = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization", "supertype_programme_panel.csv"),
       lib_audit = file.path(root, "data", "derivatives", "sea-ad", "omics_inventory", "library_obs_audit.csv.gz"),
       nb09_dir = file.path(root, "data", "derivatives", "sea-ad", "biological_anatomical_resilience"),
       frozen_dir = file.path(root, "results", "frozen"))
}

# --- registry ------------------------------------------------------------------------------------------

#' The notebook 10 hypothesis registry, fixed (and frozen to results/frozen/nb10_hypothesis_registry_20261205.txt)
#' before any notebook 10 association was computed. Families are BH-corrected separately; F-R is judged by
#' paired held-out intervals only. Ids are stable.
cs_registry <- function() {
  P5 <- names(CS_PROG)
  fa <- crossing(CS_FOCUS %>% select(population, region), property = c("yield", paste0("rel_", P5))) %>%
    mutate(family = "F-A supertype-differential pathology slope", test = "Wald: supertype-specific Global pTau PS slopes are equal (random donor intercept)",
           outcome = property, predictor = "supertype x Global pTau PS")
  fa0 <- CS_FOCUS %>% select(population, region) %>%
    mutate(family = "F-A0 differential measurability", test = "cluster-robust Wald: supertype-specific logistic slopes of adequate measurement (>= 20 nuclei) on Global pTau PS are equal",
           outcome = "adequately measured", predictor = "supertype x Global pTau PS", property = "measurability")
  fb1 <- tribble(~population, ~region,
                 "EC IT", "MEC", "Sst", "MEC", "Pvalb", "MEC", "L2/3 IT", "MTG", "Sst", "MTG", "Pvalb", "MTG",
                 "Sub-CA1", "HIP", "CA2-4", "HIP", "DG", "HIP",
                 "Astrocyte", "MEC", "Oligodendrocyte", "MEC", "OPC", "MEC", "Micro-PVM", "MEC") %>%
    mutate(family = "F-B shared and selective yield", outcome = "selective yield (library-centred)", predictor = "Global pTau PS", property = "selective_yield",
           test = "OLS slope per SD (age, sex), donor bootstrap")
  fb2 <- tibble(population = "all lineages in the library", region = c("MEC", "MTG", "HIP", "DFC"), family = "F-B shared and selective yield",
                outcome = "shared yield (library component)", predictor = "Global pTau PS", property = "shared_yield", test = "OLS slope per SD (age, sex), donor bootstrap")
  fb3 <- tibble(population = "all lineages in the library", region = "MEC, MTG, HIP, DFC", family = "F-B shared and selective yield",
                outcome = "shared yield (library component)", predictor = c("RIN", "PMI", "brain pH"), property = "shared_yield",
                test = "random-intercept REML over the four regions, age, sex, region, Global pTau PS")
  mo <- tribble(~region, ~outcome, ~population,
                "MEC", "micro|MEC|Grey matter|neun_cell_area", "EC IT", "DFC", "micro|DFC|Grey matter|neun_cell_area", "L2/3 IT",
                "MTG", "micro|MTG|Grey matter|neun_cell_area", "L2/3 IT", "HIP", "micro|HIP|CA1|neun_cell_area", "Sub-CA1")
  fc1 <- crossing(mo, predictor = c("shared yield", "selective yield")) %>% mutate(property = str_replace(predictor, " ", "_"))
  fc2 <- crossing(mo, property = paste0("rel_", c("cyto_translation", "oxphos", "axodendritic_transport"))) %>% mutate(predictor = property)
  fc3 <- mo %>% mutate(outcome = str_replace(outcome, "neun_cell_area", "nucleus_area"), predictor = "shared yield", property = "shared_yield")
  fc4 <- tribble(~region, ~outcome, ~population, ~predictor, ~property,
                 "HIP", "micro|HIP|CA1|neun_cell_area", "CA1_1", "supertype yield", "supertype_yield",
                 "HIP", "micro|HIP|Sub|neun_cell_area", "Sub_1", "supertype yield", "supertype_yield")
  fc <- bind_rows(fc1, fc2, fc3, fc4) %>% mutate(family = "F-C molecular-morphological", test = "OLS per SD (age, sex, ns(Global pTau PS, 3)), donor bootstrap")
  d_out <- c("micro|MEC|Grey matter|neun_density", "micro|MEC|Grey matter|neun_cell_area")
  d_add <- c("EC IT selective yield", "MEC shared yield", "EC IT rel_oxphos", "EC IT rel_axodendritic_transport", "MEC MG4",
             "MEC astrocyte nt_reuptake", "MEC oligodendrocyte ensheathment")
  d_int <- c("MEC AT8 x EC IT selective yield", "MEC AT8 x MEC MG4", "EC IT selective yield x MEC MG4")
  fd <- bind_rows(crossing(outcome = d_out, predictor = d_add) %>% mutate(property = "additive (joint model)", test = "joint OLS: s(P) + AT8 + all seven terms; coefficient per SD"),
                  crossing(outcome = d_out, predictor = d_int) %>% mutate(property = "interaction", test = "joint additive model + one product term (both main effects); OLS")) %>%
    mutate(family = "F-D intrinsic-extrinsic (MEC)", population = "EC IT + MEC glia", region = "MEC")
  fg <- crossing(predictor = c("MEC shared yield", "EC IT selective yield", "EC IT rel_axodendritic_transport", "MEC NeuN profile area"),
                 outcome = c("mri|ctx_entorhinal", "casi", "mem_level", "common3_level")) %>%
    mutate(family = "F-G return to anatomy and cognition (secondary)", population = "EC IT / MEC", region = "MEC", property = predictor,
           test = if_else(outcome == "mri|ctx_entorhinal", "OLS: age, sex, hemisphere, ns(Global pTau PS, 3)", "OLS: notebook 06 M2 reference (age, sex, education, PS, PS^2 [+ CASI interval])"))
  fr <- crossing(outcome = c("micro|MEC|Grey matter|neun_density", "micro|MEC|Grey matter|neun_cell_area",
                             "micro|MTG|Grey matter|neun_density", "micro|MTG|Grey matter|neun_cell_area"),
                 predictor = c("R2 supertype-resolved vs R1 subclass", "R3 subclass + supertype composition vs R1 subclass")) %>%
    mutate(family = "F-R representation (held out)", population = if_else(str_detect(outcome, "MEC"), "EC IT", "L2/3 IT"),
           region = if_else(str_detect(outcome, "MEC"), "MEC", "MTG"), property = "representation",
           test = "paired held-out delta R2 (5-fold x 10, identical donors and folds; REML ridge; all transformations refitted in training folds)")
  bind_rows(fa, fa0, fb1, fb2, fb3, fc, fd, fg, fr) %>%
    group_by(family) %>% mutate(hypothesis_id = paste0(str_extract(family, "^F-[A-Z0-9]+"), ".", row_number())) %>% ungroup() %>%
    select(hypothesis_id, family, population, region, property, outcome, predictor, test)
}

# --- data -----------------------------------------------------------------------------------------------

#' Library-level programme rows joined to the library audit (sort plan, QC, tissue quality, severity).
cs_read_library <- function(cp) {
  lp <- read_csv(cp$lib_programs, show_col_types = FALSE, guess_max = 1e5)
  la <- read_csv(cp$lib_audit, show_col_types = FALSE, guess_max = 1e5) %>%
    transmute(lineage, supertype = Supertype, library_prep, facs_plan = facs_population_plan, neun_fans = `NeuN positive fraction on FANS`,
              severe = `Severely Affected Donor` == "Y", rin = RIN, pmi = PMI, brain_ph = `Brain pH`, lib_pass = library_prep_pass_fail,
              reads_per_cell = GEX_Mean_raw_reads_per_cell, saturation = GEX_sequencing_saturation, audit_umi = total_umi)
  out <- lp %>% left_join(la, by = c("lineage", "supertype", "library_prep"))
  stopifnot("every programme row matches one audit row" = nrow(out) == nrow(lp) && !anyNA(out$audit_umi),
            "programme and audit UMI totals agree" = max(abs(out$total_umi - out$audit_umi) / pmax(out$audit_umi, 1)) < 1e-9)
  out %>% select(-audit_umi) %>%
    mutate(population = unname(CS_LINEAGE[lineage]),
           # the Immune object mixes microglia / PVM with lymphocytes and monocytes: keep the Micro-PVM supertypes only
           keep = lineage != "Immune" | str_starts(supertype, "Micro-PVM"),
           planned_neun = as.numeric(str_extract(facs_plan, "^\\d+")) / 100) %>% filter(keep) %>% select(-keep)
}

#' Aggregate library rows to a grain (any set of grouping columns): nuclei, UMIs, programme UMIs; nucleus-weighted
#' library depth and multiome share; derived yield (log2 UMI / nucleus), programme UMIs per nucleus and share.
cs_aggregate <- function(lib, ...) {
  pc <- grep("^umi_", names(lib), value = TRUE)
  # summarise() evaluates sequentially: every nucleus-weighted quantity is computed before n_nuclei is summed
  lib %>% group_by(...) %>%
    summarise(log_reads = log(stats::weighted.mean(reads_per_cell, n_nuclei, na.rm = TRUE)),
              frac_multiome = sum(n_nuclei[method == "10xMulti"]) / sum(n_nuclei),
              planned_neun = stats::weighted.mean(planned_neun, n_nuclei, na.rm = TRUE),
              n_libraries = n_distinct(library_prep), n_nuclei = sum(n_nuclei),
              across(c(total_umi, mt_umi, all_of(pc)), sum), .groups = "drop") %>%
    mutate(yield = log2(total_umi / n_nuclei + 1), mt_frac = mt_umi / total_umi,
           across(all_of(pc), list(pn = ~ log2(.x / n_nuclei + 1), share = ~ log2(.x / total_umi)), .names = "{.fn}_{str_remove(.col, '^umi_')}"))
}

# --- measurement support --------------------------------------------------------------------------------

#' Repeatability across libraries: one-way random-effects ICC(1) of y over groups g (unbalanced ANOVA
#' estimator with the n0 correction), using only groups with >= 2 observations. Repeatability across library
#' preparations of the same dissection, not tissue-level validity.
cs_icc <- function(y, g) {
  ok <- is.finite(y); y <- y[ok]; g <- g[ok]
  k <- table(g); keep <- g %in% names(k)[k >= 2]; y <- y[keep]; g <- factor(g[keep])
  if (nlevels(g) < 5) return(c(icc = NA_real_, groups = nlevels(g), n = length(y)))
  ni <- tabulate(g); N <- sum(ni); a <- length(ni)
  m <- tapply(y, g, mean); msb <- sum(ni * (m - mean(y))^2) / (a - 1); msw <- sum((y - m[g])^2) / (N - a)
  n0 <- (N - sum(ni^2) / N) / (a - 1)
  c(icc = (msb - msw) / (msb + (n0 - 1) * msw), groups = a, n = N)
}

#' Measurement status of each population (or supertype) for every donor x region:
#'   region not sampled  - the donor has no library from the region (any lineage);
#'   not recovered       - the region was sampled but no nucleus of this population was captured;
#'   insufficient        - 1-19 captured nuclei;
#'   adequate            - >= 20 captured nuclei.
cs_status <- function(lib_all, agg, key = "population") {
  sampled <- lib_all %>% distinct(donor_id, brain_region)
  grid <- crossing(sampled %>% distinct(donor_id), agg %>% distinct(across(all_of(c(key, "brain_region")))))
  grid %>% left_join(sampled %>% mutate(sampled = TRUE), by = c("donor_id", "brain_region")) %>%
    left_join(agg %>% select(all_of(c("donor_id", "brain_region", key, "n_nuclei"))), by = c("donor_id", "brain_region", key)) %>%
    mutate(status = case_when(is.na(sampled) ~ "region not sampled", is.na(n_nuclei) | n_nuclei == 0 ~ "not recovered",
                              n_nuclei < CS_MIN_NUCLEI ~ "insufficient", TRUE ~ "adequate"),
           status = factor(status, c("adequate", "insufficient", "not recovered", "region not sampled"))) %>% select(-sampled)
}

# --- Experiment A: supertype-resolved profiles and slopes ------------------------------------------------

#' Supertype-differential pathology model for one property within one subclass x region:
#'   y ~ 0 + supertype + supertype:zP + age + male [+ log_reads + frac_multiome] + (1 | donor)   (REML, ba_lmm)
#' zP is Global pTau PS standardized over the 84 donors. Returns per-supertype adjusted means at the reference
#' pathology (zP = zref; covariates at their means), per-supertype slopes per SD and the Wald test of equal slopes.
cs_supertype_model <- function(d, yvar, zref, technical = TRUE) {
  d <- d %>% filter(is.finite(.data[[yvar]]), !is.na(zgp), !is.na(age))
  st <- sort(unique(d$supertype)); if (length(st) < 2) return(NULL)
  S <- sapply(st, function(s) as.numeric(d$supertype == s)); colnames(S) <- paste0("st|", st)
  SP <- S * d$zgp; colnames(SP) <- paste0("slope|", st)
  cov <- cbind(age = d$age - mean(d$age), male = d$male - mean(d$male))
  if (technical) cov <- cbind(cov, log_reads = d$log_reads - mean(d$log_reads), multi = d$frac_multiome - mean(d$frac_multiome))
  cov <- cov[, apply(cov, 2, stats::sd) > 0, drop = FALSE]
  X <- cbind(S, SP, cov)
  f <- ba_lmm(d[[yvar]], X, d$donor_id)
  tq <- stats::qt(0.975, f$df)
  het <- ba_wald_equal(f, colnames(SP))
  per <- map_dfr(st, function(s) {
    l <- setNames(numeric(length(f$coef)), names(f$coef)); l[paste0("st|", s)] <- 1; l[paste0("slope|", s)] <- zref
    m <- sum(l * f$coef); ms <- sqrt(drop(t(l) %*% f$V %*% l))
    tibble(supertype = s, n_donors = sum(d$supertype == s), ref_mean = m, ref_se = ms,
           slope = f$coef[[paste0("slope|", s)]], slope_se = f$se[[paste0("slope|", s)]]) %>%
      mutate(slope_lo = slope - tq * slope_se, slope_hi = slope + tq * slope_se, slope_p = 2 * stats::pt(-abs(slope / slope_se), f$df))
  })
  # common slope model (one slope) for the subclass-level summary within the same rows
  Xc <- cbind(S, zgp = d$zgp, cov); fc <- ba_lmm(d[[yvar]], Xc, d$donor_id)
  list(per = per, het = het %>% mutate(n_obs = f$n, n_donors = f$n_donors, n_supertypes = length(st), icc = f$icc),
       common = tibble(common_slope = fc$coef[["zgp"]], common_se = fc$se[["zgp"]], common_df = fc$df))
}

#' Measurability: logistic models of adequate measurement (>= 20 nuclei) per supertype among sampled regions,
#'   adequate ~ 0 + supertype + supertype:zP (+ severe as sensitivity), donor-clustered Wald test of equal slopes.
cs_measurability <- function(st_status, donors) {
  d <- st_status %>% filter(status != "region not sampled") %>% left_join(donors %>% select(donor_id, zgp, severe), by = "donor_id") %>%
    mutate(y = as.numeric(status == "adequate"))
  # a supertype adequately measured in (almost) every sampled donor, or in almost none, has a separated logistic
  # fit and no estimable slope: it is reported, not tested
  cls <- d %>% group_by(supertype) %>% summarise(n_adequate = sum(y), n_not = sum(1 - y), prop_adequate = mean(y), n_sampled = n(), .groups = "drop") %>%
    mutate(estimable = n_adequate >= 3 & n_not >= 3)
  d <- d %>% filter(supertype %in% cls$supertype[cls$estimable])
  st <- sort(unique(d$supertype))
  if (length(st) < 2) return(list(slopes = cls %>% mutate(logit_slope = NA_real_, logit_se = NA_real_),
                                  het = tibble(chi2 = NA_real_, df = NA_real_, p = NA_real_, n_donors = n_distinct(d$donor_id), n_rows = nrow(d), n_estimable = length(st))))
  S <- sapply(st, function(s) as.numeric(d$supertype == s)); colnames(S) <- paste0("st|", st)
  SP <- S * d$zgp; colnames(SP) <- paste0("slope|", st)
  mm <- cbind(S, SP)
  fit <- suppressWarnings(stats::glm.fit(mm, d$y, family = stats::binomial()))
  # donor-clustered sandwich covariance (the supertypes of one donor are not independent)
  mu <- fit$fitted.values; r <- d$y - mu; W <- mu * (1 - mu)
  b <- fit$coefficients; names(b) <- colnames(mm)
  bread <- tryCatch(solve(crossprod(mm * sqrt(W))), error = function(e) NULL)
  slopes <- cls %>% left_join(tibble(supertype = st, logit_slope = unname(b[colnames(SP)])), by = "supertype")
  if (is.null(bread)) return(list(slopes = slopes %>% mutate(logit_se = NA_real_), het = tibble(chi2 = NA_real_, df = NA_real_, p = NA_real_)))
  U <- rowsum(mm * r, d$donor_id); G <- nrow(U); V <- bread %*% crossprod(U) %*% bread * G / (G - 1)
  dimnames(V) <- list(colnames(mm), colnames(mm))
  slopes <- slopes %>% left_join(tibble(supertype = st, logit_se = unname(sqrt(diag(V))[colnames(SP)])), by = "supertype")
  k <- length(st); L <- matrix(0, k - 1, ncol(mm), dimnames = list(NULL, colnames(mm)))
  for (i in seq_len(k - 1)) { L[i, colnames(SP)[1]] <- 1; L[i, colnames(SP)[i + 1]] <- -1 }
  dd <- L %*% b; W2 <- drop(t(dd) %*% solve(L %*% V %*% t(L)) %*% dd)
  list(slopes = slopes, het = tibble(chi2 = W2, df = k - 1, p = stats::pchisq(W2, k - 1, lower.tail = FALSE), n_donors = G, n_rows = nrow(d), n_estimable = k))
}

#' Exact shift-share decomposition of a subclass-level quantity into within-supertype and redistribution parts.
#' For donor d, subclass quantity Q_d = sum_s w_ds q_ds (yield: w = nucleus share, q = UMI per nucleus;
#' programme share: w = UMI share, q = programme share). Relative to the cohort reference (wbar_s, qbar_s):
#'   Q_d - Qbar = sum wbar (q - qbar) [within] + sum (w - wbar) qbar [redistribution] + sum (w - wbar)(q - qbar) [joint].
#' q is set to qbar where a supertype has no nucleus (it then contributes nothing). Linear (not log) scale, so the
#' identity is exact; the parts are expressed as % of the reference Qbar.
cs_shift_share <- function(st_agg, num, den) {
  x <- st_agg %>% group_by(donor_id) %>% mutate(w = .data[[den]] / sum(.data[[den]]), q = .data[[num]] / .data[[den]]) %>% ungroup()
  ref <- x %>% group_by(supertype) %>% summarise(wbar = sum(w) / n_distinct(x$donor_id), qbar = sum(.data[[num]]) / sum(.data[[den]]), .groups = "drop")
  ref <- ref %>% mutate(wbar = wbar / sum(wbar))
  full <- x %>% select(donor_id, supertype, w, q) %>% complete(donor_id, supertype, fill = list(w = 0)) %>%
    left_join(ref, by = "supertype") %>% mutate(q = if_else(is.na(q) | w == 0, qbar, q))
  Qbar <- sum(ref$wbar * ref$qbar)
  full %>% group_by(donor_id) %>%
    summarise(total = sum(w * q) - Qbar, within = sum(wbar * (q - qbar)), redistribution = sum((w - wbar) * qbar),
              joint = sum((w - wbar) * (q - qbar)), .groups = "drop") %>%
    mutate(across(c(total, within, redistribution, joint), ~ 100 * .x / Qbar), Qbar = Qbar)
}

# --- Experiment B: shared and selective yield --------------------------------------------------------------

#' Two-way additive decomposition of library x lineage yield within each region:
#'   y_lp = mu_{p} + L_l + S_lp   (least squares; L centred within region)
#' L_l = shared (library-wide) component, S_lp = selective (population-in-library) component. Library-level
#' technical factors (depth, chemistry, sort plan, tissue) are common to every population in a library and so are
#' part of L, not of S. Returns the input rows with mu, shared, selective.
cs_two_way <- function(ll) {
  ll %>% group_by(brain_region) %>% group_modify(function(x, k) {
    Pm <- stats::model.matrix(~ 0 + population, x); Lm <- stats::model.matrix(~ 0 + library_prep, x)
    Lc <- Lm[, -1, drop = FALSE] - matrix(colMeans(Lm[, -1, drop = FALSE]), nrow(Lm), ncol(Lm) - 1, byrow = TRUE)
    f <- stats::lm.fit(cbind(Pm, Lc), x$yield); b <- f$coefficients; b[is.na(b)] <- 0
    mu <- drop(Pm %*% b[seq_len(ncol(Pm))]); fitted <- drop(cbind(Pm, Lc) %*% b)
    x %>% mutate(mu = mu, shared = fitted - mu, selective = x$yield - fitted)
  }) %>% ungroup() %>% group_by(brain_region) %>% mutate(shared = shared - mean(shared[!duplicated(library_prep)])) %>% ungroup()
}

#' Pairwise-covariance (method-of-moments) variance components of a residual e over the sampling hierarchy
#' donor > sample (donor x region) > library, crossed with population (lineage). Pair classes:
#'   C1 same library, different population          = D + S + L
#'   C2 same sample, different library and pop.     = D + S
#'   C3 same sample, different library, same pop.   = D + S + DP + SP
#'   C4 same donor, different sample and pop.       = D
#'   C5 same donor, different sample, same pop.     = D + DP
#'   V  variance                                    = D + S + L + DP + SP + E
#' D donor-wide, S sample (dissection), L library / preparation, DP donor x population (donor-wide selective),
#' SP sample x population (region-specific selective), E residual (library x population). The number of pairs in
#' each class shows which components the design can separate.
cs_pair_cov <- function(e, donor, sample, library, pop) {
  ws <- function(g) { s <- rowsum(e, g); s2 <- rowsum(e^2, g); n <- rowsum(rep(1, length(e)), g)
    c(sum = sum((s^2 - s2) / 2), n = sum(n * (n - 1) / 2)) }
  dp <- paste(donor, pop); sp <- paste(sample, pop)
  g_lib <- ws(library); g_samp <- ws(sample); g_sp <- ws(sp); g_don <- ws(donor); g_dp <- ws(dp)
  cls <- rbind(C1 = g_lib, C3 = g_sp, C2 = g_samp - g_lib - g_sp, C5 = g_dp - g_sp, C4 = g_don - g_samp - (g_dp - g_sp))
  cv <- cls[, "sum"] / cls[, "n"]
  V <- mean(e^2)
  comp <- c(donor = cv[["C4"]], sample = cv[["C2"]] - cv[["C4"]], library = cv[["C1"]] - cv[["C2"]],
            donor_x_population = cv[["C5"]] - cv[["C4"]], sample_x_population = cv[["C3"]] - cv[["C2"]] - cv[["C5"]] + cv[["C4"]])
  comp <- c(comp, residual = V - cv[["C1"]] - comp[["donor_x_population"]] - comp[["sample_x_population"]])
  list(components = comp, pairs = setNames(cls[, "n"], rownames(cls)), variance = V)
}

#' cs_pair_cov with a donor cluster bootstrap (resampled donors relabelled as distinct).
cs_varcomp <- function(d, B = 500, seed = CS_SEED) {
  est <- cs_pair_cov(d$e, d$donor_id, d$sample, d$library_prep, d$population)
  set.seed(seed); ug <- unique(d$donor_id); idx <- split(seq_len(nrow(d)), d$donor_id)[ug]
  bb <- t(replicate(B, { s <- sample(length(ug), replace = TRUE); rows <- unlist(idx[s]); lab <- rep(seq_along(s), lengths(idx[s]))
    x <- d[rows, ]; cs_pair_cov(x$e, lab, paste(lab, x$sample), paste(lab, x$library_prep), x$population)$components }))
  tibble(component = names(est$components), estimate = est$components, lo = apply(bb, 2, stats::quantile, 0.025, na.rm = TRUE),
         hi = apply(bb, 2, stats::quantile, 0.975, na.rm = TRUE)) %>%
    mutate(share = estimate / est$variance, variance = est$variance) %>%
    left_join(tibble(component = c("donor", "sample", "library", "donor_x_population", "sample_x_population", "residual"),
                     identified_by = c("C4", "C2 - C4", "C1 - C2", "C5 - C4", "C3 - C2 - C5 + C4", "V - C1 - DP - SP")), by = "component") %>%
    mutate(pairs = list(est$pairs))
}

# --- Experiments C / D: joint models ----------------------------------------------------------------------

#' Joint OLS with standardized predictors (per SD), t intervals, donor-bootstrap intervals and LOO influence on
#' each focal coefficient. `X0` adjustment columns (unstandardized), `Fm` focal predictors (standardized here).
cs_joint <- function(y, X0, Fm, ids, B = 2000, seed = CS_SEED) {
  ok <- stats::complete.cases(y, X0, Fm); y <- y[ok]; ids <- ids[ok]
  X0 <- as.matrix(X0)[ok, , drop = FALSE]; X0 <- X0[, apply(X0, 2, stats::sd) > 0, drop = FALSE]   # e.g. chemistry where no multiome library exists
  Z <- scale(as.matrix(Fm)[ok, , drop = FALSE]); X <- cbind(1, X0, Z)
  q <- base::qr(X); if (q$rank < ncol(X)) return(NULL)
  b <- qr.coef(q, y); res <- y - X %*% b; df <- length(y) - ncol(X); s2 <- sum(res^2) / df
  XtXi <- solve(crossprod(X)); se <- sqrt(s2 * diag(XtXi)); j <- (ncol(X) - ncol(Z) + 1):ncol(X)
  h <- rowSums((X %*% XtXi) * X)
  set.seed(seed)
  bb <- if (B > 0) t(replicate(B, { k <- sample.int(length(y), replace = TRUE); qq <- base::qr(X[k, ]); if (qq$rank < ncol(X)) rep(NA_real_, length(j)) else qr.coef(qq, y[k])[j] })) else
    matrix(NA_real_, 1, length(j))
  if (length(j) == 1) bb <- matrix(bb, ncol = 1)
  map_dfr(seq_along(j), function(i) {
    # scalars first: inside tibble() a new column `se` would mask the coefficient vector `se`
    jj <- j[i]; dbj <- drop((X %*% XtXi[, jj]) * res / (1 - h)); bj <- b[[jj]]; sej <- se[[jj]]; tq <- stats::qt(0.975, df)
    tibble(term = colnames(Z)[i], n = length(y), estimate = bj, se = sej, lo = bj - tq * sej, hi = bj + tq * sej,
           boot_lo = stats::quantile(bb[, i], 0.025, na.rm = TRUE), boot_hi = stats::quantile(bb[, i], 0.975, na.rm = TRUE),
           p = 2 * stats::pt(-abs(bj / sej), df), std_estimate = bj / stats::sd(y), outcome_sd = stats::sd(y),
           loo_max_shift_se = max(abs(dbj)) / sej, loo_most_influential = ids[which.max(abs(dbj))], loo_sign_flip = any(sign(bj - dbj) != sign(bj)))
  })
}

# --- representation comparison ---------------------------------------------------------------------------

#' Repeated K-fold comparison of molecular representations of one population x region for a tissue outcome.
#' X0 (unpenalized): age, sex, ns(Global pTau PS, 3; training knots). Each representation is one REML ridge block
#' (mr_gr_fit_predict), standardized inside the training donors (mr_scale_block, which also drops features
#' missing in > 34% of training donors and imputes the rest at the training mean). Depth adjustment of yields is
#' refitted inside the training donors. `blocks` maps model -> named list of raw feature matrices (donors x features)
#' with an attribute "depth" (matrix of log reads, multiome share) for yield columns.
cs_rep_cv <- function(y, ids, D, rep_raw, models, folds, outcome) {
  bind_rows(lapply(seq_along(folds), function(r) bind_rows(lapply(sort(unique(folds[[r]])), function(f) {
    fo <- folds[[r]]; te <- names(fo)[fo == f]; tr <- names(fo)[fo != f]
    itr <- match(tr, ids); ite <- match(te, ids)
    b <- an_pbasis(D$gp[itr], "ns3"); bte <- an_pbasis(D$gp[ite], "ns3", attr(b, "sp"))
    X0tr <- cbind(1, D$age[itr], D$male[itr], b); X0te <- cbind(1, D$age[ite], D$male[ite], bte)
    blk <- lapply(rep_raw, function(M) {
      M <- cs_depth_adjust(M, itr, ite)
      mr_scale_block(M[itr, , drop = FALSE], M[ite, , drop = FALSE])
    })
    bind_rows(lapply(names(models), function(nm) {
      pred <- if (length(models[[nm]]) == 0) { cf <- stats::lm.fit(X0tr, y[itr])$coefficients; cf[is.na(cf)] <- 0; drop(X0te %*% cf) } else
        mr_gr_fit_predict(y[itr], X0tr, X0te, blk[models[[nm]]])$pred
      yte <- y[ite]; ytr_mean <- mean(y[itr])   # outside tibble(): its new column `y` would shadow the outcome
      tibble(outcome = outcome, model = nm, donor_id = te, y = yte, pred = pred, ref_mean = ytr_mean, rep = r, fold = f,
             p_features = sum(map_int(blk[models[[nm]]], "p")), imputed = mean(map_dbl(blk[models[[nm]]], "imputed_train")))
    }))
  }))))
}

#' Residualize yield columns (names starting "yield|") on their depth covariates within the training rows.
cs_depth_adjust <- function(M, itr, ite) {
  dep <- attr(M, "depth"); if (is.null(dep)) return(M)
  for (k in grep("^yield\\|", colnames(M), value = TRUE)) {
    lr <- dep[[k]]; if (is.null(lr)) next
    x <- M[, k]; ok <- itr[stats::complete.cases(x[itr], lr[itr, , drop = FALSE])]
    if (length(ok) < 10) next
    Xd <- cbind(1, lr); Xd <- Xd[, c(TRUE, apply(lr[ok, , drop = FALSE], 2, stats::sd) > 0), drop = FALSE]
    bcf <- stats::lm.fit(Xd[ok, , drop = FALSE], x[ok])$coefficients; bcf[is.na(bcf)] <- 0
    M[, k] <- x - drop(Xd %*% bcf) + mean(x[ok])
  }
  M
}
