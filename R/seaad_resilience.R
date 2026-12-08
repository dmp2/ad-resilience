# ---------------------------------------------------------------------------
# Cognitive-resilience phenotypes for SEA-AD
# (R/notebooks/06_seaad_resilience_phenotyping.qmd).
#
# Scope: build donor-level, pathology-conditioned cognitive phenotypes from the
# released cognition and pathology tables, in a form that can be re-estimated
# inside any training fold. Nothing here writes to data/ or results/, downloads
# anything, rescores a molecular state or redefines a CPS. The notebook owns all
# output files; this file owns every estimator.
#
# The fold-safe contract
#   fit  <- rs_fit_reference(train_donors, train_visits, model = "M3")
#   sc   <- rs_score(fit, new_donors, new_visits)
# `rs_fit_reference()` estimates *everything* that depends on the donor sample -
# pathology-derived pattern features, regression coefficients, mixed-model
# variance components, the cross-domain covariance and every scaling constant -
# from the training donors only. `rs_score()` uses the fitted object plus the
# new donors' own covariates, pathology and cognitive visits, nothing else. The
# only information about a held-out donor that enters its score is that donor's
# own data, which is unavoidable for a residual phenotype.
#
# Why a hand-written mixed model: neither nlme nor lme4 is installed in the
# r-quarto env (see notebook 05). The model needed is small - a random
# intercept and slope per donor, Gaussian, with a known per-visit measurement
# variance taken from the released score SEs - and is fitted by REML with
# `optim`. `rs_lmm_selftest()` checks parameter recovery on simulated data.
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(tibble)
  library(readr)
  library(readxl)
  library(stringr)
})

# --- constants --------------------------------------------------------------

RS_DOMAINS <- tibble::tibble(
  domain = c("Memory", "Executive", "Language", "Visuospatial"),
  key    = c("mem", "exf", "lan", "vsp"),
  visit  = c("MEM_E", "EXF_E", "LAN_E", "VSP_E"),
  slope  = c("slope_zmem0", "slope_zexf0", "slope_zlan0", "slope_zvsp0")
)
RS_SLOPE_GLOBAL <- "slope_zcasi_irt0"

# Longitudinal design constants (the notebook shows the evidence for each).
#   tau_ref: the reference time, in years before death, at which a donor's
#            level is evaluated. Fixed from visit *timing* alone: the latest
#            time at which <= 15% of ACT donors need > 1 year of extrapolation
#            beyond their last visit.
#   window:  all harmonized visits (Inf). A 10-year window left the
#            between-donor rate variance unidentifiable after pathology
#            adjustment; the full span did not (notebook Section 4).
#   time_quadratic: a population-level quadratic in time (terminal
#            acceleration); donor deviations remain a random intercept (level
#            at tau_ref) and a random linear slope (rate).
RS_WINDOW_YEARS <- Inf
RS_TAU_REF <- 3
RS_TIME_QUADRATIC <- TRUE
#   tau_sens: a second, observation-supported evaluation time for the domain
#            levels (5 years before death: more donors have visits on both sides
#            than at 3 years). Read from the same fitted model, never refitted.
RS_TAU_SENS <- 5
# Domains of the three-domain companion of the common level. Visuospatial is
# left out because its scale is coarse (one value holds most visits) and its
# rate is not separable from its level; the four-domain common level is kept.
RS_COMMON3_DOMAINS <- c("mem", "exf", "lan")

# NB05 constants reused unchanged.
RS_HIP_COMP <- c("EC", "Sub", "CA1", "CA2", "CA3", "CA4", "DG")
RS_LOG_OFFSET <- 0.001
RS_LC_LIMBIC <- c("HIP", "MEC")
RS_LC_CORTICAL <- c("MTG", "STG", "DFC")
RS_TOPO_CORE <- c("MTG", "DFC", "HIP", "STG", "V1C", "MEC")

# Covariates present in every reference model. Assessment timing is added per
# outcome: the CASI-to-death interval for terminal CASI, years from the last
# harmonized visit to death for released slopes; the mixed model handles time
# explicitly.
RS_BASE_COVARIATES <- c("age", "male", "education")

# --- reference-model hierarchy ------------------------------------------------

#' The pathology-reference models.
#'
#' `path` lists the pathology terms; `derived` names terms that are themselves
#' estimated from donor data (pathology only) and are therefore refitted inside
#' every training fold. `extra` lists non-pathology terms (e.g. APOE) added in
#' sensitivity specifications.
rs_reference_models <- function() {
  ad   <- c("gp", "gp2")
  cop  <- c("late_2_3", "arteriolo_severe", "lbd_limbic_neo")
  c(list(
    M0 = list(label = "Demographics and timing only", path = character(0)),
    M1 = list(label = "MTG CPS (notebook 04)", path = "cps_mtg"),
    M2 = list(label = "Global pTau PS (quadratic)", path = ad),
    M3 = list(label = "M2 + Global A\u03b2 + co-pathology", path = c(ad, "ga", cop)),
    M4 = list(label = "M2 + notebook 05 tau patterns", path = c(ad, "hip_pattern", "lc_contrast"),
              derived = c("hip_pattern", "lc_contrast")),
    M5 = list(label = "ADNC level (conventional)", path = c("adnc_low", "adnc_int", "adnc_high")),
    # --- single-term additions to M2 (evaluation of each M3 term; never used as a phenotype) ---
    A_ga    = list(label = "M2 + Global A\u03b2", path = c(ad, "ga")),
    A_late  = list(label = "M2 + LATE-NC 2\u20133", path = c(ad, "late_2_3")),
    A_arter = list(label = "M2 + severe arteriolosclerosis", path = c(ad, "arteriolo_severe")),
    A_lbd   = list(label = "M2 + limbic/neocortical Lewy body", path = c(ad, "lbd_limbic_neo")),
    # --- sensitivities of the primary model (M2) ---
    S_apoe   = list(label = "M2 + APOE \u03b54 allele count", path = ad, extra = "e4_alleles"),
    S_linear = list(label = "Linear Global pTau PS", path = "gp"),
    S_braak  = list(label = "Braak stage in place of Global pTau PS", path = "braak_num"),
    S_copath = list(label = "M3 + CAA moderate/severe + any microinfarct",
                    path = c(ad, "ga", cop, "caa_modsev", "microinf_any")),
    # --- focused progression-score reference comparison: one score family at a time ---
    # Report terminology (Travaglini et al. 2026): CPS_Global = Global PS, CPS_Global_pTau =
    # Global pTau PS, CPS_Global_ABeta = Global A-beta PS; cps_mtg = the original MTG CPS
    # (Gabitto et al. 2024). In the January 2026 release CPS_Global equals, numerically, the
    # mean of the two component scores, so C_glob_* constrain the tau and amyloid coefficients.
    C_mtg_lin   = list(label = "MTG CPS (Gabitto), linear", path = "cps_mtg"),
    C_mtg_quad  = list(label = "MTG CPS (Gabitto), quadratic", path = c("cps_mtg", "cps_mtg2")),
    C_glob_lin  = list(label = "Overall Global PS, linear", path = "cg"),
    C_glob_quad = list(label = "Overall Global PS, quadratic", path = c("cg", "cg2")),
    C_ptau_lin  = list(label = "Global pTau PS, linear", path = "gp"),
    C_ptau_quad = list(label = "Global pTau PS, quadratic (= M2)", path = c("gp", "gp2")),
    C_abeta_lin = list(label = "Global A\u03b2 PS, linear", path = "ga"),
    C_abeta_quad = list(label = "Global A\u03b2 PS, quadratic", path = c("ga", "ga2")),
    C_both_lin  = list(label = "Global pTau + A\u03b2 PS (separate terms), linear", path = c("gp", "ga")),
    C_both_quad = list(label = "Global pTau + A\u03b2 PS (separate terms), quadratic", path = c("gp", "gp2", "ga", "ga2")),
    # --- Kavli low-complexity spline references (final validation; supplement Section 12) ---------------
    # Expected level: natural cubic spline of one global PS, its interior and boundary knots placed at
    # training-donor quantiles (refitted in every fold; held-out donors beyond the boundary knots are
    # extrapolated linearly). Expected slope: linear in the same score (`slope_path`), kept distinct
    # from the population time terms. Separate fits per outcome, as for every reference.
    K_ptau_ns3 = rs_spline_spec("Global pTau PS, natural spline 3 df (Kavli)", "gp", 3),
    K_ptau_ns2 = rs_spline_spec("Global pTau PS, natural spline 2 df (restricted)", "gp", 2),
    K_glob_ns3 = rs_spline_spec("Overall Global PS, natural spline 3 df (Kavli)", "cg", 3),
    K_glob_ns2 = rs_spline_spec("Overall Global PS, natural spline 2 df (restricted)", "cg", 2),
    # control separating the two changes the spline reference makes (level form, slope form)
    K_ptau_quad_ls = list(label = "Global pTau PS quadratic level, linear slope (control)",
                          path = c("gp", "gp2"), slope_path = "gp"),
    # --- anatomically informed references: Kavli spline + regional deviations ---------------------------
    # lpd_<r> / lod_<r>: a region's Local pTau PS / Local PS minus the value expected at the donor's
    # global score (natural spline, 3 df, fitted on training donors), / the training residual SD.
    # One small feature set per domain: medial temporal (HIP, MEC) for memory, DFC for executive,
    # lateral temporal neocortex (MTG, STG) for language. Read only for the matching outcome.
    L_ptau_mtl = rs_spline_spec("Global pTau PS spline + HIP, MEC local pTau deviations", "gp", 3,
                                local = list(global = "gp", source = "lp_", prefix = "lpd_", regions = c("HIP", "MEC"))),
    L_ptau_dfc = rs_spline_spec("Global pTau PS spline + DFC local pTau deviation", "gp", 3,
                                local = list(global = "gp", source = "lp_", prefix = "lpd_", regions = "DFC")),
    L_ptau_ltc = rs_spline_spec("Global pTau PS spline + MTG, STG local pTau deviations", "gp", 3,
                                local = list(global = "gp", source = "lp_", prefix = "lpd_", regions = c("MTG", "STG"))),
    L_glob_mtl = rs_spline_spec("Overall Global PS spline + HIP, MEC Local PS deviations", "cg", 3,
                                local = list(global = "cg", source = "lo_", prefix = "lod_", regions = c("HIP", "MEC"))),
    L_glob_dfc = rs_spline_spec("Overall Global PS spline + DFC Local PS deviation", "cg", 3,
                                local = list(global = "cg", source = "lo_", prefix = "lod_", regions = "DFC")),
    L_glob_ltc = rs_spline_spec("Overall Global PS spline + MTG, STG Local PS deviations", "cg", 3,
                                local = list(global = "cg", source = "lo_", prefix = "lod_", regions = c("MTG", "STG"))),
    # --- standalone-reference completion (supplement Section 12.6) ------------------------------------------
    K_abeta_ns3 = rs_spline_spec("Global A\u03b2 PS, natural spline 3 df", "ga", 3),
    K_mtg_ns3 = rs_spline_spec("Original MTG CPS (Gabitto), natural spline 3 df", "cps_mtg", 3),
    K_glob_quad_ls = list(label = "Overall Global PS quadratic level, linear slope (control)", path = c("cg", "cg2"), slope_path = "cg")
  ), rs_regional_models())
}

#' Regional progression references (supplement Section 12.6), for each region in RS_TOPO_CORE and each
#' released local score (Local PS lo_, Local pTau PS lp_, Local Abeta PS la_):
#'   R_<src>_<region>   standalone: natural spline (3 df) of the local score, linear expected slope;
#'   L1_<src>_<region>  global spline of the matching global score + that region's deviation from the
#'                      local value expected at the donor's global score (fold-fitted).
RS_LOCAL_SOURCES <- tibble::tibble(src = c("lo", "lp", "la"), global = c("cg", "gp", "ga"),
                                   label = c("Local PS", "Local pTau PS", "Local A\u03b2 PS"),
                                   global_label = c("Global PS", "Global pTau PS", "Global A\u03b2 PS"))
rs_regional_models <- function() {
  out <- list()
  for (i in seq_len(nrow(RS_LOCAL_SOURCES))) for (r in RS_TOPO_CORE) {
    sc <- RS_LOCAL_SOURCES[i, ]
    out[[paste0("R_", sc$src, "_", r)]] <- rs_spline_spec(sprintf("%s %s, natural spline 3 df", r, sc$label), paste0(sc$src, "_", r), 3)
    out[[paste0("L1_", sc$src, "_", r)]] <- rs_spline_spec(
      sprintf("%s spline + %s %s deviation", sc$global_label, r, sc$label), sc$global, 3,
      local = list(global = sc$global, source = paste0(sc$src, "_"), prefix = paste0(sc$src, "d_"), regions = r))
  }
  out
}

#' Column names of a natural-spline basis for score `var` with `df` columns.
rs_ns_names <- function(var, df) paste0(var, "_ns", df, "_", seq_len(df))

#' Specification of a spline reference: level = natural cubic spline of `var` (df columns, fitted per
#' fold) plus optional regional deviations; expected slope = linear in `var` (plus the deviations).
rs_spline_spec <- function(label, var, df, local = NULL) {
  dev <- if (is.null(local)) character(0) else paste0(local$prefix, local$regions)
  list(label = label, path = c(rs_ns_names(var, df), dev), slope_path = c(var, dev),
       spline = list(var = var, df = df), local = local,
       fold_fitted = c("spline knots", if (length(dev)) "regional expectations given the global score"))
}
# The a priori candidate primary was M3. Notebook 06 Section 4 showed that, at fixed Global pTau,
# neither amyloid nor any co-pathology term improved held-out prediction of any principal outcome
# and that rankings barely moved, so the parsimony rule selects M2; M3 is the co-pathology-
# conditioned companion and part of every stability check.
RS_PRIMARY_MODEL <- "M2"
# Variance components at or below these are treated as boundary fits: the corresponding
# standardized deviation is undefined (NA), never a ratio of two near-zero numbers.
RS_MIN_LEVEL_VAR <- 1e-6
RS_MIN_RATE_VAR <- 1e-8

# --- data assembly ------------------------------------------------------------

#' Donor-level table, one row per donor (all 84), from the pinned sources.
#'
#' Every column is read from a named source field; nothing is imputed. The
#' pathology-pattern inputs (HIP compartment clr profile, local pTau CPS per
#' core region) are carried so that pattern features can be re-estimated in
#' any training fold.
rs_donor_table <- function(paths, omics) {
  dm <- read_excel(paths$donor_metadata, guess_max = 1e5)
  sp <- utils::read.csv(paths$specimen_index, check.names = FALSE)
  stopifnot("one row per donor in each source" = !anyDuplicated(dm$`Donor ID`) && !anyDuplicated(sp$`Donor ID`),
            "the two sources carry the same 84 donors" = setequal(dm$`Donor ID`, sp$`Donor ID`) && nrow(dm) == 84L)
  adnc_levels <- c("Not AD", "Low", "Intermediate", "High")
  d <- dm %>%
    transmute(
      donor_id = `Donor ID`, cohort = `Primary Study Name`, is_act = cohort == "ACT",
      age = `Age at Death`, sex = Sex, male = as.numeric(Sex == "Male"), education = `Years of education`,
      apoe = `APOE Genotype`, e4_alleles = str_count(`APOE Genotype`, "4"),
      cog_status = `Cognitive Status`,
      casi = `Last CASI Score`, casi_interval = `Interval from last CASI in months`,
      mmse = `Last MMSE Score`, mmse_interval = `Interval from last MMSE in months`,
      moca = `Last MOCA Score`,
      adnc = factor(`Overall AD neuropathological Change`, levels = adnc_levels),
      braak = Braak, thal = Thal, cerad = `CERAD score`,
      late = LATE, arteriolo = Arteriolosclerosis, lbd = `Highest Lewy Body Disease`,
      caa = `Overall CAA Score`, microinfarcts = `Total Microinfarcts (not observed grossly)`,
      severe = coalesce(`Severely Affected Donor`, "N") == "Y",
      ex_vivo_imaging = `Ex Vivo Imaging`, neuroimaging_reported = `Have they had neuroimaging`
    ) %>%
    left_join(sp %>% transmute(donor_id = `Donor ID`, cps_mtg = `Continuous Pseudo-progression Score`),
              by = "donor_id") %>%
    mutate(
      braak_num = match(str_remove(braak, "Braak "), c("0", "I", "II", "III", "IV", "V", "VI")) - 1,
      late_2_3 = as.numeric(late %in% c("LATE Stage 2", "LATE Stage 3")),
      arteriolo_severe = as.numeric(arteriolo == "Severe"),
      lbd_limbic_neo = as.numeric(lbd %in% c("Limbic (Transitional)", "Neocortical (Diffuse)")),
      caa_modsev = as.numeric(caa %in% c("Moderate", "Severe")),
      microinf_any = as.numeric(microinfarcts > 0),
      adnc_low = as.numeric(adnc == "Low"), adnc_int = as.numeric(adnc == "Intermediate"),
      adnc_high = as.numeric(adnc == "High"),
      adnc_int_high = adnc %in% c("Intermediate", "High")
    )
  stopifnot("every Braak label maps to a stage" = !anyNA(d$braak_num),
            "no missing ADNC" = !anyNA(d$adnc))

  cps <- read_csv(omics$cps_by_region, show_col_types = FALSE, name_repair = "unique_quiet") %>%
    select(donor_id = `Donor ID`, brain_region = `Brain Region`, CPS_Global, CPS_Global_pTau,
           CPS_Global_ABeta, CPS_Local_pTau)
  stopifnot("one released CPS row per donor x region" = !anyDuplicated(cps[c("donor_id", "brain_region")]))
  glob <- cps %>% distinct(donor_id, CPS_Global, CPS_Global_pTau, CPS_Global_ABeta)
  stopifnot("Global CPS constant within donor, all 84 donors" = nrow(glob) == 84L && !anyDuplicated(glob$donor_id))
  local <- cps %>% filter(brain_region %in% RS_TOPO_CORE) %>%
    select(donor_id, brain_region, CPS_Local_pTau) %>%
    pivot_wider(names_from = brain_region, values_from = CPS_Local_pTau, names_prefix = "lp_")
  # overall Local PS (lo_) and Local Abeta PS (la_) per core region, for the regional references
  local_all <- read_csv(omics$cps_by_region, show_col_types = FALSE, name_repair = "unique_quiet") %>%
    filter(`Brain Region` %in% RS_TOPO_CORE) %>%
    select(donor_id = `Donor ID`, brain_region = `Brain Region`, lo = CPS_Local, la = CPS_Local_ABeta) %>%
    pivot_wider(names_from = brain_region, values_from = c(lo, la), names_glue = "{.value}_{brain_region}")

  d %>% left_join(glob, by = "donor_id") %>% left_join(local, by = "donor_id") %>%
    left_join(local_all, by = "donor_id") %>%
    left_join(rs_hip_profile(paths), by = "donor_id") %>%
    mutate(gp = CPS_Global_pTau, gp2 = CPS_Global_pTau^2, ga = CPS_Global_ABeta,
           # terms for the focused CPS-reference comparison (notebook 06 supplement, Section S5)
           ga2 = CPS_Global_ABeta^2, cg = CPS_Global, cg2 = CPS_Global^2, cps_mtg2 = cps_mtg^2)
}

#' Notebook 05's hippocampal compartment profile: log2(AT8 % area + 0.001) per
#' compartment, averaged over the available hemispheres, donors with all seven
#' compartments, centred log-ratio within donor. Returns one row per donor with
#' columns `hipclr_<compartment>`.
rs_hip_profile <- function(paths) {
  hm <- read_excel(paths$qnp_2026, sheet = "Hip-MEC", guess_max = 1e5)
  hm %>%
    filter(`brain region` == "HIP", `analysis region` != "Grey matter",
           !is.na(`percent AT8 positive area`)) %>%
    transmute(donor_id = `Donor ID`, compartment = str_remove(`analysis region`, "-[LR]$"),
              y = log2(`percent AT8 positive area` + RS_LOG_OFFSET)) %>%
    group_by(donor_id, compartment) %>% summarise(y = mean(y), .groups = "drop") %>%
    group_by(donor_id) %>% filter(n() == length(RS_HIP_COMP), all(RS_HIP_COMP %in% compartment)) %>%
    mutate(clr = y - mean(y)) %>% ungroup() %>%
    select(donor_id, compartment, clr) %>%
    mutate(compartment = paste0("hipclr_", compartment)) %>%
    pivot_wider(names_from = compartment, values_from = clr) %>%
    select(donor_id, all_of(paste0("hipclr_", RS_HIP_COMP)))
}

#' Long visit table: one row per donor x visit x domain with the score, its
#' released SE, and time relative to death (years; negative = before death).
#'
#' Ages are released as whole years, so `tau` has a resolution of about one
#' year; this is stated in the notebook rather than corrected.
rs_visits <- function(paths, donors) {
  cog <- read_excel(paths$cognition, guess_max = 1e5, .name_repair = "unique_quiet") %>%
    rename(donor_id = `Donor ID`)
  stopifnot("every harmonized donor is a known donor" = all(cog$donor_id %in% donors$donor_id))
  cog <- cog %>% left_join(donors %>% select(donor_id, cohort, age), by = "donor_id")
  stopifnot("harmonized study label agrees with donor cohort" = all((cog$study == "ACT") == (cog$cohort == "ACT")),
            "no visit after death" = all(cog$age_vis <= cog$age))
  map_dfr(seq_len(nrow(RS_DOMAINS)), function(k) {
    v <- RS_DOMAINS$visit[k]
    cog %>% transmute(donor_id, cohort, visit, age_vis, tau = age_vis - age,
                      domain = RS_DOMAINS$domain[k], key = RS_DOMAINS$key[k],
                      score = .data[[v]], se = .data[[paste0(v, "_SE")]])
  }) %>% filter(!is.na(score))
}

#' Donor-constant released slopes (ACT only), checked constant within donor.
rs_released_slopes <- function(paths) {
  cog <- read_excel(paths$cognition, guess_max = 1e5, .name_repair = "unique_quiet") %>%
    rename(donor_id = `Donor ID`)
  cols <- c(RS_SLOPE_GLOBAL, RS_DOMAINS$slope)
  chk <- cog %>% group_by(donor_id) %>% summarise(across(all_of(cols), ~ n_distinct(.x, na.rm = TRUE)), .groups = "drop")
  stopifnot("every released slope is constant within donor" = all(as.matrix(chk[cols]) <= 1))
  cog %>% group_by(donor_id) %>%
    summarise(across(all_of(cols), ~ dplyr::first(.x[!is.na(.x)])), .groups = "drop")
}

# --- fold-safe pathology-pattern features (notebook 05 definitions) ---------

#' Estimate the two NB05 pattern features from a set of donors' pathology only.
#'
#' * Hippocampal tau pattern: the unit clr direction along which the HIP
#'   compartment profile changes with Global pTau, the expected projection at a
#'   donor's Global pTau (linear), and the residual SD (NB05 Section 9.3).
#' * Limbic-cortical contrast: per-region z-scores of local pTau CPS, then
#'   mean(HIP, MEC) - mean(MTG, STG, DFC) (NB05 Section 9.6); the means and SDs
#'   are the fitted quantities.
#'
#' No cognitive variable is accepted.
rs_fit_patterns <- function(pathology) {
  hipcols <- paste0("hipclr_", RS_HIP_COMP)
  stopifnot("pattern inputs are pathology only" =
              !any(c("casi", "mmse", "score", "cog_status", RS_SLOPE_GLOBAL, RS_DOMAINS$slope) %in% names(pathology)))
  h <- pathology %>% filter(if_all(all_of(c(hipcols, "CPS_Global_pTau")), ~ !is.na(.x)))
  X <- as.matrix(h[hipcols])
  b <- stats::coef(stats::lm(X ~ h$CPS_Global_pTau))[2, ]
  v <- b / sqrt(sum(b^2))
  s <- drop(X %*% v)
  f <- stats::lm(s ~ h$CPS_Global_pTau)
  lp <- paste0("lp_", c(RS_LC_LIMBIC, RS_LC_CORTICAL))
  l <- pathology %>% filter(if_all(all_of(lp), ~ !is.na(.x)))
  list(hip_v = v, hip_a = unname(stats::coef(f)), hip_sd = stats::sd(stats::residuals(f)), n_hip = nrow(h),
       lc_mean = vapply(lp, function(cc) mean(l[[cc]]), numeric(1)),
       lc_sd = vapply(lp, function(cc) stats::sd(l[[cc]]), numeric(1)), n_lc = nrow(l))
}

#' Apply fitted pattern features to any donors (NA where inputs are missing).
rs_apply_patterns <- function(fit, d) {
  hipcols <- paste0("hipclr_", RS_HIP_COMP)
  X <- as.matrix(d[hipcols])
  d$hip_pattern <- (drop(X %*% fit$hip_v) - (fit$hip_a[1] + fit$hip_a[2] * d$CPS_Global_pTau)) / fit$hip_sd
  z <- function(r) (d[[paste0("lp_", r)]] - fit$lc_mean[[paste0("lp_", r)]]) / fit$lc_sd[[paste0("lp_", r)]]
  zm <- function(regs) matrix(vapply(regs, z, numeric(nrow(d))), nrow = nrow(d))
  d$lc_contrast <- rowMeans(zm(RS_LC_LIMBIC)) - rowMeans(zm(RS_LC_CORTICAL))
  d
}

# --- fold-safe spline and regional-deviation features (Kavli references) -----------

#' Natural cubic spline basis for a progression score, knots from the given (training) donors:
#' df - 1 interior knots at equally spaced quantiles, boundary knots at the range. Pathology only.
rs_fit_spline <- function(x, df) {
  x <- x[!is.na(x)]
  b <- splines::ns(x, df = df)
  list(df = df, knots = attr(b, "knots"), boundary = attr(b, "Boundary.knots"), n = length(x))
}
#' Evaluate a fitted basis at new values (linear beyond the boundary knots; NA stays NA).
rs_ns_eval <- function(sp, x) {
  out <- matrix(NA_real_, length(x), sp$df)
  ok <- !is.na(x)
  if (any(ok)) out[ok, ] <- splines::ns(x[ok], knots = sp$knots, Boundary.knots = sp$boundary, intercept = FALSE)
  out
}

#' Regional expectations given the global score, from (training) donors' pathology only:
#' Local_r ~ ns(global, 3 df) per region; returns coefficients, basis and residual SD.
rs_fit_local <- function(pathology, local) {
  stopifnot("regional expectations use pathology only" =
              !any(c("casi", "mmse", "score", "cog_status", RS_SLOPE_GLOBAL, RS_DOMAINS$slope) %in% names(pathology)))
  map(setNames(local$regions, local$regions), function(r) {
    col <- paste0(local$source, r)
    h <- pathology[!is.na(pathology[[local$global]]) & !is.na(pathology[[col]]), ]
    sp <- rs_fit_spline(h[[local$global]], 3)
    f <- stats::lm.fit(cbind(1, rs_ns_eval(sp, h[[local$global]])), h[[col]])
    list(spline = sp, coef = f$coefficients, sd = sqrt(sum(f$residuals^2) / (nrow(h) - length(f$coefficients))),
         n = nrow(h))
  })
}

#' Add the fold-fitted columns a reference needs (pattern features, spline basis, regional
#' deviations) to any donors. `fit` is a rs_fit_reference() object.
rs_prepare_donors <- function(fit, donors) {
  if (!is.null(fit$patterns)) donors <- rs_apply_patterns(fit$patterns, donors)
  if (!is.null(fit$spline)) {
    B <- rs_ns_eval(fit$spline, donors[[fit$spline$var]])
    nm <- rs_ns_names(fit$spline$var, fit$spline$df)
    for (j in seq_along(nm)) donors[[nm[j]]] <- B[, j]
  }
  if (!is.null(fit$local)) for (r in names(fit$local$fits)) {
    lf <- fit$local$fits[[r]]; g <- donors[[fit$local$spec$global]]
    expct <- drop(cbind(1, rs_ns_eval(lf$spline, g)) %*% lf$coef)
    donors[[paste0(fit$local$spec$prefix, r)]] <- (donors[[paste0(fit$local$spec$source, r)]] - expct) / lf$sd
  }
  donors
}

# --- design matrices ------------------------------------------------------------

#' Each donor's visit nearest the reference time (t = tau + tau_ref = 0), kept only within +-1 year:
#' the directly observed level at the common reference time. Returns the row indices' rows of `vk`.
rs_reference_visit <- function(vk) {
  vk %>% mutate(.row = dplyr::row_number(), .dt = abs(tau + RS_TAU_REF)) %>% group_by(donor_id) %>%
    slice_min(.dt, n = 1, with_ties = FALSE) %>% ungroup() %>% filter(.dt <= 1) %>% select(-.dt)
}

#' Level terms of a reference (every outcome; for trajectories, the expected level).
rs_model_terms <- function(model) {
  spec <- rs_reference_models()[[model]]
  stopifnot("unknown reference model" = !is.null(spec))
  c(RS_BASE_COVARIATES, spec$path, spec$extra)
}
#' Terms of the expected slope in the trajectory model: every level term (all original
#' references), or the simpler `slope_path` of a spline reference.
rs_slope_terms <- function(model) {
  spec <- rs_reference_models()[[model]]
  if (is.null(spec$slope_path)) rs_model_terms(model) else c(RS_BASE_COVARIATES, spec$slope_path, spec$extra)
}

#' Donors usable for a model: every term present.
rs_complete <- function(d, model, extra = character(0)) {
  terms <- unique(c(rs_model_terms(model), rs_slope_terms(model), extra))
  stats::complete.cases(as.data.frame(d)[, terms, drop = FALSE])
}

# --- linear mixed model (REML, random intercept + slope, known SE) ----------

#' Fit y_ij = x_i'beta + (b0_i + b1_i t_ij) + e_ij, b_i ~ N(0, G),
#' e_ij ~ N(0, sigma2 + se_ij^2) by REML.
#'
#' `X` holds the fixed-effects design per *visit*, `t` the centred time, `se`
#' the released score SE (set `use_se = FALSE` for a homoscedastic residual).
#' Returns beta, its covariance, G, sigma2 and the convergence record.
rs_lmm_fit <- function(y, X, t, id, se = NULL, use_se = FALSE, init = NULL, maxit = 500) {
  if (!use_se) return(rs_lmm_fit_fast(y, X, t, id, init = init, maxit = maxit))
  se2 <- if (use_se && !is.null(se)) se^2 else rep(0, length(y))
  idx <- split(seq_along(y), id)
  blocks <- lapply(idx, function(ii) list(y = y[ii], X = X[ii, , drop = FALSE],
                                          Z = cbind(1, t[ii]), se2 = se2[ii]))
  p <- ncol(X)
  unpack <- function(th) {
    L <- matrix(c(exp(th[1]), th[2], 0, exp(th[3])), 2, 2)
    list(G = L %*% t(L), s2 = exp(th[4]))
  }
  reml <- function(th) {
    pr <- unpack(th)
    XtVX <- matrix(0, p, p); XtVy <- numeric(p); yVy <- 0; ld <- 0
    for (b in blocks) {
      V <- b$Z %*% pr$G %*% t(b$Z); diag(V) <- diag(V) + pr$s2 + b$se2
      R <- tryCatch(chol(V), error = function(e) NULL)
      if (is.null(R)) return(1e10)
      ld <- ld + 2 * sum(log(diag(R)))
      Xs <- backsolve(R, b$X, transpose = TRUE); ys <- backsolve(R, b$y, transpose = TRUE)
      XtVX <- XtVX + crossprod(Xs); XtVy <- XtVy + drop(crossprod(Xs, ys)); yVy <- yVy + sum(ys^2)
    }
    RX <- tryCatch(chol(XtVX), error = function(e) NULL)
    if (is.null(RX)) return(1e10)
    beta <- backsolve(RX, backsolve(RX, XtVy, transpose = TRUE))
    rss <- yVy - sum(beta * XtVy)
    0.5 * (ld + 2 * sum(log(diag(RX))) + rss)
  }
  if (is.null(init)) {
    r0 <- stats::residuals(stats::lm.fit(X, y))
    vr <- stats::var(r0)
    init <- c(log(sqrt(vr / 2)), 0, log(sqrt(vr / 50)), log(vr / 4))
  }
  opt <- stats::optim(init, reml, method = "BFGS", control = list(maxit = maxit, reltol = 1e-10))
  if (opt$convergence != 0) {
    opt2 <- stats::optim(opt$par, reml, method = "Nelder-Mead", control = list(maxit = 4000, reltol = 1e-12))
    if (opt2$value <= opt$value) opt <- opt2
  }
  pr <- unpack(opt$par)
  # GLS quantities at the optimum
  XtVX <- matrix(0, p, p); XtVy <- numeric(p)
  for (b in blocks) {
    V <- b$Z %*% pr$G %*% t(b$Z); diag(V) <- diag(V) + pr$s2 + b$se2
    Vi <- chol2inv(chol(V))
    XtVX <- XtVX + t(b$X) %*% Vi %*% b$X; XtVy <- XtVy + drop(t(b$X) %*% Vi %*% b$y)
  }
  vb <- solve(XtVX)
  beta <- drop(vb %*% XtVy); names(beta) <- colnames(X)
  list(beta = beta, vcov_beta = vb, G = pr$G, sigma2 = pr$s2, theta = opt$par,
       reml = -opt$value, convergence = opt$convergence, use_se = use_se,
       n_obs = length(y), n_donors = length(blocks),
       boundary = pr$s2 < 1e-6 || exp(opt$par[3]) < 1e-5)
}

#' Homoscedastic REML (R_i = sigma2 I) in closed form.
#'
#' With R = s2 I the Woodbury identity reduces every donor's V_i^-1 to a 2 x 2
#' inverse, M_i = s2 G^-1 + Z_i'Z_i:
#'   log|V_i|   = n_i log s2 + log|G| + log|M_i| - 2 log s2
#'   X'V^-1 X   = (X'X - sum_i X_i'Z_i M_i^-1 Z_i'X_i) / s2   (likewise X'V^-1 y, y'V^-1 y)
#' so one likelihood evaluation is a handful of donor x p cross-products.
rs_lmm_fit_fast <- function(y, X, t, id, init = NULL, maxit = 500) {
  id <- as.character(id)
  f <- factor(id, levels = unique(id))
  agg <- function(v) rowsum(v, f, reorder = FALSE)
  n <- as.numeric(agg(rep(1, length(y)))); st <- drop(agg(t)); stt <- drop(agg(t^2))
  A1 <- agg(X); A2 <- agg(X * t)                 # donors x p: Z'X rows
  y1 <- drop(agg(y)); y2 <- drop(agg(y * t))     # Z'y
  XtX <- crossprod(X); Xty <- drop(crossprod(X, y)); yty <- sum(y^2)
  p <- ncol(X); N <- length(y); nd <- length(n)
  unpack <- function(th) {
    th[c(1, 3, 4)] <- pmin(pmax(th[c(1, 3, 4)], -12), 6)    # keep the search away from overflow
    L <- matrix(c(exp(th[1]), th[2], 0, exp(th[3])), 2, 2)
    Li <- matrix(c(1 / L[1, 1], -L[2, 1] / (L[1, 1] * L[2, 2]), 0, 1 / L[2, 2]), 2, 2)
    list(G = L %*% t(L), Gi = t(Li) %*% Li, s2 = exp(th[4]), ldG = 2 * (th[1] + th[3]))
  }
  core <- function(th) {
    pr <- unpack(th); Gi <- pr$Gi; s2 <- pr$s2
    m11 <- s2 * Gi[1, 1] + n; m12 <- s2 * Gi[1, 2] + st; m22 <- s2 * Gi[2, 2] + stt
    det <- m11 * m22 - m12^2
    w11 <- m22 / det; w12 <- -m12 / det; w22 <- m11 / det
    XVX <- (XtX - crossprod(A1, A1 * w11) - crossprod(A1, A2 * w12) - crossprod(A2, A1 * w12) -
              crossprod(A2, A2 * w22)) / s2
    XVy <- (Xty - drop(crossprod(A1, w11 * y1 + w12 * y2)) - drop(crossprod(A2, w12 * y1 + w22 * y2))) / s2
    yVy <- (yty - sum(w11 * y1^2 + 2 * w12 * y1 * y2 + w22 * y2^2)) / s2
    ld <- N * log(s2) + nd * pr$ldG + sum(log(det)) - 2 * nd * log(s2)
    list(pr = pr, XVX = XVX, XVy = XVy, yVy = yVy, ld = ld)
  }
  reml <- function(th) {
    cc <- tryCatch(core(th), error = function(e) NULL)
    if (is.null(cc)) return(1e10)
    RX <- tryCatch(chol(cc$XVX), error = function(e) NULL)
    if (is.null(RX) || !is.finite(cc$ld)) return(1e10)
    beta <- backsolve(RX, backsolve(RX, cc$XVy, transpose = TRUE))
    0.5 * (cc$ld + 2 * sum(log(diag(RX))) + cc$yVy - sum(beta * cc$XVy))
  }
  if (is.null(init)) {
    vr <- stats::var(stats::residuals(stats::lm.fit(X, y)))
    init <- c(log(sqrt(vr / 2)), 0, log(sqrt(vr / 50)), log(vr / 4))
  }
  opt <- stats::optim(init, reml, method = "BFGS", control = list(maxit = maxit, reltol = 1e-12))
  if (opt$convergence != 0) {
    opt2 <- stats::optim(opt$par, reml, method = "Nelder-Mead", control = list(maxit = 4000, reltol = 1e-12))
    if (opt2$value <= opt$value) opt <- opt2
  }
  cc <- core(opt$par)
  vb <- solve(cc$XVX); beta <- drop(vb %*% cc$XVy); names(beta) <- colnames(X)
  list(beta = beta, vcov_beta = vb, G = cc$pr$G, sigma2 = cc$pr$s2, theta = opt$par,
       reml = -opt$value, convergence = opt$convergence, use_se = FALSE,
       n_obs = N, n_donors = nd,
       boundary = cc$pr$s2 < 1e-6 || abs(stats::cov2cor(cc$pr$G)[1, 2]) > 0.999)
}

#' Conditional random effects (BLUP) and their prediction-error covariance for
#' any donors, given a fitted model. Works identically for training and held-out
#' donors; the PEV includes the uncertainty of the fixed effects.
rs_lmm_ranef <- function(fit, y, X, t, id, se = NULL) {
  if (!isTRUE(fit$use_se)) return(rs_lmm_ranef_fast(fit, y, X, t, id))
  se2 <- if (fit$use_se && !is.null(se)) se^2 else rep(0, length(y))
  idx <- split(seq_along(y), id)
  G <- fit$G
  map_dfr(names(idx), function(i) {
    ii <- idx[[i]]
    Z <- cbind(1, t[ii]); Xi <- X[ii, , drop = FALSE]
    V <- Z %*% G %*% t(Z); diag(V) <- diag(V) + fit$sigma2 + se2[ii]
    Vi <- chol2inv(chol(V))
    r <- y[ii] - drop(Xi %*% fit$beta)
    GZV <- G %*% t(Z) %*% Vi
    b <- drop(GZV %*% r)
    A <- GZV %*% Xi
    pev <- G - GZV %*% Z %*% G + A %*% fit$vcov_beta %*% t(A)
    tibble(donor_id = i, n_visits = length(ii), b0 = b[1], b1 = b[2],
           pev00 = pev[1, 1], pev11 = pev[2, 2], pev01 = pev[1, 2],
           fixed_level = NA_real_)
  })
}

#' Closed-form BLUPs for the homoscedastic model: b_i = M_i^-1 Z_i'r_i and
#' PEV_i = s2 M_i^-1 + A_i Var(beta) A_i', A_i = M_i^-1 Z_i'X_i.
rs_lmm_ranef_fast <- function(fit, y, X, t, id) {
  id <- as.character(id); f <- factor(id, levels = unique(id))
  agg <- function(v) rowsum(v, f, reorder = FALSE)
  r <- y - drop(X %*% fit$beta)
  n <- as.numeric(agg(rep(1, length(y)))); st <- drop(agg(t)); stt <- drop(agg(t^2))
  r1 <- drop(agg(r)); r2 <- drop(agg(r * t)); A1 <- agg(X); A2 <- agg(X * t)
  Gi <- solve(fit$G); s2 <- fit$sigma2
  m11 <- s2 * Gi[1, 1] + n; m12 <- s2 * Gi[1, 2] + st; m22 <- s2 * Gi[2, 2] + stt
  det <- m11 * m22 - m12^2
  w11 <- m22 / det; w12 <- -m12 / det; w22 <- m11 / det
  b0 <- w11 * r1 + w12 * r2; b1 <- w12 * r1 + w22 * r2
  B1 <- A1 * w11 + A2 * w12; B2 <- A1 * w12 + A2 * w22        # rows of A_i (2 x p)
  V <- fit$vcov_beta
  q11 <- rowSums((B1 %*% V) * B1); q22 <- rowSums((B2 %*% V) * B2); q12 <- rowSums((B1 %*% V) * B2)
  tibble(donor_id = levels(f), n_visits = as.integer(n), b0 = b0, b1 = b1,
         pev00 = s2 * w11 + q11, pev11 = s2 * w22 + q22, pev01 = s2 * w12 + q12)
}

#' REML likelihood-ratio test for between-donor variation in rate: the full
#' model against the random-intercept-only model (slope variance fixed at ~0).
#' The null distribution is the 50:50 mixture of chi-square(1) and (2).
rs_lmm_slope_lrt <- function(fit_full, y, X, t, id) {
  id <- as.character(id); f <- factor(id, levels = unique(id))
  agg <- function(v) rowsum(v, f, reorder = FALSE)
  n <- as.numeric(agg(rep(1, length(y)))); A1 <- agg(X); y1 <- drop(agg(y))
  XtX <- crossprod(X); Xty <- drop(crossprod(X, y)); yty <- sum(y^2); N <- length(y); nd <- length(n)
  reml0 <- function(th) {
    g <- exp(th[1]); s2 <- exp(th[2]); m <- s2 / g + n; w <- 1 / m
    XVX <- (XtX - crossprod(A1, A1 * w)) / s2; XVy <- (Xty - drop(crossprod(A1, w * y1))) / s2
    yVy <- (yty - sum(w * y1^2)) / s2
    ld <- N * log(s2) + nd * log(g) + sum(log(m)) - nd * log(s2)
    RX <- tryCatch(chol(XVX), error = function(e) NULL); if (is.null(RX)) return(1e10)
    beta <- backsolve(RX, backsolve(RX, XVy, transpose = TRUE))
    0.5 * (ld + 2 * sum(log(diag(RX))) + yVy - sum(beta * XVy))
  }
  o <- stats::optim(c(log(fit_full$G[1, 1]), log(fit_full$sigma2)), reml0, method = "BFGS",
                    control = list(reltol = 1e-12, maxit = 500))
  stat <- max(0, 2 * (fit_full$reml - (-o$value)))
  tibble(lrt = stat, p = 0.5 * stats::pchisq(stat, 1, lower.tail = FALSE) +
           0.5 * stats::pchisq(stat, 2, lower.tail = FALSE))
}

#' Parameter-recovery check of the REML fitter on simulated data shaped like
#' the ACT visits (2-6 visits per donor over 10 years, one donor covariate).
#' Also checks that the closed-form homoscedastic path equals the general
#' block-by-block likelihood with zero measurement variance.
rs_lmm_selftest <- function(n_donors = 400, seed = 1L) {
  set.seed(seed)
  G <- matrix(c(0.25, 0.01, 0.01, 0.0025), 2)
  s2 <- 0.04
  beta <- c(0.3, 0.05, -0.4)
  sim <- map_dfr(seq_len(n_donors), function(i) {
    n <- sample(2:6, 1); tt <- sort(-runif(n, 0, 10)) + RS_TAU_REF
    x <- rnorm(1)
    b <- drop(t(chol(G)) %*% rnorm(2))
    y <- beta[1] + beta[2] * tt + beta[3] * x + b[1] + b[2] * tt + rnorm(n, 0, sqrt(s2))
    tibble(id = i, t = tt, x = x, y = y)
  })
  X <- cbind(`(Intercept)` = 1, t = sim$t, x = sim$x)
  f <- rs_lmm_fit(sim$y, X, sim$t, sim$id)
  g <- rs_lmm_fit(sim$y, X, sim$t, sim$id, se = rep(0, nrow(sim)), use_se = TRUE)
  list(recovery = tibble(parameter = c("beta0", "beta_t", "beta_x", "G_level", "G_slope", "G_cov", "sigma2"),
                         true = c(beta, G[1, 1], G[2, 2], G[1, 2], s2),
                         estimate = c(f$beta, f$G[1, 1], f$G[2, 2], f$G[1, 2], f$sigma2)),
       fast_vs_general_reml = abs(f$reml - g$reml),
       fast_vs_general_beta = max(abs(f$beta - g$beta)))
}

#' Build the visit-level design for one domain and one reference model:
#' (1 + t) x (base covariates + pathology terms), t = tau + tau_ref so that the
#' random intercept is the deviation at `tau_ref` years before death. `slope_terms`
#' (default: the level terms) are the terms interacted with t.
rs_visit_design <- function(v, terms, center, time_quadratic = FALSE, slope_terms = terms) {
  tt <- v$tau + RS_TAU_REF
  Xd <- as.matrix(v[terms])
  Xd <- sweep(Xd, 2, center[terms], "-")
  Xs <- sweep(as.matrix(v[slope_terms]), 2, center[slope_terms], "-")
  X <- cbind(`(Intercept)` = 1, Xd, t = tt, Xs * tt)
  colnames(X) <- c("(Intercept)", terms, "t", paste0(slope_terms, ":t"))
  if (time_quadratic) X <- cbind(X, t2 = tt^2)
  list(X = X, t = tt)
}

# --- multivariate empirical Bayes across domains -------------------------------

#' Convert univariate posteriors (mean m, PEV v, prior variance tau2) into the
#' equivalent unshrunk estimate u and its error variance e (exact for the
#' Gaussian scalar case): lambda = 1 - v / tau2, u = m / lambda, e = v / lambda.
rs_deshrink <- function(m, v, tau2) {
  lam <- pmax(1 - v / tau2, 1e-4)
  list(u = m / lam, e = v / lam, reliability = lam)
}

#' ML estimate of the between-donor covariance Sigma of the domain deviations,
#' given unshrunk estimates U (donors x domains, NA allowed) and error variances
#' E (same shape). Model: u_i ~ N(0, Sigma + diag(e_i)). Fitted by EM: the
#' E-step is each donor's posterior (rs_mveb_posterior), the M-step
#' Sigma = mean_i(mu_i mu_i' + P_i). Converges monotonically in likelihood.
rs_mveb_fit <- function(U, E, tol = 1e-8, maxit = 2000) {
  k <- ncol(U)
  S <- stats::cov(U, use = "pairwise.complete.obs") - diag(apply(E, 2, stats::median, na.rm = TRUE), k)
  ev <- eigen(S, symmetric = TRUE)
  S <- ev$vectors %*% diag(pmax(ev$values, 1e-3 * max(ev$values)), k) %*% t(ev$vectors)
  em <- function(S) {
    post <- rs_mveb_posterior(S, U, E)
    Sn <- Reduce(`+`, lapply(post, function(q) tcrossprod(q$mean) + q$cov)) / length(post)
    (Sn + t(Sn)) / 2
  }
  is_pd <- function(S) all(is.finite(S)) && min(eigen(S, symmetric = TRUE, only.values = TRUE)$values) > 0
  # SQUAREM-accelerated EM (Varadhan & Roland 2008, scheme S3), falling back to
  # the plain EM step whenever the extrapolation leaves the PD cone.
  it <- 0; delta <- Inf
  while (it < maxit && delta > tol) {
    S1 <- em(S); S2 <- em(S1)
    r <- S1 - S; v <- S2 - S1 - r
    alpha <- -sqrt(sum(r^2)) / max(sqrt(sum(v^2)), 1e-15)
    Sx <- S - 2 * alpha * r + alpha^2 * v
    Sn <- if (alpha < -1 && is_pd(Sx)) em((Sx + t(Sx)) / 2) else S2
    delta <- max(abs(Sn - S)); S <- Sn; it <- it + 3
  }
  dimnames(S) <- list(colnames(U), colnames(U))
  list(Sigma = S, iterations = it, converged = delta <= tol)
}

#' Multivariate posterior for each donor: mean and covariance of the domain
#' deviations, borrowing strength across domains through Sigma.
rs_mveb_posterior <- function(Sigma, U, E) {
  k <- ncol(U)
  lapply(seq_len(nrow(U)), function(i) {
    o <- which(!is.na(U[i, ]))
    if (!length(o)) return(list(mean = rep(NA_real_, k), cov = matrix(NA_real_, k, k)))
    W <- Sigma[, o, drop = FALSE] %*% solve(Sigma[o, o, drop = FALSE] + diag(E[i, o], length(o)))
    list(mean = drop(W %*% U[i, o]), cov = Sigma - W %*% Sigma[o, , drop = FALSE])
  })
}

#' Common component and within-donor domain contrasts, on the SD scale of each
#' domain's between-donor deviation. C = mean of the k domain z; contrast_d =
#' z_d - C. Returns means and SDs from the posterior covariance.
rs_decompose <- function(post, Sigma, domains) {
  k <- length(domains)
  D <- diag(1 / sqrt(diag(Sigma)), k)
  A <- rbind(rep(1 / k, k), diag(k) - matrix(1 / k, k, k))   # common, then k contrasts
  rownames(A) <- c("common", paste0("contrast_", domains))
  map_dfr(seq_along(post), function(i) {
    m <- D %*% post[[i]]$mean; C <- D %*% post[[i]]$cov %*% D
    am <- drop(A %*% m); ac <- A %*% C %*% t(A)
    tibble(row = i, component = c(paste0("z_", domains), rownames(A)),
           estimate = c(drop(m), am), sd = sqrt(pmax(c(diag(C), diag(ac)), 0)))
  })
}

# --- the fold-safe phenotype pipeline ----------------------------------------------

#' Fit every reference component for one pathology-reference model from the
#' training donors only.
#'
#' `donors`: rs_donor_table() rows (training donors); `visits`: rs_visits() rows
#' for the same donors; `slopes`: rs_released_slopes() rows. Only ACT donors
#' should be passed for the primary phenotypes (CASI and the released slopes
#' exist only for ACT).
#'
#' Components fitted:
#'   casi      OLS: last CASI ~ covariates + CASI-to-death interval + pathology
#'   rel_<k>   OLS: released slope ~ covariates + years from last visit + pathology
#'   lmm_<key> REML mixed model per domain (level at tau_ref and rate)
#'   mveb_level / mveb_rate  cross-domain covariance of the pathology-adjusted
#'                           deviations (levels; rates)
#'   mveb_level3             the same for the levels of RS_COMMON3_DOMAINS only
#'                           (three-domain companion of the common level)
rs_fit_reference <- function(donors, visits, slopes, model = RS_PRIMARY_MODEL,
                             use_se = FALSE, window = RS_WINDOW_YEARS,
                             time_quadratic = RS_TIME_QUADRATIC, init = NULL, slope_lrt = FALSE) {
  spec <- rs_reference_models()[[model]]
  stopifnot("training donors are unique" = !anyDuplicated(donors$donor_id))
  pat <- NULL
  if (length(spec$derived)) {
    pat <- rs_fit_patterns(donors %>% select(donor_id, CPS_Global_pTau, starts_with("hipclr_"), starts_with("lp_")))
    donors <- rs_apply_patterns(pat, donors)
  }
  # spline basis and regional expectations: estimated on the training donors' pathology only
  sp <- loc <- NULL
  if (!is.null(spec$spline)) sp <- c(rs_fit_spline(donors[[spec$spline$var]], spec$spline$df), var = spec$spline$var)
  if (!is.null(spec$local)) {
    loc <- list(spec = spec$local,
                fits = rs_fit_local(donors %>% select(donor_id, all_of(spec$local$global),
                                                      all_of(paste0(spec$local$source, spec$local$regions))), spec$local))
  }
  if (!is.null(sp) || !is.null(loc)) donors <- rs_prepare_donors(list(spline = sp, local = loc), donors)
  terms <- rs_model_terms(model)
  sterms <- rs_slope_terms(model)
  ok <- rs_complete(donors, model)
  d <- donors[ok, ]
  center <- vapply(unique(c(terms, sterms)), function(tm) mean(d[[tm]]), numeric(1))
  fit <- list(model = model, terms = terms, center = center, patterns = pat, use_se = use_se,
              window = window, time_quadratic = time_quadratic,
              train_ids = d$donor_id, n_train = nrow(d))
  # absent (NULL) for every original reference, so their fitted objects are unchanged
  fit$slope_terms <- if (identical(sterms, terms)) NULL else sterms
  fit$spline <- sp; fit$local <- loc

  # terminal CASI
  dc <- d %>% filter(!is.na(casi), !is.na(casi_interval))
  fc <- stats::lm(stats::reformulate(c(terms, "casi_interval"), "casi"), data = dc)
  fit$casi <- list(fit = fc, sigma = stats::sigma(fc), n = nrow(dc), ref_mean = mean(dc$casi))

  # released slopes (global + domains)
  last <- visits %>% group_by(donor_id) %>% summarise(last_ybd = -max(tau), .groups = "drop")
  ds <- d %>% inner_join(slopes, by = "donor_id") %>% left_join(last, by = "donor_id")
  for (s in c(RS_SLOPE_GLOBAL, RS_DOMAINS$slope)) {
    dd <- ds %>% filter(!is.na(.data[[s]]), !is.na(last_ybd))
    if (nrow(dd) < length(terms) + 5) next
    fs <- stats::lm(stats::reformulate(c(terms, "last_ybd"), s), data = dd)
    fit[[paste0("rel_", s)]] <- list(fit = fs, sigma = stats::sigma(fs), n = nrow(dd), ref_mean = mean(dd[[s]]))
  }

  # mixed models per domain
  vv <- visits %>% filter(donor_id %in% d$donor_id, tau >= -window) %>%
    left_join(d %>% select(donor_id, all_of(names(center))), by = "donor_id")
  for (k in RS_DOMAINS$key) {
    vk <- vv %>% filter(key == k) %>% arrange(donor_id, tau)
    des <- rs_visit_design(vk, terms, center, time_quadratic, sterms)
    f <- rs_lmm_fit(vk$score, des$X, des$t, vk$donor_id, vk$se, use_se = use_se,
                    init = init[[k]])
    re <- rs_lmm_ranef(f, vk$score, des$X, des$t, vk$donor_id, vk$se)
    f$ref_mean <- stats::weighted.mean(vk$score, 1 / ave(rep(1, nrow(vk)), vk$donor_id, FUN = length))
    # training mean of the observed level at the reference time (each donor's visit nearest t = 0, |t| <= 1):
    # the null prediction for the held-out "level at the common reference time" metric of rs_score()
    f$ref_level3 <- mean(rs_reference_visit(vk)$score)
    if (slope_lrt) f$slope_lrt <- rs_lmm_slope_lrt(f, vk$score, des$X, des$t, vk$donor_id)
    fit[[paste0("lmm_", k)]] <- f
    fit[[paste0("re_", k)]] <- re
  }
  # cross-domain covariance of levels and of rates (training donors' own posteriors)
  for (comp in c("level", "rate")) {
    ue <- rs_unshrunk_matrix(fit, fit$train_ids, comp)
    fit[[paste0("mveb_", comp)]] <- rs_mveb_fit(ue$U, ue$E)
  }
  # three-domain companion (memory, executive, language): its own Sigma, training donors only
  ue3 <- rs_unshrunk_matrix(fit, fit$train_ids, "level", domains = RS_COMMON3_DOMAINS)
  fit$mveb_level3 <- rs_mveb_fit(ue3$U, ue3$E)
  fit
}

#' TRUE when every domain's variance component for `comp` (level or rate) is
#' away from its boundary, so the cross-domain decomposition is defined.
rs_sigma_ok <- function(fit, comp, domains = RS_DOMAINS$key) {
  j <- if (comp == "level") 1 else 2
  thr <- if (comp == "level") RS_MIN_LEVEL_VAR else RS_MIN_RATE_VAR
  all(vapply(domains, function(k) fit[[paste0("lmm_", k)]]$G[j, j] > thr, logical(1)))
}

#' Matrices of unshrunk deviations (donors x domains) for levels or rates.
rs_unshrunk_matrix <- function(fit, ids, comp, re_list = NULL, domains = RS_DOMAINS$key) {
  U <- E <- R <- matrix(NA_real_, length(ids), length(domains),
                        dimnames = list(ids, domains))
  for (k in domains) {
    re <- if (is.null(re_list)) fit[[paste0("re_", k)]] else re_list[[k]]
    g <- fit[[paste0("lmm_", k)]]$G
    j <- if (comp == "level") 1 else 2
    m <- if (comp == "level") re$b0 else re$b1
    v <- if (comp == "level") re$pev00 else re$pev11
    ds <- rs_deshrink(m, v, g[j, j])
    pos <- match(re$donor_id, ids); keep <- !is.na(pos)
    U[pos[keep], k] <- ds$u[keep]; E[pos[keep], k] <- ds$e[keep]; R[pos[keep], k] <- ds$reliability[keep]
  }
  list(U = U, E = E, reliability = R)
}

#' Score donors with a fitted reference object. Returns a long table: one row
#' per donor x phenotype with the raw deviation, its standardized value (z),
#' an uncertainty SD on the z scale where one is defined, and eligibility.
#'
#' Directionality: every z is oriented so that higher = more cognitive
#' preservation than expected (released slopes are already "higher = slower
#' decline"; CASI and domain scores are "higher = better").
rs_score <- function(fit, donors, visits, slopes) {
  donors <- rs_prepare_donors(fit, donors)
  terms <- fit$terms
  sterms <- if (is.null(fit$slope_terms)) terms else fit$slope_terms
  ok <- rs_complete(donors, fit$model)
  d <- donors[ok, ]
  out <- list(); perf <- list(); perf_d <- list(); perf_l <- list()

  # terminal CASI
  dc <- d %>% filter(!is.na(casi), !is.na(casi_interval))
  if (nrow(dc)) {
    pr <- stats::predict(fit$casi$fit, dc)
    out$casi <- tibble(donor_id = dc$donor_id, phenotype = "global_casi_terminal",
                       observed = dc$casi, expected = unname(pr), deviation = dc$casi - unname(pr),
                       z = (dc$casi - unname(pr)) / fit$casi$sigma, z_sd = NA_real_)
    perf$casi <- tibble(outcome = "global_casi_terminal", sse = sum((dc$casi - pr)^2),
                        sst = sum((dc$casi - fit$casi$ref_mean)^2), n = nrow(dc))
    perf_d$casi <- tibble(outcome = "global_casi_terminal", donor_id = dc$donor_id, se = unname((dc$casi - pr)^2),
                          st = (dc$casi - fit$casi$ref_mean)^2)
  }
  # released slopes
  last <- visits %>% group_by(donor_id) %>% summarise(last_ybd = -max(tau), .groups = "drop")
  ds <- d %>% inner_join(slopes, by = "donor_id") %>% left_join(last, by = "donor_id")
  for (s in c(RS_SLOPE_GLOBAL, RS_DOMAINS$slope)) {
    f <- fit[[paste0("rel_", s)]]; if (is.null(f)) next
    dd <- ds %>% filter(!is.na(.data[[s]]), !is.na(last_ybd))
    if (!nrow(dd)) next
    pr <- unname(stats::predict(f$fit, dd))
    nm <- if (s == RS_SLOPE_GLOBAL) "global_rate_released" else
      paste0(RS_DOMAINS$key[RS_DOMAINS$slope == s], "_rate_released")
    out[[s]] <- tibble(donor_id = dd$donor_id, phenotype = nm, observed = dd[[s]], expected = pr,
                       deviation = dd[[s]] - pr, z = (dd[[s]] - pr) / f$sigma, z_sd = NA_real_)
    perf[[s]] <- tibble(outcome = nm, sse = sum((dd[[s]] - pr)^2), sst = sum((dd[[s]] - f$ref_mean)^2),
                        n = nrow(dd))
  }
  # mixed-model domain levels and rates
  vv <- visits %>% filter(donor_id %in% d$donor_id, tau >= -fit$window) %>%
    left_join(d %>% select(donor_id, all_of(names(fit$center))), by = "donor_id")
  re_new <- list()
  for (k in RS_DOMAINS$key) {
    vk <- vv %>% filter(key == k) %>% arrange(donor_id, tau)
    if (!nrow(vk)) next
    des <- rs_visit_design(vk, terms, fit$center, fit$time_quadratic, sterms)
    f <- fit[[paste0("lmm_", k)]]
    w <- 1 / ave(rep(1, nrow(vk)), vk$donor_id, FUN = length)
    perf[[k]] <- tibble(outcome = paste0(k, "_visits_marginal"),
                        sse = sum(w * (vk$score - drop(des$X %*% f$beta))^2),
                        sst = sum(w * (vk$score - f$ref_mean)^2), n = n_distinct(vk$donor_id))
    # per-donor share of the same sums (each donor's visits weighted 1/n_i), for paired donor-level comparison
    # level at the common reference time: the held-out donor's own visit nearest 3 y before death (+-1 y),
    # predicted from the population trajectory at that visit's actual time (separate attribute, "perf_level")
    if (!is.null(f$ref_level3)) {
      rv <- rs_reference_visit(vk)
      prl <- drop(des$X[rv$.row, , drop = FALSE] %*% f$beta)
      perf_l[[k]] <- tibble(outcome = paste0(k, "_level3_observed"), donor_id = rv$donor_id, t = rv$tau + RS_TAU_REF,
                            observed = rv$score, predicted = prl, se = (rv$score - prl)^2, st = (rv$score - f$ref_level3)^2)
    }
    perf_d[[k]] <- tibble(outcome = paste0(k, "_visits_marginal"), donor_id = vk$donor_id,
                          se = w * (vk$score - drop(des$X %*% f$beta))^2, st = w * (vk$score - f$ref_mean)^2) %>%
      group_by(outcome, donor_id) %>% summarise(se = sum(se), st = sum(st), .groups = "drop")
    re <- rs_lmm_ranef(f, vk$score, des$X, des$t, vk$donor_id, vk$se)
    # pathology-expected level at tau_ref (fixed part at t = 0)
    xd <- d %>% filter(donor_id %in% re$donor_id)
    xd <- xd[match(re$donor_id, xd$donor_id), ]
    Xl <- cbind(1, sweep(as.matrix(xd[terms]), 2, fit$center[terms], "-"))
    Xs <- cbind(1, sweep(as.matrix(xd[sterms]), 2, fit$center[sterms], "-"))
    re$fixed_level <- drop(Xl %*% f$beta[c("(Intercept)", terms)])
    re$fixed_rate <- drop(Xs %*% f$beta[c("t", paste0(sterms, ":t"))])
    nearest <- vk %>% group_by(donor_id) %>%
      summarise(n_window = n(), extrap_years = max(0, min(-tau) - RS_TAU_REF),
                nearest_visit_years = min(abs(-tau - RS_TAU_REF)),
                extrap5_years = max(0, min(-tau) - RS_TAU_SENS, RS_TAU_SENS - max(-tau)),
                nearest5_years = min(abs(-tau - RS_TAU_SENS)), .groups = "drop")
    re <- re %>% left_join(nearest, by = "donor_id")
    re_new[[k]] <- re
    okl <- f$G[1, 1] > RS_MIN_LEVEL_VAR; okr <- f$G[2, 2] > RS_MIN_RATE_VAR
    # observation-supported sensitivity: the same deviation read at RS_TAU_SENS years before death,
    # R(ts) = b0 + b1 ts, on the fixed scale of the primary reference (sqrt(G00)); its SD uses the full
    # PEV (fixed-effect estimation included), Var = pev00 + 2 ts pev01 + ts^2 pev11.
    ts <- RS_TAU_REF - RS_TAU_SENS
    g2 <- if (isTRUE(fit$time_quadratic)) f$beta[["t2"]] else 0
    out[[paste0(k, "_level5")]] <- re %>% transmute(
      donor_id, phenotype = paste0(k, "_level_5y_lmm"),
      observed = fixed_level + fixed_rate * ts + g2 * ts^2 + b0 + b1 * ts,
      expected = fixed_level + fixed_rate * ts + g2 * ts^2, deviation = b0 + b1 * ts,
      z = if (okl) (b0 + b1 * ts) / sqrt(f$G[1, 1]) else NA_real_,
      z_sd = if (okl) sqrt(pmax(pev00 + 2 * ts * pev01 + ts^2 * pev11, 0) / f$G[1, 1]) else NA_real_,
      n_window, extrap_years = extrap5_years, nearest_visit_years = nearest5_years)
    out[[paste0(k, "_level")]] <- re %>% transmute(
      donor_id, phenotype = paste0(k, "_level_lmm"), observed = fixed_level + b0, expected = fixed_level,
      deviation = b0, z = if (okl) b0 / sqrt(f$G[1, 1]) else NA_real_,
      z_sd = if (okl) sqrt(pev00 / f$G[1, 1]) else NA_real_,
      n_window, extrap_years, nearest_visit_years)
    out[[paste0(k, "_rate")]] <- re %>% transmute(
      donor_id, phenotype = paste0(k, "_rate_lmm"), observed = fixed_rate + b1, expected = fixed_rate,
      deviation = b1, z = if (okr) b1 / sqrt(f$G[2, 2]) else NA_real_,
      z_sd = if (okr) sqrt(pev11 / f$G[2, 2]) else NA_real_,
      n_window, extrap_years, nearest_visit_years)
  }
  # cross-domain decomposition (levels and rates)
  ids <- unique(unlist(map(re_new, "donor_id")))
  for (comp in c("level", "rate")) {
    if (!length(ids)) next
    ue <- rs_unshrunk_matrix(fit, ids, comp, re_new)
    S <- fit[[paste0("mveb_", comp)]]$Sigma
    if (!rs_sigma_ok(fit, comp)) next          # a boundary domain: the decomposition is undefined
    post <- rs_mveb_posterior(S, ue$U, ue$E)
    dec <- rs_decompose(post, S, RS_DOMAINS$key) %>% mutate(donor_id = ids[row])
    out[[paste0("mv_", comp)]] <- dec %>% transmute(
      donor_id, phenotype = paste0(sub("^z_", "", component), "_", comp, "_mv"),
      observed = NA_real_, expected = NA_real_, deviation = NA_real_, z = estimate, z_sd = sd)
  }
  # three-domain companion of the common level. Defined whenever the three domains' level variances
  # are away from the boundary, even when the visuospatial one is not (then the four-domain common
  # level is undefined). Absent from fits saved before the companion existed.
  if (length(ids) && !is.null(fit$mveb_level3) && rs_sigma_ok(fit, "level", RS_COMMON3_DOMAINS)) {
    ue3 <- rs_unshrunk_matrix(fit, ids, "level", re_new, RS_COMMON3_DOMAINS)
    S3 <- fit$mveb_level3$Sigma
    dec3 <- rs_decompose(rs_mveb_posterior(S3, ue3$U, ue3$E), S3, RS_COMMON3_DOMAINS) %>%
      filter(component == "common") %>% mutate(donor_id = ids[row])
    out$mv3_level <- dec3 %>% transmute(donor_id, phenotype = "common3_level_mv", observed = NA_real_,
                                        expected = NA_real_, deviation = NA_real_, z = estimate, z_sd = sd)
  }
  res <- bind_rows(out) %>% mutate(model = fit$model)
  attr(res, "perf") <- bind_rows(perf) %>% mutate(model = fit$model)
  attr(res, "perf_donor") <- bind_rows(perf_d) %>% mutate(model = fit$model)
  attr(res, "perf_level") <- bind_rows(perf_l) %>% mutate(model = fit$model)
  res
}

#' Reference function of a fitted reference: the cohort-expected value of each outcome along one
#' progression score `var` (values `x`), every other term at its training-donor mean, regional
#' deviations at 0 (regional pathology as expected at that global score), CASI at the mean
#' training CASI-to-death interval. Returns one row per x and outcome:
#'   global_casi_terminal  expected last CASI
#'   <k>_level, <k>_level_5y  expected domain level 3 (5) years before death
#'   <k>_rate              expected domain slope (per year) at t = 0
#' This is the outcome-specific reference function notebook 07 can reuse (s_d(P) in
#' Y_d = s_d(P) + covariates + ...); it reads the same coefficients rs_score() uses.
rs_expected_curve <- function(fit, x, var) {
  sq <- unname(c(gp = "gp2", cg = "cg2", ga = "ga2", cps_mtg = "cps_mtg2")[var])
  nd <- as_tibble(as.list(fit$center))[rep(1, length(x)), ]
  nd[[var]] <- x
  if (!is.na(sq) && sq %in% names(nd)) nd[[sq]] <- x^2
  if (!is.null(fit$spline)) {
    stopifnot("the curve is drawn along the spline's own score" = fit$spline$var == var)
    B <- rs_ns_eval(fit$spline, x); nm <- rs_ns_names(var, fit$spline$df)
    for (j in seq_along(nm)) nd[[nm[j]]] <- B[, j]
  }
  if (!is.null(fit$local)) for (r in names(fit$local$fits)) nd[[paste0(fit$local$spec$prefix, r)]] <- 0
  terms <- fit$terms; sterms <- fit$slope_terms %||% terms
  nd$casi_interval <- mean(fit$casi$fit$model$casi_interval)
  out <- list(tibble(x = x, outcome = "global_casi_terminal", expected = unname(stats::predict(fit$casi$fit, nd))))
  ts <- RS_TAU_REF - RS_TAU_SENS
  for (k in RS_DOMAINS$key) {
    b <- fit[[paste0("lmm_", k)]]$beta
    lv <- drop(cbind(1, sweep(as.matrix(nd[terms]), 2, fit$center[terms], "-")) %*% b[c("(Intercept)", terms)])
    rt <- drop(cbind(1, sweep(as.matrix(nd[sterms]), 2, fit$center[sterms], "-")) %*% b[c("t", paste0(sterms, ":t"))])
    g2 <- if (isTRUE(fit$time_quadratic)) b[["t2"]] else 0
    nx <- length(x)   # (inside tibble(), `x` would already be the new, repeated column)
    out[[k]] <- tibble(x = rep(x, 3), outcome = rep(paste0(k, c("_level", "_level_5y", "_rate")), each = nx),
                       expected = c(lv, lv + rt * ts + g2 * ts^2, rt))
  }
  bind_rows(out) %>% mutate(model = fit$model, var = var)
}

#' Fold-safe ridge comparator for terminal CASI: unpenalized covariates, CASI-to-death interval and a
#' natural spline (3 df) of the global score, plus ridge-penalized regional deviations of every region
#' in `local$regions` (standardized, expectation given the global score fitted on the training donors).
#' The penalty is chosen by generalized cross-validation inside each training fold. Returns held-out
#' predictions (one row per donor) for the ridge model and for the same spline without regions.
rs_casi_ridge_cv <- function(donors, folds, local, lambdas = 10^seq(-2, 3, by = 0.25)) {
  map_dfr(sort(unique(folds)), function(f) {
    te_ids <- names(folds)[folds == f]
    tr <- donors %>% filter(!donor_id %in% te_ids); te <- donors %>% filter(donor_id %in% te_ids)
    sp <- c(rs_fit_spline(tr[[local$global]], 3), var = local$global)
    loc <- list(spec = local, fits = rs_fit_local(tr %>% select(donor_id, all_of(local$global),
                                                                all_of(paste0(local$source, local$regions))), local))
    prep <- function(d) rs_prepare_donors(list(spline = sp, local = loc), d)
    tr <- prep(tr); te <- prep(te)
    unpen <- c(RS_BASE_COVARIATES, "casi_interval", rs_ns_names(local$global, 3))
    pen <- paste0(local$prefix, local$regions)
    mu <- vapply(c(unpen, pen), function(v) mean(tr[[v]]), numeric(1))
    dm <- function(d, v) sweep(as.matrix(d[v]), 2, mu[v], "-")
    X0 <- cbind(1, dm(tr, unpen)); Xp <- dm(tr, pen); y <- tr$casi
    X <- cbind(X0, Xp); D <- diag(c(rep(0, ncol(X0)), rep(1, ncol(Xp))))
    gcv <- vapply(lambdas, function(l) {
      H <- X %*% solve(crossprod(X) + l * D, t(X)); r <- y - H %*% y
      nrow(X) * sum(r^2) / (nrow(X) - sum(diag(H)))^2
    }, numeric(1))
    lam <- lambdas[which.min(gcv)]
    b <- solve(crossprod(X) + lam * D, crossprod(X, y))
    b0 <- solve(crossprod(X0), crossprod(X0, y))
    Xt0 <- cbind(1, dm(te, unpen)); Xt <- cbind(Xt0, dm(te, pen))
    tibble(donor_id = te$donor_id, fold = f, casi = te$casi, ref_mean = mean(y), lambda = lam,
           pred_ridge = drop(Xt %*% b), pred_global = drop(Xt0 %*% b0),
           ridge_coef = list(setNames(drop(b)[-seq_len(ncol(X0))], pen))[rep(1, nrow(te))])
  })
}

#' Cross-fitted scores: for each fold, fit on the other donors and score the
#' held-out donors. `folds` is a named integer vector (names = donor_id).
#' Returns the held-out scores with the per-fold prediction sums of squares as
#' attribute "perf" (pooled into a cross-validated R^2 by the caller).
rs_crossfit <- function(donors, visits, slopes, model, folds, use_se = FALSE, init = NULL) {
  res <- lapply(sort(unique(folds)), function(f) {
    te_ids <- names(folds)[folds == f]
    tr <- donors %>% filter(!donor_id %in% te_ids)
    te <- donors %>% filter(donor_id %in% te_ids)
    fit <- rs_fit_reference(tr, visits %>% filter(donor_id %in% tr$donor_id),
                            slopes %>% filter(donor_id %in% tr$donor_id), model, use_se = use_se, init = init)
    stopifnot("held-out donors never enter their own reference fit" = !any(te_ids %in% fit$train_ids))
    sc <- rs_score(fit, te, visits %>% filter(donor_id %in% te_ids), slopes %>% filter(donor_id %in% te_ids))
    list(scores = sc %>% mutate(fold = f), perf = attr(sc, "perf") %>% mutate(fold = f),
         perf_donor = attr(sc, "perf_donor") %>% mutate(fold = f), perf_level = attr(sc, "perf_level") %>% mutate(fold = f))
  })
  out <- bind_rows(map(res, "scores"))
  attr(out, "perf") <- bind_rows(map(res, "perf"))
  attr(out, "perf_donor") <- bind_rows(map(res, "perf_donor"))
  attr(out, "perf_level") <- bind_rows(map(res, "perf_level"))
  out
}

#' Pool per-fold prediction sums of squares into a cross-validated R^2.
rs_cv_r2 <- function(perf) {
  perf %>% group_by(model, outcome) %>%
    summarise(cv_r2 = 1 - sum(sse) / sum(sst), n = sum(n), .groups = "drop")
}

# --- resampling, classification and the phenotype dictionary -----------------------

#' Relabel a donor resample so that a donor drawn twice enters the fit as two
#' independent donors (the donor is the resampling unit; all of its visits move
#' with it).
rs_relabel_sample <- function(donors, visits, slopes, ids) {
  key <- tibble(donor_id = ids, new_id = paste0(ids, "#", seq_along(ids)))
  relab <- function(x) key %>% inner_join(x, by = "donor_id", relationship = "many-to-many") %>%
    mutate(donor_id = new_id) %>% select(-new_id)
  list(donors = relab(donors), visits = relab(visits), slopes = relab(slopes))
}

#' Prespecified classification of a standardized resilience score.
#'
#' `z`: point estimate (SD units, higher = more preserved than expected);
#' `p_pos`: probability that the true deviation is > 0. Rules (fixed before
#' any result was seen, and never tuned to a downstream association):
#'   resilient    z >= +0.5 and p_pos >= 0.90
#'   vulnerable   z <= -0.5 and p_pos <= 0.10
#'   as expected  |z| < 0.5
#'   uncertain    |z| >= 0.5 but the probability criterion is not met
RS_Z_THRESHOLD <- 0.5
RS_PROB_THRESHOLD <- 0.90
rs_classify <- function(z, p_pos, thr = RS_Z_THRESHOLD, prob = RS_PROB_THRESHOLD) {
  dplyr::case_when(
    is.na(z) ~ NA_character_,
    z >= thr & !is.na(p_pos) & p_pos >= prob ~ "resilient",
    z <= -thr & !is.na(p_pos) & p_pos <= 1 - prob ~ "vulnerable",
    abs(z) < thr ~ "as expected",
    TRUE ~ "uncertain"
  )
}
#' Point-estimate-only category, used to compare reference-model variants.
rs_zcat <- function(z, thr = RS_Z_THRESHOLD) {
  dplyr::case_when(is.na(z) ~ NA_character_, z >= thr ~ "resilient", z <= -thr ~ "vulnerable",
                   TRUE ~ "as expected")
}

#' Dictionary of every phenotype `rs_score()` returns: what it is, its scale,
#' its estimator and who is eligible. Directionality is always "higher = more
#' preserved than expected".
rs_phenotype_dictionary <- function() {
  dom <- RS_DOMAINS
  bind_rows(
    tibble(phenotype = "global_casi_terminal", family = "global", kind = "terminal level",
           domain = "Global", estimator = "OLS residual of last CASI",
           definition = "Last CASI minus the CASI expected from the reference model (covariates + CASI-to-death interval), divided by the residual SD",
           eligibility = "ACT donors with Last CASI"),
    tibble(phenotype = "global_rate_released", family = "global", kind = "rate",
           domain = "Global", estimator = "OLS residual of released slope",
           definition = "Released slope_zcasi_irt0 minus its expected value (covariates + years from last visit to death), / residual SD",
           eligibility = "ACT donors (released slopes exist only for ACT)"),
    tibble(phenotype = paste0(c("common_level", "common_rate"), "_mv"), family = "global", kind = c("level", "rate"),
           domain = "Common (4 domains)", estimator = "multivariate empirical Bayes",
           definition = paste("Mean of the four pathology-adjusted domain", c("levels", "rates"),
                              "on each domain's between-donor SD scale (posterior)"),
           eligibility = "donors with harmonized visits"),
    tibble(phenotype = paste0(dom$key, "_level_lmm"), family = "domain", kind = "level", domain = dom$domain,
           estimator = "mixed model (random intercept)",
           definition = sprintf("Donor deviation of %s at %d years before death from the pathology-expected level, / between-donor SD", dom$visit, RS_TAU_REF),
           eligibility = "donors with >= 1 visit of the domain"),
    tibble(phenotype = paste0(dom$key, "_rate_lmm"), family = "domain", kind = "rate", domain = dom$domain,
           estimator = "mixed model (random slope)",
           definition = sprintf("Donor deviation of the %s rate from the pathology-expected rate, / between-donor SD", dom$visit),
           eligibility = "donors with >= 2 visits of the domain"),
    tibble(phenotype = paste0(dom$key, "_rate_released"), family = "domain", kind = "rate", domain = dom$domain,
           estimator = "OLS residual of released slope",
           definition = sprintf("Released %s minus its expected value, / residual SD", dom$slope),
           eligibility = "ACT donors"),
    tibble(phenotype = paste0(rep(dom$key, 2), rep(c("_level_mv", "_rate_mv"), each = 4)), family = "domain",
           kind = rep(c("level", "rate"), each = 4), domain = rep(dom$domain, 2),
           estimator = "multivariate empirical Bayes",
           definition = "Domain deviation posterior that borrows strength from the other three domains",
           eligibility = "donors with harmonized visits"),
    tibble(phenotype = paste0("contrast_", rep(dom$key, 2), rep(c("_level_mv", "_rate_mv"), each = 4)),
           family = "selective", kind = rep(c("level", "rate"), each = 4), domain = rep(dom$domain, 2),
           estimator = "multivariate empirical Bayes",
           definition = "Domain z minus the donor's common component: relative (within-donor) preservation, not absolute. A positive contrast does not establish above-expected performance in that domain (e.g. memory -1.5, executive 0, language 0 gives positive executive and language contrasts); read it with the domain's own level phenotype",
           eligibility = "donors with harmonized visits"),
    tibble(phenotype = "common3_level_mv", family = "global", kind = "level",
           domain = "Common (memory, executive, language)", estimator = "multivariate empirical Bayes",
           definition = "Mean of the memory, executive and language pathology-adjusted level deviations on each domain's between-donor SD scale (posterior; Sigma estimated on these three domains only). Companion of common_level_mv without visuospatial",
           eligibility = "donors with harmonized visits"),
    tibble(phenotype = paste0(dom$key, "_level_5y_lmm"), family = "domain", kind = "level (5-y sensitivity)",
           domain = dom$domain, estimator = "mixed model (random intercept + slope read at 5 y)",
           definition = sprintf("Donor deviation of %s at %d years before death, b0 + b1 * (%d), / between-donor level SD at the %d-year reference (fixed scale)",
                                dom$visit, RS_TAU_SENS, RS_TAU_REF - RS_TAU_SENS, RS_TAU_REF),
           eligibility = "donors with >= 1 visit of the domain")
  ) %>% mutate(direction = "higher = more preserved than expected given pathology and covariates")
}

# --- downstream phenotype hierarchy, machine-readable specification -------------------

#' Status of every phenotype for downstream (notebook 07) use. Final hierarchy (notebook 06
#' final validation, 2026-12-02): the independently modelled cognitive outcomes are the foundation;
#' cross-domain summaries are derived from them.
#'   foundational          independently modelled outcome, each with its own pathology reference
#'   foundational_limited  foundational, with explicit measurement limitations (visuospatial level)
#'   derived               supporting summary of the foundational profile (three-domain common level,
#'                         selective contrasts: relative, not absolute, preservation)
#'   derived_sensitivity   derived summary kept as a sensitivity (four-domain common level)
#'   secondary             alternative temporal reference of a foundational level (5 years before death)
#'   exploratory           weakly identified or partly redundant (rates); never a headline target
#'   descriptive_only      available for description; never in the molecular-learning target set
#'   auxiliary             intermediate quantity returned by rs_score(); not a phenotype for learning
#' Superseded mapping (freeze of 2026-12-01): primary = terminal CASI, memory level, four-domain
#' common level; primary_companion = three-domain common level; secondary = executive and language
#' levels, mem/exf/lan contrasts and 5-year levels. Values, ids and estimators are unchanged.
rs_phenotype_status <- function(phenotype) {
  st <- c(global_casi_terminal = "foundational", mem_level_lmm = "foundational", exf_level_lmm = "foundational",
          lan_level_lmm = "foundational", vsp_level_lmm = "foundational_limited",
          common3_level_mv = "derived",
          contrast_mem_level_mv = "derived", contrast_exf_level_mv = "derived", contrast_lan_level_mv = "derived",
          common_level_mv = "derived_sensitivity",
          mem_level_5y_lmm = "secondary", exf_level_5y_lmm = "secondary", lan_level_5y_lmm = "secondary",
          mem_rate_lmm = "exploratory", exf_rate_lmm = "exploratory", lan_rate_lmm = "exploratory",
          common_rate_mv = "exploratory", global_rate_released = "exploratory",
          mem_rate_released = "exploratory", exf_rate_released = "exploratory", lan_rate_released = "exploratory")
  out <- unname(st[phenotype])
  out[is.na(out) & grepl("vsp", phenotype)] <- "descriptive_only"
  out[is.na(out)] <- "auxiliary"
  out
}
#' Statuses that form the downstream outcome set (the default of rs_downstream_phenotypes()).
RS_TARGET_STATUS <- c("foundational", "foundational_limited", "derived", "derived_sensitivity", "secondary")

#' Explicit allowlist: phenotype ids with the requested status(es).
rs_downstream_phenotypes <- function(status = RS_TARGET_STATUS) {
  d <- rs_phenotype_dictionary()
  d$phenotype[rs_phenotype_status(d$phenotype) %in% status]
}

#' One row per phenotype: the machine-readable specification exported by notebook 06.
#' `sources` names the released files (basenames) the phenotypes were built from.
rs_phenotype_spec <- function(sources = list(cognition = NA_character_, donor_metadata = NA_character_,
                                             progression = NA_character_)) {
  d <- rs_phenotype_dictionary()
  dom_of <- function(p) stringr::str_match(p, "^(?:contrast_)?(mem|exf|lan|vsp)_")[, 2]
  vis <- setNames(RS_DOMAINS$visit, RS_DOMAINS$key)
  sl <- setNames(RS_DOMAINS$slope, RS_DOMAINS$key)
  base_cov <- "age at death, male sex, years of education (centred at training-donor means)"
  d %>% mutate(
    status = rs_phenotype_status(phenotype),
    k = dom_of(phenotype),
    cognitive_outcome = case_when(
      phenotype == "global_casi_terminal" ~ "Last CASI score (donor metadata 'Last CASI Score', 0-100)",
      phenotype == "global_rate_released" ~ sprintf("released donor slope %s (ACT; undocumented construction)", RS_SLOPE_GLOBAL),
      grepl("_rate_released$", phenotype) ~ sprintf("released donor slope %s (ACT; undocumented construction)", sl[k]),
      grepl("^common3_", phenotype) ~ "harmonized MEM_E, EXF_E, LAN_E visits (co-calibrated factor scores)",
      grepl("^common_", phenotype) ~ "harmonized MEM_E, EXF_E, LAN_E, VSP_E visits (co-calibrated factor scores)",
      TRUE ~ sprintf("harmonized %s visits (co-calibrated factor score)", vis[k])),
    pathology_reference = sprintf("%s (primary; any rs_reference_models() id can be passed: C_glob_quad, C_both_quad, M3, M4 are the required sensitivities; K_ptau_ns3 / K_glob_ns3 are the Kavli natural-spline companions; rs_expected_curve() returns each reference function)", RS_PRIMARY_MODEL),
    covariates = case_when(
      phenotype == "global_casi_terminal" ~ paste0(base_cov, "; CASI-to-death interval (months)"),
      grepl("_released$", phenotype) ~ paste0(base_cov, "; years from last harmonized visit to death"),
      TRUE ~ paste0(base_cov, "; every term also enters the expected slope (term x time); population quadratic in time")),
    temporal_reference = case_when(
      phenotype == "global_casi_terminal" ~ "terminal: last CASI (interval to death as covariate)",
      grepl("_released$", phenotype) ~ "whole released record (donor-constant slope)",
      grepl("_5y_", phenotype) ~ sprintf("%d years before death (t = %d), observation-supported sensitivity", RS_TAU_SENS, RS_TAU_REF - RS_TAU_SENS),
      grepl("_rate_", phenotype) ~ "whole visit history (random slope; t = years relative to death + 3)",
      TRUE ~ sprintf("%d years before death (t = 0; t = years relative to death + %d)", RS_TAU_REF, RS_TAU_REF)),
    raw_score = case_when(
      phenotype == "global_casi_terminal" ~ "deviation = observed - expected last CASI (OLS reference)",
      grepl("_released$", phenotype) ~ "deviation = released slope - expected slope (OLS reference)",
      grepl("_level_lmm$", phenotype) ~ "deviation = b0 (BLUP of the random intercept): fitted minus cohort-expected level at t = 0",
      grepl("_rate_lmm$", phenotype) ~ "deviation = b1 (BLUP of the random slope): fitted minus cohort-expected slope (per year)",
      grepl("_5y_", phenotype) ~ sprintf("deviation = b0 + b1 * (%d): fitted minus cohort-expected level at t = %d", RS_TAU_REF - RS_TAU_SENS, RS_TAU_REF - RS_TAU_SENS),
      TRUE ~ "no raw score (posterior on the z scale only)"),
    standardized_score = case_when(
      phenotype == "global_casi_terminal" | grepl("_released$", phenotype) ~ "z = deviation / residual SD of the training-fold OLS fit",
      grepl("_level_lmm$|_5y_", phenotype) ~ "z = deviation / sqrt(G00) (training-fold between-donor level SD at the 3-y reference)",
      grepl("_rate_lmm$", phenotype) ~ "z = deviation / sqrt(G11) (training-fold between-donor rate SD)",
      grepl("^contrast_", phenotype) ~ "z_domain - common component, each domain on its training-fold between-donor SD scale",
      TRUE ~ "posterior mean on each domain's training-fold between-donor SD scale (domain z, or their mean for the common component)"),
    uncertainty = case_when(
      phenotype == "global_casi_terminal" | grepl("_released$", phenotype) ~
        "none per donor in rs_score (z_sd = NA; no measurement error released); notebook 06 adds a donor bootstrap of the reference (reference uncertainty only)",
      grepl("_lmm$", phenotype) ~ "z_sd = sqrt(PEV)/scale: posterior SD given the fitted variance components, including fixed-effect estimation; variance-component uncertainty only via bootstrap",
      TRUE ~ "z_sd = multivariate posterior SD given the fitted Sigma and the domain PEVs; Sigma uncertainty only via bootstrap"),
    donor_eligibility = paste0("ACT donors only for reference fits; ", eligibility),
    source_release = sprintf("%s; %s; %s", sources$cognition, sources$donor_metadata, sources$progression),
    fold_safe_construction = paste(
      "Fit rs_fit_reference() on the training donors of each outer (and, if nested, inner) fold;",
      "score training and held-out donors with rs_score(fit, ...). A held-out donor's deviation uses that",
      "donor's own cognitive observations with the training-fitted population model fixed (retrospective",
      "outcome estimation, not prospective prediction). Never reuse a globally fitted or another scheme's",
      "out-of-fold table as supervision."),
    ) %>%
    select(phenotype, status, family, kind, domain, cognitive_outcome, pathology_reference, covariates,
           temporal_reference, raw_score, standardized_score, direction, uncertainty, donor_eligibility,
           source_release, estimator, definition, fold_safe_construction)
}

#' Role of each donor-registry column for downstream joins. Only identifiers, adjustment
#' terms (covariates, pathology reference) and outcome columns may enter a model; clinical,
#' temporal and classification fields are descriptive and must never become predictors.
rs_registry_column_roles <- function(cols) {
  role <- dplyr::case_when(
    cols %in% c("donor_id", "cohort", "phenotyped", "reference_model") ~ "identifier",
    cols %in% c("age", "sex", "education") ~ "reference_covariate",
    cols %in% c("CPS_Global", "CPS_Global_pTau", "CPS_Global_ABeta", "cps_mtg", "adnc", "braak", "braak_num", "thal",
                "cerad", "late", "arteriolo", "lbd", "caa", "adnc_int_high", "hip_pattern", "lc_contrast") ~ "pathology",
    cols %in% c("severe") ~ "sample_flag",
    cols %in% c("apoe", "e4_alleles") ~ "genetic_risk",
    grepl("__(z|z_sd|z_loo|p_pos)$", cols) ~ "phenotype_value",
    cols %in% c("casi", "casi_interval", "mmse") ~ "cognitive_outcome_raw",
    grepl("^source_|^notebook$|^code_commit$|^tau_ref_years", cols) ~ "provenance",
    grepl("^adrc_transported", cols) ~ "exploratory_transport",
    grepl("cog_status|dementia|Dementia|consensus_dx|^clinical_|onset|^dx_|last_casi_years|temporal_pattern|sign_sustained", cols) ~
      "clinical_or_temporal_descriptive",
    grepl("__(category|stable)$|_resilient$|_vulnerable$|_relatively_|^selective_|followup_tier|registry_group|^global_|despite|^preserved_|^unimpaired_|substantial_pathology|casi_ceiling|n_unstable_key|any_uncertain|^influential$|m4_changes|any_domain", cols) ~
      "classification_label",
    grepl("observed_profile|observed_mean_z|^n_low$|n_mem_visits|_visit_ybd$", cols) ~ "cognitive_descriptive",
    TRUE ~ "data_availability")
  use <- c(identifier = "join key", reference_covariate = "adjustment term (reference covariate)",
           pathology = "adjustment term or stratum (pathology reference / sensitivity)",
           genetic_risk = "sensitivity adjustment only (S_apoe); never part of the primary reference",
           phenotype_value = "outcome (M2 phenotype values; fold-safe versions must be recomputed per fold)",
           cognitive_outcome_raw = "raw outcome for joint adjusted outcome models",
           classification_label = "interpretation and donor selection only; not a learning target, never a predictor",
           clinical_or_temporal_descriptive = "descriptive only; never a predictor or adjustment term",
           cognitive_descriptive = "descriptive only", data_availability = "sample selection only; never a predictor",
           sample_flag = "sensitivity exclusion only (severely affected donor: snRNA-seq QC phenotype, not pathology); never a predictor",
           provenance = "provenance", exploratory_transport = "exploratory ADRC transport; never pooled")
  tibble(column = cols, role = role, downstream_use = unname(use[role]),
         allowed_in_model = role %in% c("reference_covariate", "pathology", "phenotype_value", "cognitive_outcome_raw"),
         allowed_as_adjustment_term = role %in% c("reference_covariate", "pathology"))
}
