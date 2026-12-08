# ---------------------------------------------------------------------------------------------------
# Notebook 10, Stage 10C: integrated investigation motivated by the Stage 10B review (prefix `cc_`, seed 20261209).
#
# Used by R/notebooks/10c_seaad_cellular_investigation.qmd. Nothing here is registered: every result is exploratory
# and is reported with its competing biological and measurement explanations.
#
# Conventions
#   * The registered notebook 10 objects and the Stage 10A-10B review objects are rebuilt by evaluating the code
#     chunks of 10s (registered) and 10r (review) read-only; their figure files are not rewritten (ggsave is masked
#     during that evaluation) and none of their exports is written.
#   * Notebook 06 pathology references are used as frozen: definitions from resilience_reference_spec.json,
#     donor-level predictions from the phenotype exports, held-out performance from resilience_model_comparison.csv.
#     No reference is refitted and no new progression score is constructed.
#   * Area measures (AT8, pTDP-43) use the analysis-interface transform: log10(x + half the smallest positive value).
#   * Reuses cr_* (seaad_cellular_review.R), cs_* (seaad_cellular_specialization.R), an_*, ba_*, mr_* unchanged.
# ---------------------------------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(tibble); library(dplyr); library(tidyr); library(purrr); library(stringr)
})

CC_SEED <- 20261209
#: the notebook 06 references used here, by role (classification is this notebook's, from the frozen definitions)
CC_REFS <- tribble(
  ~model, ~role, ~source, ~relation_to_M2, ~content,
  "C_glob_quad", "overall Global PS (pTau + Aβ average), quadratic", "released score", "replaces", "proteinopathy",
  "C_both_quad", "Global pTau PS + Global Aβ PS, separate quadratics", "released scores", "extends", "proteinopathy",
  "A_ga", "M2 + Global Aβ PS", "released scores", "extends", "proteinopathy",
  "A_late", "M2 + LATE-NC stage 2-3", "released score + neuropathology staging", "extends", "proteinopathy + co-pathology",
  "A_arter", "M2 + severe arteriolosclerosis", "released score + neuropathology staging", "extends", "proteinopathy + vascular",
  "A_lbd", "M2 + limbic/neocortical Lewy body", "released score + neuropathology staging", "extends", "proteinopathy + co-pathology",
  "M3", "M2 + Global Aβ + LATE + arteriolosclerosis + Lewy body", "project multivariable", "extends", "proteinopathy + co-pathology + vascular",
  "S_copath", "M3 + CAA + microinfarcts", "project multivariable", "extends", "proteinopathy + co-pathology + vascular",
  "M4", "M2 + notebook 05 tau distribution patterns", "project multivariable (QNP AT8 + Local pTau PS)", "extends", "tau distribution",
  "M5", "ADNC level", "conventional staging", "replaces", "proteinopathy (staged)",
  "S_braak", "Braak stage", "conventional staging", "replaces", "tau (staged)",
  "M1", "original MTG CPS (Gabitto et al. 2024)", "released score", "replaces", "incorporates cellular / tissue-integrity measurements")

cc_paths <- function(root) {
  list(fig_dir = file.path(root, "results", "analysis", "figures", "10_cellular_specialization", "investigation_10c"),
       tab_dir = file.path(root, "results", "analysis", "tables", "10_cellular_specialization", "investigation_10c"),
       out_dir = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization", "investigation_10c"),
       cache_dir = file.path(root, "results", "analysis", "cache", "10c_cellular_investigation"),
       review_qmd = file.path(root, "R", "notebooks", "10r_seaad_cellular_review.qmd"),
       nb06_tables = file.path(root, "results", "analysis", "tables", "06_resilience"))
}

#' Analysis-interface transform for area measures with zeros.
cc_log_area <- function(x) { m <- min(x[x > 0], na.rm = TRUE) / 2; log10(x + m) }

#' Hippocampal subfield table from the QNP workbook (Hip-MEC sheet): hemispheres averaged; raw values.
cc_hip_subfields <- function(qnp_xlsx) {
  hm <- readxl::read_excel(qnp_xlsx, sheet = "Hip-MEC", guess_max = 1e5)
  hm %>% filter(`brain region` == "HIP") %>%
    transmute(donor_id = `Donor ID`, subfield = str_remove(`analysis region`, "-[LR]$"),
              at8 = `percent AT8 positive area`, tdp = `percent pTDP43 positive area`,
              neun = `number of NeuN positive cells per area`, nuclei = `number of Hematoxylin positive nuclei per area`) %>%
    group_by(donor_id, subfield) %>% summarise(across(c(at8, tdp, neun, nuclei), ~ mean(.x, na.rm = TRUE)), .groups = "drop") %>%
    mutate(across(c(at8, tdp, neun, nuclei), ~ if_else(is.nan(.x), NA_real_, .x)))
}

# --- notebook 06 references ------------------------------------------------------------------------------

#' Exact decomposition of the primary (M2) phenotype under a broader or alternative reference R, per donor:
#'   M2 deviation = [M2 deviation - R deviation] (absorbed: the change in expected phenotype under R, plus the small
#'   change in the LMM-estimated level) + R deviation (remaining).
#' Terminal CASI and the domain levels are decomposed in outcome units and expressed on the M2 residual scale;
#' the multivariate common level and contrasts (deviation not exported) are decomposed on the z scale.
cc_decompose <- function(ph, phen, refs) {
  x <- ph %>% filter(phenotype %in% phen) %>% mutate(ph = names(phen)[match(phenotype, phen)])
  m2 <- x %>% filter(model == "M2") %>% select(donor_id, ph, dev2 = deviation, z2 = z)
  x %>% filter(model %in% refs) %>% select(donor_id, ph, model, dev = deviation, z) %>% left_join(m2, by = c("donor_id", "ph")) %>%
    mutate(scale = if_else(is.na(dev), "z", "M2 residual SD"),
           absorbed = if_else(is.na(dev), z2 - z, (dev2 - dev) / (dev2 / z2)),
           remaining = if_else(is.na(dev), z, dev / (dev2 / z2)))
}

# --- recoverability of functional specificity --------------------------------------------------------------

#' Statistics a functional-anatomical specificity analysis would report, from anatomy A (n x 3: MTL, temporal,
#' frontal) and cognition Y (n x 3: memory, executive, language), both standardized:
#'   difference of differences (memory vs executive x MTL vs frontal; language vs executive x temporal vs frontal)
#'   with its OLS interval (common design, correlated outcomes), the MTL -> memory constituent, the matched
#'   selective-selective correlations (system minus mean of systems vs domain contrast) and shared-common.
cc_spec_stats <- function(A, Y) {
  n <- nrow(A); A <- scale(A); Y <- scale(Y)
  dod <- function(i1, i2, j1, j2) {
    X <- cbind(1, A[, c(j1, j2)]); XtXi <- solve(crossprod(X)); B <- XtXi %*% crossprod(X, Y[, c(i1, i2)])
    R <- Y[, c(i1, i2)] - X %*% B; Sig <- crossprod(R) / (n - 3)
    est <- unname((B[2, 1] - B[3, 1]) - (B[2, 2] - B[3, 2])); cv <- c(0, 1, -1); v <- drop(t(cv) %*% XtXi %*% cv)
    se <- sqrt(v * (Sig[1, 1] + Sig[2, 2] - 2 * Sig[1, 2])); tq <- stats::qt(0.975, n - 3)
    c(est = est, lo = est - tq * se, hi = est + tq * se, b11 = unname(B[2, 1]), b11_lo = unname(B[2, 1] - tq * sqrt(XtXi[2, 2] * Sig[1, 1])))
  }
  d1 <- dod(1, 2, 1, 3); d2 <- dod(3, 2, 2, 3)
  sel <- A - rowMeans(A); con <- Y - rowMeans(Y); tc <- stats::qt(0.975, n - 2); rt <- function(r) r * sqrt((n - 2) / (1 - r^2))
  r_m <- stats::cor(sel[, 1], con[, 1]); r_l <- stats::cor(sel[, 2], con[, 3]); r_e <- stats::cor(sel[, 3], con[, 2]); r_s <- stats::cor(rowMeans(A), rowMeans(Y))
  c(dod_me = d1[["est"]], dod_me_detected = d1[["lo"]] > 0, b11_mem_mtl_detected = d1[["b11_lo"]] > 0,
    dod_le = d2[["est"]], dod_le_detected = d2[["lo"]] > 0,
    r_mtl_memory = r_m, r_mtl_memory_detected = rt(r_m) > tc, r_temporal_language = r_l, r_temporal_language_detected = rt(r_l) > tc,
    r_frontal_executive = r_e, r_shared_common = r_s, r_shared_common_detected = rt(r_s) > tc)
}

#' One simulated cohort on the actual anatomy A (true systems): cognition generated under a mapping
#'   shared   - every domain follows the mean of the three systems;
#'   partial  - each domain follows the mean of the systems plus its own system, equally weighted;
#'   specific - each domain follows only its own system (memory <- MTL, language <- temporal, executive <- frontal),
#' with anatomical R^2 `R2` in each true domain, non-anatomical domain correlation `rw`, cognitive reliability
#' `relC` (measurement error on each domain) and anatomical reliability `relA` (measurement error on each system).
cc_sim_once <- function(A, map, R2, relA, relC, rw = 0.4) {
  n <- nrow(A); A <- scale(A); S <- drop(scale(rowMeans(A)))
  G <- switch(map, shared = cbind(S, S, S), partial = scale(cbind(S + A[, 1], S + A[, 3], S + A[, 2])), specific = A[, c(1, 3, 2)])
  W <- sqrt(rw) * stats::rnorm(n) + sqrt(1 - rw) * matrix(stats::rnorm(3 * n), n)
  Y <- sqrt(R2) * G + sqrt(1 - R2) * W + matrix(stats::rnorm(3 * n, sd = sqrt((1 - relC) / relC)), n)
  Ao <- A + matrix(stats::rnorm(3 * n, sd = sqrt((1 - relA) / relA)), n)
  cc_spec_stats(Ao, Y)
}

# --- Experiment: challenging the MTG supertype specialization --------------------------------------------------

#' MTG supertype frame for the transformation analysis: every neuronal supertype with >= 20 nuclei in >= 20 donors;
#' yield adjusted for library depth and multiome share by a pooled within-supertype regression; reference profile
#' r = the supertype's mean adjusted yield over the other donors (leave-donor-out, so a donor's own values never
#' define its reference).
cc_mtg_frame <- function(st, D, min_nuclei, min_donors) {
  m <- st %>% filter(brain_region == "MTG", n_nuclei >= min_nuclei) %>% group_by(population, supertype) %>% filter(n() >= min_donors) %>% ungroup() %>%
    left_join(D %>% select(donor_id, zgp, age, male, severe), by = "donor_id") %>%
    mutate(key = paste(population, supertype, sep = "|"), lr = log_reads - mean(log_reads), mo = frac_multiome - mean(frac_multiome))
  tf <- stats::lm(yield ~ 0 + key + lr + mo, data = m)
  m <- m %>% mutate(y = yield - stats::coef(tf)[["lr"]] * lr - stats::coef(tf)[["mo"]] * mo)
  tot <- m %>% group_by(key) %>% summarise(s_ = sum(y), k_ = n(), .groups = "drop")
  m %>% left_join(tot, by = "key") %>% mutate(r = (s_ - y) / (k_ - 1)) %>% select(-s_, -k_) %>%
    mutate(set = if_else(population == "L2/3 IT", "L2/3 IT", "interneurons (Sst, Pvalb)"))
}

#' Per-donor transformations of the reference profile, from the rows given:
#'   shift  - y = a + r          (common multiplicative factor on the UMI scale)
#'   affine - y = a + b (r - 15) (log-scale affine: a power transformation of UMI per nucleus; b < 1 compresses)
#'   linear - U = c + k R        (UMI scale, multiplicative + additive; U = 2^y - 1)
cc_donor_transforms <- function(rows, min_rows = 4) {
  rows %>% group_by(donor_id) %>% filter(n() >= min_rows) %>%
    summarise(n_rows = n(), shift = mean(y - r),
              a = stats::coef(stats::lm(y ~ I(r - 15)))[[1]], b = stats::coef(stats::lm(y ~ I(r - 15)))[[2]],
              lin_c = stats::coef(stats::lm(I(2^y - 1) ~ I(2^r - 1)))[[1]], lin_k = stats::coef(stats::lm(I(2^y - 1) ~ I(2^r - 1)))[[2]], .groups = "drop")
}

#' Programme UMIs per nucleus against the general recovery relationship, within one subclass x region:
#'   pn_p ~ 0 + supertype + gamma * (yield - supertype mean yield) + beta * zP + age + sex + depth + multiome + (1 | donor)
#' gamma is the recovery slope (1 = programme UMIs scale with total UMIs); beta is the pathology association at fixed
#' recovered yield (a deviation not explained by the recovery relationship). Also returns the raw programme and yield slopes.
cc_programme_recovery <- function(st, D, pop, region, progs, min_nuclei, min_donors) {
  d <- st %>% filter(population == pop, brain_region == region, n_nuclei >= min_nuclei) %>% group_by(supertype) %>% filter(n() >= min_donors) %>% ungroup() %>%
    left_join(D %>% select(donor_id, zgp, age, male), by = "donor_id") %>% mutate(lr = log_reads - mean(log_reads), mo = frac_multiome - mean(frac_multiome))
  S <- stats::model.matrix(~ 0 + supertype, d); yc <- d$yield - stats::ave(d$yield, d$supertype)
  cov <- cbind(age = d$age - mean(d$age), male = d$male - mean(d$male), lr = d$lr, mo = d$mo); cov <- cov[, apply(cov, 2, stats::sd) > 0, drop = FALSE]
  fy <- ba_lmm(d$yield, cbind(S, zgp = d$zgp, cov), d$donor_id)
  map_dfr(progs, function(p) {
    y <- d[[paste0("pn_", p)]]
    fr <- ba_lmm(y, cbind(S, yield_c = yc, zgp = d$zgp, cov), d$donor_id); f0 <- ba_lmm(y, cbind(S, zgp = d$zgp, cov), d$donor_id)
    tibble(population = pop, region = region, programme = p, n_rows = nrow(d), n_donors = n_distinct(d$donor_id),
           gamma = fr$coef[["yield_c"]], gamma_se = fr$se[["yield_c"]], slope_yield = fy$coef[["zgp"]], slope_programme = f0$coef[["zgp"]],
           slope_at_fixed_yield = fr$coef[["zgp"]], slope_at_fixed_yield_se = fr$se[["zgp"]])
  }) %>% mutate(p = 2 * stats::pnorm(-abs(slope_at_fixed_yield / slope_at_fixed_yield_se)))
}

#' Supertype composition (centred log-ratio of nuclei within a subclass x region; supertypes with median share > 1%,
#' donors with >= 100 nuclei of the subclass). Donor x supertype matrix aligned to ids.
cc_composition <- function(st, pop, region, ids, min_total = 100, min_share = 0.01) {
  x <- st %>% filter(population == pop, brain_region == region) %>% group_by(donor_id) %>% filter(sum(n_nuclei) >= min_total) %>% mutate(share = n_nuclei / sum(n_nuclei)) %>% ungroup()
  keep <- x %>% group_by(supertype) %>% summarise(m = stats::median(share), .groups = "drop") %>% filter(m > min_share) %>% pull(supertype)
  w <- x %>% filter(supertype %in% keep) %>% select(donor_id, supertype, n_nuclei) %>% pivot_wider(names_from = supertype, values_from = n_nuclei, values_fill = 0)
  M <- log(as.matrix(w[-1]) + 0.5); M <- M - rowMeans(M)
  out <- matrix(NA_real_, length(ids), ncol(M), dimnames = list(ids, colnames(M))); out[match(w$donor_id, ids), ] <- M; out
}

#' Joint standardized model y ~ X + a + b (all standardized), with donor-bootstrap intervals for both coefficients and
#' their difference: are two exposures (e.g. hippocampal tau and pTDP-43) followed by the same or different responses?
cc_joint_two <- function(y, X, a, b, B = 2000, seed = CC_SEED) {
  ok <- stats::complete.cases(y, X, a, b); n <- sum(ok); ys <- cr_z(y[ok]); za <- cr_z(a[ok]); zb <- cr_z(b[ok]); Xo <- as.matrix(X)[ok, , drop = FALSE]
  f <- function(i) { co <- stats::lm.fit(cbind(1, Xo[i, , drop = FALSE], za[i], zb[i]), ys[i])$coefficients; k <- length(co); c(co[k - 1], co[k]) }
  e <- f(seq_len(n)); set.seed(seed); bb <- t(replicate(B, f(sample(n, n, TRUE))))
  s <- summary(stats::lm(ys ~ Xo + za + zb))$coef
  q <- function(v) unname(stats::quantile(v, c(0.025, 0.975), na.rm = TRUE))
  tibble(n = n, a_est = e[[1]], a_lo = q(bb[, 1])[1], a_hi = q(bb[, 1])[2], b_est = e[[2]], b_lo = q(bb[, 2])[1], b_hi = q(bb[, 2])[2],
         diff = e[[1]] - e[[2]], diff_lo = q(bb[, 1] - bb[, 2])[1], diff_hi = q(bb[, 1] - bb[, 2])[2], p_a = s["za", 4], p_b = s["zb", 4])
}

#' Cognition (standardized) on a set of standardized terms beside the cognitive adjustment set: one row per term.
cc_cog_terms <- function(y, Xc, terms, set = rep(TRUE, length(y))) {
  Z <- do.call(cbind, terms); ok <- stats::complete.cases(y, Xc, Z) & set
  f <- summary(stats::lm(cr_z(y[ok]) ~ as.matrix(Xc)[ok, ] + apply(Z[ok, , drop = FALSE], 2, cr_z)))$coef
  k <- nrow(f); j <- (k - ncol(Z) + 1):k
  tibble(n = sum(ok), term = colnames(Z), estimate = f[j, 1], se = f[j, 2], p = f[j, 4])
}
