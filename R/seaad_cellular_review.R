# ---------------------------------------------------------------------------------------------------
# Notebook 10 review (Stages 10A-10B): bounded verification of the registered notebook 10 analysis and
# reverse-translational discovery over integrated donor profiles (prefix `cr_`, seed 20261208).
#
# Used by R/notebooks/10r_seaad_cellular_review.qmd. Nothing here is registered: every result it produces is
# either a verification of a registered notebook 10 result or exploratory discovery, and is labelled so.
#
# Conventions
#   * The registered notebook 10 objects are rebuilt by evaluating the code chunks of the registered supplement
#     (10s) up to, but not including, its figure and export chunks (cr_registered_code()). Its own caches are
#     reused; none of its exports is written.
#   * Partial associations adjust for age, sex (and education for cognition) and the M2 form of Global pTau PS
#     (PS + PS^2), as notebook 06 phenotypes and notebook 10 F-G do. Biological measures are not phenotypes:
#     they enter joint models beside the reference, never as residual-on-residual regressions.
#   * "Shared" and "selective" are always qualified by what they are shared across (populations of a library,
#     regions of a donor, domains of a cognitive profile).
#   * Reuses cs_* (seaad_cellular_specialization.R), an_* (seaad_anatomy.R), ba_* (seaad_biology_anatomy.R)
#     unchanged.
# ---------------------------------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(tibble); library(dplyr); library(tidyr); library(purrr); library(stringr)
})

CR_SEED <- 20261208
CR_REGIONS <- c("MEC", "HIP", "MTG", "STG", "DFC", "V1C")   # the six core regions every donor's release covers
CR_MTL <- c("MEC", "HIP"); CR_NEO <- c("MTG", "STG", "DFC", "V1C")

cr_paths <- function(root) {
  list(fig_dir = file.path(root, "results", "analysis", "figures", "10_cellular_specialization", "review"),
       tab_dir = file.path(root, "results", "analysis", "tables", "10_cellular_specialization", "review"),
       out_dir = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization", "review_10ab"),
       cache_dir = file.path(root, "results", "analysis", "cache", "10r_cellular_review"),
       snapshot = file.path(root, "results", "frozen", "nb10_registered_20261207"))
}

#' Code of the registered supplement's R chunks, in order, stopping before the chunk labelled `stop_label`.
cr_registered_code <- function(qmd, stop_label = "supp-figures") {
  x <- readLines(qmd, warn = FALSE)
  open <- grep("^```\\{r", x); close <- grep("^```\\s*$", x)
  out <- character(0)
  for (o in open) {
    cl <- close[close > o][1]; body <- x[seq.int(o + 1, cl - 1)]
    if (any(str_detect(body, paste0("^#\\|\\s*label:\\s*", stop_label, "\\s*$")))) break
    out <- c(out, body[!str_starts(body, "#\\|")], "")
  }
  out
}

#' Rank-based inverse normal transform.
cr_rin <- function(v) { r <- rank(v, na.last = "keep"); stats::qnorm((r - 0.5) / sum(!is.na(v))) }
cr_z <- function(v) (v - mean(v, na.rm = TRUE)) / stats::sd(v, na.rm = TRUE)

#' OLS residual of y on X (with intercept), NA where y or X is missing.
cr_resid <- function(y, X) {
  X <- as.matrix(X); ok <- stats::complete.cases(y, X); r <- rep(NA_real_, length(y))
  r[ok] <- stats::lm.fit(cbind(1, X[ok, , drop = FALSE]), y[ok])$residuals; r
}

#' Partial Spearman association of every column of A with every column of B, adjusting both for X.
#' Long table with rho, n and an approximate Fisher-z 95% interval (n - k - 3 degrees of freedom).
cr_pcor <- function(A, B, X) {
  RA <- apply(as.matrix(A), 2, function(v) cr_resid(v, X)); RB <- apply(as.matrix(B), 2, function(v) cr_resid(v, X))
  k <- ncol(as.matrix(X))
  crossing(a = colnames(RA), b = colnames(RB)) %>% mutate(stats = map2(a, b, function(i, j) {
    ok <- stats::complete.cases(RA[, i], RB[, j]); n <- sum(ok)
    if (n < 12) return(tibble(rho = NA_real_, n = n, lo = NA_real_, hi = NA_real_, p = NA_real_))
    r <- stats::cor(RA[ok, i], RB[ok, j], method = "spearman"); se <- 1 / sqrt(max(n - k - 3, 1))
    tibble(rho = r, n = n, lo = tanh(atanh(r) - 1.96 * se), hi = tanh(atanh(r) + 1.96 * se), p = 2 * stats::pnorm(-abs(atanh(r) / se)))
  })) %>% unnest(stats)
}

#' Heteroscedasticity-consistent (HC3) t statistic of column j of a design X.
cr_hc3_t <- function(y, X, j = ncol(X)) {
  f <- stats::lm.fit(X, y); e <- f$residuals; XtXi <- solve(crossprod(X)); h <- rowSums((X %*% XtXi) * X)
  V <- XtXi %*% crossprod(X * (e / (1 - h))) %*% XtXi; f$coefficients[j] / sqrt(V[j, j])
}

#' Freedman-Lane permutation p for the last column `pr` of a model y ~ X0 + pr.
cr_freedman_lane <- function(y, X0, pr, B = 5000, seed = CR_SEED) {
  X1 <- cbind(X0, pr); j <- ncol(X1)
  tstat <- function(v) { f <- stats::lm.fit(X1, v); s2 <- sum(f$residuals^2) / (length(v) - j); f$coefficients[j] / sqrt(s2 * solve(crossprod(X1))[j, j]) }
  f0 <- stats::lm.fit(X0, y); e0 <- f0$residuals; fit0 <- y - e0
  set.seed(seed); t_obs <- tstat(y); tp <- replicate(B, tstat(fit0 + sample(e0)))
  c(t = unname(t_obs), p = mean(abs(tp) >= abs(t_obs)))
}

#' Leave-focal-out selective yield: the library component is re-estimated without the focal population, and the
#' focal population's yield is taken relative to it (centred over its rows), then nucleus-weighted per donor.
cr_lofo_selective <- function(ll, pop, region, ids) {
  x <- ll %>% filter(brain_region == region)
  L <- cs_two_way(x %>% filter(population != pop)) %>% distinct(library_prep, shared)
  f <- x %>% filter(population == pop) %>% inner_join(L, by = "library_prep") %>% mutate(r = yield - shared, sel = r - mean(r))
  d <- f %>% group_by(donor_id) %>% summarise(sel = stats::weighted.mean(sel, n_nuclei), .groups = "drop")
  d$sel[match(ids, d$donor_id)]
}

#' Global pTau PS against the mean of the donor's own released Local pTau PS (all rows of the release).
cr_coupling <- function(cps) {
  m <- cps %>% group_by(donor_id) %>%
    summarise(n_regions = n(), gp = first(CPS_Global_pTau), ga = first(CPS_Global_ABeta),
              mean_local_ptau = mean(CPS_Local_pTau, na.rm = TRUE), mean_local_abeta = mean(CPS_Local_ABeta, na.rm = TRUE), .groups = "drop")
  fits <- m %>% group_by(n_regions) %>% filter(n() > 3) %>%
    group_modify(~ { f <- stats::lm(gp ~ mean_local_ptau, .x); fa <- stats::lm(ga ~ mean_local_abeta, .x)
      tibble(donors = nrow(.x), intercept = stats::coef(f)[1], slope = stats::coef(f)[2], r = stats::cor(.x$gp, .x$mean_local_ptau),
             max_abs_residual = max(abs(stats::residuals(f))), r_abeta = stats::cor(.x$ga, .x$mean_local_abeta)) }) %>% ungroup()
  list(donors = m, fits = fits)
}

#' Regional pathology under two references. LP: released Local pTau PS (donors x CR_REGIONS);
#' LRO: mean Local pTau PS of the other core regions; EXG / EXL: standardized residual of each region's Local pTau
#' PS on a 3-df natural spline of Global pTau PS / of LRO.
cr_regional <- function(D, regions = CR_REGIONS, prefix = "lp_") {
  LP <- sapply(regions, function(r) D[[paste0(prefix, r)]])
  LRO <- sapply(regions, function(r) rowMeans(LP[, setdiff(regions, r), drop = FALSE], na.rm = TRUE))
  ex <- function(y, x) { ok <- stats::complete.cases(y, x); r <- rep(NA_real_, length(y))
    r[ok] <- stats::residuals(stats::lm(y[ok] ~ splines::ns(x[ok], 3))); r / stats::sd(r, na.rm = TRUE) }
  list(LP = LP, LRO = LRO, EXG = sapply(regions, function(r) ex(LP[, r], D$gp)), EXL = sapply(regions, function(r) ex(LP[, r], LRO[, r])))
}

#' Joint association of two outcomes with two (system) predictors, with constituent coefficients, the two
#' within-outcome and two within-predictor differences and the difference of differences, on identical donors
#' (outcomes and predictors standardized on them). Each outcome is regressed on both predictors and X.
#' Donor-bootstrap percentile intervals. Labels: y = c(y1, y2), f = c(f1, f2).
cr_dissociation <- function(Y, Fm, X, ids, B = 2000, seed = CR_SEED) {
  X <- as.matrix(X); ok <- stats::complete.cases(Y, Fm, X); w <- which(ok)
  yl <- colnames(Y); fl <- colnames(Fm)
  Ys <- apply(Y[ok, , drop = FALSE], 2, function(v) (v - mean(v)) / stats::sd(v))
  Fs <- apply(Fm[ok, , drop = FALSE], 2, function(v) (v - mean(v)) / stats::sd(v))
  Xd <- cbind(1, X[ok, , drop = FALSE], Fs)
  one <- function(k) {
    b <- sapply(1:2, function(i) { cf <- stats::lm.fit(Xd[k, , drop = FALSE], Ys[k, i])$coefficients; cf[(length(cf) - 1):length(cf)] })
    b <- unname(b); c(b11 = b[1, 1], b12 = b[2, 1], b21 = b[1, 2], b22 = b[2, 2])
  }
  stat <- function(b) c(b, y1_f1_minus_f2 = b[["b11"]] - b[["b12"]], y2_f1_minus_f2 = b[["b21"]] - b[["b22"]],
                        f1_y1_minus_y2 = b[["b11"]] - b[["b21"]], f2_y1_minus_y2 = b[["b12"]] - b[["b22"]],
                        difference_of_differences = (b[["b11"]] - b[["b12"]]) - (b[["b21"]] - b[["b22"]]))
  est <- stat(one(seq_len(nrow(Ys))))
  set.seed(seed); bb <- t(replicate(B, stat(one(sample.int(nrow(Ys), replace = TRUE)))))
  lab <- c(b11 = paste(yl[1], "~", fl[1]), b12 = paste(yl[1], "~", fl[2]), b21 = paste(yl[2], "~", fl[1]), b22 = paste(yl[2], "~", fl[2]),
           y1_f1_minus_f2 = sprintf("%s: %s - %s", yl[1], fl[1], fl[2]), y2_f1_minus_f2 = sprintf("%s: %s - %s", yl[2], fl[1], fl[2]),
           f1_y1_minus_y2 = sprintf("%s: %s - %s", fl[1], yl[1], yl[2]), f2_y1_minus_y2 = sprintf("%s: %s - %s", fl[2], yl[1], yl[2]),
           difference_of_differences = "difference of differences")
  tibble(quantity = names(est), label = unname(lab[names(est)]),
         kind = c(rep("constituent", 4), rep("within outcome", 2), rep("within predictor", 2), "difference of differences"),
         n = sum(ok), estimate = unname(est), lo = apply(bb, 2, stats::quantile, 0.025, na.rm = TRUE),
         hi = apply(bb, 2, stats::quantile, 0.975, na.rm = TRUE), cor_predictors = stats::cor(Fs[, 1], Fs[, 2]))
}

#' Donor-level shared and system-selective summaries of a donors x regions matrix of z scores:
#' shared = mean over regions (>= min_regions measured); selective(system) = mean over the system's regions minus the
#' mean over the other regions.
cr_shared_selective <- function(Z, systems, min_regions = 3) {
  shared <- ifelse(rowSums(!is.na(Z)) >= min_regions, rowMeans(Z, na.rm = TRUE), NA_real_)
  sel <- sapply(systems, function(s) rowMeans(Z[, intersect(s, colnames(Z)), drop = FALSE], na.rm = TRUE) -
                  rowMeans(Z[, setdiff(colnames(Z), s), drop = FALSE], na.rm = TRUE))
  sel[is.nan(sel)] <- NA
  list(shared = shared, selective = sel)
}

#' One donor-card panel: the donor's values (z) on every profile row, against the cohort's central 90%.
cr_card_data <- function(P, donors) {
  P %>% filter(!is.na(z)) %>% group_by(row) %>% mutate(q05 = stats::quantile(z, 0.05), q95 = stats::quantile(z, 0.95)) %>% ungroup() %>%
    filter(donor_id %in% donors)
}
