# ---------------------------------------------------------------------------------------------------
# Notebook 09: anatomically guided biological reverse translation.
#
# Which pathological, cellular and molecular properties accompany the anatomical phenotypes of notebook 08,
# and does anatomy retain cognitive information beyond the measured biology? Used by
# R/notebooks/09s_seaad_biological_anatomical_supplement.qmd (record) and
# R/notebooks/09_seaad_biological_anatomical_resilience.qmd (main report).
#
# Conventions
#   * Anatomy is read only through the corrected notebook 08 interface (an_read_integrity(),
#     anatomical_measurement_interface.csv.gz); absolute measurements are primary.
#   * Kavli construction for an anatomical outcome A:  A = s(P) + X b + Q g + T t + Q*T e + error, with
#     s(P) = ns(Global pTau PS, 3 df; fitting-donor knots) (the notebook 08 anatomy convention) and the
#     notebook 06 M2 form (P + P^2) as the companion. The actual anatomical measurement is the outcome.
#   * Feature-wise standardization across donors is used for interpretation; nothing is centred within donor
#     unless the decomposition into donor-wide and regional components is the explicit question, and then
#     both components are kept.
#   * Reuses an_* (R/seaad_anatomy.R), mr_* (R/seaad_molecular.R) and rs_* unchanged.
# ---------------------------------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(tibble); library(dplyr); library(tidyr); library(purrr); library(stringr); library(readr)
})

BA_SEED <- 20261205
BA_PROG <- c(oxphos = "energetic (OXPHOS)", synapse_maintenance = "synaptic maintenance",
             proteasome = "proteostatic (proteasome)", cyto_translation = "biosynthetic (cytoplasmic translation)")
# IT-type excitatory projection population of each region with a direct (or partial) MRI counterpart
BA_IT <- tribble(
  ~region, ~population, ~mri_key, ~level,
  "MTG", "L2/3 IT", "ctx_middle_temporal", "close",
  "STG", "L2/3 IT", "ctx_superior_temporal", "close",
  "ITG", "L2/3 IT", "ctx_inferior_temporal", "close",
  "DFC", "L2/3 IT", "ctx_rostral_middle_frontal", "partial",
  "MEC", "EC IT", "ctx_entorhinal", "partial")
BA_DW_REGIONS <- tribble(~region, ~population, "MEC", "EC IT", "MTG", "L2/3 IT", "DFC", "L2/3 IT")   # donor-wide excitatory summary

ba_paths <- function(root) {
  list(out_dir = file.path(root, "data", "derivatives", "sea-ad", "biological_anatomical_resilience"),
       nb08_dir = file.path(root, "data", "derivatives", "sea-ad", "anatomical_resilience"),
       frozen_dir = file.path(root, "results", "frozen"))
}

ba_z <- function(x) (x - mean(x, na.rm = TRUE)) / stats::sd(x, na.rm = TRUE)

# --- molecular features beyond the notebook 07 assembly ------------------------------------------------

#' Transcript yield per captured nucleus (log2 UMI per nucleus) of each neuronal population x region, with a
#' depth-adjusted version: the residual (+ the population mean, so units stay log2 UMI) of a regression on
#' log mean raw reads per cell and the multiome share, fitted within population x region on `fit_ids`.
#' Not calibrated absolute transcriptional output: it depends on capture, chemistry and saturation.
ba_yield <- function(pern, fit_ids = NULL, min_nuclei = MR_MIN_NUCLEI) {
  pern %>% filter(n_nuclei >= min_nuclei, is.finite(log2_umi_per_nucleus), is.finite(GEX_Mean_raw_reads_per_cell)) %>%
    group_by(region = brain_region, population) %>% group_modify(function(x, k) {
      fi <- if (is.null(fit_ids)) rep(TRUE, nrow(x)) else x$donor_id %in% fit_ids
      X <- cbind(1, log(x$GEX_Mean_raw_reads_per_cell), if (stats::sd(x$frac_multiome[fi]) > 0) x$frac_multiome)
      if (sum(fi) < ncol(X) + 5) return(tibble())
      b <- stats::lm.fit(X[fi, , drop = FALSE], x$log2_umi_per_nucleus[fi])$coefficients
      tibble(donor_id = x$donor_id, yield_raw = x$log2_umi_per_nucleus,
             yield = x$log2_umi_per_nucleus - drop(X %*% b) + mean(x$log2_umi_per_nucleus[fi]),
             log_reads = log(x$GEX_Mean_raw_reads_per_cell), frac_multiome = x$frac_multiome, n_nuclei = x$n_nuclei)
    }) %>% ungroup()
}

#' Long molecular feature table for notebook 09: the notebook 07 assembly (A$long) plus neuronal scores and
#' composition for ITG (neuronal pseudobulk and released abundances, 43 donors) and STG composition, and the
#' depth-adjusted yield as features "yield|region|population".
ba_molecular_long <- function(A, mp, pern) {
  extra_n <- mr_neuronal_features(mp, c("ITG")) %>% filter(str_starts(feature, "N|"))
  extra_c <- mr_composition_features(A$comp_counts, c("ITG", "STG")) %>% filter(kind == "neu") %>% select(donor_id, feature, value)
  y <- ba_yield(pern) %>% transmute(donor_id, feature = paste("yield", region, population, sep = "|"), value = yield)
  bind_rows(A$long, extra_n %>% filter(!feature %in% A$long$feature), extra_c %>% filter(!feature %in% A$long$feature), y) %>%
    distinct(donor_id, feature, .keep_all = TRUE)
}

#' Donor x feature vector (NA = not measured) for donors `ids`.
ba_vec <- function(long, ids, feature) { v <- long$value[long$feature == feature]; v[match(ids, long$donor_id[long$feature == feature])] }

#' Donor-wide summary: mean of the donor-standardized (across donors) component features, requiring at least
#' `min_k` components. Returns the summary and the number of components used.
ba_donor_wide <- function(long, ids, features, min_k = 2) {
  Z <- sapply(features, function(f) ba_z(ba_vec(long, ids, f)))
  if (is.null(dim(Z))) Z <- matrix(Z, nrow = length(ids))
  k <- rowSums(!is.na(Z)); s <- rowMeans(Z, na.rm = TRUE); s[k < min_k] <- NA
  s
}

#' Donor-wide predictors of the registered family F-A (names follow an_nb09_hypotheses()).
ba_dw_features <- function(long, ids) {
  comp <- function(fmt) sprintf(fmt, BA_DW_REGIONS$region, BA_DW_REGIONS$population)
  out <- list(`dw|yield_exc` = ba_donor_wide(long, ids, comp("yield|%s|%s")))
  for (p in names(BA_PROG)) out[[paste0("dw|prog_", p)]] <- ba_donor_wide(long, ids, paste0(comp("N|%s|%s|"), p))
  out[["dw|MG4"]] <- ba_donor_wide(long, ids, paste0("T0|", c("MTG", "DFC", "MEC"), "|MG4"))
  out[["dw|astro_cholesterol"]] <- ba_donor_wide(long, ids, paste0("T|", c("MTG", "DFC", "MEC"), "|Astrocyte|cholesterol"))
  out[["dw|share_exc_it"]] <- ba_donor_wide(long, ids, comp("C|%s|neu|%s"))
  as_tibble(out) %>% mutate(donor_id = ids, .before = 1)
}

# --- microscopic measurement compatibility (Section 13 of the brief) ---------------------------------

#' Derived microscopic quantities from the interface, per donor x region x compartment x hemisphere, only
#' where the inputs are QC-passed and from the same QNP analysis unit:
#'   neun_representation  = NeuN+ profile density / hematoxylin nucleus density (both per mm2; separate stains
#'                          analysed on the same block annotation; values > 1 are impossible as a fraction and
#'                          flagged as incompatible)
#'   neun_area_fraction   = NeuN+ profile density x mean NeuN+ profile area (same NeuN segmentation): the
#'                          fraction of analysed section area covered by segmented NeuN+ profiles (no overlap
#'                          correction; segmented objects do not overlap)
ba_micro_derived <- function(iface) {
  iface %>% filter(modality == "QNP", is.na(layer), measure %in% c("neun_density", "nuclei_density", "neun_cell_area")) %>%
    mutate(v = if_else(qc_flag, NA_real_, raw_value)) %>%
    select(donor_id, region, compartment, hemisphere, measure, v) %>%
    pivot_wider(names_from = measure, values_from = v) %>%
    mutate(neun_representation = neun_density / nuclei_density,
           representation_incompatible = !is.na(neun_representation) & neun_representation > 1,
           neun_representation = if_else(representation_incompatible, NA_real_, neun_representation),
           neun_area_fraction = neun_density * neun_cell_area / 1e6)
}

# --- estimators ----------------------------------------------------------------------------------------

#' Base adjustment for an anatomical outcome: age, sex (+ imaged hemisphere for MRI) and the progression
#' function ("ns3" = Kavli natural spline, knots from the analysed donors; "quad" = notebook 06 M2 form).
ba_base <- function(d, mri = FALSE, ref = "ns3") {
  P <- an_pbasis(d$gp, ref)
  X <- cbind(age = d$age, male = d$male, if (mri) cbind(right = d$right), P)
  as.data.frame(X)
}

#' One focused association: an_effect() of standardized feature f on outcome y given X0, with the outcome scale
#' noted so % per SD can be computed (ln -> 100(exp(b)-1); log10 -> 100(10^b-1)).
ba_assoc <- function(y, X0, f, ids, scale = c("ln", "log10", "identity"), boot = TRUE) {
  scale <- match.arg(scale)
  e <- an_effect(y, X0, f, ids, boot = boot)
  if (is.na(e$estimate[1])) return(e)
  tr <- switch(scale, ln = function(b) 100 * (exp(b) - 1), log10 = function(b) 100 * (10^b - 1), identity = function(b) NA_real_)
  e %>% mutate(pct = tr(estimate), pct_lo = tr(lo), pct_hi = tr(hi), scale = scale)
}

#' Interaction of two standardized variables (both main effects kept, unpenalized OLS). Returns the coefficient
#' of zP x zT: the change in the outcome-per-SD-T slope per SD of P, in outcome units, with CI, p, partial R2
#' and leave-one-out influence.
ba_interaction <- function(y, X0, p, t, ids) {
  ok <- stats::complete.cases(y, X0, p, t); zp <- ba_z(p[ok]); zt <- ba_z(t[ok])
  X0 <- cbind(as.matrix(X0)[ok, , drop = FALSE], zp = zp, zt = zt)
  e <- an_effect(y[ok], X0, zp * zt, ids[ok], boot = FALSE)
  s <- stats::sd(zp * zt)
  e %>% mutate(estimate = estimate / s, se = se / s, lo = lo / s, hi = hi / s, std_estimate = estimate / outcome_sd)
}

#' Sequential conditioning ladder (Kavli blocks). `steps` is a named list of column blocks added in order to
#' the covariates X. Returns, per step, n, model R2, delta R2 (F test of the block) and closed-form LOO delta R2.
#' All steps use the same donors (complete cases over every block).
ba_ladder <- function(y, X, steps) {
  M <- do.call(cbind, c(list(as.matrix(X)), lapply(steps, as.matrix)))
  ok <- stats::complete.cases(y, M)
  cur <- as.matrix(X)[ok, , drop = FALSE]; yy <- y[ok]; sst <- sum((yy - mean(yy))^2)
  out <- list()
  for (nm in names(steps)) {
    b <- as.matrix(steps[[nm]])[ok, , drop = FALSE]
    bt <- an_block_test(yy, cur, b)
    cur <- cbind(cur, b)
    r2 <- 1 - sum(stats::lm.fit(cbind(1, cur), yy)$residuals^2) / sst
    out[[nm]] <- bt %>% mutate(step = nm, r2 = r2)
  }
  bind_rows(out) %>% mutate(step = factor(step, names(steps)))
}

#' Linear model with a donor random intercept, fitted by REML (profile over the variance ratio; quasi-demeaning
#' gives the GLS fit). lme4/nlme are absent from the r-quarto environment. Returns fixed effects with model-
#' based SEs; t df = number of donors - number of fixed effects (conservative for within-donor terms).
ba_lmm <- function(y, X, g) {
  X <- as.matrix(X); ok <- stats::complete.cases(y, X, g)
  y <- y[ok]; X <- X[ok, , drop = FALSE]; g <- as.character(g[ok])
  gf <- factor(g); gi <- as.integer(gf); ng <- tabulate(gi)
  Xm <- rowsum(X, gi) / ng; ym <- drop(rowsum(y, gi)) / ng
  tf <- function(gam) { th <- 1 - 1 / sqrt(1 + gam * ng); list(ys = y - th[gi] * ym[gi], Xs = X - th[gi] * Xm[gi, , drop = FALSE]) }
  n <- length(y); p <- base::qr(X)$rank
  reml <- function(lg) { t <- tf(exp(lg)); q <- base::qr(t$Xs); r <- qr.resid(q, t$ys)
    (n - p) * log(sum(r^2)) + sum(log(1 + exp(lg) * ng)) + 2 * sum(log(abs(diag(qr.R(q))[seq_len(q$rank)]))) }
  o <- stats::optimize(reml, c(-12, 8)); gam <- exp(o$minimum)
  t <- tf(gam); XtX <- crossprod(t$Xs); b <- drop(solve(XtX, crossprod(t$Xs, t$ys)))
  s2 <- sum((t$ys - t$Xs %*% b)^2) / (n - p); V <- s2 * solve(XtX)
  df <- max(nlevels(gf) - p, 5)
  list(coef = b, se = sqrt(diag(V)), V = V, df = df, sigma2 = s2, tau2 = gam * s2, n = n, n_donors = nlevels(gf),
       icc = gam / (1 + gam), boundary = o$minimum < -11)
}

#' Tidy ba_lmm() terms with t intervals and a donor cluster bootstrap (resampled donors become distinct groups).
ba_lmm_terms <- function(y, X, g, terms, B = 500, seed = BA_SEED) {
  f <- ba_lmm(y, X, g)
  out <- tibble(term = terms, estimate = f$coef[terms], se = f$se[terms]) %>%
    mutate(lo = estimate - stats::qt(0.975, f$df) * se, hi = estimate + stats::qt(0.975, f$df) * se,
           p = 2 * stats::pt(-abs(estimate / se), f$df), n_obs = f$n, n_donors = f$n_donors, icc = f$icc)
  if (B > 0) {
    X <- as.matrix(X); ok <- stats::complete.cases(y, X, g); y <- y[ok]; X <- X[ok, , drop = FALSE]; g <- as.character(g[ok])
    ug <- unique(g); idx <- split(seq_along(g), g)[ug]
    set.seed(seed)
    bb <- t(replicate(B, { s <- sample(length(ug), replace = TRUE); rows <- unlist(idx[s]); lab <- rep(seq_along(s), lengths(idx[s]))
      r <- tryCatch(ba_lmm(y[rows], X[rows, , drop = FALSE], lab)$coef[terms], error = function(e) rep(NA_real_, length(terms))); r }))
    if (length(terms) == 1) bb <- matrix(bb, ncol = 1)
    out <- out %>% mutate(boot_lo = apply(bb, 2, stats::quantile, 0.025, na.rm = TRUE), boot_hi = apply(bb, 2, stats::quantile, 0.975, na.rm = TRUE))
  }
  out
}

#' Wald F test that a set of coefficients are equal (heterogeneity of region-specific slopes).
ba_wald_equal <- function(fit, terms) {
  k <- length(terms)
  L <- matrix(0, k - 1, length(fit$coef)); colnames(L) <- names(fit$coef)
  for (i in seq_len(k - 1)) { L[i, terms[1]] <- 1; L[i, terms[i + 1]] <- -1 }
  d <- L %*% fit$coef; W <- drop(t(d) %*% solve(L %*% fit$V %*% t(L)) %*% d)
  tibble(F = W / (k - 1), df1 = k - 1, df2 = fit$df, p = stats::pf(W / (k - 1), k - 1, fit$df, lower.tail = FALSE))
}

# --- matched-donor multimodal cognition comparison (Section 15 of the brief) ----------------------------

#' Raw (unscaled) block matrices for donors `ids`. Anatomy MRI labels are returned as ln volume and adjusted for
#' the imaged hemisphere inside each training fold by ba_cv(); yield is returned raw with its depth covariates
#' and residualized inside each training fold.
ba_blocks_raw <- function(A, long, ids, D, LV, micro_feats, q_feats, mol_feats, yield_parts) {
  list(Q = mr_matrix(A$long, ids, q_feats),
       mol = mr_matrix(long, ids, mol_feats),
       yield = yield_parts,
       macro_global = matrix(c(D$log_bw[match(ids, D$donor_id)], D$log_cereb[match(ids, D$donor_id)]), ncol = 2,
                             dimnames = list(ids, c("ln_brain_weight", "ln_cerebral_hemisphere"))),
       macro_labels = LV[ids, , drop = FALSE],
       micro = micro_feats[ids, , drop = FALSE],
       right = setNames(D$right[match(ids, D$donor_id)], ids))
}

#' Fold-specific feature construction for the anatomy and molecular blocks.
ba_fold_blocks <- function(R, tr, te, sys_core) {
  rt <- R$right
  hadj <- function(M) sapply(colnames(M), function(k) { f <- an_habs_fit(M[tr, k], rt[tr]); an_habs_apply(f, M[c(tr, te), k], rt[c(tr, te)]) })
  lab <- hadj(R$macro_labels); rownames(lab) <- c(tr, te)
  sysm <- sapply(sys_core, function(keys) { s <- rowMeans(lab[, keys, drop = FALSE], na.rm = TRUE); s[rowMeans(!is.na(lab[, keys, drop = FALSE])) < 2 / 3] <- NA; s })
  hemi <- { f <- an_habs_fit(R$macro_global[tr, "ln_cerebral_hemisphere"], rt[tr]); an_habs_apply(f, R$macro_global[c(tr, te), "ln_cerebral_hemisphere"], rt[c(tr, te)]) }
  macro <- cbind(ln_brain_weight = R$macro_global[c(tr, te), "ln_brain_weight"], cerebral_hemisphere_hadj = hemi,
                 setNames(as.data.frame(sysm), paste0("system_", names(sys_core))) %>% as.matrix(),
                 hippocampus = lab[, "sub_hippocampus"], entorhinal = lab[, "ctx_entorhinal"])
  # yield: residualize on depth within training donors (per population x region)
  Y <- R$yield
  ycols <- sapply(names(Y), function(nm) { x <- Y[[nm]][c(tr, te), , drop = FALSE]; fi <- seq_along(tr)
    ok <- stats::complete.cases(x[fi, ]); if (sum(ok) < 8) return(rep(NA_real_, nrow(x)))
    Xd <- cbind(1, x[, "log_reads"], if (stats::sd(x[fi, "frac_multiome"], na.rm = TRUE) > 0) x[, "frac_multiome"])
    b <- stats::lm.fit(Xd[fi, , drop = FALSE][ok, , drop = FALSE], x[fi, "yield_raw"][ok])$coefficients
    x[, "yield_raw"] - drop(Xd %*% b) })
  colnames(ycols) <- paste0("yield|", names(Y))
  mol <- cbind(R$mol[c(tr, te), , drop = FALSE], ycols)
  sp <- function(M) mr_scale_block(M[seq_along(tr), , drop = FALSE], M[-seq_along(tr), , drop = FALSE])
  list(Q = sp(R$Q[c(tr, te), , drop = FALSE]), mol = sp(mol), anat = sp(cbind(macro, R$micro[c(tr, te), , drop = FALSE])),
       anat_macro = sp(macro), anat_micro = sp(R$micro[c(tr, te), , drop = FALSE]))
}

#' Repeated K-fold CV of the M0-M4 ladder for one outcome on identical donors and folds. Every model has the
#' notebook 06 M2 reference as unpenalized X0 and one REML-penalized ridge block per biological modality.
BA_MODELS <- list(M0 = character(0), M1 = "Q", M2 = c("Q", "mol"), M3 = c("Q", "anat"), M4 = c("Q", "mol", "anat"),
                  M3_macro = c("Q", "anat_macro"), M3_micro = c("Q", "anat_micro"), M4_macro = c("Q", "mol", "anat_macro"))
ba_cv <- function(A, R, folds, outcome, Ycache, sys_core, models = BA_MODELS, par = lapply) {
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  bind_rows(par(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    Y <- Ycache[[paste(tk, collapse = "_")]] %>% filter(outcome == !!outcome); y <- setNames(Y$y, Y$donor_id)
    tr <- intersect(tr, Y$donor_id[Y$set == "train"]); te <- intersect(te, Y$donor_id[Y$set == "test"])
    x0 <- mr_x0(A$donors[match(tr, A$donors$donor_id), ], A$donors[match(te, A$donors$donor_id), ], ref = "M2", casi = str_starts(outcome, "casi"))
    bl <- ba_fold_blocks(R, tr, te, sys_core)
    imap_dfr(models, function(bk, nm) {
      fit <- mr_gr_fit_predict(unname(y[tr]), x0$train, x0$test, bl[bk])
      ytr_mean <- mean(y[tr]); yte <- unname(y[te])
      tibble(outcome = outcome, model = nm, donor_id = te, y = yte, pred = fit$pred, ref_mean = ytr_mean, edf = fit$edf,
             rep = tk[1], fold = tk[2], lam = paste(sprintf("%s=%.3g", names(fit$lam), fit$lam), collapse = ";"))
    })
  }))
}
