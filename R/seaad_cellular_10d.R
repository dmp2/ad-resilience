# Notebook 10, Stage 10D: bounded final investigation and freeze preparation.
#
# Helpers for R/notebooks/10d_seaad_cellular_final.qmd (prefix cf_). Stage 10D resolves four interpretations left
# open by Stage 10C and prepares the record for freezing:
#   1. Observation 10a: respiratory-chain assembly at gene level (nuclear-encoded vs MT-encoded members), with
#      chaperone folding as the comparison programme;
#   2. what the donor profile transformation transfers between neuronal populations (donor-held-out prediction);
#   3. the transformation across the existing sampling hierarchy (libraries, sort plan, chemistry, regions);
#   4. the hippocampal nucleus-versus-NeuN+ density pattern as one joint measurement.
# Nothing here refits a registered model, a notebook 06 reference or a Stage 10A-10C quantity.

suppressPackageStartupMessages({ library(tidyverse) })

CF_SEED <- 20261210
CF_REGION <- c(`L2/3 IT` = "MTG", `EC IT` = "MEC", `Sub-CA1` = "HIP")

cf_paths <- function(root) {
  list(fig_dir = file.path(root, "results", "analysis", "figures", "10_cellular_specialization", "final_10d"),
       tab_dir = file.path(root, "results", "analysis", "tables", "10_cellular_specialization", "final_10d"),
       out_dir = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization", "final_10d"),
       handoff_dir = file.path(root, "data", "derivatives", "sea-ad", "cellular_specialization", "handoff_nb11"),
       cache_dir = file.path(root, "results", "analysis", "cache", "10d_cellular_final"),
       c_qmd = file.path(root, "R", "notebooks", "10c_seaad_cellular_investigation.qmd"),
       frozen = file.path(root, "results", "frozen"))
}

# --- integrity ----------------------------------------------------------------------------------------

#' Verify a frozen snapshot. Final snapshots: every listed live file still matches. Intermediate snapshots (taken
#' before a later, recorded change of the live files): every stored copy in the folder matches its recorded MD5, and
#' entries without a stored copy match the live file.
#' `living`: snapshot paths of documents that later stages extend (verified against the stored copy, not the live
#' file); `living_changed` counts those whose live file now differs.
cf_verify_snapshot <- function(root, dir, kind = c("final", "intermediate"), living = character()) {
  kind <- match.arg(kind)
  m <- read_table(file.path(dir, "MD5SUMS.txt"), col_names = c("md5", "path"), col_types = "cc")
  live_md5 <- function(p) { f <- file.path(root, p); if (file.exists(f)) unname(tools::md5sum(f)) else NA_character_ }
  stored <- list.files(dir, recursive = TRUE, full.names = TRUE)
  copy_md5 <- function(p) { c_ <- stored[basename(stored) == basename(p)]; if (length(c_)) unname(tools::md5sum(c_[1])) else NA_character_ }
  m <- m %>% mutate(live = map_chr(path, live_md5), copy = map_chr(path, copy_md5),
                    is_living = path %in% living,
                    ok = if_else(is_living, copy == md5,
                                 if (kind == "final") live == md5 else if_else(is.na(copy), live == md5, copy == md5)))
  tibble(snapshot = basename(dir), kind = kind, files = nrow(m), verified = sum(m$ok, na.rm = TRUE),
         live_changed = sum(m$live != m$md5 & !m$is_living, na.rm = TRUE),
         living_changed = sum(m$live != m$md5 & m$is_living, na.rm = TRUE), all_ok = all(m$ok %in% TRUE))
}

# --- 1. Observation 10a: gene-level programme representations ----------------------------------------

#' Library-summed focal frame for the region Stage 10C modelled for each population, with the derived yields and
#' programme representations (log2 UMI per nucleus + 1; log2 shares). MT-encoded programme members are those whose
#' symbol starts with "MT-".
cf_focal_frame <- function(lib_focal, defs, st) {
  gcols <- grep("^g_", names(lib_focal), value = TRUE)
  mt_g <- intersect(paste0("g_", defs %>% filter(pathway == "resp_chain_assembly", mt_encoded) %>% distinct(gene_symbol) %>% pull()), gcols)
  l2 <- function(u, n) log2(u / n + 1)
  lib_focal %>% filter(brain_region == CF_REGION[population]) %>% group_by(population, donor_id, brain_region, supertype) %>%
    summarise(across(c(n_nuclei, total_umi, mt_umi, umi_resp_chain_assembly, umi_chaperone_folding, all_of(gcols)), sum), .groups = "drop") %>%
    mutate(rca_mt = rowSums(across(all_of(mt_g))), rca_nuc = umi_resp_chain_assembly - rca_mt) %>%
    inner_join(st %>% select(population, donor_id, brain_region, supertype, log_reads, frac_multiome, st_nuclei = n_nuclei, st_yield = yield),
               by = c("population", "donor_id", "brain_region", "supertype")) %>%
    mutate(yield_total = l2(total_umi, n_nuclei), yield_nuclear = l2(total_umi - mt_umi, n_nuclei),
           yield_nuc_nofocal = l2(total_umi - mt_umi - rca_nuc, n_nuclei), yield_nuc_nochap = l2(total_umi - mt_umi - umi_chaperone_folding, n_nuclei),
           pn_mt = l2(mt_umi, n_nuclei), mt_frac = log2(mt_umi / total_umi),
           pn_rca = l2(umi_resp_chain_assembly, n_nuclei), pn_rca_nuc = l2(rca_nuc, n_nuclei), pn_rca_mt = l2(rca_mt, n_nuclei),
           share_rca = log2(umi_resp_chain_assembly / total_umi), share_rca_nuc = log2(rca_nuc / (total_umi - mt_umi)),
           pn_chap = l2(umi_chaperone_folding, n_nuclei), share_chap = log2(umi_chaperone_folding / (total_umi - mt_umi)))
}

#' One representation against Global pTau PS within a population (Stage 10C's recovery model, generalised):
#'   y ~ 0 + supertype [+ gamma * (yield_ref - supertype mean)] + beta * zP + age + sex + depth + multiome [+ extra] + (1 | donor)
#' beta with a yield reference is the pathology association at fixed recovered yield; without one it is the raw slope.
cf_recovery <- function(x, D, pop, yv, yref = NULL, extra = character(), min_nuclei = 20, min_donors = 20) {
  d <- x %>% filter(population == pop, n_nuclei >= min_nuclei, is.finite(.data[[yv]])) %>% group_by(supertype) %>% filter(n() >= min_donors) %>% ungroup() %>%
    left_join(D %>% select(donor_id, zgp, age, male, pmi, brain_ph, rin), by = "donor_id") %>% filter(if_all(all_of(extra), ~ !is.na(.x))) %>%
    mutate(lr = log_reads - mean(log_reads), mo = frac_multiome - mean(frac_multiome))
  cov <- cbind(age = d$age - mean(d$age), male = d$male - mean(d$male), lr = d$lr, mo = d$mo)
  for (e in extra) cov <- cbind(cov, setNames(data.frame(d[[e]] - mean(d[[e]])), e) %>% as.matrix())
  cov <- cov[, apply(cov, 2, stats::sd) > 0, drop = FALSE]
  X <- cbind(stats::model.matrix(~ 0 + supertype, d), zgp = d$zgp, cov)
  if (!is.null(yref)) X <- cbind(X, yield_c = d[[yref]] - stats::ave(d[[yref]], d$supertype))
  f <- ba_lmm(d[[yv]], X, d$donor_id)
  tibble(population = pop, outcome = yv, yield_ref = if (is.null(yref)) "none" else yref, adjustment = if (length(extra)) paste(extra, collapse = ", ") else "",
         n_rows = nrow(d), n_donors = n_distinct(d$donor_id), gamma = if (!is.null(yref)) f$coef[["yield_c"]] else NA_real_,
         gamma_se = if (!is.null(yref)) f$se[["yield_c"]] else NA_real_, slope = f$coef[["zgp"]], se = f$se[["zgp"]],
         p = 2 * stats::pnorm(-abs(f$coef[["zgp"]] / f$se[["zgp"]])))
}

#' Per-gene representation (log2 UMI per nucleus + 1) at fixed nuclear yield, with each gene's share of the
#' programme's UMIs in the modelled rows.
cf_gene_slopes <- function(x, D, pop, genes, min_donors = 20) {
  d <- x %>% filter(population == pop) %>% group_by(supertype) %>% filter(n() >= min_donors) %>% ungroup() %>%
    left_join(D %>% select(donor_id, zgp, age, male), by = "donor_id") %>% mutate(lr = log_reads - mean(log_reads), mo = frac_multiome - mean(frac_multiome))
  cov <- cbind(age = d$age - mean(d$age), male = d$male - mean(d$male), lr = d$lr, mo = d$mo)
  cov <- cov[, apply(cov, 2, stats::sd) > 0, drop = FALSE]                     # e.g. no multiome libraries in MEC EC IT
  X <- cbind(stats::model.matrix(~ 0 + supertype, d), zgp = d$zgp, cov, yield_c = d$yield_nuclear - stats::ave(d$yield_nuclear, d$supertype))
  tot <- sum(sapply(genes, function(g) sum(d[[g]])))
  map_dfr(genes, function(g) {
    f <- ba_lmm(log2(d[[g]] / d$n_nuclei + 1), X, d$donor_id)
    tibble(population = pop, gene = sub("^g_", "", g), mt_encoded = str_starts(g, "g_MT-"), umi_share = sum(d[[g]]) / tot,
           gamma = f$coef[["yield_c"]], slope = f$coef[["zgp"]], se = f$se[["zgp"]])
  })
}

# --- 2. what the profile transformation transfers ----------------------------------------------------------

#' Donor profile components on centred references: y - r = level + kappa * (r - centre) + departure.
#' level = the donor's general log-yield departure at the reference centre; kappa = compression (b - 1; < 0
#' compresses); departures = population-specific residuals. Also returns kappa's SE and the reference range.
cf_components <- function(x, min_rows) {
  x <- x %>% group_by(donor_id, set) %>% filter(n() >= min_rows) %>% ungroup()
  if (nrow(x) == 0) return(tibble(donor_id = character(), set = character(), n = integer(), lvl = numeric(), kap = numeric(), kap_se = numeric(), rc_sd = numeric()))
  x %>% group_by(donor_id, set) %>% summarise(n = n(), {
    f <- summary(stats::lm(I(y - r) ~ rc)); tibble(lvl = f$coefficients[1, 1], kap = f$coefficients[2, 1], kap_se = f$coefficients[2, 2])
  }, rc_sd = stats::sd(rc), .groups = "drop")
}

#' MTG frame for the transfer test: Stage 10C eligibility (>= 20 nuclei, supertypes in >= 20 donors), L2/3 IT
#' ("L", the excitatory target) and Sst + Pvalb ("I", the source). Donor-level preparation summaries for the
#' covariate predictor.
cf_transfer_frame <- function(st, D, min_nuclei, min_donors) {
  m0 <- st %>% filter(brain_region == "MTG", n_nuclei >= min_nuclei, is.finite(log_reads), is.finite(frac_multiome)) %>% group_by(population, supertype) %>% filter(n() >= min_donors) %>% ungroup() %>%
    mutate(key = paste(population, supertype, sep = "|"), set = if_else(population == "L2/3 IT", "L", "I"))
  prep <- m0 %>% group_by(donor_id) %>% summarise(mtg_multiome = stats::weighted.mean(frac_multiome, n_nuclei),
                                                  mtg_planned_neun = stats::weighted.mean(planned_neun, n_nuclei, na.rm = TRUE),
                                                  mtg_log_reads = stats::weighted.mean(log_reads, n_nuclei), .groups = "drop")
  DV <- D %>% transmute(donor_id, zgp, age, male, severe = as.numeric(severe), pmi, brain_ph, rin) %>% left_join(prep, by = "donor_id")
  list(m0 = m0, DV = DV)
}

CF_COV_A <- c("zgp", "age", "male")
CF_COV_B <- c(CF_COV_A, "pmi", "brain_ph", "rin", "severe", "mtg_multiome", "mtg_planned_neun", "mtg_log_reads")
CF_MATCH <- c("zgp", "pmi", "brain_ph", "rin", "severe", "age")

#' One held-out donor. Everything that defines the prediction (depth coefficients, reference profiles and their
#' centre, the other donors' components, every calibration and covariate model) is estimated without the held-out
#' donor; the held-out donor contributes only its interneuron rows and its covariates. Training donors' components
#' use nested leave-donor-out references. Returns per-predictor errors on the donor's L2/3 IT rows:
#'   level = mean residual; centred = RMS of residual minus its mean; total = RMS residual.
cf_transfer_fold <- function(d, m0, DV, min_L = 3, min_I = 4, k_match = 5) {
  tr_ <- m0 %>% filter(donor_id != d); te <- m0 %>% filter(donor_id == d)
  mlr <- mean(tr_$log_reads); mmo <- mean(tr_$frac_multiome)
  cf <- utils::tail(stats::coef(stats::lm(yield ~ 0 + key + I(log_reads - mlr) + I(frac_multiome - mmo), data = tr_)), 2)
  cf[is.na(cf)] <- 0
  adj <- function(x) x %>% mutate(y = yield - cf[1] * (log_reads - mlr) - cf[2] * (frac_multiome - mmo))
  tr_ <- adj(tr_); te <- adj(te)
  ref <- tr_ %>% group_by(key, set) %>% summarise(r = mean(y), S = sum(y), k = n(), .groups = "drop") %>% group_by(set) %>% mutate(ctr = mean(r)) %>% ungroup()
  tr_ <- tr_ %>% left_join(ref, by = c("key", "set")) %>% mutate(r = (S - y) / (k - 1), rc = r - ctr)
  te <- te %>% left_join(ref, by = c("key", "set")) %>% mutate(rc = r - ctr)
  teL <- te %>% filter(set == "L"); teI <- cf_components(te %>% filter(set == "I"), min_I)
  if (nrow(teI) == 0 || nrow(teL) < min_L) return(NULL)
  T_ <- cf_components(tr_ %>% filter(set == "L"), min_L) %>% select(donor_id, lvl_L = lvl, kap_L = kap) %>%
    inner_join(cf_components(tr_ %>% filter(set == "I"), min_I) %>% select(donor_id, lvl_I = lvl, kap_I = kap), by = "donor_id") %>% left_join(DV, by = "donor_id")
  for (v in CF_COV_B) T_[[v]][is.na(T_[[v]])] <- mean(T_[[v]], na.rm = TRUE)
  dv <- DV %>% filter(donor_id == d); for (v in CF_COV_B) if (is.na(dv[[v]])) dv[[v]] <- mean(T_[[v]], na.rm = TRUE)
  dvI <- dv %>% mutate(lvl_I = teI$lvl, kap_I = teI$kap)
  pr <- function(fl, fk, nd) c(stats::predict(fl, nd), stats::predict(fk, nd))
  fit2 <- function(cv) list(stats::lm(reformulate(cv, "lvl_L"), T_), stats::lm(reformulate(cv, "kap_L"), T_))
  P <- list(`no donor information (mean)` = c(mean(T_$lvl_L), mean(T_$kap_L)),
            `pathology (Global pTau PS, age, sex)` = do.call(pr, c(fit2(CF_COV_A), list(dv))),
            `pathology + preservation + preparation` = do.call(pr, c(fit2(CF_COV_B), list(dv))),
            `own interneurons, uncalibrated` = c(teI$lvl, teI$kap),
            `own interneurons, calibrated` = pr(stats::lm(lvl_L ~ lvl_I, T_), stats::lm(kap_L ~ kap_I, T_), dvI),
            `covariates + own interneurons` = pr(stats::lm(reformulate(c(CF_COV_B, "lvl_I"), "lvl_L"), T_), stats::lm(reformulate(c(CF_COV_B, "kap_I"), "kap_L"), T_), dvI))
  fl <- stats::lm(lvl_L ~ lvl_I, T_); fk <- stats::lm(kap_L ~ kap_I, T_)
  oth <- T_ %>% mutate(pl = stats::predict(fl, T_), pk = stats::predict(fk, T_))
  Z <- scale(rbind(as.matrix(T_[, CF_MATCH]), as.matrix(dv[, CF_MATCH])))
  dist <- sqrt(rowSums((Z[seq_len(nrow(T_)), , drop = FALSE] - matrix(Z[nrow(Z), ], nrow(T_), ncol(Z), byrow = TRUE))^2))
  nn <- order(dist)[seq_len(k_match)]
  u <- teL$y - teL$r; rc <- teL$rc; okap <- unname(stats::coef(stats::lm(u ~ rc))[2])
  err <- function(l, k) { l <- unname(l); k <- unname(k); e <- u - (l + k * rc); c(level = mean(e), centred = sqrt(mean((e - mean(e))^2)), total = sqrt(mean(e^2)), kap_err = k - okap) }
  E <- imap_dfr(P, ~ tibble(predictor = .y, !!!as.list(err(.x[1], .x[2])), pred_lvl = .x[1], pred_kap = .x[2]))
  donor_null <- function(idx, lab) {
    e <- t(sapply(idx, function(i) err(oth$pl[i], oth$pk[i])))
    tibble(predictor = lab, level = NA_real_, centred = mean(e[, "centred"]), total = mean(e[, "total"]), kap_err = NA_real_,
           abs_level = mean(abs(e[, "level"])), abs_kap_err = mean(abs(e[, "kap_err"])), pred_lvl = NA_real_, pred_kap = NA_real_)
  }
  E %>% mutate(abs_level = abs(level), abs_kap_err = abs(kap_err)) %>%
    bind_rows(donor_null(seq_len(nrow(oth)), "another donor's interneurons (any)"),
              donor_null(nn, sprintf("another donor's interneurons (%d most similar)", k_match))) %>%
    mutate(donor_id = d, n_L = nrow(teL), n_I = teI$n, obs_lvl = mean(u), obs_kap = okap)
}

#' Paired donor-level difference of an error measure between two predictors (a - b; negative favours a), with a
#' donor bootstrap interval.
cf_paired <- function(res, a, b, v, B = 4000, seed = CF_SEED) {
  w <- res %>% filter(predictor %in% c(a, b)) %>% select(donor_id, predictor, val = all_of(v)) %>% pivot_wider(names_from = predictor, values_from = val) %>% drop_na()
  dd <- w[[a]] - w[[b]]; set.seed(seed); bs <- replicate(B, mean(sample(dd, replace = TRUE)))
  tibble(a = a, b = b, measure = v, n = length(dd), mean_diff = mean(dd), lo = unname(stats::quantile(bs, 0.025)), hi = unname(stats::quantile(bs, 0.975)), share_a_better = mean(dd < 0))
}

# --- 3. the transformation across the sampling hierarchy ------------------------------------------------

#' Region frame: every neuronal supertype of the region with >= 20 nuclei in >= `min_donors` donors (all neuronal
#' populations together); yield adjusted for depth and multiome share (pooled within-supertype regression);
#' leave-donor-out reference; reference centred on the region's mean reference.
cf_region_frame <- function(st, region, pops, min_nuclei, min_donors) {
  m <- st %>% filter(brain_region == region, population %in% pops, n_nuclei >= min_nuclei, is.finite(log_reads), is.finite(frac_multiome)) %>% group_by(population, supertype) %>% filter(n() >= min_donors) %>% ungroup()
  if (n_distinct(m$supertype) < 5) return(NULL)
  m <- m %>% mutate(key = paste(population, supertype, sep = "|"), mlr = mean(log_reads), mmo = mean(frac_multiome))
  cf <- utils::tail(stats::coef(stats::lm(yield ~ 0 + key + I(log_reads - mlr) + I(frac_multiome - mmo), data = m)), 2)
  cf[is.na(cf)] <- 0                                  # a region without multiome (or constant depth) has no such term
  m <- m %>% mutate(y = yield - cf[1] * (log_reads - mlr) - cf[2] * (frac_multiome - mmo), set = "neurons")
  tot <- m %>% group_by(key) %>% summarise(s_ = sum(y), k_ = n(), r_all = mean(y), .groups = "drop")
  m <- m %>% left_join(tot, by = "key") %>% mutate(r = (s_ - y) / (k_ - 1), ctr = mean(tot$r_all), rc = r - ctr) %>% select(-s_, -k_)
  attr(m, "depth") <- c(lr = cf[[1]], mo = cf[[2]], mlr = m$mlr[1], mmo = m$mmo[1], ctr = m$ctr[1])
  m
}

#' Library-level components within one region: each library's neuronal supertype rows (>= 20 nuclei), adjusted with
#' the region frame's pooled depth coefficients, against the donor's leave-donor-out region reference.
cf_library_components <- function(lib, frame, min_nuclei, min_rows) {
  dp <- attr(frame, "depth")
  refs <- frame %>% select(donor_id, key, r)
  lib %>% filter(brain_region == frame$brain_region[1], n_nuclei >= min_nuclei) %>% mutate(key = paste(population, supertype, sep = "|")) %>%
    inner_join(refs, by = c("donor_id", "key")) %>%
    mutate(y = log2(total_umi / n_nuclei + 1) - dp[["lr"]] * (log(reads_per_cell) - dp[["mlr"]]) - dp[["mo"]] * (as.numeric(method == "10xMulti") - dp[["mmo"]]),
           rc = r - dp[["ctr"]], set = library_prep) %>% filter(is.finite(y)) %>%
    cf_components(min_rows) %>% rename(library_prep = set)
}

# --- 4. hippocampal nuclei versus NeuN+ density --------------------------------------------------------

#' Joint unstandardised model of log10 NeuN+ density, log10 nucleus density and their difference (log10 NeuN+ /
#' nucleus ratio) on standardised hippocampal AT8 and pTDP-43 (+ covariates), with one donor bootstrap so the
#' difference between the NeuN+ and nucleus slopes is tested directly rather than inferred from significance.
cf_hip_ratio <- function(hsf, ids, X, tau, tdp, subfield, B = 2000, seed = CF_SEED) {
  x <- hsf %>% filter(subfield == !!subfield)
  ln <- log10(x$neun)[match(ids, x$donor_id)]; lu <- log10(x$nuclei)[match(ids, x$donor_id)]
  ok <- stats::complete.cases(ln, lu, X, tau, tdp); n <- sum(ok)
  za <- cr_z(tau[ok]); zb <- cr_z(tdp[ok]); Xo <- cbind(1, as.matrix(X)[ok, , drop = FALSE], za, zb); k <- ncol(Xo)
  Y <- cbind(neun = ln[ok], nuclei = lu[ok], ratio = ln[ok] - lu[ok])
  f <- function(i) { co <- stats::lm.fit(Xo[i, , drop = FALSE], Y[i, , drop = FALSE])$coefficients; c(co[k - 1, ], co[k, ]) }
  e <- f(seq_len(n)); set.seed(seed); bb <- t(replicate(B, f(sample(n, n, TRUE))))
  nm <- c(paste("AT8", colnames(Y)), paste("pTDP-43", colnames(Y)))
  tibble(subfield = subfield, n = n, term = nm, estimate = e, lo = apply(bb, 2, stats::quantile, 0.025), hi = apply(bb, 2, stats::quantile, 0.975)) %>%
    separate(term, c("exposure", "measure"), sep = " (?=[a-z]+$)")
}

# --- claims with kinds ----------------------------------------------------------------------------------

#' Stage 10D claims carry a kind:
#'   assertion    - computational integrity (inputs, checksums, reproduction of a stored quantity): halts the render
#'   reproduction - a number recomputed here must equal (or agree with) a stored number: halts the render
#'   description  - a statement made in the text must match the computed output: halts the render (text consistency)
#'   hypothesis   - a prospective scientific expectation: recorded with its outcome, never halts the render
CF_KINDS <- c("assertion", "reproduction", "description", "hypothesis")
