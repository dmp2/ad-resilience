# Notebook 09 bounded final verification (2026-12-04), prefix `bv_`.
#
# Every analysis here is a SUBSEQUENT, data-motivated investigation added after the registered notebook 09
# results were seen. None replaces a registered estimate. The helpers reuse the notebook 07-09 estimators
# (ba_yield, ba_assoc, an_pbasis, mr_folds, mr_paired, mr_gr_fit_predict, an_habs_*) unchanged.

BV_SEED <- 20261206

#' Hippocampal neuronal composition under the two representations used so far.
#' NB07: log share of all captured neuronal nuclei (log((n + 0.5) / (neuronal + 0.5))).
#' NB09: centred log-ratio over every neuronal subclass observed in HIP (mr_composition_features()).
bv_hip_representations <- function(cc) {
  hn <- cc %>% dplyr::filter(region == "HIP", stringr::str_detect(class, "^Neuronal")) %>%
    dplyr::group_by(donor_id, subclass) %>% dplyr::summarise(n = sum(n), .groups = "drop") %>%
    tidyr::complete(donor_id, subclass, fill = list(n = 0)) %>%
    dplyr::group_by(subclass) %>% dplyr::filter(sum(n) > 0) %>% dplyr::ungroup()
  w <- hn %>% tidyr::pivot_wider(names_from = subclass, values_from = n)
  M <- as.matrix(w[-1]); neu <- rowSums(M); l <- log(M + 0.5); clr <- l - rowMeans(l)
  tibble::tibble(donor_id = w$donor_id, n_neuronal = neu, n_subclasses = ncol(M), n_sub = M[, "Sub-CA1"], n_dg = M[, "DG"], n_ca24 = M[, "CA2-4"],
                 lsn_sub = log((n_sub + 0.5) / (neu + 0.5)), lsn_dg = log((n_dg + 0.5) / (neu + 0.5)),
                 clr_sub = clr[, "Sub-CA1"], clr_dg = clr[, "DG"], lr_sub_dg = log((n_sub + 0.5) / (n_dg + 0.5)),
                 sub_dg_fraction = (n_sub + n_dg) / neu)
}

#' Repeated K-fold OLS comparison with every cohort-dependent step refitted inside the training donors:
#' ns(Global pTau PS) knots and the transcript-yield depth residualization (`yield_fn(train_ids)` returns
#' the yield of all donors). `blocks(k, yv, rows)` returns the feature columns of block `k`; `base` names
#' the blocks every model shares. Returns predictions in the mr_perf() / mr_paired() format.
bv_ols_cv <- function(y, ids, sel, gp, cov, base, models, blocks, yield_fn, outcome, K = 5, R = 20, seed = BV_SEED, suffix = "") {
  did <- ids[sel]; folds <- mr_folds(did, gp[sel], K, R, seed)
  purrr::map_dfr(seq_along(folds), function(r) purrr::map_dfr(sort(unique(folds[[r]])), function(f) {
    fo <- folds[[r]]; te <- names(fo)[fo == f]; tr <- names(fo)[fo != f]; itr <- match(tr, ids); ite <- match(te, ids)
    yv <- yield_fn(tr)
    b <- an_pbasis(gp[itr], "ns3"); bte <- an_pbasis(gp[ite], "ns3", attr(b, "sp"))
    btr <- cbind(1, cov[itr, , drop = FALSE], b, do.call(cbind, lapply(base, blocks, yv = yv, rows = itr)))
    bts <- cbind(1, cov[ite, , drop = FALSE], bte, do.call(cbind, lapply(base, blocks, yv = yv, rows = ite)))
    purrr::imap_dfr(models, function(ks, nm) {
      Xtr <- cbind(btr, do.call(cbind, lapply(ks, blocks, yv = yv, rows = itr)))
      Xte <- cbind(bts, do.call(cbind, lapply(ks, blocks, yv = yv, rows = ite)))
      cf <- stats::lm.fit(Xtr, y[itr])$coefficients; cf[is.na(cf)] <- 0
      yte <- y[ite]; ytr_mean <- mean(y[itr])   # outside tibble(): its new column `y` would shadow the outcome
      tibble::tibble(outcome = outcome, model = paste0(nm, suffix), donor_id = te, y = yte, pred = drop(Xte %*% cf),
                     ref_mean = ytr_mean, rep = r, fold = f)
    })
  }))
}

#' Notebook 08's 40-label absolute-volume ridge block, built inside the training donors exactly as in
#' notebook 08 (hemisphere-adjusted z per label, missing set to 0, scaled by 1 / sqrt(40)).
bv_lab40_block <- function(LV, keys, right, tr, te) {
  M <- sapply(keys, function(k) { f <- an_habs_fit(LV[tr, k], right[tr]); z <- an_habs_apply(f, LV[c(tr, te), k], right[c(tr, te)]); z[is.na(z)] <- 0; z }) /
    sqrt(length(keys))
  list(train = M[seq_along(tr), , drop = FALSE], test = M[-seq_along(tr), , drop = FALSE])
}

#' Depth-adjusted transcript yield of every population (neuronal and glial) per donor x region from the
#' library-level audit (cli.omics_library_obs): UMIs summed over libraries and supertypes, nucleus-weighted
#' mean raw reads per cell, multiome share; then ba_yield(). Not an absolute calibration.
bv_library_yield <- function(lo, regions) {
  lo %>% dplyr::filter(`Brain Region` %in% regions) %>%
    dplyr::group_by(donor_id = `Donor ID`, brain_region = `Brain Region`, population = lineage) %>%
    dplyr::summarise(n_nuclei = sum(`Number of nuclei`), umi = sum(total_umi),
                     GEX_Mean_raw_reads_per_cell = stats::weighted.mean(GEX_Mean_raw_reads_per_cell, `Number of nuclei`, na.rm = TRUE),
                     frac_multiome = sum(`Number of nuclei`[method == "10xMulti"]) / n_nuclei, .groups = "drop") %>%
    dplyr::mutate(log2_umi_per_nucleus = log2(umi / n_nuclei + 1)) %>% ba_yield()
}

#' Library-level sorting audit for one population x region: libraries, sort plans and nucleus recovery per donor.
bv_sort_audit <- function(lo, lineage, region) {
  lo %>% dplyr::filter(.data$lineage == !!lineage, `Brain Region` == region) %>%
    dplyr::group_by(donor_id = `Donor ID`) %>%
    dplyr::summarise(n_nuclei = sum(`Number of nuclei`), n_libraries = dplyr::n_distinct(library_prep),
                     sort_plans = paste(sort(unique(facs_population_plan)), collapse = " / "),
                     planned_neun_fraction = stats::weighted.mean(as.numeric(stringr::str_extract(facs_population_plan, "^\\d+")) / 100, `Number of nuclei`),
                     umi_per_nucleus = sum(total_umi) / n_nuclei, severe = any(`Severely Affected Donor` == "Y"), .groups = "drop")
}
