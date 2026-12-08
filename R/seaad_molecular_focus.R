# ---------------------------------------------------------------------------
# Notebook 07 refinement: hypothesis-driven molecular tests, detectability, reliability,
# and the regional-integrity handoff (R/notebooks/07s_seaad_molecular_supplement.qmd Part II).
#
# The broad ridge/REML analysis of R/seaad_molecular.R is kept unchanged. This file adds:
#   * a prespecified hypothesis registry (written from anatomy, cell identity and mechanism,
#     before any new outcome association was evaluated; each entry records whether its
#     feature had already been seen in the notebook 07 v1 broad screens);
#   * focused Kavli models Y = s(P) + X b + [Q g] + T t (+ Q x T e) with small, prespecified T;
#   * effect sizes with intervals, partial R^2, donor influence, family-wise BH, and a held-out
#     increment from donor-disjoint CV with fold-built outcomes;
#   * a bounded detectability simulation (oracle / focused / broad estimators);
#   * the reliability of molecular features and of their progression-residual component;
#   * donor x region tables for notebooks 08-09 (integrity, morphometry, MRI ROI volumes).
# Nothing here writes files.
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(purrr); library(tibble); library(readr); library(stringr)
})

# --- hypothesis registry -------------------------------------------------------------------------

MR_Q_MTL <- c("Q|MEC|at8_area", "Q|HIP|at8_area", "Q|MEC|abeta_area", "Q|HIP|abeta_area", "Qd|late_2_3")
MR_Q_DFC <- c("Q|DFC|at8_area", "Q|DFC|abeta_area")
MR_Q_LTC <- c("Q|MTG|at8_area", "Q|STG|at8_area", "Q|MTG|abeta_area")
MR_Q_GLOBAL <- c("Qs|at8_mean6", "Qs|abeta_mean6", "Qd|late_2_3", "Qd|arteriolo_severe")

#' The hypothesis registry. Families define the multiplicity procedure (BH within family on the
#' primary test: the hypothesis' primary outcome under conditioning C1). Every field is fixed here,
#' before the focused associations were computed.
#'   feature_kind: composition (captured-nucleus share, CLR) | molecular_state (pathway competitive
#'                 score of the reference supertype) | spatial_fraction (MERFISH, unsorted tissue)
#'   prior_exposure: whether the feature already appeared among the ~500 features of the v1 broad
#'                 screens (results seen), which makes its test non-confirmatory in these donors.
mr_hypothesis_registry <- function() {
  h <- function(id, family, system, outcome, secondary, region, population, feature, kind, property, challenge,
                direction, local_q, interaction = NA_character_, comp_adjust = character(0), prior, limitation, rationale)
    tibble(id = id, family = family, cognitive_system = system, primary_outcome = outcome,
           secondary_outcomes = paste(secondary, collapse = ";"), anatomical_system = region, population = population,
           feature = feature, feature_kind = kind, molecular_property = property, pathological_challenge = challenge,
           expected_direction = direction, local_q = list(local_q), interaction_with = interaction,
           comp_adjust = list(comp_adjust), prior_exposure = prior, evidence_limitation = limitation, rationale = rationale)
  bind_rows(
    # --- F1: medial temporal system and memory ---------------------------------------------------
    h("H1", "F1 medial temporal / memory", "memory", "mem_level", c("casi", "common3_level"), "MEC", "EC IT",
      "C|MEC|neu|EC IT", "composition", "entorhinal excitatory neuron preservation (share of captured neuronal nuclei)",
      "MEC and HIP tau", "positive", MR_Q_MTL, "Q|MEC|at8_area", prior = "screened in v1 (composition block)",
      limitation = "EC IT = 6 EC IT + 2 parasubicular supertypes, no layer label: not Layer II- or TEC-specific; captured share, not density",
      rationale = "entorhinal projection neurons are an early tau target and the entorhinal-hippocampal input to memory"),
    h("H2", "F1 medial temporal / memory", "memory", "mem_level", c("casi"), "MEC", "Sst",
      "C|MEC|neu|Sst", "composition", "vulnerable Sst interneuron preservation", "MEC and HIP tau", "positive", MR_Q_MTL,
      prior = "screened in v1 (composition block)", limitation = "captured share within neuronal nuclei",
      rationale = "Sst interneurons are among the earliest populations lost along SEA-AD progression"),
    h("H3", "F1 medial temporal / memory", "memory", "mem_level", c("casi"), "HIP", "Sub-CA1",
      "C|HIP|neu|Sub-CA1", "composition", "subiculum / CA1 pyramidal neuron preservation", "HIP and MEC tau", "positive", MR_Q_MTL,
      prior = "screened in v1 (composition block; progression association seen)",
      limitation = "HIP snRNA-seq only in the AD-spectrum subset (~31 ACT donors)",
      rationale = "CA1/subiculum is the hippocampal output most affected by tau and neuronal loss"),
    h("H4", "F1 medial temporal / memory", "memory", "mem_level", c("casi"), "MEC", "Micro-PVM",
      "T0|MEC|MG4", "molecular_state", "microglial lipid processing (Sun 2023 MG4)", "MEC and HIP tau", "two-sided", MR_Q_MTL,
      "Q|MEC|at8_area", c("C|MEC|st|Micro-PVM_2_3-SEAAD", "C|MEC|st|Micro-PVM_3-SEAAD"),
      prior = "screened in v1, NB04 and NB05", limitation = "glial pseudobulk of the population (MG4 baseline is nucleus-weighted over supertypes)",
      rationale = "lipid handling by microglia is a candidate response that could protect or harm the local circuit"),
    h("H5", "F1 medial temporal / memory", "memory", "mem_level", c("casi"), "MEC", "Astrocyte",
      "T|MEC|Astrocyte|cholesterol", "molecular_state", "astrocytic cholesterol supply / metabolic support", "MEC and HIP tau",
      "two-sided", MR_Q_MTL, comp_adjust = "C|MEC|st|Astro_6-SEAAD", prior = "screened in v1 (T block)",
      limitation = "reference supertype (Astro_2) state; neuronal uptake not measured",
      rationale = "astrocytes supply cholesterol for synapse maintenance"),
    h("H6", "F1 medial temporal / memory", "memory", "mem_level", c("casi"), "MEC", "Oligodendrocyte",
      "T|MEC|Oligodendrocyte|ensheathment", "molecular_state", "oligodendroglial myelin / ensheathment programme", "MEC and HIP tau",
      "two-sided", MR_Q_MTL, comp_adjust = c("C|MEC|st|Oligo_2_1-SEAAD", "C|MEC|st|Oligo_5-SEAAD"), prior = "screened in v1 (T block)",
      limitation = "identity-associated axis in notebook 03 (myelin programmes track oligodendrocyte identity)",
      rationale = "entorhinal-hippocampal connections are myelinated long-range projections"),
    # --- F2: neocortical association systems ---------------------------------------------------------
    h("H7", "F2 neocortical systems", "executive", "exf_level", c("casi"), "DFC", "L2/3 IT",
      "C|DFC|neu|L2/3 IT", "composition", "supragranular IT neuron preservation (prefrontal)", "DFC tau", "positive", MR_Q_DFC,
      prior = "screened in v1 (composition block)", limitation = "captured share within neuronal nuclei",
      rationale = "L2/3 IT neurons form cortico-cortical association circuits and are lost along progression"),
    h("H8", "F2 neocortical systems", "language", "lan_level", c("casi"), "MTG", "L2/3 IT",
      "C|MTG|neu|L2/3 IT", "composition", "supragranular IT neuron preservation (lateral temporal)", "MTG / STG tau", "positive",
      MR_Q_LTC, "Q|MTG|at8_area", prior = "screened in v1 (composition block)", limitation = "captured share within neuronal nuclei",
      rationale = "lateral temporal association cortex supports semantic and language function"),
    h("H9", "F2 neocortical systems", "language", "lan_level", c("casi"), "MTG", "L2/3 IT",
      "M|MTG|frac_all|L2/3 IT", "spatial_fraction", "supragranular IT neurons as a share of all segmented cells (MERFISH, unsorted)",
      "MTG / STG tau", "positive", MR_Q_LTC, prior = "not previously examined",
      limitation = "27 MERFISH donors (24 ACT); share of segmented cells, sections are not volume-registered",
      rationale = "an unsorted spatial measure of the same population, independent of FACS sorting"),
    h("H10", "F2 neocortical systems", "global", "casi", c("common3_level"), "MTG+DFC+MEC", "Micro-PVM",
      "T0|donor|MG4", "molecular_state", "donor-wide microglial lipid processing (MG4, mean of MTG, DFC, MEC)", "global tau",
      "two-sided", MR_Q_GLOBAL, "gp", prior = "screened in v1; NB04 reported an inverse association with adjusted CASI",
      limitation = "aggregate of three regions; population-level MG4 baseline",
      rationale = "a donor-wide glial response may modify the global pathology-cognition slope"),
    # --- F4: post hoc follow-ups of v1 leads (never confirmatory here) ----------------------------------
    h("P1", "F4 post hoc (v1 leads)", "executive", "exf_level", character(0), "MTG", "Micro-PVM",
      "T|MTG|Micro-PVM|macroautophagy", "molecular_state", "microglial macroautophagy", "lateral temporal tau", "negative (as observed)",
      MR_Q_LTC, prior = "selected because it was the only v1 FDR feature", limitation = "post hoc: cannot be confirmed in the donors that produced it",
      rationale = "reported for completeness, not as a test"),
    h("P2", "F4 post hoc (v1 leads)", "memory", "mem_level", character(0), "HIP", "OPC",
      "T|HIP|OPC|upr", "molecular_state", "OPC unfolded-protein response", "HIP and MEC tau", "negative (as observed)", MR_Q_MTL,
      prior = "selected as the leading v1 memory feature", limitation = "post hoc; ~31 donors",
      rationale = "reported for completeness, not as a test")
  )
}

#' Interaction family F3: the registry entries with an interaction term, tested on their primary
#' outcome under C2 (main effects included).
mr_interaction_family <- function(reg) reg %>% filter(!is.na(interaction_with), !str_starts(family, "F4"))

# --- extra features used by the focused analysis --------------------------------------------------

#' Features not in the broad blocks: MERFISH neuronal fractions (MTG), donor-wide MG4 (mean of the
#' broad regions), donor-level means of standardized log AT8 / 6E10 over the six core regions.
mr_focus_features <- function(A, mp) {
  mer <- read_csv(file.path(mp$molecular_dir, "merfish_mtg_donor_subclass_fractions.csv"), show_col_types = FALSE) %>%
    transmute(donor_id, feature = paste("M", "MTG", "frac_all", subclass, sep = "|"), value = frac_all_cells)
  mg4 <- A$long %>% filter(feature %in% paste("T0", MR_BROAD_REGIONS, "MG4", sep = "|")) %>%
    group_by(donor_id) %>% filter(n() == length(MR_BROAD_REGIONS)) %>%
    summarise(value = mean(value), .groups = "drop") %>% mutate(feature = "T0|donor|MG4")
  qs <- map_dfr(c(at8_mean6 = "at8_area", abeta_mean6 = "abeta_area"), function(v) {
    A$long %>% filter(feature %in% paste("Q", MR_CORE_REGIONS, v, sep = "|")) %>%
      group_by(feature) %>% mutate(z = (value - mean(value)) / sd(value)) %>% ungroup() %>%
      group_by(donor_id) %>% summarise(value = mean(z), n = n(), .groups = "drop")
  }, .id = "var") %>% transmute(donor_id, feature = paste0("Qs|", var), value)
  bind_rows(mer, mg4, qs)
}

# --- focused models -------------------------------------------------------------------------------

#' Design pieces for one hypothesis and conditioning set, on a donor table `d` (one row per donor,
#' with the outcome in column y and features as columns).
mr_focus_terms <- function(hyp, cond, casi = FALSE) {
  base <- c("age", "male", "education", if (casi) "casi_interval", "gp", "gp2")
  switch(cond,
    C1 = base,
    C2 = c(base, hyp$local_q[[1]]),
    C3 = c(base, hyp$local_q[[1]], hyp$comp_adjust[[1]]),
    stop("unknown conditioning set"))
}

#' OLS estimate of the standardized feature `f` in y ~ terms + f (+ f x int): coefficient in outcome
#' units per SD of the feature, standardized coefficient, normal-theory CI, donor-bootstrap CI,
#' partial R^2, and leave-one-donor-out influence (largest |change| and the range of estimates).
mr_focus_estimate <- function(d, terms, f, int = NULL, B = 1000, seed = MR_SEED) {
  d <- d[stats::complete.cases(d[c("y", terms, f, int)]), ]
  z <- function(x) (x - mean(x)) / stats::sd(x)
  d$.f <- z(d[[f]])
  X0 <- cbind(1, as.matrix(d[terms]))
  target <- ".f"
  X <- cbind(X0, .f = d$.f)
  if (!is.null(int)) { d$.a <- z(d[[int]]); d$.fa <- d$.f * d$.a
    if (!int %in% terms) X <- cbind(X, .a = d$.a)
    X <- cbind(X, .fa = d$.fa); target <- ".fa" }
  fit1 <- function(Xm, y) { q <- base::qr(Xm); b <- qr.coef(q, y); r <- y - Xm %*% b
    list(b = b, rss = sum(r^2), df = nrow(Xm) - q$rank, XtXi = chol2inv(qr.R(q))) }
  ft <- fit1(X, d$y); j <- which(colnames(X) == target)
  s2 <- ft$rss / ft$df; se <- sqrt(s2 * ft$XtXi[j, j]); b <- ft$b[j]; tval <- b / se
  set.seed(seed)
  bs <- replicate(B, { i <- sample.int(nrow(X), replace = TRUE); bb <- tryCatch(qr.coef(base::qr(X[i, ]), d$y[i])[j], error = function(e) NA); bb })
  loo <- vapply(seq_len(nrow(X)), function(i) qr.coef(base::qr(X[-i, ]), d$y[-i])[j], numeric(1))
  tibble(n = nrow(X), estimate = unname(b), se = se, lo = b - stats::qt(0.975, ft$df) * se, hi = b + stats::qt(0.975, ft$df) * se,
         std_estimate = unname(b) / stats::sd(d$y), p = 2 * stats::pt(-abs(tval), ft$df), partial_r2 = tval^2 / (tval^2 + ft$df),
         boot_lo = stats::quantile(bs, 0.025, na.rm = TRUE), boot_hi = stats::quantile(bs, 0.975, na.rm = TRUE),
         loo_min = min(loo), loo_max = max(loo), max_influence = max(abs(loo - b)) / se,
         most_influential = d$donor_id[which.max(abs(loo - b))])
}

#' Every registry hypothesis under C1, C2, C3 (molecular-state features only) and, where
#' registered, the interaction under C2, on the primary and secondary outcomes. One common
#' complete-case cohort per hypothesis (the C2/C3 cohort) so conditioning sets are comparable.
mr_focus_run <- function(reg, dfun, B = 1000) {
  map_dfr(split(reg, seq_len(nrow(reg))), function(hyp) {
    outs <- c(hyp$primary_outcome, if (nzchar(hyp$secondary_outcomes)) str_split(hyp$secondary_outcomes, ";")[[1]])
    map_dfr(outs, function(o) {
      d <- dfun(o, c(hyp$feature, hyp$local_q[[1]], hyp$comp_adjust[[1]], if (!is.na(hyp$interaction_with)) hyp$interaction_with))
      conds <- c("C1", "C2", if (length(hyp$comp_adjust[[1]])) "C3")
      cc <- stats::complete.cases(d[unique(c("y", mr_focus_terms(hyp, tail(conds, 1), o == "casi"), hyp$feature))])
      d <- d[cc, ]
      est <- map_dfr(conds, ~ mr_focus_estimate(d, mr_focus_terms(hyp, .x, o == "casi"), hyp$feature, B = B) %>%
                       mutate(conditioning = .x, term = "main effect"))
      if (!is.na(hyp$interaction_with) && o == hyp$primary_outcome)
        est <- bind_rows(est, mr_focus_estimate(d, mr_focus_terms(hyp, "C2", o == "casi"), hyp$feature, int = hyp$interaction_with, B = B) %>%
                           mutate(conditioning = "C2", term = paste("x", hyp$interaction_with)))
      est %>% mutate(id = hyp$id, family = hyp$family, outcome = o, primary = o == hyp$primary_outcome)
    })
  })
}

#' Multiplicity: BH within each family over the primary tests (primary outcome, C1, main effect;
#' interaction family F3 = the interaction terms under C2). Other rows are descriptive.
mr_focus_adjust <- function(res) {
  res %>% mutate(test_family = case_when(primary & term == "main effect" & conditioning == "C1" & !str_starts(family, "F4") ~ family,
                                         primary & term != "main effect" ~ "F3 effect modification",
                                         TRUE ~ NA_character_)) %>%
    group_by(test_family) %>% mutate(q = if_else(is.na(test_family), NA_real_, stats::p.adjust(p, "BH"))) %>% ungroup()
}

#' Held-out increment of one hypothesis: OLS with the conditioning terms (unpenalized) with and
#' without the feature, outcomes rebuilt in every training fold (Ycache from mr_outcome_cache).
mr_focus_cv <- function(A, hyp, cond, folds, Ycache, extra_long) {
  long <- bind_rows(A$long, extra_long)
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  o <- hyp$primary_outcome
  bind_rows(lapply(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    Y <- Ycache[[paste(tk, collapse = "_")]] %>% filter(outcome == o)
    tr <- intersect(tr, Y$donor_id[Y$set == "train"]); te <- intersect(te, Y$donor_id[Y$set == "test"])
    terms <- mr_focus_terms(hyp, cond, o == "casi")
    feats <- unique(c(intersect(terms, unique(long$feature)), hyp$feature))
    mk <- function(ids) {
      d <- A$donors[match(ids, A$donors$donor_id), ] %>% mutate(gp2 = gp^2)
      M <- mr_matrix(long, ids, feats); for (k in colnames(M)) d[[k]] <- M[, k]
      d$y <- Y$y[match(ids, Y$donor_id)]; d
    }
    dtr <- mk(tr); dte <- mk(te)
    dtr <- dtr[stats::complete.cases(dtr[c("y", terms, hyp$feature)]), ]; dte <- dte[stats::complete.cases(dte[c("y", terms, hyp$feature)]), ]
    if (nrow(dtr) < length(terms) + 8 || !nrow(dte)) return(NULL)
    pr <- function(vars) { X <- cbind(1, as.matrix(dtr[vars])); b <- qr.coef(base::qr(X), dtr$y); drop(cbind(1, as.matrix(dte[vars])) %*% b) }
    bind_rows(tibble(model = "base", donor_id = dte$donor_id, y = dte$y, pred = pr(terms)),
              tibble(model = "base+feature", donor_id = dte$donor_id, y = dte$y, pred = pr(c(terms, hyp$feature)))) %>%
      mutate(ref_mean = mean(dtr$y), outcome = o, rep = tk[1], fold = tk[2])
  }))
}

# --- detectability simulation ---------------------------------------------------------------------

#' Bounded simulation on the real donors, feature covariance and coverage. y_sim = fitted(y ~ X0) +
#' c * s + resampled residuals, where s is the true signal residualized on X0 (so the progression
#' reference cannot absorb it) and standardized; c^2 = f / (1 - f) * Var(residual), so f is the
#' signal's share of the residual variance after X0. Scenarios: one feature; a five-feature programme
#' within one population x region; a feature x Global pTau PS interaction (residualized on X0 and the
#' feature's main effect). Estimators:
#'   oracle  OLS with the true residualized signal (detection: p < 0.05);
#'   focused a 6-hypothesis family containing the truth and 5 decoys of the same kind, each tested by
#'           OLS (main effect or main + interaction); detection: BH q < 0.05 for the true hypothesis;
#'   broad   REML ridge on every T feature (the v1 M0_T estimator; main effects only).
#' Every estimator also gets a 5-fold held-out increment (focused: the true hypothesis' model).
mr_detect_sim <- function(y, X0, Tm, groups, gpz, scenario, f, rep, k_folds = 5) {
  set.seed(MR_SEED + 1000 * rep + round(1000 * f) + match(scenario, c("single", "programme", "interaction")) * 7)
  n <- length(y); p <- ncol(Tm)
  base_fit <- lm.fit(X0, y); fit0 <- y - base_fit$residuals; res0 <- base_fit$residuals
  resid_on <- function(v, M) v - M %*% qr.coef(base::qr(M), v)
  draw <- function() {
    if (scenario == "single") { j <- sample(p, 1); list(raw = Tm[, j], main = NULL, j = j) }
    else if (scenario == "programme") { g <- sample(unique(groups), 1); js <- sample(which(groups == g), min(5, sum(groups == g)))
      list(raw = rowMeans(Tm[, js, drop = FALSE]), main = NULL, j = js) }
    else { j <- sample(p, 1); list(raw = Tm[, j] * gpz, main = Tm[, j], j = j) }
  }
  truth <- draw(); decoys <- replicate(5, draw(), simplify = FALSE)
  Xr <- if (is.null(truth$main)) X0 else cbind(X0, truth$main)
  s <- drop(resid_on(truth$raw, Xr)); s <- s / stats::sd(s)
  cc <- sqrt(f / (1 - f) * stats::var(res0))
  ys <- fit0 + cc * s + sample(res0, n, replace = TRUE)
  # oracle
  Xo <- cbind(Xr, s); fo <- lm.fit(Xo, ys); df <- n - fo$rank
  s2 <- sum(fo$residuals^2) / df; XtXi <- chol2inv(qr.R(fo$qr)); k <- ncol(Xo)
  bo <- fo$coefficients[k]; seo <- sqrt(s2 * XtXi[k, k])
  p_or <- 2 * stats::pt(-abs(bo / seo), df)
  # focused family
  ptest <- function(cand) {
    X <- if (is.null(cand$main)) cbind(X0, cand$raw) else cbind(X0, cand$main, cand$raw)
    ff <- lm.fit(X, ys); dfk <- n - ff$rank; s2k <- sum(ff$residuals^2) / dfk; Xi <- chol2inv(qr.R(ff$qr)); kk <- ncol(X)
    2 * stats::pt(-abs(ff$coefficients[kk] / sqrt(s2k * Xi[kk, kk])), dfk)
  }
  pf <- vapply(c(list(truth), decoys), ptest, numeric(1)); qf <- stats::p.adjust(pf, "BH")
  # held-out
  folds <- sample(rep(seq_len(k_folds), length.out = n))
  ho <- sapply(seq_len(k_folds), function(kf) {
    tr <- folds != kf; te <- !tr
    ols <- function(X) { b <- qr.coef(base::qr(X[tr, , drop = FALSE]), ys[tr]); b[is.na(b)] <- 0; drop(X[te, , drop = FALSE] %*% b) }
    e0 <- ys[te] - ols(X0)
    eo <- ys[te] - ols(cbind(Xr, truth$raw))
    ef <- ys[te] - ols(if (is.null(truth$main)) cbind(X0, truth$raw) else cbind(X0, truth$main, truth$raw))
    bl <- list(T = mr_scale_block(Tm[tr, , drop = FALSE], Tm[te, , drop = FALSE]))
    eb <- ys[te] - mr_gr_fit_predict(ys[tr], X0[tr, , drop = FALSE], X0[te, , drop = FALSE], bl)$pred
    c(sst = sum((ys[te] - mean(ys[tr]))^2), e0 = sum(e0^2), eo = sum(eo^2), ef = sum(ef^2), eb = sum(eb^2))
  })
  hs <- rowSums(ho)
  tibble(scenario = scenario, f_residual = f, rep = rep, share_total = cc^2 / stats::var(ys),
         oracle_est = unname(bo), oracle_true = cc, oracle_cover = abs(bo - cc) <= stats::qt(0.975, df) * seo,
         detect_oracle = p_or < 0.05, detect_focused = qf[1] < 0.05,
         dr2_oracle = (hs[["e0"]] - hs[["eo"]]) / hs[["sst"]], dr2_focused = (hs[["e0"]] - hs[["ef"]]) / hs[["sst"]],
         dr2_broad = (hs[["e0"]] - hs[["eb"]]) / hs[["sst"]])
}

# --- reliability of molecular features ----------------------------------------------------------------

#' Reliability from repeated libraries of the same donor x region (reference supertype). One-way
#' random-effects ANOVA per feature: ICC(1) of a single library; reliability of the aggregated
#' feature with the cell's mean number of libraries (Spearman-Brown); and the approximate
#' reliability of the component left after removing progression (between-cell true variance minus
#' the variance explained by Global pTau PS, its square, age and sex at the cell level).
mr_reliability <- function(lib, donors) {
  lib <- lib %>% separate(brain_region, c("region", "row"), sep = "#") %>%
    group_by(donor_id, region, population, pathway) %>% mutate(k = n()) %>% ungroup()
  lib %>% group_by(region, population, pathway) %>% group_modify(function(x, key) {
    cells <- x %>% group_by(donor_id) %>% summarise(m = mean(competitive_score), k = n(), v = if (n() > 1) stats::var(competitive_score) else NA_real_, .groups = "drop")
    rep_cells <- cells %>% filter(k >= 2)
    if (nrow(rep_cells) < 10) return(tibble(n_cells = nrow(cells), n_replicated = nrow(rep_cells)))
    s2w <- stats::weighted.mean(rep_cells$v, rep_cells$k - 1)
    kbar <- mean(cells$k)
    s2b <- max(stats::var(cells$m) - s2w * mean(1 / cells$k), 0)
    dd <- donors[match(cells$donor_id, donors$donor_id), ]
    ok <- stats::complete.cases(dd[c("gp", "age", "male")])
    fit <- lm.fit(cbind(1, dd$gp, dd$gp^2, dd$age, dd$male)[ok, ], cells$m[ok])
    var_prog <- stats::var(cells$m[ok] - fit$residuals)
    s2b_res <- max(s2b - var_prog, 0)
    tibble(n_cells = nrow(cells), n_replicated = nrow(rep_cells), mean_libraries = kbar,
           icc_single = s2b / (s2b + s2w), reliability_aggregate = s2b / (s2b + s2w / kbar),
           share_progression = min(var_prog / max(s2b, 1e-12), 1),
           reliability_residual = s2b_res / (s2b_res + s2w / kbar))
  }) %>% ungroup()
}

# --- regional integrity / morphology handoff -------------------------------------------------------------

#' FreeSurfer-style MRI ROI volumes mapped to the SEA-AD regions (left + right). The DFC mapping is
#' approximate (A9 dorsolateral prefrontal ~ rostral middle frontal); MEC maps to the whole
#' entorhinal ROI (medial / lateral / transentorhinal not separable); HIP to the hippocampus.
MR_MRI_MAP <- c(MEC = "Entorhinal Cortex Volume", HIP = "Hippocampus Volume", MTG = "Middle Temporal Cortex Volume",
                STG = "Superior Temporal Cortex Volume", DFC = "Rostral Middle Frontal Cortex Volume", V1C = "Pericalcarine Cortex Volume")

#' Donor x region table for notebooks 08-09 (one row per donor x core region). Columns are typed by
#' measurement kind: progression scores, proteinopathy (QNP area), tissue integrity (QNP NeuN density,
#' hematoxylin nuclei density), cellular morphometry (NeuN soma size, nucleus size), composition
#' (captured-nucleus CLR shares), molecular state (glial pathway scores), MRI ROI volume.
mr_integrity_table <- function(A, paths, extra_long) {
  long <- bind_rows(A$long, extra_long)
  mri <- readxl::read_excel(paths$mri_volumetrics) %>% rename(donor_id = `Donor ID`)
  mri_l <- imap_dfr(MR_MRI_MAP, function(roi, r) tibble(donor_id = mri$donor_id, region = r,
                                                        mri_volume_mm3 = suppressWarnings(as.numeric(mri[[paste("Left", roi)]]) + as.numeric(mri[[paste("Right", roi)]])),
                                                        mri_roi = roi))
  pick <- function(pattern, name) long %>% filter(str_detect(feature, pattern)) %>%
    mutate(region = str_split_fixed(feature, fixed("|"), 5)[, 2]) %>% transmute(donor_id, region, var = name, value)
  vars <- bind_rows(
    pick("^PS\\|.*\\|lp$", "local_ptau_ps"), pick("^PS\\|.*\\|la$", "local_abeta_ps"),
    pick("^Q\\|.*\\|at8_area$", "qnp_at8_log10_area"), pick("^Q\\|.*\\|abeta_area$", "qnp_6e10_log10_area"),
    pick("^Q\\|.*\\|tdp_area$", "qnp_ptdp43_log10_area"),
    pick("^Q\\|.*\\|neun_cells$", "integrity_neun_log10_density"), pick("^Q\\|.*\\|hema_nuclei$", "integrity_nuclei_log10_density"),
    pick("^Q\\|.*\\|neun_cellsize$", "morph_neun_log10_soma_area"), pick("^Q\\|.*\\|hema_nucarea$", "morph_log10_nucleus_area"),
    pick("^Q\\|.*\\|gfap_area$", "glia_gfap_log10_area"), pick("^Q\\|.*\\|iba1_cells$", "glia_iba1_log10_density"),
    pick("^T0\\|.*\\|MG4$", "state_micro_MG4"), pick("^T\\|.*\\|Astrocyte\\|cholesterol$", "state_astro_cholesterol"),
    pick("^T\\|.*\\|Oligodendrocyte\\|ensheathment$", "state_oligo_ensheathment"),
    long %>% filter(str_detect(feature, "^N\\|[A-Z0-9]+\\|(EC IT|L2/3 IT|Sub-CA1|CA2-4|DG|Sst|Pvalb)\\|(oxphos|synapse_maintenance|proteasome|cyto_translation)$")) %>%
      mutate(region = str_split_fixed(feature, fixed("|"), 4)[, 2],
             var = paste0("neuronal_state_", str_replace_all(str_split_fixed(feature, fixed("|"), 4)[, 3], "[ /-]", ""), "_", str_split_fixed(feature, fixed("|"), 4)[, 4])) %>%
      select(donor_id, region, var, value)
  ) %>% filter(region %in% MR_CORE_REGIONS)
  comp <- long %>% filter(str_detect(feature, "^C\\|[A-Z0-9]+\\|neu\\|(EC IT|L2/3 IT|Sst|Pvalb|Sub-CA1)$")) %>%
    mutate(region = str_split_fixed(feature, fixed("|"), 5)[, 2], var = paste0("comp_clr_", str_replace_all(str_split_fixed(feature, fixed("|"), 5)[, 4], "[ /-]", "")))
  tab <- bind_rows(vars, comp %>% select(donor_id, region, var, value)) %>%
    pivot_wider(names_from = var, values_from = value) %>%
    full_join(mri_l %>% filter(region %in% MR_CORE_REGIONS), by = c("donor_id", "region")) %>%
    left_join(A$donors %>% select(donor_id, cohort, age, sex, global_ptau_ps = gp, global_ps = cg, global_abeta_ps = ga), by = "donor_id") %>%
    arrange(donor_id, region)
  dict <- tibble(column = names(tab)) %>% mutate(kind = case_when(
    str_detect(column, "_ps$") ~ "progression score (released, cross-sectional)",
    str_detect(column, "^qnp_") ~ "proteinopathy (QNP grey matter % area, log10)",
    str_detect(column, "^integrity_") ~ "tissue integrity: density per area (QNP; not absolute counts)",
    str_detect(column, "^morph_") ~ "cellular morphometry (QNP)",
    str_detect(column, "^glia_") ~ "glial response (QNP)",
    str_detect(column, "^comp_") ~ "composition: CLR of captured-nucleus share within neuronal nuclei (relative, not density)",
    str_detect(column, "^state_") ~ "glial molecular state (pathway competitive score)",
    str_detect(column, "^neuronal_state_") ~ "neuronal molecular state (pathway competitive score, canonical grain; relative expression)",
    str_detect(column, "^mri_") ~ "MRI ROI volume (left + right, mm3; no intracranial volume released)",
    TRUE ~ "identifier / covariate"))
  list(table = tab, dictionary = dict)
}

# --- Neuronal extension: registry (written 2026-12-03 before any neuronal-outcome association) -----------

#' Neuronal hypotheses. Feature ids: N|<region>|<population>|<pathway> (canonical-grain competitive score).
#' Families: F5 medial temporal neuronal state / memory (primary, 8); F6 restricted interactions (4);
#' F7 neocortical and inhibitory (4); F8 circuit aggregates (4, defined in mr_circuit_spec()). Primary
#' features are one per system: OXPHOS (mitochondrial), maintenance of synapse structure (synaptic),
#' proteasome (proteostasis), cytoplasmic translation (biosynthetic). Direction: positive for the
#' maintenance programmes (energetic, synaptic), two-sided for proteostasis and translation (they can be
#' induced by stress as well as reflect capacity). Conditioning C3 adds the population's own captured
#' share: state beyond preservation of the population.
mr_neuronal_registry <- function() {
  h <- function(id, family, system, outcome, region, population, pathway, direction, local_q, interaction = NA_character_,
                limitation, rationale)
    tibble(id = id, family = family, cognitive_system = system, primary_outcome = outcome,
           secondary_outcomes = paste(c("casi", "exf_level", "lan_level")[c("casi", "exf_level", "lan_level") != outcome], collapse = ";"),
           anatomical_system = region, population = population,
           feature = paste("N", region, population, pathway, sep = "|"), feature_kind = "neuronal_state",
           molecular_property = pathway, pathological_challenge = paste(sub("^Q\\|([A-Z]+)\\|.*$", "\\1", local_q[1]), "tau"),
           expected_direction = direction, local_q = list(local_q), interaction_with = interaction,
           comp_adjust = list(paste("C", region, "neu", population, sep = "|")),
           prior_exposure = "new: neuronal expression not previously examined (SEA-AD donors; not independent of the cohort)",
           evidence_limitation = limitation, rationale = rationale)
  ec_lim <- "EC IT canonical = EC IT_1-6 (ParaS excluded); no layer label (not Layer II / TEC specific); relative expression (TMM)"
  sub_lim <- "HIP snRNA-seq only in the AD-spectrum subset (~30 ACT donors); Sub-CA1 mixes subiculum and CA1 supertypes"
  bind_rows(
    h("N1", "F5 MTL neuronal state / memory", "memory", "mem_level", "MEC", "EC IT", "oxphos", "positive", MR_Q_MTL, "Q|MEC|at8_area", ec_lim,
      "energetic maintenance of entorhinal projection neurons under early tau"),
    h("N2", "F5 MTL neuronal state / memory", "memory", "mem_level", "MEC", "EC IT", "synapse_maintenance", "positive", MR_Q_MTL, "Q|MEC|at8_area", ec_lim,
      "maintenance of entorhinal output synapses (perforant path)"),
    h("N3", "F5 MTL neuronal state / memory", "memory", "mem_level", "MEC", "EC IT", "proteasome", "two-sided", MR_Q_MTL, limitation = ec_lim,
      rationale = "protein clearance capacity under proteinopathic challenge"),
    h("N4", "F5 MTL neuronal state / memory", "memory", "mem_level", "MEC", "EC IT", "cyto_translation", "two-sided", MR_Q_MTL, limitation = ec_lim,
      rationale = "biosynthetic capacity to maintain and repair neuronal structures"),
    h("N5", "F5 MTL neuronal state / memory", "memory", "mem_level", "HIP", "Sub-CA1", "oxphos", "positive", MR_Q_MTL, "Q|HIP|at8_area", sub_lim,
      "energetic maintenance of hippocampal output neurons"),
    h("N6", "F5 MTL neuronal state / memory", "memory", "mem_level", "HIP", "Sub-CA1", "synapse_maintenance", "positive", MR_Q_MTL, "Q|HIP|at8_area", sub_lim,
      "synaptic maintenance in CA1 / subiculum"),
    h("N7", "F5 MTL neuronal state / memory", "memory", "mem_level", "HIP", "Sub-CA1", "proteasome", "two-sided", MR_Q_MTL, limitation = sub_lim,
      rationale = "protein clearance in hippocampal output neurons"),
    h("N8", "F5 MTL neuronal state / memory", "memory", "mem_level", "HIP", "Sub-CA1", "cyto_translation", "two-sided", MR_Q_MTL, limitation = sub_lim,
      rationale = "biosynthetic capacity of hippocampal output neurons"),
    h("N9", "F7 neocortical and inhibitory", "language", "lan_level", "MTG", "L2/3 IT", "synapse_maintenance", "positive", MR_Q_LTC,
      limitation = "relative expression; L2/3 IT canonical excludes L2/3 IT_14-SEAAD", rationale = "lateral temporal association synapses"),
    h("N10", "F7 neocortical and inhibitory", "executive", "exf_level", "DFC", "L2/3 IT", "synapse_maintenance", "positive", MR_Q_DFC,
      limitation = "relative expression", rationale = "prefrontal cortico-cortical synapses"),
    h("N11", "F7 neocortical and inhibitory", "memory", "mem_level", "MEC", "Pvalb", "oxphos", "positive", MR_Q_MTL,
      limitation = "Pvalb canonical excludes -SEAAD supertypes", rationale = "high energetic demand of fast-spiking interneurons in entorhinal circuits"),
    h("N12", "F7 neocortical and inhibitory", "memory", "mem_level", "MEC", "Sst", "proteasome", "two-sided", MR_Q_MTL,
      limitation = "Sst canonical excludes -SEAAD supertypes", rationale = "proteostasis of the vulnerable Sst population")
  )
}

#' Circuit-informed aggregates (family F8): for each programme, the mean of the within-(region x population)
#' z-scores of the constituent neuronal features, equal weights fixed in advance (no learned weights).
mr_circuit_spec <- function() tribble(
  ~id, ~programme, ~members,
  "A2_oxphos", "oxphos", c("N|MEC|EC IT|oxphos", "N|MTG|L2/3 IT|oxphos"),
  "A3_oxphos", "oxphos", c("N|MEC|EC IT|oxphos", "N|HIP|Sub-CA1|oxphos", "N|MTG|L2/3 IT|oxphos"),
  "A2_synapse", "synapse_maintenance", c("N|MEC|EC IT|synapse_maintenance", "N|MTG|L2/3 IT|synapse_maintenance"),
  "A3_synapse", "synapse_maintenance", c("N|MEC|EC IT|synapse_maintenance", "N|HIP|Sub-CA1|synapse_maintenance", "N|MTG|L2/3 IT|synapse_maintenance"))

#' Candidates for the cognitive-domain specificity contrasts (fixed in advance).
MR_SPECIFICITY_CANDIDATES <- c(H3 = "C|HIP|neu|Sub-CA1", N1 = "N|MEC|EC IT|oxphos", N2 = "N|MEC|EC IT|synapse_maintenance", A2_oxphos = "A2_oxphos")

# --- Part III analysis functions -------------------------------------------------------------------------

#' Circuit aggregates on matched donors: the individual constituent features, the prespecified equal-weight
#' aggregate (mean of within-feature z-scores) and the joint model of the constituents, each under C1, on the
#' donors with every constituent measured (no imputation). Returns estimates (aggregate / individual: per SD;
#' joint: block partial R^2 and F-test p).
mr_circuit_fit <- function(spec_row, dfun, outcome = "mem_level") {
  mem <- spec_row$members[[1]]
  d <- dfun(outcome, mem); terms <- c("age", "male", "education", if (outcome == "casi") "casi_interval", "gp", "gp2")
  d <- d[stats::complete.cases(d[c("y", terms, mem)]), ]
  z <- sapply(mem, function(f) (d[[f]] - mean(d[[f]])) / stats::sd(d[[f]]))
  d$agg <- rowMeans(z)
  ind <- map_dfr(mem, ~ mr_focus_estimate(d, terms, .x, B = 500) %>% mutate(component = .x))
  agg <- mr_focus_estimate(d, terms, "agg", B = 500) %>% mutate(component = "equal-weight aggregate")
  X0 <- cbind(1, as.matrix(d[terms])); X1 <- cbind(X0, z)
  r0 <- sum(stats::lm.fit(X0, d$y)$residuals^2); r1 <- sum(stats::lm.fit(X1, d$y)$residuals^2)
  df1 <- ncol(z); df2 <- nrow(d) - ncol(X1); Fs <- ((r0 - r1) / df1) / (r1 / df2)
  joint <- tibble(n = nrow(d), component = "joint model (regional coefficients free)", partial_r2 = (r0 - r1) / r0,
                  p = stats::pf(Fs, df1, df2, lower.tail = FALSE))
  bind_rows(ind, agg, joint) %>% mutate(circuit = spec_row$id, programme = spec_row$programme, outcome = outcome)
}

#' Held-out comparison of the base (C1) model with the aggregate and with the joint model of the constituents,
#' on matched donors; the aggregate's z-standardization uses training donors only; equal weights are fixed.
mr_circuit_cv <- function(A, spec_row, folds, Ycache, outcome = "mem_level") {
  mem <- spec_row$members[[1]]
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  bind_rows(lapply(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    Y <- Ycache[[paste(tk, collapse = "_")]] %>% filter(outcome == !!outcome)
    tr <- intersect(tr, Y$donor_id[Y$set == "train"]); te <- intersect(te, Y$donor_id[Y$set == "test"])
    mk <- function(ids) { d <- A$donors[match(ids, A$donors$donor_id), ] %>% mutate(gp2 = gp^2)
      M <- mr_matrix(A$long, ids, mem); d <- bind_cols(d, as_tibble(M)); d$y <- Y$y[match(ids, Y$donor_id)]; d }
    dtr <- mk(tr); dte <- mk(te)
    terms <- c("age", "male", "education", if (outcome == "casi") "casi_interval", "gp", "gp2")
    mu <- colMeans(as.matrix(dtr[mem])); s <- apply(as.matrix(dtr[mem]), 2, stats::sd)
    agg <- function(d) rowMeans(sweep(sweep(as.matrix(d[mem]), 2, mu, "-"), 2, s, "/"))
    dtr$agg <- agg(dtr); dte$agg <- agg(dte)
    pr <- function(vars) { b <- qr.coef(base::qr(cbind(1, as.matrix(dtr[vars]))), dtr$y); b[is.na(b)] <- 0; drop(cbind(1, as.matrix(dte[vars])) %*% b) }
    bind_rows(tibble(model = "base", donor_id = dte$donor_id, y = dte$y, pred = pr(terms)),
              tibble(model = "aggregate", donor_id = dte$donor_id, y = dte$y, pred = pr(c(terms, "agg"))),
              tibble(model = "joint", donor_id = dte$donor_id, y = dte$y, pred = pr(c(terms, mem)))) %>%
      mutate(ref_mean = mean(dtr$y), outcome = outcome, rep = tk[1], fold = tk[2])
  }))
}

#' Cognitive-domain specificity on matched donors: the feature's coefficient for each standardized domain
#' level and the common level, and the contrast beta_mem - (beta_exf + beta_lan)/2, with a paired donor
#' bootstrap (every outcome refitted on the same resampled donors, so their covariance is kept).
mr_specificity <- function(fvec, Yw, donors, B = 2000, seed = MR_SEED) {
  outs <- c("mem_level", "exf_level", "lan_level", "common3_level")
  d <- donors %>% mutate(gp2 = gp^2) %>% inner_join(Yw, by = "donor_id")
  d$f <- fvec[d$donor_id]
  d <- d[stats::complete.cases(d[c(outs, "f", "age", "male", "education", "gp")]), ]
  for (o in outs) d[[o]] <- (d[[o]] - mean(d[[o]])) / stats::sd(d[[o]])
  d$f <- (d$f - mean(d$f)) / stats::sd(d$f)
  X <- cbind(1, as.matrix(d[c("age", "male", "education", "gp", "gp2")]), f = d$f); j <- ncol(X)
  est <- function(i) vapply(outs, function(o) qr.coef(base::qr(X[i, ]), d[[o]][i])[j], numeric(1))
  b <- est(seq_len(nrow(d)))
  set.seed(seed); bs <- t(replicate(B, est(sample.int(nrow(d), replace = TRUE))))
  contrast <- function(v) v[1] - (v[2] + v[3]) / 2
  cs <- apply(bs, 1, contrast)
  tibble(n = nrow(d), term = c(outs, "memory - mean(executive, language)"),
         estimate = c(b, contrast(b)), lo = c(apply(bs, 2, stats::quantile, 0.025), stats::quantile(cs, 0.025)),
         hi = c(apply(bs, 2, stats::quantile, 0.975), stats::quantile(cs, 0.975)))
}

#' Population-share representations for one population in one region from the released abundances:
#' share of all captured nuclei, of neuronal nuclei, of a named reference group, and the CLR used so far.
#' Pseudocount 0.5 nuclei for every log ratio; rows with no nuclei in the denominator are dropped.
mr_share_representations <- function(cc, region, population, reference_group) {
  x <- cc %>% filter(.data$region == !!region) %>% group_by(donor_id) %>%
    summarise(target = sum(n[subclass == population]), all = sum(n), neuronal = sum(n[str_detect(class, "^Neuronal")]),
              ref = sum(n[subclass %in% reference_group]), .groups = "drop")
  x %>% transmute(donor_id, n_target = target, n_all = all, n_neuronal = neuronal, n_ref = ref,
                  log_share_all = log((target + 0.5) / (all + 0.5)), log_share_neuronal = log((target + 0.5) / (neuronal + 0.5)),
                  log_ratio_reference = log((target + 0.5) / (pmax(ref - target, 0) + 0.5)), zero_target = target == 0)
}

#' Calibrated detectability (replaces the nominal-threshold comparison): returns raw statistics so detection
#' thresholds can be set from the zero-signal replicates. Adds a broad estimator with an interaction block
#' (every T feature x Global pTau PS, its own REML penalty floored at the main-effect penalty) as the
#' positive control for the interaction scenario, and the same block without the floor (unconstrained REML
#' penalty): the floor ties the interaction penalty to the main-effect penalty, so when REML shrinks the main
#' effects out it shrinks the interactions out too. f = 0 gives the null.
mr_detect_sim2 <- function(y, X0, Tm, groups, gpz, scenario, f, rep, k_folds = 5) {
  set.seed(MR_SEED + 1000 * rep + round(10000 * f) + match(scenario, c("single", "programme", "interaction")) * 7 + 3)
  n <- length(y); p <- ncol(Tm)
  base_fit <- lm.fit(X0, y); fit0 <- y - base_fit$residuals; res0 <- base_fit$residuals
  resid_on <- function(v, M) v - M %*% qr.coef(base::qr(M), v)
  draw <- function() {
    if (scenario == "single") { j <- sample(p, 1); list(raw = Tm[, j], main = NULL) }
    else if (scenario == "programme") { g <- sample(unique(groups), 1); js <- sample(which(groups == g), min(5, sum(groups == g)))
      list(raw = rowMeans(Tm[, js, drop = FALSE]), main = NULL) }
    else { j <- sample(p, 1); list(raw = Tm[, j] * gpz, main = Tm[, j]) }
  }
  truth <- draw(); decoys <- replicate(5, draw(), simplify = FALSE)
  Xr <- if (is.null(truth$main)) X0 else cbind(X0, truth$main)
  s <- drop(resid_on(truth$raw, Xr)); s <- s / stats::sd(s)
  cc <- sqrt(f / (1 - f) * stats::var(res0))
  ys <- fit0 + cc * s + sample(res0, n, replace = TRUE)
  ptest <- function(cand) {
    X <- if (is.null(cand$main)) cbind(X0, cand$raw) else cbind(X0, cand$main, cand$raw)
    ff <- lm.fit(X, ys); dfk <- n - ff$rank; s2k <- sum(ff$residuals^2) / dfk; Xi <- chol2inv(qr.R(ff$qr)); kk <- ncol(X)
    c(b = unname(ff$coefficients[kk]), se = sqrt(s2k * Xi[kk, kk]), p = 2 * stats::pt(-abs(ff$coefficients[kk] / sqrt(s2k * Xi[kk, kk])), dfk))
  }
  tt <- ptest(truth); pf <- c(tt[["p"]], vapply(decoys, function(dd) ptest(dd)[["p"]], numeric(1)))
  # oracle estimate of the injected effect on the residualized signal
  fo <- lm.fit(cbind(Xr, s), ys); k <- ncol(Xr) + 1; dfo <- n - fo$rank
  seo <- sqrt(sum(fo$residuals^2) / dfo * chol2inv(qr.R(fo$qr))[k, k])
  folds <- sample(rep(seq_len(k_folds), length.out = n))
  TxG <- Tm * gpz
  ho <- sapply(seq_len(k_folds), function(kf) {
    tr <- folds != kf; te <- !tr
    ols <- function(X) { b <- qr.coef(base::qr(X[tr, , drop = FALSE]), ys[tr]); b[is.na(b)] <- 0; drop(X[te, , drop = FALSE] %*% b) }
    e0 <- ys[te] - ols(X0)
    ef <- ys[te] - ols(if (is.null(truth$main)) cbind(X0, truth$raw) else cbind(X0, truth$main, truth$raw))
    bT <- mr_scale_block(Tm[tr, , drop = FALSE], Tm[te, , drop = FALSE])
    fb <- mr_gr_fit_predict(ys[tr], X0[tr, , drop = FALSE], X0[te, , drop = FALSE], list(T = bT))
    bI <- mr_scale_block(TxG[tr, , drop = FALSE], TxG[te, , drop = FALSE])
    fi <- mr_gr_fit_predict(ys[tr], X0[tr, , drop = FALSE], X0[te, , drop = FALSE], list(T = bT, TxP = bI), floors = c(T = -Inf, TxP = fb$lam[["T"]]))
    fu <- mr_gr_fit_predict(ys[tr], X0[tr, , drop = FALSE], X0[te, , drop = FALSE], list(T = bT, TxP = bI))
    c(sst = sum((ys[te] - mean(ys[tr]))^2), e0 = sum(e0^2), ef = sum(ef^2), eb = sum((ys[te] - fb$pred)^2),
      ei = sum((ys[te] - fi$pred)^2), eu = sum((ys[te] - fu$pred)^2), lamT = fb$lam[["T"]], lamI = fi$lam[["TxP"]],
      lamU = fu$lam[["TxP"]], edf_b = fb$edf, edf_i = fi$edf, edf_u = fu$edf)
  })
  hs <- rowSums(ho[1:6, , drop = FALSE])
  tibble(scenario = scenario, f_residual = f, rep = rep, share_total = cc^2 / stats::var(ys),
         p_oracle = tt[["p"]], q_focused = stats::p.adjust(pf, "BH")[1],
         oracle_est = unname(fo$coefficients[k]), oracle_true = cc, oracle_cover = abs(fo$coefficients[k] - cc) <= stats::qt(0.975, dfo) * seo,
         dr2_correct = (hs[["e0"]] - hs[["ef"]]) / hs[["sst"]], dr2_broad = (hs[["e0"]] - hs[["eb"]]) / hs[["sst"]],
         dr2_broad_int = (hs[["e0"]] - hs[["ei"]]) / hs[["sst"]], dr2_broad_int_free = (hs[["e0"]] - hs[["eu"]]) / hs[["sst"]],
         lamU_median = stats::median(ho["lamU", ]), lamU_shrunk_out = mean(ho["lamU", ] >= 1e5), edf_broad_int_free = mean(ho["edf_u", ]),
         lamT_median = stats::median(ho["lamT", ]), lamI_median = stats::median(ho["lamI", ]),
         lamI_at_floor = mean(abs(ho["lamI", ] - ho["lamT", ]) < 1e-9), lamI_shrunk_out = mean(ho["lamI", ] >= 1e5),
         edf_broad = mean(ho["edf_b", ]), edf_broad_int = mean(ho["edf_i", ]))
}

#' Nested evaluation of a discovery procedure: inside every training fold, screen `features` for the outcome
#' beyond the Global pTau PS reference (training donors only), take the smallest-p feature, fit OLS with it and
#' predict the held-out donors (donors lacking the feature get the base prediction).
mr_nested_discovery <- function(A, folds, Ycache, outcome, features) {
  tasks <- unlist(lapply(seq_along(folds), function(r) lapply(sort(unique(folds[[r]])), function(f) c(r, f))), recursive = FALSE)
  bind_rows(lapply(tasks, function(tk) {
    fo <- folds[[tk[1]]]; te <- names(fo)[fo == tk[2]]; tr <- names(fo)[fo != tk[2]]
    Y <- Ycache[[paste(tk, collapse = "_")]] %>% filter(outcome == !!outcome)
    tr <- intersect(tr, Y$donor_id[Y$set == "train"]); te <- intersect(te, Y$donor_id[Y$set == "test"])
    terms <- c("age", "male", "education", if (outcome == "casi") "casi_interval", "gp", "gp2")
    mk <- function(ids) { d <- A$donors[match(ids, A$donors$donor_id), ] %>% mutate(gp2 = gp^2); d$y <- Y$y[match(ids, Y$donor_id)]; d }
    dtr <- mk(tr); dte <- mk(te)
    Ftr <- mr_matrix(A$long, tr, features); Fte <- mr_matrix(A$long, te, features)
    ok <- colSums(!is.na(Ftr)) >= 20
    sc <- mr_screen(dtr$y, tr, as.matrix(dtr[terms]), Ftr[, ok, drop = FALSE])
    best <- sc$feature[which.min(sc$p)]
    X0tr <- cbind(1, as.matrix(dtr[terms])); X0te <- cbind(1, as.matrix(dte[terms]))
    b0 <- qr.coef(base::qr(X0tr), dtr$y); p0 <- drop(X0te %*% b0)
    h <- !is.na(Ftr[, best]); b1 <- qr.coef(base::qr(cbind(X0tr, Ftr[, best])[h, ]), dtr$y[h])
    p1 <- ifelse(is.na(Fte[, best]), p0, drop(cbind(X0te, Fte[, best]) %*% b1))
    bind_rows(tibble(model = "base", donor_id = te, y = dte$y, pred = p0), tibble(model = "discovered", donor_id = te, y = dte$y, pred = p1)) %>%
      mutate(ref_mean = mean(dtr$y), outcome = outcome, rep = tk[1], fold = tk[2], selected = best)
  }))
}
