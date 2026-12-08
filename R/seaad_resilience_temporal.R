# ---------------------------------------------------------------------------
# Temporal reference features for the SEA-AD resilience phenotypes
# (R/notebooks/06_seaad_resilience_phenotyping.qmd, Section 12).
#
# Scope: (1) a donor-event table built from the released clinical fields, with
# explicit event status and timing precision; (2) the time course of each
# donor's pathology-adjusted cognitive deviation, R_i(t) = b0_i + b1_i t, read
# from the *already fitted* trajectory models of R/seaad_resilience.R, with its
# joint uncertainty. Nothing here refits a reference model, changes a primary
# phenotype, or uses diagnosis or symptom onset as an adjustment covariate.
#
# Time convention (shared with R/seaad_resilience.R):
#   time relative to death  tau = event_age - age_at_death   (negative before death)
#   model time              t   = tau + RS_TAU_REF            (0 = primary reference)
#   "years before death"    ybd = -tau                        (used only for display)
# Ages are released in whole years, so every clinical tau carries about +/- 1
# year of rounding; only the CASI/MMSE/MoCA intervals are released in months.
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(tibble)
  library(readxl)
})

RS_EVENT_STATUS <- c(
  observed_known_time = "event documented, timing known",
  documented_unknown_time = "event documented, timing not released",
  not_documented_through_observation = "no event documented through the known observation period",
  unknown_status = "event status unknown",
  model_derived = "model-derived estimate (not an observed event)"
)

#' Long donor x event table from the released clinical fields.
#'
#' One row per donor and event type. `status` is one of RS_EVENT_STATUS;
#' `age_at_event` and `tau` are NA unless timing is known. Dementia diagnosis
#' for a donor documented as not demented carries `obs_limit_tau` (the last
#' cognitive assessment) and `time_to_event_bookkeeping = Inf`; that Inf is a
#' bookkeeping convention for a censored/competing-risk representation and must
#' never enter a summary statistic or a plot coordinate.
rs_clinical_events <- function(paths, donors, visits) {
  dm <- read_excel(paths$donor_metadata, guess_max = 1e5)
  im <- read_excel(paths$imaging_availability, sheet = "Data")
  base <- dm %>%
    transmute(donor_id = `Donor ID`, age_at_death = `Age at Death`, cog_status = `Cognitive Status`,
              onset_age = `Age of onset cognitive symptoms`, dx_age = `Age of Dementia diagnosis`,
              casi_int = `Interval from last CASI in months`, mmse_int = `Interval from last MMSE in months`,
              moca_int = `Interval from last MOCA in months`, ex_vivo = `Ex Vivo Imaging`) %>%
    left_join(im %>% transmute(donor_id = `AIBS ID`, am_scans = `Number of ante-mortem brain scans`), by = "donor_id") %>%
    left_join(visits %>% group_by(donor_id) %>%
                summarise(first_visit_tau = min(tau), last_visit_tau = max(tau), .groups = "drop"), by = "donor_id") %>%
    mutate(last_assess_tau = pmax(last_visit_tau, -casi_int / 12, -mmse_int / 12, -moca_int / 12, na.rm = TRUE),
           last_assess_tau = if_else(is.infinite(last_assess_tau), NA_real_, last_assess_tau))
  stopifnot("one row per donor" = !anyDuplicated(base$donor_id),
            "whole-year clinical ages" = all(c(base$onset_age, base$dx_age) == round(c(base$onset_age, base$dx_age)), na.rm = TRUE),
            "onset <= diagnosis <= death where recorded" =
              all(base$onset_age <= base$dx_age, na.rm = TRUE) && all(base$dx_age <= base$age_at_death, na.rm = TRUE) &&
              all(base$onset_age <= base$age_at_death, na.rm = TRUE))
  ev <- function(type, age, status, precision, basis, source, note = NA_character_) {
    tibble(donor_id = base$donor_id, event_type = type, age_at_event = age, status = status,
           precision = precision, basis = basis, source_field = source, note = note)
  }
  demented <- base$cog_status == "Dementia"
  out <- bind_rows(
    ev("dementia_diagnosis", base$dx_age,
       case_when(demented & !is.na(base$dx_age) ~ "observed_known_time",
                 demented ~ "documented_unknown_time",
                 base$cog_status == "No dementia" ~ "not_documented_through_observation",
                 TRUE ~ "unknown_status"),
       "whole year (+/- 1 y)", "clinically reported", "Cognitive Status; Age of Dementia diagnosis",
       if_else(base$cog_status == "No dementia", "DSM-IV dementia not diagnosed; observation limit = last cognitive assessment", NA_character_)),
    ev("symptom_onset", base$onset_age,
       case_when(!is.na(base$onset_age) ~ "observed_known_time",
                 demented ~ "documented_unknown_time",
                 TRUE ~ "not_documented_through_observation"),
       "whole year (+/- 1 y)", "clinically reported", "Age of onset cognitive symptoms",
       case_when(!is.na(base$onset_age) & !demented ~ "symptoms reported without a dementia diagnosis",
                 is.na(base$onset_age) & !demented ~ "field defined only 'if cognitive impairment was present'; blank = none reported",
                 TRUE ~ NA_character_)),
    ev("last_casi", base$age_at_death - base$casi_int / 12,
       if_else(is.na(base$casi_int), "unknown_status", "observed_known_time"),
       "month (interval released in months)", "directly observed", "Interval from last CASI in months"),
    ev("first_harmonized_visit", base$age_at_death + base$first_visit_tau,
       if_else(is.na(base$first_visit_tau), "unknown_status", "observed_known_time"),
       "whole year (+/- 1 y)", "directly observed", "harmonized cognition: age_vis"),
    ev("last_harmonized_visit", base$age_at_death + base$last_visit_tau,
       if_else(is.na(base$last_visit_tau), "unknown_status", "observed_known_time"),
       "whole year (+/- 1 y)", "directly observed", "harmonized cognition: age_vis"),
    ev("antemortem_brain_scan", NA_real_,
       case_when(coalesce(base$am_scans, 0) > 0 ~ "documented_unknown_time",
                 !is.na(base$am_scans) ~ "not_documented_through_observation",
                 TRUE ~ "unknown_status"),
       "not released", "clinically reported", "Number of ante-mortem brain scans",
       if_else(coalesce(base$am_scans, 0) > 0, sprintf("%d scan(s), type and date not released", as.integer(base$am_scans)), NA_character_)),
    ev("postmortem_mri", NA_real_,
       case_when(base$ex_vivo == "Yes" ~ "documented_unknown_time", base$ex_vivo == "No" ~ "not_documented_through_observation",
                 TRUE ~ "unknown_status"),
       "after death; date not released", "directly observed", "Ex Vivo Imaging",
       if_else(base$ex_vivo == "Yes", "ex vivo imaging performed after death", NA_character_)),
    ev("death", base$age_at_death, "observed_known_time", "whole year (age); tau = 0 by definition", "directly observed", "Age at Death")
  ) %>%
    left_join(base %>% select(donor_id, age_at_death, last_assess_tau, cog_status), by = "donor_id") %>%
    mutate(tau = if_else(status == "observed_known_time", age_at_event - age_at_death, NA_real_),
           years_before_death = -tau,
           event_observed = status == "observed_known_time",
           obs_limit_tau = if_else(status == "not_documented_through_observation" & event_type %in% c("dementia_diagnosis", "symptom_onset"),
                                   last_assess_tau, NA_real_),
           time_to_event_bookkeeping = case_when(event_observed ~ tau,
                                                 status == "not_documented_through_observation" & event_type == "dementia_diagnosis" ~ Inf,
                                                 TRUE ~ NA_real_),
           status_label = RS_EVENT_STATUS[status], provenance = basename(paths$donor_metadata)) %>%
    select(donor_id, event_type, status, status_label, event_observed, age_at_event, tau, years_before_death,
           precision, basis, obs_limit_tau, time_to_event_bookkeeping, age_at_death, cog_status, source_field, note, provenance)
  stopifnot("every donor has every event type" = all(count(out, donor_id)$n == n_distinct(out$event_type)),
            "Inf only as dementia bookkeeping for documented no-dementia donors" =
              all(out$status[is.infinite(out$time_to_event_bookkeeping)] == "not_documented_through_observation") &&
              !any(is.infinite(out$tau), na.rm = TRUE))
  out
}

#' Donor random-effect posteriors with two covariance conventions, for one
#' domain of a fitted reference object:
#'   cond: s2 M_i^-1, conditional on beta, G and sigma2 (the "pure" posterior);
#'   full: + A_i Var(beta) A_i', also propagating the estimation of beta
#'         (= the PEV returned by rs_lmm_ranef).
#' Neither propagates uncertainty in G or sigma2 (that needs the bootstrap).
rs_ranef_posterior <- function(fit, k, donors, visits) {
  donors <- rs_prepare_donors(fit, donors)
  d <- donors[rs_complete(donors, fit$model), ]
  vk <- visits %>% filter(donor_id %in% d$donor_id, key == k, tau >= -fit$window) %>%
    left_join(d %>% select(donor_id, all_of(names(fit$center))), by = "donor_id") %>% arrange(donor_id, tau)
  des <- rs_visit_design(vk, fit$terms, fit$center, fit$time_quadratic, fit$slope_terms %||% fit$terms)
  f <- fit[[paste0("lmm_", k)]]
  full <- rs_lmm_ranef_fast(f, vk$score, des$X, des$t, vk$donor_id)
  fid <- factor(vk$donor_id, levels = unique(vk$donor_id))
  n <- as.numeric(rowsum(rep(1, nrow(vk)), fid, reorder = FALSE)); st <- drop(rowsum(des$t, fid, reorder = FALSE))
  stt <- drop(rowsum(des$t^2, fid, reorder = FALSE))
  Gi <- solve(f$G); s2 <- f$sigma2
  m11 <- s2 * Gi[1, 1] + n; m12 <- s2 * Gi[1, 2] + st; m22 <- s2 * Gi[2, 2] + stt; det <- m11 * m22 - m12^2
  span <- vk %>% group_by(donor_id) %>% summarise(t_first = min(tau) + RS_TAU_REF, t_last = max(tau) + RS_TAU_REF,
                                                  n_visits = n(), .groups = "drop")
  full %>% select(-n_visits) %>%
    mutate(key = k, c00 = s2 * m22 / det, c11 = s2 * m11 / det, c01 = -s2 * m12 / det,
           G00 = f$G[1, 1], G11 = f$G[2, 2], G01 = f$G[1, 2]) %>%
    left_join(span, by = "donor_id")
}

#' Evaluate R_i(t) = b0 + b1 t and its variance
#'   Var = V00 + 2 t V01 + t^2 V11
#' under both covariance conventions. `z_fixed` divides by the between-donor
#' level SD at the primary reference (sqrt(G00)) at every t, so values are on
#' one scale across times; `z_pop_t` divides by the population SD of the true
#' deviation at time t, sqrt(G00 + 2 t G01 + t^2 G11), and is reported only as
#' an explicitly labelled alternative.
rs_resilience_at <- function(post, t) {
  if (nrow(post) == 1L && length(t) > 1L) post <- post[rep(1L, length(t)), ]   # one donor over a time grid
  stopifnot("t is a scalar or one value per row" = length(t) %in% c(1L, nrow(post)))
  post %>% mutate(
    t = t, R = b0 + b1 * t,
    sd_cond = sqrt(pmax(c00 + 2 * t * c01 + t^2 * c11, 0)),
    sd_full = sqrt(pmax(pev00 + 2 * t * pev01 + t^2 * pev11, 0)),
    pop_sd_t = sqrt(pmax(G00 + 2 * t * G01 + t^2 * G11, 0)),
    z_fixed = R / sqrt(G00), z_fixed_sd = sd_full / sqrt(G00),
    z_pop_t = R / pop_sd_t,
    p_pos = stats::pnorm(R / sd_full),
    support = case_when(t >= t_first & t <= t_last ~ "within observed visits",
                        t > t_last ~ "after last visit (extrapolated)",
                        TRUE ~ "before first visit (extrapolated)"),
    extrap_years = pmax(0, t - t_last, t_first - t)
  )
}

#' Classify each donor-domain resilience time course over its own observed
#' interval [t_first, t_last], using the full-convention 90% band. Because R is
#' linear in t and its SD is convex, a band that excludes zero at both ends
#' excludes it throughout, so the endpoints are sufficient.
rs_temporal_pattern <- function(post, z = stats::qnorm(0.95)) {
  a <- rs_resilience_at(post, post$t_first) %>% transmute(donor_id, key, R_first = R, sd_first = sd_full)
  b <- rs_resilience_at(post, post$t_last) %>% transmute(donor_id, key, R_last = R, sd_last = sd_full)
  post %>% inner_join(a, by = c("donor_id", "key")) %>% inner_join(b, by = c("donor_id", "key")) %>%
    mutate(
      pos_first = R_first - z * sd_first > 0, pos_last = R_last - z * sd_last > 0,
      neg_first = R_first + z * sd_first < 0, neg_last = R_last + z * sd_last < 0,
      slope_z = b1 / sqrt(pev11),
      t_cross = if_else(abs(b1) > 0, -b0 / b1, NA_real_),
      cross_supported = (pos_first & neg_last) | (neg_first & pos_last),
      pattern = case_when(
        pos_first & pos_last ~ "persistent positive",
        neg_first & neg_last ~ "persistent negative",
        cross_supported & b1 > 0 ~ "crosses expected trajectory upward",
        cross_supported & b1 < 0 ~ "crosses expected trajectory downward",
        slope_z > z ~ "increasing relative resilience",
        slope_z < -z ~ "declining relative resilience",
        TRUE ~ "no confident temporal pattern"),
      t_cross_reported = if_else(cross_supported, t_cross, NA_real_),
      cross_years_before_death = RS_TAU_REF - t_cross_reported
    )
}
