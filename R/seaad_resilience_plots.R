# ---------------------------------------------------------------------------
# Figure design system and donor-trajectory plotting for notebook 06
# (06s supplement, 06 main report, 06g donor gallery).
#
# The design system is shared with notebooks 04/05 (font, inks, theme, point
# glyph, ADNC ramp, validated diverging pair). `rs_traj_plot()` draws observed
# visits, the cohort-expected trajectory conditional on terminal pathology, the
# donor's fitted trajectory with its latent-trajectory band, and clinical event
# landmarks. It computes nothing new: every quantity comes from the fitted
# reference object and R/seaad_resilience_temporal.R.
#
# Callers must define FIG_DIR before calling save_figure() without `dir`.
# ---------------------------------------------------------------------------

suppressPackageStartupMessages({
  library(ggplot2)
  library(cowplot)
  library(dplyr)
  library(tidyr)
  library(purrr)
  library(stringr)
  library(scales)
})


# --- figure design system ---------------------------------------------------
# Shared with notebooks 04/05: font, inks, theme, point glyph, ADNC ramp, diverging pair and
# export path. The diverging pair is notebook 05's validated blue / warm grey / orange-red;
# here blue always reads "more preserved than expected" and orange "less preserved".
FIG_FONT <- "Arial"
FIG_WIDTH_MM <- 180
INK   <- "#0b0b0b"
INK2  <- "#52514e"
MUTED <- "#8a8984"
GRID  <- "#ebeae6"
OUTLINE <- "#2b2b29"
MISSING <- "#bdbcb6"
DIV_POS <- "#1c5cab"; DIV_MID <- "#f4f3ef"; DIV_NEG <- "#c2410c"
ADNC_LEVELS <- c("Not AD", "Low", "Intermediate", "High")
PAL_ADNC <- setNames(c("#86b6ef", "#3987e5", "#1c5cab", "#0d366b"), ADNC_LEVELS)
CAT_LEVELS <- c("resilient", "as expected", "uncertain", "vulnerable")
PAL_CAT <- c(resilient = DIV_POS, `as expected` = "#d9d7d0", uncertain = "#f1efe9", vulnerable = DIV_NEG)
DOM_LABEL <- c(mem = "Memory", exf = "Executive", lan = "Language", vsp = "Visuospatial")

theme_fig <- function(base_size = 8) {
  theme_classic(base_size = base_size, base_family = FIG_FONT) +
    theme(
      text = element_text(colour = INK),
      axis.text = element_text(colour = INK2, size = rel(0.9)),
      axis.title = element_text(colour = INK, size = rel(0.95)),
      axis.line = element_line(colour = MUTED, linewidth = 0.3),
      axis.ticks = element_line(colour = MUTED, linewidth = 0.3),
      panel.grid.major.y = element_line(colour = GRID, linewidth = 0.3),
      plot.title = element_text(face = "bold", size = rel(1.05), margin = margin(b = 2)),
      plot.subtitle = element_text(colour = INK2, size = rel(0.85), margin = margin(b = 4), lineheight = 1.1),
      plot.caption = element_text(colour = MUTED, size = rel(0.8), hjust = 0),
      strip.background = element_blank(),
      strip.text = element_text(face = "bold", hjust = 0, size = rel(0.95)),
      legend.title = element_text(size = rel(0.9), colour = INK, margin = margin(r = 12)),
      legend.text = element_text(size = rel(0.85), colour = INK2),
      legend.key.size = unit(3.2, "mm"),
      legend.key.spacing.x = unit(2.5, "mm"),
      legend.title.position = "left",
      legend.background = element_blank(),
      plot.margin = margin(8, 8, 6, 8),
      plot.background = element_rect(fill = "white", colour = NA)
    )
}
theme_set(theme_fig())
point_args <- list(shape = 21, size = 1.9, stroke = 0.2, colour = OUTLINE, alpha = 0.9)
adnc_fill <- function(...) scale_fill_manual(values = PAL_ADNC, name = "ADNC", drop = FALSE, ...)
cat_fill  <- function(name = "Classification", ...) scale_fill_manual(values = PAL_CAT, name = name, drop = FALSE, ...)
no_legend <- theme(legend.position = "none")
heat_theme <- theme(axis.line = element_blank(), axis.ticks = element_blank(),
                    panel.grid.major.y = element_blank())
shared_legend <- function(p, position = "top") {
  cowplot::get_legend(p + theme(legend.position = position, legend.justification = "center",
                                legend.box.margin = margin(0, 0, 0, 0)))
}
compose <- function(..., labels = "AUTO", label_size = 10, align = "hv", axis = "tblr") {
  plot_grid(..., labels = labels, label_size = label_size, label_fontfamily = FIG_FONT,
            label_fontface = "bold", align = align, axis = axis)
}
save_figure <- function(plot, name, height_mm, width_mm = FIG_WIDTH_MM, dir = FIG_DIR) {
  plot <- ggdraw(plot) + theme(plot.background = element_rect(fill = "white", colour = NA))
  base <- file.path(dir, name)
  ggsave(paste0(base, ".pdf"), plot, width = width_mm, height = height_mm, units = "mm", device = cairo_pdf)
  ggsave(paste0(base, ".png"), plot, width = width_mm, height = height_mm, units = "mm",
         dpi = 400, device = ragg::agg_png, bg = "white")
  paste0(base, ".png")
}
fmt_ci <- function(est, lo, hi, digits = 2) sprintf(paste0("%.", digits, "f [%.", digits, "f, %.", digits, "f]"), est, lo, hi)
fmt_pm <- function(est, lo, hi, digits = 2) sprintf(paste0("%+.", digits, "f [%+.", digits, "f, %+.", digits, "f]"), est, lo, hi)
fmt_p <- function(p) map_chr(p, ~ if (is.na(.x)) "–" else if (.x < 0.001) "< 0.001" else sprintf("%.3f", .x))
scor <- function(a, b) { ok <- !is.na(a) & !is.na(b); if (sum(ok) < 5) NA_real_ else cor(a[ok], b[ok], method = "spearman") }
qr <- function(x, d = 0) sprintf(paste0("%.", d, "f [%.", d, "f–%.", d, "f]"),
                                 median(x, na.rm = TRUE), quantile(x, .25, na.rm = TRUE), quantile(x, .75, na.rm = TRUE))


PAL_DEM <- c(`no dementia documented` = "#d9d7d0", `dementia, diagnosis age recorded` = "#3a3a37",
             `dementia, diagnosis age missing` = "#eb6834")
EV_SHAPE <- c(onset = 2, diagnosis = 18, `last CASI` = 3)
EV_COL <- c(onset = INK, diagnosis = "#c2410c", `last CASI` = INK2)
PAL_TRAJ <- c(`better than expected` = DIV_POS, `worse than expected` = DIV_NEG, `selective` = "#7a5aa6",
              `Tier B` = "#7a5aa6", `Tier C` = "#1baf7a", `A+` = DIV_POS, `A−` = DIV_NEG, donor = "#3a3a37")

#' Uncertainty convention of the trajectory band, in one sentence (used in captions).
RS_TRAJ_BAND_TXT <- paste(
  "pointwise 90% interval of the donor's latent (noise-free) trajectory, from the posterior of its random intercept and slope",
  "with the fitted population parameters (fixed effects, G, sigma^2) treated as known; not a simultaneous band, it omits the",
  "estimation uncertainty of those parameters, and a single new observed score would scatter more widely by the residual SD")

#' Drawn key for the trajectory figures: every graphical element named once.
rs_traj_key <- function(text_size = 2.25) {
  col <- "#3a3a37"; g <- 0.38; lab <- function(x, y, l, ...) annotate("text", x = x, y = y, label = l, hjust = 0, size = text_size,
                                                                   colour = INK2, family = FIG_FONT, ...)
  ev <- tibble::tibble(x = c(7.45, 8.35, 9.4), lab = c("onset", "diagnosis", "last CASI"),
                       lt = c("13", "solid", "42"), cl = c(INK, "#c2410c", INK2))
  ggplot() +
    # row 3: observations, band, reference time
    annotate("point", x = 0.18, y = 3, shape = 21, size = 1.6, stroke = 0.2, fill = col, colour = OUTLINE) + lab(0.4, 3, "observed visit") +
    annotate("rect", xmin = 2.0, xmax = 2.0 + g, ymin = 2.78, ymax = 3.22, fill = col, alpha = 0.18) +
    lab(2.0 + g + 0.08, 3, "pointwise 90% interval of the fitted trajectory") +
    annotate("segment", x = 5.6 + g / 2, xend = 5.6 + g / 2, y = 2.7, yend = 3.3, colour = GRID, linewidth = 2) +
    lab(5.6 + g + 0.08, 3, "3-year reference") +
    # row 2: the donor's fitted trajectory
    annotate("segment", x = 0, xend = g, y = 2, yend = 2, colour = col, linewidth = 0.65) +
    lab(g + 0.08, 2, "fitted individual trajectory, within the visit span") +
    annotate("segment", x = 4.0, xend = 4.0 + g, y = 2, yend = 2, colour = col, linewidth = 0.5, linetype = "11") +
    lab(4.0 + g + 0.08, 2, "fitted, extrapolated beyond the last visit") +
    # row 1: the cohort expectation
    annotate("segment", x = 0, xend = g, y = 1, yend = 1, colour = MUTED, linewidth = 0.45, linetype = "22") +
    lab(g + 0.08, 1, "cohort-expected cognitive trajectory conditional on terminal pathology") +
    # clinical events
    annotate("text", x = 7.45, y = 3, label = "clinical events", hjust = 0, size = text_size, colour = INK, family = FIG_FONT, fontface = "bold") +
    geom_segment(data = ev, aes(x = x, xend = x, y = 0.75, yend = 2.35, linetype = lt, colour = cl), linewidth = 0.35) +
    geom_text(data = ev, aes(x = x + 0.08, y = 1.55, label = lab), hjust = 0, size = text_size, colour = INK2, family = FIG_FONT) +
    scale_linetype_identity() + scale_colour_identity() +
    coord_cartesian(xlim = c(0, 10.4), ylim = c(0.6, 3.4), clip = "off", expand = FALSE) +
    theme_void() + theme(plot.margin = margin(2, 8, 2, 8))
}

#' Donor trajectories: rows = donors, columns = domains.
#'
#' `ctx` is a list with: fit (reference object), post (rs_ranef_posterior rows
#' for that fit), donors (donor table rows incl. the fit's terms), visits
#' (rs_visits rows), clin (per-donor clinical view: onset_tau, dx_tau,
#' last_casi_tau, dementia_timing) and reg (registry rows: donor_id, age, braak,
#' adnc, late, arteriolo, lbd, CPS_Global, CPS_Global_pTau, CPS_Global_ABeta, casi,
#' global_casi_terminal__z). `grp` names each donor's colour group (a name in
#' PAL_TRAJ). The band is RS_TRAJ_BAND_TXT.
#'
#' layout = "right": one ggplot, donor annotation in a strip at the right of each row
#'   (supplement figures). layout = "top": a composite with a drawn key and a compact
#'   two-line annotation above each donor's row, leaving the full width to the
#'   trajectories (main report, donor gallery).
rs_traj_plot <- function(ids, grp, ctx, title, domains = RS_DOMAINS$key, strip_size = 0.68,
                         subtitle = paste("points = visits; solid = donor trajectory over observed visits, dotted = beyond the last visit;",
                                          "band = pointwise 90% interval of the latent trajectory;\ndashed grey = cohort-expected trajectory conditional on",
                                          "terminal Global pTau PS (M2); grey band = 3-year reference"),
                         layout = c("right", "top")) {
  layout <- match.arg(layout)
  z90 <- stats::qnorm(0.95)
  f3 <- ctx$fit
  curves <- map_dfr(ids, function(id) map_dfr(domains, function(k) {
    v <- ctx$visits %>% filter(donor_id == id, key == k)
    grid <- tibble(donor_id = id, tau = seq(min(v$tau), 0, by = 0.25))
    gg <- grid %>% bind_cols(rs_prepare_donors(f3, ctx$donors %>% filter(donor_id == id)) %>%
                               select(all_of(names(f3$center))) %>% slice(rep(1, nrow(grid))))
    des <- rs_visit_design(gg, f3$terms, f3$center, f3$time_quadratic, f3$slope_terms %||% f3$terms)
    pr <- rs_resilience_at(ctx$post %>% filter(donor_id == id, key == k), des$t)
    fx <- drop(des$X %*% f3[[paste0("lmm_", k)]]$beta)
    tibble(donor_id = id, key = k, ybd = -grid$tau, expected = fx, fitted = fx + pr$R,
           lo = fx + pr$R - z90 * pr$sd_cond, hi = fx + pr$R + z90 * pr$sd_cond,
           observed_span = grid$tau <= max(v$tau) + 1e-9)
  }))
  pts <- ctx$visits %>% filter(donor_id %in% ids, key %in% domains)
  info <- ctx$reg %>% filter(donor_id %in% ids) %>%
    left_join(ctx$clin %>% select(donor_id, onset_tau, dx_tau, dementia_timing), by = "donor_id") %>%
    mutate(dem = case_when(dementia_timing == "no dementia documented" ~ "no dementia documented",
                           is.na(dx_tau) ~ "dementia (diagnosis age missing)",
                           TRUE ~ sprintf("dementia dx at %d (%d y before death)", age + as.integer(dx_tau), as.integer(-dx_tau))),
           ons = if_else(is.na(onset_tau), "", sprintf("; onset %d", age + as.integer(onset_tau))))
  info$copath <- map_chr(seq_len(nrow(info)), function(i) paste(c(
    if (info$late[i] %in% c("LATE Stage 2", "LATE Stage 3")) "LATE-NC 2–3", if (info$arteriolo[i] == "Severe") "severe arteriolosclerosis",
    if (info$lbd[i] %in% c("Limbic (Transitional)", "Neocortical (Diffuse)")) "limbic/neocortical LBD"), collapse = ", "))
  gps <- if ("CPS_Global" %in% names(info)) sprintf("Global PS %.2f · ", info$CPS_Global) else ""
  info <- info %>% mutate(
    strip = sprintf("%s · %s\ndied %d · %s%s\n%sGlobal pTau PS %.2f, Aβ PS %.2f · Braak %s · ADNC %s%s\nlast CASI %d (z %+.1f)",
                    donor_id, grp[donor_id], as.integer(age), dem, ons, gps, CPS_Global_pTau, CPS_Global_ABeta,
                    str_remove(braak, "Braak "), adnc, if_else(copath == "", "", paste0(" · ", copath)),
                    as.integer(casi), global_casi_terminal__z),
    top = sprintf("%s · %s · died %d · %s%s · last CASI %d (CASI resilience z %+.1f)\n%sGlobal pTau PS %.2f · Global Aβ PS %.2f · Braak %s · ADNC %s · co-pathology: %s",
                  donor_id, grp[donor_id], as.integer(age), dem, ons, as.integer(casi), global_casi_terminal__z,
                  gps, CPS_Global_pTau, CPS_Global_ABeta, str_remove(braak, "Braak "), adnc, if_else(copath == "", "none of the M3 terms", copath)))
  lev <- info$strip[match(ids, info$donor_id)]
  prep <- function(x) x %>% left_join(info %>% select(donor_id, strip), by = "donor_id") %>%
    mutate(strip = factor(strip, levels = lev), Domain = factor(DOM_LABEL[key], levels = DOM_LABEL[domains]), grp = grp[donor_id])
  marks <- ctx$clin %>% filter(donor_id %in% ids) %>% select(donor_id, onset = onset_tau, diagnosis = dx_tau, `last CASI` = last_casi_tau) %>%
    pivot_longer(-donor_id, names_to = "event", values_to = "tau") %>% filter(!is.na(tau)) %>%
    mutate(ybd = -tau, event = factor(event, levels = names(EV_COL))) %>% tidyr::crossing(key = domains)
  cu <- prep(curves)
  layers <- function(cu, mk, pt) list(
    geom_vline(xintercept = RS_TAU_REF, colour = GRID, linewidth = 2),
    geom_vline(data = mk, aes(xintercept = ybd, linetype = event, colour = event), linewidth = 0.35),
    geom_ribbon(data = cu, aes(ybd, ymin = lo, ymax = hi, fill = grp), alpha = 0.18),
    geom_line(data = cu, aes(ybd, expected), colour = MUTED, linewidth = 0.45, linetype = "22"),
    geom_line(data = cu %>% filter(observed_span), aes(ybd, fitted, colour = grp), linewidth = 0.65),
    geom_line(data = cu %>% filter(ybd <= min(ybd[observed_span]) + 1e-9, .by = c(donor_id, key)), aes(ybd, fitted, colour = grp),
              linewidth = 0.5, linetype = "11"),
    geom_point(data = pt, aes(-tau, score, fill = grp), shape = 21, size = 1.2, stroke = 0.15, colour = OUTLINE),
    scale_colour_manual(values = c(PAL_TRAJ, EV_COL), breaks = names(EV_COL), name = "Clinical event"),
    scale_fill_manual(values = PAL_TRAJ, guide = "none"),
    scale_linetype_manual(values = c(onset = "13", diagnosis = "solid", `last CASI` = "42"), name = "Clinical event"))
  if (layout == "right") {
    return(ggplot() + layers(cu, prep(marks), prep(pts)) +
      scale_x_reverse(breaks = seq(0, 24, 6)) +
      facet_grid(strip ~ Domain) +
      labs(x = "Years before death", y = "Harmonized domain score", title = title, subtitle = subtitle) +
      theme(strip.text.y = element_text(angle = 0, hjust = 0, face = "plain", size = rel(strip_size), lineheight = 1.05),
            legend.position = "top", panel.spacing = unit(2, "mm")))
  }
  xmax <- max(cu$ybd, -pts$tau, na.rm = TRUE)
  rows <- map(seq_along(ids), function(i) {
    id <- ids[i]; last <- i == length(ids)
    ggplot() + layers(cu %>% filter(donor_id == id), prep(marks) %>% filter(donor_id == id), prep(pts) %>% filter(donor_id == id)) +
      scale_x_reverse(breaks = seq(0, 24, 3), limits = c(xmax + 0.3, -0.3), expand = expansion(0)) +
      facet_wrap(~ Domain, nrow = 1) +
      labs(x = if (last) "Years before death" else NULL, y = "Domain score", subtitle = info$top[info$donor_id == id]) +
      theme(legend.position = "none", panel.spacing = unit(3, "mm"),
            plot.subtitle = element_text(colour = INK, lineheight = 1.15, hjust = 0, size = rel(strip_size + 0.2), margin = margin(b = 3)),
            axis.title.x = if (last) element_text() else element_blank(),
            plot.margin = margin(4, 8, if (last) 4 else 1, 8))
  })
  head <- if (is.null(title)) NULL else ggdraw() + draw_label(title, fontfamily = FIG_FONT, fontface = "bold", size = 8.4, x = 0.01, hjust = 0)
  parts <- c(if (!is.null(head)) list(head), list(rs_traj_key()), rows)
  hts <- c(if (!is.null(head)) 0.09, 0.27, rep(1, length(ids)))
  hts[length(hts)] <- hts[length(hts)] + 0.12
  plot_grid(plotlist = parts, ncol = 1, rel_heights = hts, align = "v", axis = "lr")
}
