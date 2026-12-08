"""Donor-level summaries, deviations and neighbourhood contrasts for notebook 11.

These are deliberately simple, transparent estimators for a first look at the tissue:
sums of counts over sums of observed support area, leave-one-donor-out linear
references, and ratios of edge-corrected local densities.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import mtg_merfish as mm

CORTEX = mm.CORTICAL_LAYERS


# --------------------------------------------------------------------------- section QC
def section_flags(qc: pd.DataFrame, layer_counts: pd.DataFrame) -> pd.DataFrame:
    """Per-section usability for tissue-centred measures, with the reason for each exclusion."""
    q = qc.copy()
    ctx = layer_counts[(layer_counts["level"] == "cls") & layer_counts["layer"].isin(CORTEX)]
    dens = ctx.groupby("section").agg(n=("n", "sum"))
    area = ctx.drop_duplicates(["section", "layer"]).groupby("section")["area_mm2"].sum()
    dens["cortex_cells_per_mm2"] = dens["n"] / area
    q = q.merge(dens["cortex_cells_per_mm2"], left_on="section", right_index=True, how="left")
    med = q["cortex_cells_per_mm2"].median()
    reasons = []
    for _, r in q.iterrows():
        why = []
        if not r["has_strip"]:
            why.append("no provider column geometry")
        if r["tissue_mm2"] < 5 or r["median_volume_um3"] < 700:
            why.append("fragment / anomalous segmentation")
        if np.isfinite(r["cortex_cells_per_mm2"]) and r["cortex_cells_per_mm2"] < 0.6 * med:
            why.append("cortical detection < 0.6 x median")
        reasons.append("; ".join(why))
    q["exclusion"] = reasons
    q["usable_tissue"] = q["exclusion"] == ""
    return q


# --------------------------------------------------------------------------- densities
def complete_counts(counts: pd.DataFrame, level: str, strata: list[str], populations=None) -> pd.DataFrame:
    """Counts for every (stratum, population) combination at ``level`` (missing = 0), with area."""
    c = counts[counts["level"] == level]
    pops = populations if populations is not None else sorted(c["population"].unique())
    areas = c.drop_duplicates(strata)[strata + ["area_mm2"]]
    grid = areas.merge(pd.DataFrame({"population": pops}), how="cross")
    out = grid.merge(c[strata + ["population", "n"]], on=strata + ["population"], how="left")
    out["n"] = out["n"].fillna(0)
    return out


def pooled_density(counts: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Sum of counts / sum of support area within ``by`` (area counted once per stratum)."""
    n = counts.groupby(by + ["population"], observed=True)["n"].sum()
    area_keys = [k for k in by if k != "population"]
    a = counts.drop_duplicates(["section"] + [k for k in area_keys if k not in ("section", "donor")]) \
        .groupby(area_keys)["area_mm2"].sum()
    out = n.reset_index().merge(a.rename("area_mm2").reset_index(), on=area_keys)
    out["density"] = out["n"] / out["area_mm2"]
    return out


# --------------------------------------------------------------------------- deviations
def loo_reference(donor_values: pd.DataFrame, value: str, covariate: str, group: list[str],
                  log: bool = True, eps: float = 0.5) -> pd.DataFrame:
    """D = observed - E[observed | covariate], leave-one-donor-out OLS within each group.

    On the log scale (default) D is a log ratio: exp(D) - 1 is the fractional departure
    from what donors with the same progression score show.  ``eps`` (cells / mm²) keeps
    empty strata finite.  Physical values are kept beside the deviation.
    """
    rows = []
    for key, g in donor_values.groupby(group, observed=True):
        y = np.log(g[value].to_numpy() + eps) if log else g[value].to_numpy()
        x = g[covariate].to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        for i in np.flatnonzero(ok):
            tr = ok.copy()
            tr[i] = False
            if tr.sum() < 5:
                continue
            A = np.c_[np.ones(tr.sum()), x[tr]]
            beta, *_ = np.linalg.lstsq(A, y[tr], rcond=None)
            resid_sd = np.std(y[tr] - A @ beta, ddof=2)
            e = beta[0] + beta[1] * x[i]
            row = dict(zip(group, key if isinstance(key, tuple) else (key,)))
            row |= {"donor_id": g["donor_id"].iloc[i], "observed": g[value].iloc[i], "expected_log": e,
                    "expected": np.exp(e) - eps if log else e, "D": y[i] - e, "D_sd": (y[i] - e) / resid_sd,
                    "slope_per_ps": beta[1], "resid_sd": resid_sd}
            rows.append(row)
    return pd.DataFrame(rows)


def deviation_pattern(dev: pd.DataFrame, layers=CORTEX, value="D_sd") -> pd.DataFrame:
    """Per donor x population: broad (mean over layers) and laminar (spread around it) components."""
    d = dev[dev["layer"].isin(layers)]
    g = d.groupby(["donor_id", "population"])[value]
    out = pd.DataFrame({"broad": g.mean(), "laminar_range": g.max() - g.min(),
                        "most_negative_layer": d.loc[g.idxmin().values].set_index(["donor_id", "population"])["layer"],
                        "most_negative": g.min()})
    return out.reset_index()


# --------------------------------------------------------------------------- neighbourhoods
def local_density(df: pd.DataFrame, group: str, r: int = 100) -> pd.Series:
    cov = df[f"cover_r{r}_mm2"]
    return df[f"n_{group}_r{r}"] / cov.where(cov > 0.25 * np.pi * (r / 1000) ** 2)


def depleted_fraction(points: pd.DataFrame, group: str, ref: pd.Series, frac: float = 0.5, r: int = 100,
                      layer_col: str = "layer_fit") -> pd.DataFrame:
    """Share of tissue lattice points whose local density of ``group`` is < frac x reference(layer).

    ``ref`` maps layer -> reference local density (e.g. pooled median over all sections).
    Under a homogeneous Poisson process at the reference rate the expected share is small
    but not zero (r = 100 µm, 450 Exc/mm²: P(N <= 7 | 14.1) ~ 0.03).
    """
    p = points[points[layer_col].isin(ref.index)].copy()
    p["dens"] = local_density(p, group, r)
    p["low"] = p["dens"] < frac * p[layer_col].map(ref)
    return p.groupby(["section", layer_col], observed=True).agg(points=("low", "size"), depleted=("low", "mean")) \
        .reset_index()


def cell_vs_tissue(cells: pd.DataFrame, points: pd.DataFrame, focal: str, target: str, r: int = 100,
                   layer_col: str = "layer_fit", focal_col: str = "cls") -> pd.DataFrame:
    """Mean local density of ``target`` around ``focal`` cells vs over tissue lattice points.

    Same section, same layer, same radius and edge correction.  ratio = 1 when focal cells
    sit in ordinary tissue for that layer; > 1 when they sit where ``target`` cells are
    denser than the layer's tissue average (co-location), < 1 when sparser.
    """
    c = cells[(cells[focal_col].astype(str) == focal) & cells[layer_col].isin(CORTEX)].copy()
    c["dens"] = local_density(c, target, r)
    p = points[points[layer_col].isin(CORTEX)].copy()
    p["dens"] = local_density(p, target, r)
    cc = c.groupby(["section", layer_col], observed=True)["dens"].agg(cell_centred="mean", n_focal="size")
    tc = p.groupby(["section", layer_col], observed=True)["dens"].agg(tissue_centred="mean", n_points="size")
    out = cc.join(tc, how="inner").reset_index()
    out["ratio"] = out["cell_centred"] / out["tissue_centred"]
    out["focal"], out["target"], out["radius_um"] = focal, target, r
    return out


# --------------------------------------------------------------------------- repeated sections
def variance_partition(values: pd.DataFrame, value: str, by: str = "measure") -> pd.DataFrame:
    """One-way random-effects partition (donor) of a section-level measure, per measure.

    Returns between-donor and within-donor (section) SD and the intraclass correlation,
    using donors with >= 2 sections for the within component (ANOVA estimator).
    """
    rows = []
    for m, g in values.groupby(by):
        g = g.dropna(subset=[value])
        k = g.groupby("donor_id")[value].agg(["mean", "var", "size"])
        rep = k[k["size"] >= 2]
        if len(rep) < 3:
            continue
        within = np.average(rep["var"], weights=rep["size"] - 1)
        n0 = k["size"].mean()
        between = max(np.var(k["mean"], ddof=1) - within / n0, 0.0)
        rows.append({by: m, "donors": len(k), "donors_repeated": len(rep), "sd_between": np.sqrt(between),
                     "sd_within": np.sqrt(within), "icc": between / (between + within) if between + within > 0 else np.nan,
                     "mean": g[value].mean()})
    return pd.DataFrame(rows)
