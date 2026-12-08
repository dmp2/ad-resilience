"""Section geometry processing and the basic spatial measurements of notebook 11.

Coordinates
-----------
``u``  depth along the provider's column axis (µm; equals ``Depth from pia`` on selected cells)
``v``  lateral position across the column (µm)
``a``  layer-anchored cortical depth: 0 at the pia, canonical positions at the layer
       boundaries, 1 at the L6 | WM boundary, >1 in white matter.  The boundaries are
       evaluated at each point's own lateral position (quadratic in ``v``), so a
       column cut obliquely to the layers is not blurred into its neighbours.

Every density in this module is "cells per mm² of observed section support": the
denominator is the tissue-mask area (see :func:`mtg_merfish.tissue_mask`), never a
convex hull.  Section thickness is not used; the numbers are areal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from sklearn.linear_model import LogisticRegression

from . import mtg_merfish as mm

PIXEL_UM = 20.0
LATERAL_BIN_UM = 100.0
BOUNDARIES = [f"{a}|{b}" for a, b in zip(mm.LAYER_ORDER[:-1], mm.LAYER_ORDER[1:])]   # 5 boundaries
KNOTS = ["pia"] + BOUNDARIES                                                          # 6 knots
RADII_UM = (50.0, 100.0)
DEPTH_EDGES = np.round(np.arange(-0.05, 1.5001, 0.05), 3)
GRID_STEP_UM = 40.0   # tissue-centred lattice = every second 20-µm support pixel


# --------------------------------------------------------------------------- boundary curves
def _quad_design(v: np.ndarray, v0: float) -> np.ndarray:
    s = (v - v0) / 1000.0
    return np.c_[s, s ** 2]


def fit_boundary(u: np.ndarray, v: np.ndarray, upper: np.ndarray, v0: float) -> tuple[np.ndarray, str]:
    """Boundary depth u = c0 + c1 s + c2 s² (s = (v - v0)/mm) separating ``upper`` from the rest.

    Three nested candidates are fitted: a constant (misassignment-minimising threshold),
    a tilted line and a quadratic (class-balanced logistic regression on (u, s[, s²]),
    solved for u).  The simplest candidate is kept unless a more complex one lowers the
    class-balanced misassignment rate by more than 1 percentage point, so a sparse layer
    (e.g. L1 in a low-yield section) cannot bend the curve.
    """
    if upper.sum() < 20 or (~upper).sum() < 20:
        return np.array([np.nan, 0.0, 0.0]), "insufficient"
    lab = (~upper).astype(int)  # 1 = deeper layer

    def balanced_error(coef: np.ndarray) -> float:
        deeper = u > eval_curve(coef, v, v0)
        return 0.5 * (deeper[upper].mean() + (~deeper[~upper]).mean())

    a, bb = np.sort(u[upper]), np.sort(u[~upper])
    cand = np.unique(np.r_[a, bb])
    err = (len(a) - np.searchsorted(a, cand, "right")) / len(a) + np.searchsorted(bb, cand, "left") / len(bb)
    best = (np.array([float(np.median(cand[err == err.min()])), 0.0, 0.0]), "constant")
    best_err = balanced_error(best[0])
    S = _quad_design(v, v0)
    for name, X in (("tilted", np.c_[u / 100.0, S[:, :1]]), ("quadratic", np.c_[u / 100.0, S])):
        try:
            clf = LogisticRegression(C=10.0, max_iter=2000, class_weight="balanced").fit(X, lab)
        except ValueError:
            continue
        w, b = clf.coef_[0], clf.intercept_[0]
        if w[0] <= 0.5:
            continue
        coef = np.zeros(3)
        coef[: len(w)] = np.r_[-b, -w[1:]] * 100.0 / w[0]
        if name == "quadratic" and _bow(coef, v, v0) > MAX_BOW_UM:
            continue
        e = balanced_error(coef)
        if e < best_err - 0.01:
            best, best_err = (coef, name), e
    return best[0], f"{best[1]} (balanced error {best_err:.3f})"


def eval_curve(coef: np.ndarray, v: np.ndarray, v0: float) -> np.ndarray:
    s = (v - v0) / 1000.0
    return coef[0] + coef[1] * s + coef[2] * s ** 2


MAX_BOW_UM = 150.0   # a quadratic may bow at most this much across the observed lateral range


def _bow(coef: np.ndarray, v: np.ndarray, v0: float) -> float:
    s = (v - v0) / 1000.0
    return abs(coef[2]) * (s.max() - s.min()) ** 2 / 4.0


def fit_top_curve(u: np.ndarray, v: np.ndarray, v0: float, lateral_bin: float = LATERAL_BIN_UM
                  ) -> tuple[np.ndarray, pd.DataFrame]:
    """Curve through the shallowest point per lateral bin (robust: 3-MAD trimming).

    Quadratic in the lateral coordinate unless its bow across the observed range exceeds
    ``MAX_BOW_UM``, in which case a tilted line is used (the quadratic then only
    extrapolates noise from a few bins).
    """
    bins = np.floor(v / lateral_bin)
    tops = pd.DataFrame({"v": v, "u": u, "bin": bins}).groupby("bin").agg(v=("v", "mean"), u=("u", "min"))
    tops = tops[pd.DataFrame({"v": v, "bin": bins}).groupby("bin").size() >= 3]
    coef = np.array([np.nan, 0.0, 0.0])
    for degree in (2, 1):
        keep = np.ones(len(tops), bool)
        for _ in range(3):
            if keep.sum() < 4:
                break
            A = np.c_[np.ones(keep.sum()), _quad_design(tops.v.to_numpy()[keep], v0)[:, :degree]]
            beta = np.linalg.lstsq(A, tops.u.to_numpy()[keep], rcond=None)[0]
            coef = np.zeros(3)
            coef[: len(beta)] = beta
            res = tops.u.to_numpy() - eval_curve(coef, tops.v.to_numpy(), v0)
            mad = np.median(np.abs(res[keep] - np.median(res[keep]))) * 1.4826 + 1e-6
            keep = np.abs(res - np.median(res[keep])) < 3 * mad + 20.0
        if degree == 1 or len(tops) < 4 or _bow(coef, tops.v.to_numpy(), v0) <= MAX_BOW_UM:
            break
    tops["kept"] = keep if len(tops) else []
    return coef, tops.reset_index(drop=True)


# --------------------------------------------------------------------------- per section
def _disk_kernel(r_um: float, px: float) -> np.ndarray:
    r = int(np.ceil(r_um / px))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return ((xx ** 2 + yy ** 2) * px ** 2 <= r_um ** 2).astype(float)


def process_section(sec: pd.DataFrame, g: mm.SectionGeometry) -> dict:
    """Tissue support, column coordinates, boundary curves and per-pixel support for one section."""
    xy = sec[["x", "y"]].to_numpy()
    tm = mm.tissue_mask(xy, pixel=PIXEL_UM)
    out = {"tissue": tm, "geometry": g}
    qc = {
        "section": g.section, "donor": g.donor, "n_cells": len(sec),
        "tissue_mm2": tm.area_mm2, "hull_mm2": mm.convex_hull_area_mm2(xy),
        "median_spots": float(sec["n_spots"].median()), "median_genes": float(sec["n_genes"].median()),
        "median_volume_um3": float(sec["volume"].median()),
        "neuron_share": float((sec["cls"] != "NonN").mean()),
        "n_selected": int(sec["selected"].sum()), "has_strip": g.selection_ring is not None,
        "layer_polygons_usable": g.layer_polygons_usable,
    }
    cells = pd.DataFrame(index=sec.index)

    def finish_cover() -> dict:
        # tissue coverage of disks, for edge-corrected local densities (after any mask augmentation)
        return {r: ndimage.convolve(tm.mask.astype(float), _disk_kernel(r, PIXEL_UM), mode="constant")
                * PIXEL_UM ** 2 / 1e6 for r in RADII_UM}

    if g.selection_ring is None:
        out["cover"] = finish_cover()
        cells["in_tissue"] = tm.contains(xy)
        out["qc"], out["cells"], out["pixels"], out["curves"] = qc, cells, None, None
        return out

    u, v = g.column_coords(xy)
    cells["u"], cells["v"] = u, v
    cells["in_strip"] = mm.inside(g.selection_ring, xy)
    strip = mm.polygon_raster(g.selection_ring, tm)
    centres = tm.centres().reshape(tm.mask.shape + (2,))
    su, sv = g.column_coords(centres[strip])
    v0 = float(np.median(sv))

    # boundary curves from the provider's per-cell labels
    sel = sec["selected"].to_numpy()
    lab = sec["layer"].astype(object).to_numpy()
    curves, methods = {}, {}
    for (upper, lower), name in zip(zip(mm.LAYER_ORDER[:-1], mm.LAYER_ORDER[1:]), BOUNDARIES):
        k = sel & np.isin(lab, [upper, lower])
        coef, how = fit_boundary(u[k], v[k], lab[k] == upper, v0)
        if how == "insufficient":
            # one side has < 20 cells (the strip stops at the L6|WM boundary, or L1 is nearly
            # empty): take the edge of the populated layer instead
            if (lab[sel] == lower).sum() < 20 and (lab[sel] == upper).sum() >= 20:
                m = sel & (lab == upper)
                coef, _ = fit_top_curve(-u[m], v[m], v0, lateral_bin=200.0)
                coef, how = -coef, f"deepest {upper} cell (fallback)"
            elif (lab[sel] == lower).sum() >= 20:
                m = sel & (lab == lower)
                coef, _ = fit_top_curve(u[m], v[m], v0, lateral_bin=200.0)
                how = f"shallowest {lower} cell (fallback)"
        curves[name], methods[name] = coef, how
    # pia: the provider's L1 polygon top where usable; otherwise the shallowest selected cell
    # per 200-µm lateral bin (L1 can be too sparse for the cell-derived tissue mask to reach it)
    in_t = tm.mask[strip]
    pia_tissue, _ = fit_top_curve(su[in_t], sv[in_t], v0)
    pia_cells, _ = fit_top_curve(u[sel], v[sel], v0, lateral_bin=200.0)
    pia_poly = None
    if g.layer_polygons_usable:
        l1 = next(r for l, r in g.layer_rings if l == "L1")
        l1px = mm.polygon_raster(l1, tm) & strip
        if l1px.sum() > 20:
            qu, qv = g.column_coords(centres[l1px])
            pia_poly, _ = fit_top_curve(qu, qv, v0)
    curves["pia"] = pia_poly if pia_poly is not None else pia_cells
    methods["pia"] = "L1 polygon top" if pia_poly is not None else "shallowest selected cell"
    at0 = lambda c: float(eval_curve(c, np.array([v0]), v0)[0])  # noqa: E731
    qc["pia_method"] = methods["pia"]
    qc["pia_minus_tissue_top_um"] = at0(curves["pia"]) - at0(pia_tissue)
    qc["pia_minus_top_cell_um"] = at0(curves["pia"]) - at0(pia_cells)
    qc["boundary_methods"] = ";".join(f"{k}:{m}" for k, m in methods.items())
    for name in KNOTS:
        qc[f"knot_{name}_um"] = at0(curves[name])
    qc["cortical_thickness_um"] = qc["knot_L6|WM_um"] - qc["knot_pia_um"]
    qc["boundary_tilt_deg"] = float(np.degrees(np.arctan(np.mean([curves[b][1] for b in BOUNDARIES]) / 1000.0)))

    def knots_at(vv: np.ndarray) -> np.ndarray:
        K = np.stack([eval_curve(curves[n], vv, v0) for n in KNOTS], 1)
        return np.maximum.accumulate(K, axis=1)  # enforce monotone order

    # L1 band (pia .. L1|L2/3) inside the strip is counted as tissue: layer-1 area is anatomical,
    # not "where cells happened to be detected"
    Ks = knots_at(sv)
    band = (su >= Ks[:, 0]) & (su < Ks[:, 1])
    added = band & ~tm.mask[strip]
    aug = tm.mask[strip] | band
    tm.mask[strip] = aug
    qc["l1_band_added_mm2"] = added.sum() * PIXEL_UM ** 2 / 1e6
    cover = finish_cover()
    out["cover"] = cover
    cells["in_tissue"] = tm.contains(xy)
    support = strip & tm.mask
    pc = centres[support]
    pu, pv = g.column_coords(pc)
    qc |= {"strip_mm2": strip.sum() * PIXEL_UM ** 2 / 1e6, "strip_support_mm2": support.sum() * PIXEL_UM ** 2 / 1e6,
           "strip_tissue_share": support.sum() / max(strip.sum(), 1), "v0_um": v0,
           "unselected_inside_strip": g.unselected_inside, "tissue_mm2_with_l1_band": tm.area_mm2}

    Kc = knots_at(v)
    for i, n in enumerate(KNOTS):
        cells[f"k_{n}"] = Kc[:, i]
    Kp = knots_at(pv)
    pix = pd.DataFrame({"x": pc[:, 0], "y": pc[:, 1], "u": pu, "v": pv})
    for i, n in enumerate(KNOTS):
        pix[f"k_{n}"] = Kp[:, i]
    if g.layer_polygons_usable:
        poly_lab = np.full(len(pc), "WM", dtype=object)  # strip support outside every cortical ring = beyond L6
        for l, r in g.layer_rings:
            poly_lab[mm.inside(r, pc)] = l
        # above the pia: support that is shallower than the L1 ring is not cortex
        poly_lab[(poly_lab == "WM") & (pu < Kp[:, 1])] = "above"
        pix["layer_polygon"] = poly_lab
    else:
        pix["layer_polygon"] = None
    for r in RADII_UM:
        ix, iy, ok = tm.index(pc)
        pix[f"cover_r{int(r)}_mm2"] = cover[r][iy, ix]
    out["qc"], out["cells"], out["pixels"], out["curves"] = qc, cells, pix, curves
    return out


def canonical_targets(qc: pd.DataFrame) -> np.ndarray:
    """Median relative position of each boundary (pia = 0, L6|WM = 1) across usable sections."""
    q = qc[qc["has_strip"] & qc["layer_polygons_usable"]]
    rel = np.stack([(q[f"knot_{n}_um"] - q["knot_pia_um"]) / q["cortical_thickness_um"] for n in KNOTS], 1)
    t = np.nanmedian(rel, 0)
    t[0], t[-1] = 0.0, 1.0
    return t


def anchored(u: np.ndarray, K: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Row-wise piecewise-linear map of depth u through knots K (n x 6) onto ``targets``."""
    a = np.empty(len(u))
    thick = K[:, -1] - K[:, 0]
    for j in range(len(targets) - 1):
        lo, hi = K[:, j], K[:, j + 1]
        m = (u >= lo) & (u <= hi)
        span = np.where(hi > lo, hi - lo, 1.0)
        a[m] = targets[j] + (u[m] - lo[m]) / span[m] * (targets[j + 1] - targets[j])
    above, below = u < K[:, 0], u > K[:, -1]
    a[above] = (u[above] - K[above, 0]) / thick[above]
    a[below] = 1.0 + (u[below] - K[below, -1]) / thick[below]
    return a


def layer_of(a: np.ndarray, targets: np.ndarray) -> np.ndarray:
    out = np.full(len(a), "WM", dtype=object)
    out[a < 0] = "above"
    for j, l in enumerate(mm.CORTICAL_LAYERS):
        out[(a >= targets[j]) & (a < targets[j + 1])] = l
    return out


# --------------------------------------------------------------------------- neighbourhoods
def neighbourhoods(sec: pd.DataFrame, res: dict, targets: np.ndarray, groups_of: dict[str, list[str]]
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cell-centred (every cell) and tissue-centred (40-µm lattice over the strip support) local densities.

    Local density = count within r / tissue-covered area of the disk (edge-corrected by the
    tissue mask, not by discarding cells near edges).  Focal cells do not count themselves.
    """
    tm = res["tissue"]
    xy = sec[["x", "y"]].to_numpy()
    sub = sec["subclass"].astype(str).to_numpy()
    cls = sec["cls"].astype(str).to_numpy()
    masks = {}
    for g, members in groups_of.items():
        masks[g] = np.isin(cls, members) | np.isin(sub, members)
    trees = {g: cKDTree(xy[m]) for g, m in masks.items() if m.any()}
    # cell-centred
    cc = pd.DataFrame(index=sec.index)
    ix, iy, ok = tm.index(xy)
    for r in RADII_UM:
        cov = np.full(len(xy), np.nan)
        cov[ok] = res["cover"][r][iy[ok], ix[ok]]
        cc[f"cover_r{int(r)}_mm2"] = cov
        for g, m in masks.items():
            n = trees[g].query_ball_point(xy, r=r, return_length=True).astype(float) if g in trees else np.zeros(len(xy))
            n -= m  # remove self
            cc[f"n_{g}_r{int(r)}"] = n
    # tissue-centred grid inside cortical strip support
    pix = res["pixels"]
    tc = None
    if pix is not None:
        gx = np.round((pix["x"] - tm.origin[0]) / PIXEL_UM).astype(int)
        gy = np.round((pix["y"] - tm.origin[1]) / PIXEL_UM).astype(int)
        keep = (gx % 2 == 0) & (gy % 2 == 0)
        P = pix[keep].copy()
        pts = P[["x", "y"]].to_numpy()
        for r in RADII_UM:
            for g in masks:
                P[f"n_{g}_r{int(r)}"] = (trees[g].query_ball_point(pts, r=r, return_length=True).astype(float)
                                         if g in trees else 0.0)
        tc = P
    return cc, tc


# --------------------------------------------------------------------------- tabulation
def tabulate(cells: pd.DataFrame, pixels: pd.DataFrame, by_cells: list[str], by_pixels: list[str],
             population_cols: list[str]) -> pd.DataFrame:
    """Counts of each population per stratum, with the stratum's support area (mm²)."""
    area = (pixels.groupby(by_pixels, observed=True).size() * PIXEL_UM ** 2 / 1e6).rename("area_mm2")
    frames = []
    for col in population_cols:
        n = cells.groupby(by_cells + [col], observed=True).size().rename("n").reset_index()
        n = n.rename(columns={col: "population"})
        n["level"] = col
        frames.append(n)
    tab = pd.concat(frames, ignore_index=True)
    area = area.reset_index()
    area.columns = by_cells + ["area_mm2"]
    return tab.merge(area, on=by_cells, how="left")
