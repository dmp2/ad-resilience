"""Molecular observations of the MTG MERFISH release (Notebook 11 extension, 2026-12-08).

What the local object holds, per cell: spot counts of 180 features = 140 biological genes and 40 blank (non-targeting)
barcodes; their sum is ``Number of spots`` (blanks included). ``Genes detected`` tracks the spot total, not
the number of distinct genes. No unassigned transcripts are kept in the object (they exist only in the native
per-section transcript tables; see :mod:`spatial.native`).

Quantities are kept apart, never merged into one score:

* cell count and areal density (cells per mm² of observed support; :mod:`spatial.measures`),
* spots per detected cell (gene-assigned spots, blanks separate),
* relative composition (a gene's share of a cell's or a population's gene spots),
* assigned spots per mm² of support = density x mean spots per cell (an identity when the cells and the
  support are the same, which is how :func:`decompose` builds it).

None of these is absolute expression, population size or cell morphology.
"""
from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import ndimage

from .mtg_merfish import MTG_H5AD, PROJECT, gene_names

GMT_DIR = PROJECT / "data/derivatives/sea-ad/omics_state/msigdb"
GMT_FILES = ("h.all.v2025.1.Hs.symbols.gmt", "c5.go.bp.v2025.1.Hs.symbols.gmt")
PROGRAMME_PANEL = PROJECT / "data/derivatives/sea-ad/cellular_specialization/supertype_programme_panel.csv"
GLIAL_SIGNATURES = PROJECT / "data/derivatives/sea-ad/omics_state/signature_genes.csv"

#: broad GO processes used only to describe what the panel can speak to (not scored)
DESCRIPTIVE_SETS = {
    "synaptic signaling": "GOBP_SYNAPTIC_SIGNALING",
    "synapse organization": "GOBP_SYNAPSE_ORGANIZATION",
    "regulation of membrane potential": "GOBP_REGULATION_OF_MEMBRANE_POTENTIAL",
    "calcium ion transmembrane transport": "GOBP_CALCIUM_ION_TRANSMEMBRANE_TRANSPORT",
    "cell-cell adhesion (plasma membrane molecules)": "GOBP_CELL_CELL_ADHESION_VIA_PLASMA_MEMBRANE_ADHESION_MOLECULES",
    "gliogenesis": "GOBP_GLIOGENESIS",
    "vasculature development": "GOBP_VASCULATURE_DEVELOPMENT",
    "lysosomal transport": "GOBP_LYSOSOMAL_TRANSPORT",
    "lipid metabolic process": "GOBP_LIPID_METABOLIC_PROCESS",
    "cellular response to stress": "GOBP_CELLULAR_RESPONSE_TO_STRESS",
    "response to topologically incorrect protein": "GOBP_RESPONSE_TO_TOPOLOGICALLY_INCORRECT_PROTEIN",
}


# --------------------------------------------------------------------------- features
def feature_table(path: Path = MTG_H5AD) -> pd.DataFrame:
    names = gene_names(path)
    kind = np.where(np.char.startswith(names.astype(str), "Blank"), "blank", "gene")
    return pd.DataFrame({"feature": names, "kind": kind, "column": np.arange(len(names))})


def read_matrix(rows: np.ndarray, path: Path = MTG_H5AD, chunk: int = 200_000,
                columns: np.ndarray | None = None) -> np.ndarray:
    """Counts (float32) of the given h5ad rows, reading the dense gzip matrix once in chunks."""
    rows = np.sort(np.asarray(rows))
    with h5py.File(path, "r") as f:
        X = f["X"]
        ncol = X.shape[1] if columns is None else len(columns)
        out = np.empty((len(rows), ncol), np.float32)
        pos = 0
        for lo in range(0, X.shape[0], chunk):
            hi = min(lo + chunk, X.shape[0])
            sel = rows[(rows >= lo) & (rows < hi)]
            if not len(sel):
                continue
            block = X[lo:hi]
            block = block[sel - lo]
            out[pos:pos + len(sel)] = block if columns is None else block[:, columns]
            pos += len(sel)
    return out


# --------------------------------------------------------------------------- programme coverage
def read_gmt(files=GMT_FILES) -> dict[str, list[str]]:
    sets: dict[str, list[str]] = {}
    for g in files:
        for line in (GMT_DIR / g).read_text().splitlines():
            parts = line.split("\t")
            sets[parts[0]] = parts[2:]
    return sets


def programme_sets() -> pd.DataFrame:
    """The gene programmes of notebooks 07-10 (and the glial states of NB05/07) with their members."""
    gmt = read_gmt()
    rows = []
    for r in pd.read_csv(PROGRAMME_PANEL).itertuples():
        for g in gmt[r.msigdb_set]:
            rows.append({"programme": r.pathway, "source": r.msigdb_set, "system": r.system, "origin": r.origin,
                         "gene": g})
    sig = pd.read_csv(GLIAL_SIGNATURES)
    for name, g in sig.groupby("signature_name"):
        for gene in g["gene_symbol"]:
            rows.append({"programme": name, "source": name, "system": "glial state / identity",
                         "origin": "notebook 05/07 glial signatures", "gene": gene})
    for label, name in DESCRIPTIVE_SETS.items():
        for g in gmt[name]:
            rows.append({"programme": label, "source": name, "system": "descriptive (not scored)",
                         "origin": "panel description", "gene": g})
    return pd.DataFrame(rows)


def programme_coverage(panel_genes, sets: pd.DataFrame | None = None) -> pd.DataFrame:
    sets = programme_sets() if sets is None else sets
    panel = set(panel_genes)
    g = sets.groupby(["programme", "source", "system", "origin"])["gene"]
    out = g.agg(n_genes=lambda s: s.nunique(),
                n_on_panel=lambda s: len(set(s) & panel),
                genes_on_panel=lambda s: ", ".join(sorted(set(s) & panel))).reset_index()
    out["share_on_panel"] = out["n_on_panel"] / out["n_genes"]
    return out


# --------------------------------------------------------------------------- specificity
def group_means(X: np.ndarray, labels: np.ndarray, features: list[str]) -> pd.DataFrame:
    """Mean spots per cell of every feature within each label."""
    lab = pd.Categorical(labels)
    S = np.zeros((len(lab.categories), X.shape[1]))
    np.add.at(S, lab.codes, X)
    n = np.bincount(lab.codes, minlength=len(lab.categories))
    return pd.DataFrame(S / n[:, None], index=lab.categories, columns=features)


def tau(means: pd.DataFrame) -> pd.Series:
    """Tissue-specificity index (Yanai 2005) over groups: 0 = uniform, 1 = one group only."""
    m = means.to_numpy()
    mx = m.max(0)
    t = np.where(mx > 0, (1 - m / np.where(mx > 0, mx, 1)).sum(0) / (m.shape[0] - 1), np.nan)
    return pd.Series(t, index=means.columns)


# --------------------------------------------------------------------------- decomposition
def decompose(n_cells: pd.Series, spots: pd.Series, area_mm2: pd.Series) -> pd.DataFrame:
    """Assigned spots per mm² = cells per mm² x spots per cell, on one support (log10 terms add exactly)."""
    density = n_cells / area_mm2
    per_cell = spots / n_cells.where(n_cells > 0)
    per_area = spots / area_mm2
    out = pd.DataFrame({"n_cells": n_cells, "spots": spots, "area_mm2": area_mm2, "cells_per_mm2": density,
                        "spots_per_cell": per_cell, "spots_per_mm2": per_area})
    with np.errstate(divide="ignore"):
        out["log10_density"] = np.log10(density)
        out["log10_per_cell"] = np.log10(per_cell)
        out["log10_per_area"] = np.log10(per_area)
    return out


# --------------------------------------------------------------------------- smoothed fields
def support_grid(xy: np.ndarray, pixel: float = 20.0, margin: float = 300.0):
    lo = xy.min(0) - margin
    hi = xy.max(0) + margin
    shape = (int(np.ceil((hi[1] - lo[1]) / pixel)) + 1, int(np.ceil((hi[0] - lo[0]) / pixel)) + 1)
    return lo, shape


def binned(xy: np.ndarray, w: np.ndarray, origin, shape, pixel: float) -> np.ndarray:
    ix = np.round((xy[:, 0] - origin[0]) / pixel).astype(int)
    iy = np.round((xy[:, 1] - origin[1]) / pixel).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < shape[1]) & (iy < shape[0])
    g = np.zeros(shape)
    np.add.at(g, (iy[ok], ix[ok]), w[ok])
    return g


def smoothed_field(grid: np.ndarray, support: np.ndarray, sigma_um: float, pixel: float = 20.0,
                   min_support: float = 0.3) -> np.ndarray:
    """Gaussian-kernel density per mm² of *observed support*: smoothed counts / smoothed support area.

    Normalizing by the smoothed support (not the kernel area) keeps densities unbiased at tissue edges and
    holes; pixels whose kernel sees < ``min_support`` support, or outside the support, are NaN.
    """
    s = sigma_um / pixel
    num = ndimage.gaussian_filter(grid, s, mode="constant")
    den = ndimage.gaussian_filter(support.astype(float), s, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        f = num / den / (pixel ** 2 / 1e6)
    f[(den < min_support) | ~support] = np.nan
    return f


def column_raster(pixels: pd.DataFrame, section: str, pixel: float = 20.0, margin: float = 300.0):
    """Column support raster of one section from ``strip_support_pixels.parquet``.

    Returns (origin, shape, support mask, layer-anchored depth per pixel; NaN off support). The grid is the
    20-µm support lattice padded by ``margin`` so that kernels see the support edge.
    """
    p = pixels[pixels["section"] == section]
    origin = np.array([p["x"].min() - margin, p["y"].min() - margin])
    shape = (int((p["y"].max() - p["y"].min() + 2 * margin) / pixel) + 1,
             int((p["x"].max() - p["x"].min() + 2 * margin) / pixel) + 1)
    ix = np.round((p["x"].to_numpy() - origin[0]) / pixel).astype(int)
    iy = np.round((p["y"].to_numpy() - origin[1]) / pixel).astype(int)
    sup = np.zeros(shape, bool)
    sup[iy, ix] = True
    dep = np.full(shape, np.nan)
    dep[iy, ix] = p["depth_anchored"].to_numpy()
    return origin, shape, sup, dep


def depth_residual(values: np.ndarray, depth: np.ndarray, width: float = 0.025) -> np.ndarray:
    """Values minus their laminar profile: bin means (``width`` in anchored depth) linearly interpolated at each depth.

    Interpolating between bin centres avoids the banding that subtracting piecewise-constant bin means leaves
    where layers are steep. The profile itself is reported elsewhere; it is organization, not noise.
    """
    v = np.asarray(values, float)
    d = np.asarray(depth, float)
    b = np.floor(d / width)
    prof = pd.Series(v).groupby(b).mean()
    centres = (prof.index.to_numpy() + 0.5) * width
    return v - np.interp(d, centres, prof.to_numpy())
