"""Reading the SEA-AD MTG MERFISH release and reconstructing each section's geometry.

Provider conventions used here, each verified against the file rather than assumed
(see ``notebook 11 §1``):

* ``obsm['X_spatial_raw']`` (= ``obsm['spatial']``) is in micrometres, per section.
* ``X`` holds per-cell spot counts (rows sum to ``Number of spots``), not the
  ``ln(spots per 10k + 1)`` that ``uns['X_normalization']`` claims.
* ``Layer annotation`` is non-missing exactly for the cells inside the provider's
  *selection polygon* (the cortical column used in Allen's proportion analyses,
  their ``selected_cells``).  Inside it, the empty label marks cells below L6
  (white matter); here it is renamed ``WM``.
* ``uns['layer_polygons']`` / ``uns['selection_polygons']`` are keyed by an
  identifier that does not match ``Section`` one-to-one; they are matched to
  sections here by containment of the selected cells.  Their frame is
  ``(-y, x)`` of ``X_spatial_raw``, identified by trying all eight axis
  permutations / sign flips.
* The selection geometry carries a ``LineString``: the column axis along which
  ``Depth from pia`` is measured.  ``Normalized depth from pia`` divides by the
  strip length (white matter included), so it is *not* a cortical-thickness
  normalization.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from matplotlib.path import Path as MplPath
from scipy import ndimage

PROJECT = Path(__file__).resolve().parents[3]
MTG_H5AD = PROJECT / "data/raw/sea-ad/merfish/SEAAD_MTG_MERFISH.2024-12-11.h5ad"

#: provider polygon coordinates = POLYGON_FROM_RAW @ X_spatial_raw (identified, see match_geometry)
POLYGON_FROM_RAW = np.array([[0.0, -1.0], [1.0, 0.0]])
RAW_FROM_POLYGON = np.linalg.inv(POLYGON_FROM_RAW)

CORTICAL_LAYERS = ["L1", "L2/3", "L4", "L5", "L6"]
LAYER_ORDER = CORTICAL_LAYERS + ["WM"]

CLASS_SHORT = {
    "Neuronal: Glutamatergic": "Exc",
    "Neuronal: GABAergic": "Inh",
    "Non-neuronal and Non-neural": "NonN",
}

OBS_CATEGORICAL = {
    "Donor ID": "donor",
    "Section": "section",
    "Specimen Barcode": "barcode",
    "Merscope": "merscope",
    "Class": "class_full",
    "Subclass": "subclass",
    "Supertype": "supertype",
    "Layer annotation": "layer",
}
OBS_NUMERIC = {
    "Depth from pia": "depth_provider",
    "Normalized depth from pia": "ndepth_provider",
    "Cell volume": "volume",
    "Number of spots": "n_spots",
    "Genes detected": "n_genes",
    "Supertype confidence": "supertype_conf",
}

#: donor-level provider columns (constant within donor; verified in donor_table)
DONOR_COLUMNS = [
    "Age at Death", "Sex", "APOE4 Status", "Braak", "Thal", "CERAD score",
    "Overall AD neuropathological Change", "LATE", "Highest Lewy Body Disease",
    "Overall CAA Score", "Arteriolosclerosis", "Atherosclerosis", "Cognitive Status",
    "Continuous Pseudo-progression Score", "Last CASI Score", "Interval from last CASI in months",
    "Fresh Brain Weight", "PMI", "Brain pH", "Years of education", "Primary Study Name",
]


# --------------------------------------------------------------------------- reading
def _decode(values) -> np.ndarray:
    return np.array([v.decode() if isinstance(v, bytes) else v for v in values], dtype=object)


def _read_obs_column(f: h5py.File, name: str) -> np.ndarray:
    node = f["obs"][name]
    if isinstance(node, h5py.Group):  # categorical
        cats = _decode(node["categories"][:])
        codes = node["codes"][:]
        out = np.empty(len(codes), dtype=object)
        ok = codes >= 0
        out[ok] = cats[codes[ok]]
        out[~ok] = None
        return out
    values = node[:]
    return _decode(values) if values.dtype.kind in "OS" else values


def read_cells(path: Path = MTG_H5AD) -> pd.DataFrame:
    """One row per cell, in h5ad order (``row`` indexes the file), with raw-frame µm coordinates."""
    with h5py.File(path, "r") as f:
        data = {short: _read_obs_column(f, long) for long, short in OBS_CATEGORICAL.items()}
        data.update({short: _read_obs_column(f, long).astype(float) for long, short in OBS_NUMERIC.items()})
        xy = f["obsm"]["X_spatial_raw"][:]
    cells = pd.DataFrame(data)
    cells.insert(0, "row", np.arange(len(cells)))
    cells["x"], cells["y"] = xy[:, 0], xy[:, 1]
    cells["selected"] = cells["layer"].notna()
    layer = cells["layer"].fillna("").replace({"": "WM"})
    cells["layer"] = np.where(cells["selected"], layer, None)
    cells["cls"] = cells["class_full"].map(CLASS_SHORT)
    for col in ("donor", "section", "barcode", "merscope", "class_full", "subclass", "supertype", "cls"):
        cells[col] = cells[col].astype("category")
    cells["layer"] = pd.Categorical(cells["layer"], categories=LAYER_ORDER)
    cells["transformed_copy"] = transformed_copies(cells)
    return cells


def transformed_copies(cells: pd.DataFrame) -> np.ndarray:
    """Flag the second, rescaled copy of cells that the release lists twice.

    In seven sections (H20.33.015 x3, H21.33.031 x2, H21.33.040 3.03.01/3.03.03) every cell occurs twice at
    identical coordinates: once with integer spot counts (the copy that carries the provider's layer /
    selection annotation) and once with non-integer, gene- and cell-dependently rescaled counts (same
    non-zero pattern, ~0.55x the total, independently label-transferred: ~8 % other subclass). Found
    2026-12-08; the release documents no reason. The copy flagged here is the twin whose spot or gene total is not
    *exactly* integer, of a duplicated (section, x, y). The test must be exact: in 54 pairs the rescaled total lands
    within float tolerance of an integer (e.g. 36.000231), and ``np.isclose`` kept both twins. Both twins share the
    provider ``Cell ID``; only the integer twin carries layer, selection, volume and depth annotations.
    Analyses use the integer copy only.
    """
    dup = cells.duplicated(["section", "x", "y"], keep=False).to_numpy()
    def nonint(col):
        v = cells[col].to_numpy()
        return v != np.round(v)
    return dup & (nonint("n_spots") | nonint("n_genes"))


def donor_table(path: Path = MTG_H5AD) -> pd.DataFrame:
    """Donor-level provider metadata; fails if a column varies within a donor."""
    with h5py.File(path, "r") as f:
        donor = _read_obs_column(f, "Donor ID")
        frame = pd.DataFrame({c: _read_obs_column(f, c) for c in DONOR_COLUMNS})
    frame.insert(0, "donor", donor)
    first = frame.groupby("donor").first()
    nunique = frame.groupby("donor").nunique(dropna=False)
    varying = nunique.columns[(nunique > 1).any()].tolist()
    if varying:
        raise ValueError(f"donor-level columns vary within donor: {varying}")
    return first.reset_index()


def gene_names(path: Path = MTG_H5AD) -> np.ndarray:
    with h5py.File(path, "r") as f:
        return _decode(f["var"]["_index"][:])


def read_counts(rows: np.ndarray, path: Path = MTG_H5AD, genes: list[str] | None = None) -> pd.DataFrame:
    """Spot counts for the given cell rows (sorted, contiguous blocks read efficiently)."""
    rows = np.asarray(rows)
    order = np.argsort(rows)
    with h5py.File(path, "r") as f:
        names = _decode(f["var"]["_index"][:])
        lo, hi = rows[order[0]], rows[order[-1]] + 1
        block = f["X"][lo:hi]
    X = np.empty((len(rows), block.shape[1]))
    X[order] = block[rows[order] - lo]
    out = pd.DataFrame(X, columns=names)
    return out[genes] if genes is not None else out


_SECTION_TAIL = re.compile(r"\.MTG\.\d+\.\d+\.(?P<tail>.+)$", re.IGNORECASE)


def parse_section(section: str) -> dict:
    """Block and slice from an Allen section name (``…MTG.02.007.<block…>.<slice>``)."""
    m = _SECTION_TAIL.search(section)
    tokens = m.group("tail").split(".") if m else [section]
    return {"block": ".".join(tokens[:-1]) or "?", "slice": tokens[-1]}


# --------------------------------------------------------------------------- geometry
def _load_geometry(f: h5py.File, group: str, key: str) -> list[dict]:
    raw = f["uns"][group][key][()]
    return json.loads(raw.decode() if isinstance(raw, bytes) else raw)["geometries"]


def _to_raw(coords) -> np.ndarray:
    return np.asarray(coords, float) @ RAW_FROM_POLYGON.T


def inside(ring: np.ndarray, xy: np.ndarray) -> np.ndarray:
    return MplPath(ring).contains_points(xy)


@dataclass
class SectionGeometry:
    section: str
    donor: str
    key: str | None = None
    selection_ring: np.ndarray | None = None   # raw frame, µm
    axis: np.ndarray | None = None             # (2, 2): column-axis LineString end points, raw frame
    layer_rings: list[tuple[str, np.ndarray]] = field(default_factory=list)
    selection_containment: float = np.nan      # share of selected cells inside the selection ring
    unselected_inside: float = np.nan          # share of unselected cells inside the selection ring
    layer_agreement: float = np.nan            # share of selected cortical cells whose polygon label matches
    layer_polygons_usable: bool = False
    depth_sign: float = np.nan                 # provider depth = sign * (xy - axis[0]) . e + offset
    depth_offset: float = np.nan
    depth_residual_max: float = np.nan

    @property
    def e_depth(self) -> np.ndarray:
        d = self.axis[1] - self.axis[0]
        return self.depth_sign * d / np.linalg.norm(d)

    @property
    def e_lateral(self) -> np.ndarray:
        e = self.e_depth
        return np.array([-e[1], e[0]])

    def column_coords(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(depth, lateral) in µm; depth reproduces ``Depth from pia`` on selected cells."""
        rel = xy - self.axis[0]
        return rel @ self.e_depth + self.depth_offset, rel @ self.e_lateral


def match_geometry(cells: pd.DataFrame, path: Path = MTG_H5AD,
                   min_containment: float = 0.99, min_layer_agreement: float = 0.85) -> tuple[dict, pd.DataFrame]:
    """Match each section to its provider selection / layer polygons.

    The key is chosen among the donor's keys by the share of the section's selected
    cells inside the selection ring (the selected set *is* the ring's contents when
    the match is right).  Layer rings are named by the majority label of the selected
    cells they contain.
    """
    out, rows = {}, []
    with h5py.File(path, "r") as f:
        keys = list(f["uns"]["selection_polygons"].keys())
        for section, sec in cells.groupby("section", observed=True):
            donor = str(sec["donor"].iloc[0])
            xy = sec[["x", "y"]].to_numpy()
            sel = sec["selected"].to_numpy()
            g = SectionGeometry(section=str(section), donor=donor)
            best = (0.0, None)
            for key in (k for k in keys if k.startswith(donor)):
                geoms = _load_geometry(f, "selection_polygons", key)
                ring = _to_raw(next(x["coordinates"] for x in geoms if x["type"] == "Polygon"))
                share = inside(ring, xy[sel]).mean() if sel.any() else 0.0
                if share > best[0]:
                    best = (share, key)
            g.selection_containment = best[0]
            if best[0] >= min_containment:
                g.key = best[1]
                geoms = _load_geometry(f, "selection_polygons", g.key)
                g.selection_ring = _to_raw(next(x["coordinates"] for x in geoms if x["type"] == "Polygon"))
                g.axis = _to_raw(next(x["coordinates"] for x in geoms if x["type"] == "LineString"))
                g.unselected_inside = inside(g.selection_ring, xy[~sel]).mean() if (~sel).any() else 0.0
                # column axis orientation / origin from the provider depth
                d = g.axis[1] - g.axis[0]
                proj = (xy[sel] - g.axis[0]) @ (d / np.linalg.norm(d))
                depth = sec["depth_provider"].to_numpy()[sel]
                ok = np.isfinite(depth)
                sign = np.sign(np.corrcoef(proj[ok], depth[ok])[0, 1])
                g.depth_sign = sign
                g.depth_offset = float(np.median(depth[ok] - sign * proj[ok]))
                g.depth_residual_max = float(np.abs(depth[ok] - sign * proj[ok] - g.depth_offset).max())
                # layer rings
                lgeoms = _load_geometry(f, "layer_polygons", g.key)
                rings = [_to_raw(x["coordinates"]) for x in lgeoms if x["type"] == "Polygon"]
                labels = sec["layer"].astype(object).to_numpy()[sel]
                cort = labels != "WM"
                named = []
                for ring in rings:
                    lab = pd.Series(labels[inside(ring, xy[sel])])
                    named.append((lab.value_counts().index[0] if len(lab) else "?", ring))
                g.layer_rings = named
                assigned = np.full(sel.sum(), "outside", dtype=object)
                for lab, ring in named:
                    assigned[inside(ring, xy[sel])] = lab
                g.layer_agreement = float((assigned[cort] == labels[cort]).mean()) if cort.any() else np.nan
                g.layer_polygons_usable = bool(
                    g.layer_agreement >= min_layer_agreement
                    and sorted(l for l, _ in named) == sorted(CORTICAL_LAYERS))
            out[g.section] = g
            rows.append({k: getattr(g, k) for k in (
                "section", "donor", "key", "selection_containment", "unselected_inside", "layer_agreement",
                "layer_polygons_usable", "depth_sign", "depth_offset", "depth_residual_max")}
                | {"n_layer_rings": len(g.layer_rings)})
    return out, pd.DataFrame(rows)


# --------------------------------------------------------------------------- tissue masks
@dataclass
class Raster:
    origin: np.ndarray   # (x0, y0) of pixel (0, 0) centre, µm
    pixel: float         # µm
    mask: np.ndarray     # (ny, nx) bool, row = y

    def centres(self) -> np.ndarray:
        ny, nx = self.mask.shape
        yy, xx = np.mgrid[0:ny, 0:nx]
        return np.c_[self.origin[0] + xx.ravel() * self.pixel, self.origin[1] + yy.ravel() * self.pixel]

    def index(self, xy: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ix = np.round((xy[:, 0] - self.origin[0]) / self.pixel).astype(int)
        iy = np.round((xy[:, 1] - self.origin[1]) / self.pixel).astype(int)
        ok = (ix >= 0) & (iy >= 0) & (ix < self.mask.shape[1]) & (iy < self.mask.shape[0])
        return ix, iy, ok

    def contains(self, xy: np.ndarray) -> np.ndarray:
        ix, iy, ok = self.index(xy)
        out = np.zeros(len(xy), bool)
        out[ok] = self.mask[iy[ok], ix[ok]]
        return out

    @property
    def area_mm2(self) -> float:
        return float(self.mask.sum() * self.pixel ** 2 / 1e6)


def _disk(radius_px: int) -> np.ndarray:
    r = int(radius_px)
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    return xx ** 2 + yy ** 2 <= r ** 2


def tissue_mask(xy: np.ndarray, pixel: float = 20.0, close_um: float = 75.0,
                min_hole_mm2: float = 0.005, min_object_mm2: float = 0.02, margin_um: float = 200.0) -> Raster:
    """Observed-tissue support from detected cell centres.

    Pixels holding at least one cell are closed with a disk of radius ``close_um``
    (bridging ordinary inter-cell gaps: median nearest-neighbour spacing is ~15 µm, but
    layer 1 of a low-yield section has cells ~100 µm apart; at 40 µm the mask lost the
    outer half of L1 in such sections, so 75 µm is the default), holes smaller than ``min_hole_mm2`` are filled and
    components smaller than ``min_object_mm2`` dropped.  Larger holes (tears, vessels,
    cell-free territory) stay *out* of the mask.  This is a support estimate, not a
    histological tissue boundary: territory that has tissue but no detected cells
    over more than ~2 x close_um is excluded by construction.
    """
    lo = xy.min(0) - margin_um
    hi = xy.max(0) + margin_um
    shape = (int(np.ceil((hi[1] - lo[1]) / pixel)) + 1, int(np.ceil((hi[0] - lo[0]) / pixel)) + 1)
    r = Raster(origin=lo, pixel=pixel, mask=np.zeros(shape, bool))
    ix, iy, ok = r.index(xy)
    occ = np.zeros(shape, bool)
    occ[iy[ok], ix[ok]] = True
    k = _disk(max(1, round(close_um / pixel)))
    m = ndimage.binary_closing(occ, structure=k, iterations=1)
    m |= occ
    holes = ndimage.binary_fill_holes(m) & ~m
    lab, n = ndimage.label(holes)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * pixel ** 2 / 1e6
        small = np.isin(lab, np.flatnonzero(sizes < min_hole_mm2) + 1)
        m |= small
    lab, n = ndimage.label(m)
    if n:
        sizes = ndimage.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1)) * pixel ** 2 / 1e6
        m = np.isin(lab, np.flatnonzero(sizes >= min_object_mm2) + 1)
    r.mask = m
    return r


def polygon_raster(ring: np.ndarray, like: Raster) -> np.ndarray:
    """Pixels of ``like`` whose centres fall inside ``ring``."""
    return inside(ring, like.centres()).reshape(like.mask.shape)


def convex_hull_area_mm2(xy: np.ndarray) -> float:
    from scipy.spatial import ConvexHull
    return float(ConvexHull(xy).volume / 1e6)


# --------------------------------------------------------------------------- cortical depth
def layer_boundaries(depth: np.ndarray, layer: np.ndarray) -> dict[str, float]:
    """Depth of each boundary between consecutive layers (L1|L2/3 … L6|WM).

    Each boundary is the threshold that minimises misassigned cells of the two
    adjacent labels, i.e. it is read from the provider's per-cell labels.
    """
    out = {}
    for upper, lower in zip(LAYER_ORDER[:-1], LAYER_ORDER[1:]):
        a, b = depth[layer == upper], depth[layer == lower]
        if len(a) < 5 or len(b) < 5:
            out[f"{upper}|{lower}"] = np.nan
            continue
        cand = np.unique(np.r_[a, b])
        cand = cand[(cand >= np.quantile(a, 0.5)) & (cand <= np.quantile(b, 0.5))]
        if len(cand) == 0:
            out[f"{upper}|{lower}"] = (np.median(a) + np.median(b)) / 2
            continue
        a_s, b_s = np.sort(a), np.sort(b)
        err = (len(a_s) - np.searchsorted(a_s, cand, "right")) + np.searchsorted(b_s, cand, "left")
        best = cand[err == err.min()]
        out[f"{upper}|{lower}"] = float(np.median(best))
    return out


def pia_depth(support_depth: np.ndarray, support_lateral: np.ndarray, lateral_bin: float = 100.0,
              q: float = 0.0) -> tuple[float, float]:
    """Pial surface depth inside the column: per lateral bin, the shallowest supported pixel.

    Returns (median over lateral bins, IQR across bins).  The IQR measures how far the
    pial surface departs from the provider's depth-zero line across the strip.
    """
    bins = np.floor(support_lateral / lateral_bin)
    tops = pd.Series(support_depth).groupby(bins).quantile(q)
    return float(tops.median()), float(tops.quantile(0.75) - tops.quantile(0.25))


def anchored_depth(depth: np.ndarray, knots: np.ndarray, targets: np.ndarray) -> np.ndarray:
    """Piecewise-linear map of physical depth to a layer-anchored cortical coordinate.

    ``knots`` are this section's [pia, L1|L2/3, …, L6|WM] depths; ``targets`` are the
    canonical positions of the same boundaries (0 … 1).  Beyond the knots the map is
    continued with the section's mean cortical scale, so white matter is 1 + distance
    / cortical thickness and anything above the pia is negative.
    """
    thick = knots[-1] - knots[0]
    out = np.interp(depth, knots, targets)
    below = depth > knots[-1]
    above = depth < knots[0]
    out[below] = 1.0 + (depth[below] - knots[-1]) / thick
    out[above] = (depth[above] - knots[0]) / thick
    return out
