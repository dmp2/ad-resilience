"""Tissue maps and magnified views for notebook 11.

All views use physical units (µm).  Whole-section maps are drawn in the provider's raw
frame (y down); column views are drawn in the column frame (lateral ``v`` across, depth
``u`` down, pia at the top), so cortical layers run horizontally.  At high magnification
each cell is a disc whose diameter is the equivalent-sphere diameter of its segmented
volume, (6V/π)^(1/3): a 3-D segmentation summary, not the cell's profile in this plane.
"""

from __future__ import annotations

import h5py
import numpy as np
import pandas as pd
from matplotlib.collections import EllipseCollection
from matplotlib.lines import Line2D

from . import measures as ms
from . import mtg_merfish as mm

CLASS_COLORS = {"Exc": "#2f6db3", "Inh": "#d1342b", "NonN": "#b9b9b9"}
LAYER_COLORS = {"L1": "#e6ab02", "L2/3": "#1b9e77", "L4": "#d95f02", "L5": "#7570b3", "L6": "#e7298a",
                "WM": "#8c8c8c"}
#: coarse non-neuronal palette used when glia must be distinguished
GLIA_COLORS = {"Astrocyte": "#f0a30a", "Oligodendrocyte": "#9e9e9e", "OPC": "#6a3d9a", "Microglia-PVM": "#33a02c",
               "Endothelial": "#a6611a", "VLMC": "#5e3c99"}


def provider_palettes(path=mm.MTG_H5AD) -> dict[str, dict[str, str]]:
    """Allen's own subclass / supertype colours from ``uns`` (keeps figures comparable with the portal)."""
    with h5py.File(path, "r") as f:
        out = {}
        for col, key in (("Subclass", "Subclass_colors"), ("Supertype", "Supertype_colors")):
            cats = mm._decode(f["obs"][col]["categories"][:])
            cols = mm._decode(f["uns"][key][:])
            out[col.lower()] = dict(zip(cats, cols))
    return out


def equivalent_diameter(volume_um3: np.ndarray) -> np.ndarray:
    return (6.0 * np.asarray(volume_um3, float) / np.pi) ** (1.0 / 3.0)


def draw_cells(ax, x, y, colors, diam=None, size=1.0, alpha=1.0, zorder=2, edge=None):
    """Scatter (``diam`` None, marker size in points²) or physically sized discs (``diam`` µm)."""
    if diam is None:
        ax.scatter(x, y, s=size, c=colors, linewidths=0, alpha=alpha, zorder=zorder, rasterized=True)
        return
    ec = EllipseCollection(diam, diam, np.zeros(len(diam)), units="xy", offsets=np.c_[x, y],
                           offset_transform=ax.transData, facecolors=colors, alpha=alpha, zorder=zorder,
                           edgecolors=edge or "none", linewidths=0.3 if edge else 0)
    ax.add_collection(ec)


def _bare(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def ring_line(ax, ring, **kw):
    ring = np.asarray(ring)
    ax.plot(*np.vstack([ring, ring[:1]]).T, **kw)


def section_map(ax, sec: pd.DataFrame, geom: dict | None, colors: pd.Series, size=0.4, title=None,
                show_layers=True, scalebar_um=1000):
    """Whole section, raw frame (y down), column strip and provider layer polygons overlaid."""
    draw_cells(ax, sec["x"].to_numpy(), sec["y"].to_numpy(), colors.to_numpy(), size=size)
    if geom and geom.get("selection_ring"):
        ring_line(ax, geom["selection_ring"], color="k", lw=0.9)
        ax.plot(*np.asarray(geom["axis"])[0], "k^", ms=4)
        if show_layers:
            for lr in geom["layer_rings"]:
                ring_line(ax, lr["ring"], color="0.25", lw=0.4)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    _bare(ax)
    if scalebar_um:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        ax.plot([x0 + 0.05 * (x1 - x0), x0 + 0.05 * (x1 - x0) + scalebar_um], [y0 - 0.04 * (y0 - y1)] * 2, "k-", lw=2)
    if title:
        ax.set_title(title, fontsize=8)


def column_frame(cells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return cells["v"].to_numpy(), cells["u"].to_numpy()


def column_map(ax, cells: pd.DataFrame, geom: dict, colors: pd.Series, window=None, diam=None, size=0.8,
               curves=True, title=None, scalebar_um=None, alpha=1.0):
    """Cells in the column frame (pia up).  ``window`` = (v0, v1, u0, u1) in µm."""
    v, u = column_frame(cells)
    m = np.isfinite(u)
    if window is not None:
        m &= (v >= window[0]) & (v <= window[1]) & (u >= window[2]) & (u <= window[3])
    draw_cells(ax, v[m], u[m], colors.to_numpy()[m], diam=None if diam is None else diam[m], size=size, alpha=alpha)
    if curves and geom.get("curves"):
        vv = np.linspace(v[m].min(), v[m].max(), 200) if window is None else np.linspace(window[0], window[1], 200)
        for name, coef in geom["curves"].items():
            ax.plot(vv, ms.eval_curve(np.asarray(coef), vv, geom["v0"]), color="k", lw=0.6, ls="--" if name == "pia" else "-",
                    alpha=0.7, zorder=3)
    if window is not None:
        ax.set_xlim(window[0], window[1])
        ax.set_ylim(window[3], window[2])
    else:
        ax.invert_yaxis()
    ax.set_aspect("equal")
    _bare(ax)
    if window is not None:
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_linewidth(0.5)
    if scalebar_um:
        x0, x1 = ax.get_xlim()
        y1, y0 = ax.get_ylim()
        ax.plot([x0 + 0.05 * (x1 - x0), x0 + 0.05 * (x1 - x0) + scalebar_um],
                [y1 - 0.04 * (y1 - y0)] * 2, "k-", lw=2.5, zorder=5)
        ax.text(x0 + 0.05 * (x1 - x0) + scalebar_um / 2, y1 - 0.07 * (y1 - y0), f"{scalebar_um:g} µm",
                ha="center", va="bottom", fontsize=7, zorder=5)
    if title:
        ax.set_title(title, fontsize=8)


def legend_handles(mapping: dict[str, str], marker="o", ms_=5):
    return [Line2D([0], [0], marker=marker, ls="", color=c, label=k, markersize=ms_) for k, c in mapping.items()]
