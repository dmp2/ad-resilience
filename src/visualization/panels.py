"""2-D montage primitives for the multiscale anatomical figures.

Panels, headers, scale bars, linked camera windows, native-histology windows and the space–feature
and biological-measurement panels used by every anatomical reference.  Geometry comes from
:mod:`visualization.anatomy3d`; data comes from :mod:`visualization.qnp_cases`.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.collections import EllipseCollection
from matplotlib.colors import to_rgb
from matplotlib.patches import ConnectionPatch, Patch, Polygon, Rectangle
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

from .anatomy3d import INK, aperture, pixels, square_perimeter
from .style import HALO_COLORS

MUTED = "#435b6a"
ACCENT = "#27798b"
REGION = "#14687d"
DETAIL = "#a8441e"
STAIN = {"LFB": "LFB", "NEUN": "NeuN", "AT": "AT", "I6": "I6", "ASYN": "ASYN", "GFAP": "GFAP"}
LAYER_COLORS = dict(zip(("L1", "L2", "L3", "L4", "L5-6"),
                        ("#e34948", "#a67314", "#349776", "#3b78d3", "#9a4cba")))
APPEARANCE_COLORS = np.array([to_rgb(c) for c in ("#435bb2", "#ea8b36", "#2e9569", "#b75292")])
MASS_COLORS = np.array([to_rgb("#a14d83"), to_rgb("#526d91")])


def discs(ax, X, w, color, extent, *, radius_scale=.40):
    """Match xmodmap.plot.plot2d: radius ∝ sqrt(area) in physical coordinates."""
    keep = w > 0
    diameter = 2 * radius_scale * np.sqrt(w[keep])
    collection = EllipseCollection(diameter, diameter, np.zeros_like(diameter), offsets=X[keep, :2],
                                   units="xy", offset_transform=ax.transData, facecolors=color[keep],
                                   edgecolors="none", alpha=.8, rasterized=True)
    ax.add_collection(collection)
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")


def mixtures(nu, colors):
    w = nu.sum(1)
    rgb = np.divide(nu @ colors, w[:, None], out=np.zeros((len(w), 3)), where=w[:, None] > 0)
    return w, np.clip(rgb, 0., 1.)


def scale_bar(ax, mm=2):
    ax.add_artist(AnchoredSizeBar(ax.transData, mm, f"{mm:g} mm", "lower right", pad=.3,
                                  color="#262626", frameon=True, size_vertical=.045))


def scale_note(ax, img, mm, span, position=(.88, .92)):
    """Scale bar on a rendered image whose vertical extent is ``span`` mm."""
    h, w = img.shape[:2]
    x, y = position[0] * w, position[1] * h
    length = mm * h / span
    ax.plot([x - length, x], [y, y], color="#202b36", linewidth=2)
    ax.text(x - length / 2, y - 8, f"{mm:g} mm", ha="center", va="bottom", fontsize=9)


# --------------------------------------------------------------------------------------
# panel furniture
# --------------------------------------------------------------------------------------

def panel(ax, title, image=None, *, detail=None):
    if image is not None:
        ax.imshow(image)
    ax.set_axis_off()
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="semibold", pad=8)
    if detail:
        ax.text(.5, -.025, detail, transform=ax.transAxes, ha="center", va="top", fontsize=9, color=MUTED)


def header(fig, title, subtitle):
    fig.text(.047, .967, title, fontsize=24, color=INK, weight="bold", va="top")
    fig.text(.047, .917, subtitle, fontsize=11, color=MUTED, va="top")
    fig.add_artist(plt.Line2D([.047, .953], [.885, .885], transform=fig.transFigure, color="#c9d6de", lw=.9))


def glass(ax, view, label):
    image, span = view
    panel(ax, label, image)
    scale_note(ax, image, 20, span)


def camera_panel(ax, view, title, mm):
    img, span, _ = view
    panel(ax, title, img)
    scale_note(ax, img, mm, span, position=(.88, .12) if mm == 20 else (.88, .92))


def save(fig, name):
    for extension in (".png", ".pdf"):
        fig.savefig(name.parent / (name.name + extension), dpi=195)
    plt.close(fig)


def linked(source, target, point, *, color=REGION, dest=(0., .5)):
    """Connector from a data point in one panel to an anchor on another panel."""
    source.figure.add_artist(ConnectionPatch(
        xyA=point, xyB=dest, coordsA=source.transData, coordsB=target.transAxes,
        color=color, lw=.95, alpha=.73, clip_on=False, zorder=8))


def outline(ax, xy, color, *, linestyle="-", width=1.3):
    ax.add_patch(Polygon(xy, closed=True, fill=False, ec=color, lw=width, ls=linestyle, zorder=7))


def mark_detail(ax, points):
    outline(ax, points, DETAIL, width=1.65)
    x, y = points[np.argmin(points[:, 0])]
    ax.annotate("ROI", (x, y), xytext=(2, 3), textcoords="offset points", va="bottom",
                color="white", fontsize=6, weight="bold",
                bbox=dict(fc=DETAIL, ec="none", pad=1.4), zorder=9)


def badge(ax, view, world, number, color, *, offset=(12, 12)):
    xy, = pixels(view, np.asarray(world)[None, :])
    ax.scatter(*xy, s=38, facecolor="none", edgecolor=color, lw=1.6, zorder=10)
    ax.annotate(str(number), xy, xytext=offset, textcoords="offset points", ha="center",
                va="center", color="white", fontsize=9, weight="bold", zorder=11,
                bbox=dict(boxstyle="circle,pad=.28", fc=color, ec="white", lw=.9),
                arrowprops=dict(arrowstyle="-", color=color, lw=1, shrinkB=4))


def territory_legend(ax, territories):
    handles = [Patch(fc=t["render"][0], label=name.split(":")[-1]) for name, t in territories.items()]
    ax.legend(handles=handles, loc="upper left", ncols=3, fontsize=8, frameon=True, framealpha=.75,
              handlelength=1.25, columnspacing=.85, borderpad=.25)


def project_rings(ax, view, rings, color, *, width=1.05, alpha=.9):
    for ring in rings:
        ax.plot(*pixels(view, ring).T, color=color, lw=width, alpha=alpha)


def order_key(ax, order, case=None, *, y=.62):
    """Section-order hypothesis: anchor shaded, mapped stains solid, unshown stains dashed."""
    mapped = set(case["rgb_stains"]) | {case["anchor"]} if case else set(order)
    anchor = case["anchor"] if case else None
    for i, stain in enumerate(order):
        x = .11 + i * .154
        active = stain in mapped
        color = ACCENT if stain == anchor else MUTED if active else "#99a8b1"
        ax.add_patch(Rectangle((x - .032, y), .064, .21, transform=ax.transAxes,
                               facecolor="#cce4e7" if stain == anchor else "#e8eff2" if active else "none",
                               edgecolor=color, linewidth=1.1, linestyle="-" if active else "--"))
        ax.text(x, y - .04, STAIN[stain], transform=ax.transAxes, fontsize=9, ha="center", va="top", color=INK)
        if i < len(order) - 1:
            ax.text(x + .077, y + .105, "→", transform=ax.transAxes, ha="center", va="center", color=MUTED)


def stack_panel(slot, fig, case, manifest, letter, stack_image, *, compact=False):
    cells = slot.subgridspec(2, 1, height_ratios=(3.2, 1.15) if compact else (5, 1.15), hspace=.05)
    ax = fig.add_subplot(cells[0])
    key = fig.add_subplot(cells[1])
    key.set_axis_off()
    if len(case["rgb_stains"]) > 1:
        panel(ax, f"{letter}  Section stack · {manifest['close_up_depth_factor']}× depth", stack_image)
        detail = "Anchor shaded · dashed slot lacks a displayed map"
    else:
        panel(ax, f"{letter}  Section order hypothesis")
        ax.text(.5, .58, "Common multistain placement withheld", transform=ax.transAxes,
                ha="center", color=INK, fontsize=12)
        ax.text(.5, .40, "The highlighted anchor has a saved exploratory map.", transform=ax.transAxes,
                ha="center", color=MUTED, fontsize=9)
        detail = "Anchor shaded · dashed slots show the assumed order"
    order_key(key, manifest["order"], case)
    if not compact:
        key.text(.5, .05, detail, transform=key.transAxes, ha="center", fontsize=8, color=MUTED)


# --------------------------------------------------------------------------------------
# linked camera panels
# --------------------------------------------------------------------------------------

def regional_panel(ax, data, title):
    camera_panel(ax, data["region"], title, 10)
    outline(ax, pixels(data["region"], data["plane"]), REGION, linestyle="--")


def complete_panel(ax, data, title):
    view = data["complete"]
    camera_panel(ax, view, title, 10)
    outline(ax, pixels(view, aperture(data["region"])), REGION, width=1.10)
    for ring in data["tissue_edges"]:
        ax.plot(*pixels(view, ring).T, color="#68394d", lw=1.15, zorder=7,
                path_effects=[patheffects.withStroke(linewidth=2.2, foreground="#fffbfa", alpha=.83)])
    if not data["tissue_edges"]:
        ax.scatter(*pixels(view, data["mapped"][::2]).T, s=1.1, c="#68394d",
                   alpha=.65, linewidths=0, zorder=7, rasterized=True)
    territory_legend(ax, data["territories"])


# --------------------------------------------------------------------------------------
# native histology and representations
# --------------------------------------------------------------------------------------

def native_image(ax, data, bounds, *, show_rgb=True, show_interface=False):
    """Native RGB / HALO (or sampled space–feature measure) in native section mm."""
    lo, hi = bounds
    rgb = data["rgb"]
    if show_rgb and rgb is not None:
        dy, dx = data["px"]
        ox, oy = data["origin"]
        h, w = rgb.shape[:2]
        ax.imshow(rgb, extent=(ox - dx / 2, ox + (w - .5) * dx, oy + (h - .5) * dy, oy - dy / 2), origin="upper")
    else:
        if show_rgb:
            points, area = data["native"], data["mass"]
        else:
            points, area = data["feature_xy"], data["feature_mass"]
        mass, colors = mixtures(area, data["colors"])
        discs(ax, points, mass, colors, (lo[0], hi[0], hi[1], lo[1]), radius_scale=.57)
    for rings, color in data["annotations"].values():
        for ring in rings:
            ax.plot(*ring.T, color=color, linewidth=.9, alpha=.9)
    if show_interface:
        for ring in data["interfaces"]:
            ax.plot(*ring.T, color="#223340", lw=.95, linestyle="--", alpha=.85)
    ax.set(xlim=(lo[0], hi[0]), ylim=(hi[1], lo[1]), aspect="equal", xlabel="Native x (mm)",
           ylabel="Native y (mm) ↓")
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    scale_bar(ax, 2 if np.ptp(bounds[:, 0]) < 13 else 5)


def complete_native(ax, data, title):
    """The complete native section or crop with the linked detail window."""
    lo, hi = data["native"].min(0), data["native"].max(0)
    if data["tissue"]:
        xy = np.vstack(data["tissue"])
        lo, hi = np.minimum(lo, xy.min(0)), np.maximum(hi, xy.max(0))
    native_image(ax, data, np.vstack([np.minimum(lo, data["window"][0]) - 1,
                                      np.maximum(hi, data["window"][1]) + 1]))
    mark_detail(ax, data["border"])
    ax.set_title(title, loc="left", fontsize=12, weight="semibold", color=INK)


def source_slide(ax, cx):
    """The paired source slide with the crop's baseline box."""
    from preprocess.qnp_particles import read_slide

    slide = read_slide(cx["source_wsi"])
    dy, dx = slide.px_mm
    h, w = slide.rgb.shape[:2]
    ax.imshow(slide.rgb, extent=(0, w * dx, h * dy, 0))
    box = np.asarray(cx["crop_baseline_bounds_xy"]) * slide.mpp_baseline_um / 1000
    outline(ax, square_perimeter(box), REGION, width=1.4)
    ax.set_axis_off()
    ax.text(1.04, .58, "Paired A12 source slide", transform=ax.transAxes, va="center",
            fontsize=8, color=MUTED)


@lru_cache(maxsize=3)
def biological_table(tab):
    from omics import xlsx

    book = next(Path("data/raw/sea-ad").glob("*_specimen_metadata/*quantitative-neuropathology*.xlsx"))
    return book, xlsx.read_records(book, tab)


def biological_measurements(saved, data):
    """Published QNP measurements for the specimen's analysis regions (not the native inset)."""
    from .scene import QNP_TABLE_LAYERS

    hip = saved["roi"].startswith("A12")
    tab = "Hip-MEC" if hip else "MTG" if saved["roi"] == "MTG" else "DFC"
    source, rows = biological_table(tab)
    if hip:
        side = saved["roi"][-1]
        region_names = [f"{name}-{side}" for name in ("CA1", "CA2", "CA3", "CA4", "DG", "Sub")]
        labels = ["CA1", "CA2", "CA3", "CA4", "DG", "Sub"]
        pathology = "GFAP" if saved["anchor"] == "GFAP" else "AT8"
    else:
        region_names = list(QNP_TABLE_LAYERS)
        labels = list(QNP_TABLE_LAYERS.values())
        pathology = "AT8"
    match = {r["analysis region"]: r for r in rows if r["Donor ID"] == saved["donor"]}
    metrics = (("number of NeuN positive cells per area", "NeuN+ cells / mm²", 1e6),
               (f"percent {pathology} positive area", f"{pathology}+ area (%)", 1.))
    measurements = []
    for field, name, scale in metrics:
        values = [float(match.get(k, {}).get(field) or "nan") * scale for k in region_names]
        measurements.append(dict(field=field, label=name, display_multiplier=scale,
                                 values=[v if np.isfinite(v) else None for v in values]))
    return dict(source=str(source), tab=tab, regions=region_names, labels=labels,
                highlighted=data["cue"].split("-")[0], measures=measurements,
                support="Published whole analysis layer or subfield, not the native inset")


def measurement_panel(fig, slot, biology, hip, *, label="H"):
    grid = slot.subgridspec(2, 1, hspace=.62)
    for i, measurement in enumerate(biology["measures"]):
        ax = fig.add_subplot(grid[i])
        labels = biology["labels"]
        values = np.asarray([np.nan if v is None else v for v in measurement["values"]])
        pos = np.arange(len(labels))
        colors = [HALO_COLORS.get("SB" if l == "Sub" else l, "#4d8092") if hip else LAYER_COLORS[l]
                  for l in labels]
        ax.bar(pos, values, width=.64, color=colors, alpha=.83)
        for x, region_label in zip(pos, labels):
            if region_label == biology["highlighted"]:
                ax.axvspan(x - .44, x + .44, color=DETAIL, alpha=.09, zorder=0)
        for x in pos[~np.isfinite(values)]:
            ax.text(x, .06, "NA", transform=ax.get_xaxis_transform(), ha="center", fontsize=7)
        ax.set(xticks=pos, xticklabels=labels, ylim=(0, None))
        ax.tick_params(axis="both", length=0, labelsize=8)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.grid(axis="y", alpha=.20)
        ax.set_axisbelow(True)
        heading = f"{label}  Reported biological measurements\n" if not i else ""
        ax.set_title(heading + measurement["label"], loc="left", fontsize=10, weight="semibold")
        if i:
            ax.text(0, -.44, "Whole analysis regions · separate stains", transform=ax.transAxes,
                    fontsize=8, color=MUTED)


def candidate_profiles(ax, candidates, title, ylabel, *, legend_frame=True):
    """Fine native-plane candidate scores of each stain (and the acquisition prior)."""
    for stain, detail in candidates["stains"].items():
        ax.plot([r["y_mm"] for r in detail["fine_candidates"]],
                [r["score"] for r in detail["fine_candidates"]], ".-", label=stain)
    ax.legend(fontsize=8, frameon=legend_frame)
    ax.set(title=title, xlabel="Native A (mm)", ylabel=ylabel)
