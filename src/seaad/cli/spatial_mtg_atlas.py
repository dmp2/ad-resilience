"""Per-section atlas pages for inspecting the MTG MERFISH tissue directly.

One PNG per section: (a) whole section by subclass, (b) whole section by local cell density,
(c) the provider column in its own frame by subclass with the fitted layer boundaries,
(d) a 1-mm window across L2/3-L4 with cells drawn at segmented size.

    PYTHONPATH=src/seaad ~/miniconda3/envs/seaad-spatial/bin/python -m cli.spatial_mtg_atlas
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402

from spatial import figures as fg  # noqa: E402
from spatial import measures as ms  # noqa: E402
from spatial import mtg_merfish as mm  # noqa: E402

D = mm.PROJECT / "data/derivatives/sea-ad/spatial_exploration"
OUT = mm.PROJECT / "results/analysis/figures/11_spatial/section_atlas"


def page(sec: pd.DataFrame, g: dict, q: pd.Series, sub_colors: dict, out: Path) -> None:
    fig = plt.figure(figsize=(26, 13))
    gs = fig.add_gridspec(1, 4, width_ratios=[1.3, 1.3, 0.7, 1.0])
    a = fig.add_subplot(gs[0])
    fg.section_map(a, sec, g, sec["subclass"].astype(str).map(sub_colors), size=0.6, title="(a) subclass")
    b = fig.add_subplot(gs[1])
    dens = (sec["n_Exc_r100"] + sec["n_Inh_r100"] + sec["n_NonN_r100"] + 1) / sec["cover_r100_mm2"]
    b.scatter(sec["x"], sec["y"], c=dens, s=0.6, cmap="viridis", norm=LogNorm(300, 4000), rasterized=True)
    if g.get("selection_ring"):
        fg.ring_line(b, g["selection_ring"], color="w", lw=1)
    b.set_aspect("equal"); b.invert_yaxis(); b.set_xticks([]); b.set_yticks([])
    b.set_title("(b) local cell density, r = 100 µm (300-4000 / mm², log)", fontsize=8)
    title = (f"{q['section']}   donor {q['donor']}   {q['n_cells']:,} cells   tissue {q['tissue_mm2']:.1f} mm²   "
             f"median spots {q['median_spots']:.0f}   median volume {q['median_volume_um3']:.0f} µm³")
    if g.get("selection_ring"):
        sel = sec[sec["selected"]]
        c = fig.add_subplot(gs[2])
        fg.column_map(c, sel, g, sel["subclass"].astype(str).map(sub_colors), size=1.2, title="(c) column, subclass",
                      scalebar_um=500)
        mid = ms.eval_curve(np.asarray(g["curves"]["L2/3|L4"]), np.array([g["v0"]]), g["v0"])[0]
        win = (g["v0"] - 500, g["v0"] + 500, mid - 650, mid + 350)
        c.add_patch(plt.Rectangle((win[0], win[2]), 1000, 1000, fill=False, ec="k", lw=1))
        d = fig.add_subplot(gs[3])
        fg.column_map(d, sel, g, sel["subclass"].astype(str).map(sub_colors), window=win,
                      diam=fg.equivalent_diameter(sel["volume"].to_numpy()), title="(d) 1 mm window, segmented size",
                      scalebar_um=100, alpha=0.85)
        present = sel["subclass"].astype(str).value_counts().index
        d.legend(handles=fg.legend_handles({k: sub_colors[k] for k in present}), fontsize=7, loc="upper left",
                 bbox_to_anchor=(1.0, 1.0), frameon=False)
        title += f"   column thickness {q['cortical_thickness_um']:.0f} µm   tilt {q['boundary_tilt_deg']:.1f}°"
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.suptitle(title, fontsize=11, y=0.985)
    fig.savefig(out, dpi=110)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--sections", nargs="*")
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    cells = pd.read_parquet(D / "cells_annotated.parquet")
    geo = {g["section"]: g for g in json.loads((D / "section_geometry.json").read_text())}
    qc = pd.read_csv(D / "section_qc.csv").set_index("section", drop=False)
    sub_colors = fg.provider_palettes()["subclass"]
    for s in args.sections or sorted(geo):
        page(cells[cells["section"] == s], geo[s], qc.loc[s], sub_colors, args.out / f"{s}.png")
        print(s, flush=True)


if __name__ == "__main__":
    main()
