"""Lay out the archived QNP cut faces, section stacks and native histology."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
from PIL import Image

import render_qnp_checkpoint_placements as placements
from qnp_hippocampus_stage1_qc import scale_bar
from render_qnp_hippocampus_stage3 import brain_envelope, scale_note

ROOT = placements.DEFAULT_INPUT
ARCHIVE = ROOT / "anatomical"
NATIVE = Path("results/qc/qnp/hippocampus/stage4/native")
BG, INK = placements.BG, placements.INK
MUTED = "#435b6a"
ACCENT = "#27798b"
STAIN = {"LFB": "LFB", "NEUN": "NeuN", "AT": "AT", "I6": "I6", "ASYN": "ASYN", "GFAP": "GFAP"}


def slug(case):
    return f"{case['donor']}_{case['roi'].replace(' ', '_')}"


def status(case):
    if case["status"] == "Unresolved":
        return "Unresolved · representative exploratory hypothesis"
    return f"{case['status']} · reviewed common reference"


def crop(path, bounds):
    with Image.open(path) as image:
        w, h = image.size
        x0, y0, x1, y1 = bounds
        return image.crop((round(x0*w), round(y0*h), round(x1*w), round(y1*h))).convert("RGB")


def archived_panel(case, panel):
    # Panel bounds on the saved 2160 × 750 anatomical figures, including in-panel scale bars.
    bounds = {"local": (0, .172, .329, .878), "cut": (.330, .132, .670, .989),
              "stack": (.696, .189, .993, .875), "mapped_rgb": (.672, .224, 1, .843)}
    return crop(ARCHIVE / "virtual_sections" / f"{slug(case)}_{case['tag']}.png", bounds[panel])


def saved_cases(manifest, primary):
    config = placements.scene.load_project_config()
    atlas = placements.atlas_setup(config, placements.scene.qnp_job(config)["atlas_scan"])
    spacing = manifest["center_spacing_um"]
    cases = list(placements.prior_cases(ROOT, spacing, atlas))
    cases.extend([placements.mtg_043(atlas, spacing, "admissible"),
                  placements.hip_043_right("GFAP", "stage3", "matched_rigid_y-014.5", spacing),
                  placements.frontal("H20.33.034", spacing, 3),
                  placements.frontal("H20.33.043", spacing, 1)])
    selected = {slug(case): (case["anchor"], case["y"], case["status"], case["note"]) for case in primary}
    if {slug(case): (case["anchor"], case["y"], case["status"], case["note"]) for case in cases} != selected:
        raise ValueError("Template previews must match the saved anatomical selection")
    brain = brain_envelope(SimpleNamespace(atlas_cfg={"brodmann": placements.ATLAS /
                                                      "ahrav2_brodmann_annotations_500um.nii.gz"}))
    return atlas, brain, cases


def template_views(manifest, primary):
    _, brain, cases = saved_cases(manifest, primary)
    return {"combined": placements.screenshot(cases, brain, front=True),
            **{slug(case): placements.screenshot([case], brain, front=True) for case in cases}}


def panel(ax, title, image=None, *, detail=None):
    if image is not None:
        ax.imshow(image)
    ax.set_axis_off()
    ax.set_title(title, loc="left", color=INK, fontsize=12, fontweight="semibold", pad=8)
    if detail:
        ax.text(.5, -.025, detail, transform=ax.transAxes, ha="center", va="top", fontsize=9, color=MUTED)


def glass(ax, view, label):
    image, span = view
    panel(ax, label, image)
    scale_note(ax, image, 20, span)


def order_key(ax, manifest, case=None, *, y=.62):
    order = manifest["order"]
    mapped = set(case["rgb_stains"]) | {case["anchor"]} if case else set(order)
    anchor = case["anchor"] if case else None
    for i, stain in enumerate(order):
        x = .11 + i*.154
        active = stain in mapped
        color = ACCENT if stain == anchor else MUTED if active else "#99a8b1"
        ax.add_patch(Rectangle((x-.032, y), .064, .21, transform=ax.transAxes,
                               facecolor="#cce4e7" if stain == anchor else "#e8eff2" if active else "none",
                               edgecolor=color, linewidth=1.1, linestyle="-" if active else "--"))
        ax.text(x, y-.04, STAIN[stain], transform=ax.transAxes, fontsize=9, ha="center", va="top", color=INK)
        if i < len(order)-1:
            ax.text(x+.077, y+.105, "→", transform=ax.transAxes, ha="center", va="center", color=MUTED)


def stack_panel(slot, fig, case, manifest, letter, *, compact=False):
    cells = slot.subgridspec(2, 1, height_ratios=(3.2, 1.15) if compact else (5, 1.15), hspace=.05)
    ax = fig.add_subplot(cells[0])
    key = fig.add_subplot(cells[1])
    key.set_axis_off()
    if len(case["rgb_stains"]) > 1:
        panel(ax, f"{letter}  Section stack · {manifest['close_up_depth_factor']}× depth",
              archived_panel(case, "stack"))
        detail = "Anchor shaded · dashed slot lacks a displayed map"
    else:
        panel(ax, f"{letter}  Section order hypothesis")
        ax.text(.5, .58, "Common multistain placement withheld", transform=ax.transAxes,
                ha="center", color=INK, fontsize=12)
        ax.text(.5, .40, "The highlighted anchor has a saved exploratory map.", transform=ax.transAxes,
                ha="center", color=MUTED, fontsize=9)
        detail = "Anchor shaded · dashed slots show the assumed order"
    order_key(key, manifest, case)
    if not compact:
        key.text(.5, .05, detail, transform=key.transAxes, ha="center", fontsize=8, color=MUTED)


def tissue(ax, case, letter, *, detail=False):
    donor, roi, stain = case["donor"], case["roi"], case["anchor"]
    if roi.startswith("A12"):
        path = NATIVE / f"{donor}-A12-{stain}_{roi[-1]}.png"
        bounds = (.337, .164, .669, .939) if detail else (0, .146, .331, .939)
        title = f"{stain} · CA and dentate detail" if detail else f"{stain} · native RGB / HALO"
        panel(ax, f"{letter}  {title}", crop(path, bounds))
    elif roi == "DLPFC":
        if detail and not case["rgb_stains"]:
            panel(ax, f"{letter}  NeuN · archived mapped RGB / HALO", archived_panel(case, "mapped_rgb"))
            return
        # The native review's upper row is NeuN, LFB, AT.
        bounds = (0, .061, .337, .496) if detail else (.337, .071, .666, .496)
        source = placements.DLPFC / donor / "native_rgb_halo.png"
        panel(ax, f"{letter}  {'NeuN · native RGB / HALO' if detail else 'LFB · native RGB'}",
              crop(source, bounds))
    else:
        job = placements.scene.qnp_job(placements.scene.load_project_config(), f"{donor}_MTG")
        stain = "NEUN" if detail else "LFB"
        maps = placements.scene.load_qnp_map(job, stain)
        raster = maps["rgb"]
        ax.imshow(raster.array, extent=raster.extent)
        mask = maps["mask"].array
        rows, cols = mask.nonzero()
        x0, y0 = raster.origin
        px, py = raster.px
        ax.set(xlim=(x0+cols.min()*px-1, x0+cols.max()*px+1),
               ylim=(y0+rows.max()*py+1, y0+rows.min()*py-1))
        if stain == "NEUN" and "layers" in maps:
            from prepare_qnp_section_particles import LAYER_ORDER
            labels = maps["layers"].array
            # HALO raster and RGB share the same saved pixel grid.
            halo = {name: labels == n for n, name in enumerate(LAYER_ORDER, start=1)}
            for name, region in halo.items():
                if region.any():
                    ax.contour(x0 + px*np.arange(region.shape[1]), y0 + py*np.arange(region.shape[0]), region,
                               levels=[.5], linewidths=.65, colors=[LAYER_COLORS[name]])
        scale_bar(ax, 5)
        panel(ax, f"{letter}  {'NeuN · native RGB / HALO' if detail else 'LFB · native RGB'}")


def header(fig, title, subtitle):
    fig.text(.047, .967, title, fontsize=24, color=INK, weight="bold", va="top")
    fig.text(.047, .917, subtitle, fontsize=11, color=MUTED, va="top")
    fig.add_artist(plt.Line2D([.047, .953], [.885, .885], transform=fig.transFigure, color="#c9d6de", lw=.9))


def specimen(out, case, manifest, view):
    fig = plt.figure(figsize=(15.5, 10), facecolor=BG)
    header(fig, f"{case['donor']}  /  {case['roi']}", f"{status(case)}  |  {case['kind']}  |  MNI y {case['y']:+g} mm")
    grid = fig.add_gridspec(2, 3, left=.047, right=.953, top=.834, bottom=.084, wspace=.17, hspace=.30)
    glass(fig.add_subplot(grid[0, 0]), view, "A  Template placement")
    panel(fig.add_subplot(grid[0, 1]), "B  Local anatomy and mapped tissue", archived_panel(case, "local"))
    panel(fig.add_subplot(grid[0, 2]), "C  Atlas cut face", archived_panel(case, "cut"))
    stack_panel(grid[1, 0], fig, case, manifest, "D")
    tissue(fig.add_subplot(grid[1, 1]), case, "E")
    tissue(fig.add_subplot(grid[1, 2]), case, "F", detail=True)
    fig.text(.047, .032, f"{case['note']}  ·  {manifest['center_spacing_um']:g} µm center spacing  ·  "
             f"{manifest['thickness_um']:g} µm nominal thickness  ·  caudal cutting direction assumed",
             fontsize=9, color=MUTED)
    fig.savefig(out / f"{slug(case)}.png", dpi=170)
    plt.close(fig)


def overview(out, primary, manifest, view):
    fig = plt.figure(figsize=(18, 10.2), facecolor=BG)
    header(fig, "QNP mapping across scales",
           "AHRAv2 / symmetric MNI ICBM 2009b  ·  8 investigated placements  ·  2 donors")
    outer = fig.add_gridspec(1, 2, width_ratios=(.88, 1.50), left=.047, right=.953, top=.837, bottom=.105, wspace=.12)
    left = outer[0].subgridspec(3, 1, height_ratios=(5, 1.12, 1.15), hspace=.19)
    glass(fig.add_subplot(left[0]), view, "A  All placements in template space")
    ax = fig.add_subplot(left[1])
    ax.axis("off")
    for i, donor in enumerate(("034", "043")):
        group = [p for p in primary if p["donor"].endswith(donor)]
        lines = [f"{p['roi']}  {'· C' if p['status'] == 'Conditional' else '· U'}" for p in group]
        ax.text(.05+i*.49, .95, f"H20.33.{donor}", va="top", color=INK, weight="bold", fontsize=10)
        ax.text(.05+i*.49, .68, "    ".join(lines[:2]) + "\n" + "    ".join(lines[2:]),
                va="top", color=MUTED, fontsize=9, linespacing=1.5)
    ax.text(.05, .01, "C  Conditional   ·   U  Unresolved, exploratory", color=MUTED, fontsize=9)
    ax = fig.add_subplot(left[2])
    panel(ax, "Working sequence")
    order_key(ax, manifest, y=.49)
    ax.text(.5, .035, "5 µm spacing and thickness · one plane per duplex", color=MUTED,
            ha="center", transform=ax.transAxes, fontsize=9)
    right = outer[1].subgridspec(4, 3, height_ratios=(.14, 1, .14, 1), hspace=.17, wspace=.12)
    for row, key in enumerate(("H20.33.034_A12_L", "H20.33.043_MTG")):
        case = next(p for p in primary if slug(p) == key)
        head = fig.add_subplot(right[2*row, :])
        head.axis("off")
        name = "034 left A12 crop" if row == 0 else "043 MTG · A7 block"
        tag = "Conditional tail placement" if row == 0 else "Unresolved · representative exploratory hypothesis"
        head.text(0, .46, f"{name}  /  {tag}  /  y {case['y']:+g} mm", fontweight="semibold", color=INK, fontsize=13)
        r = 2*row+1
        letter = "BCD" if row == 0 else "EFG"
        panel(fig.add_subplot(right[r, 0]), f"{letter[0]}  Atlas cut face", archived_panel(case, "cut"))
        panel(fig.add_subplot(right[r, 1]), f"{letter[1]}  RGB stack · {manifest['close_up_depth_factor']}× depth",
              archived_panel(case, "stack"))
        tissue(fig.add_subplot(right[r, 2]), case, letter[2], detail=row == 1)
    fig.text(.047, .034, "True scale in template view  ·  caudal cutting direction assumed  ·  "
             "A12 left and right are regional crops from the same slide series", color=MUTED, fontsize=10)
    fig.savefig(out / "project_overview.png", dpi=180)
    plt.close(fig)


def alternatives(out, primary, choices):
    cases = [primary, *choices]
    fig = plt.figure(figsize=(4.5*len(cases), 8.5), facecolor=BG)
    header(fig, f"{primary['donor']}  /  {primary['roi']} alternatives",
           "Unresolved · separate exploratory hypotheses from the saved review")
    grid = fig.add_gridspec(2, len(cases), left=.047, right=.953, top=.832, bottom=.069, wspace=.12, hspace=.23)
    for i, case in enumerate(cases):
        name = case["note"] if i else "Representative · " + case["note"]
        panel(fig.add_subplot(grid[0, i]), f"{chr(65+i)}  {name}\nMNI y {case['y']:+g} mm", archived_panel(case, "local"))
        panel(fig.add_subplot(grid[1, i]), "Atlas cut face", archived_panel(case, "cut"))
    fig.savefig(out / f"{slug(primary)}_alternatives.png", dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, nargs="?", default=ROOT / "multiscale_montage")
    parser.add_argument("--linked", action="store_true", help="compose linked views in the linked output folder")
    parser.add_argument("--specimen", action="append", help="linked preview for one or more specimen filenames")
    args = parser.parse_args()
    output = args.output
    manifest = placements.read(ARCHIVE / "selected_paths.json")
    entries = manifest["placements"]
    primary = [p for p in entries if p["tag"] == "representative"]
    if args.linked:
        from qnp_linked_panels import linked_montages
        if output.resolve() == (ROOT / "multiscale_montage").resolve():
            if args.specimen:
                parser.error("give specimen previews a separate output directory")
            output = output / "linked" / "refined" / "complete_roi"
        linked_montages(output, manifest, primary, args.specimen)
        return
    views = template_views(manifest, primary)
    (output / "specimens").mkdir(parents=True, exist_ok=True)
    (output / "alternatives").mkdir(exist_ok=True)
    overview(output, primary, manifest, views["combined"])
    for case in primary:
        specimen(output / "specimens", case, manifest, views[slug(case)])
        group = [p for p in entries if slug(p) == slug(case) and p["tag"] != "representative"]
        if group:
            alternatives(output / "alternatives", case, group)


LAYER_COLORS = dict(zip(("L1", "L2", "L3", "L4", "L5-6"),
                        ("#e34948", "#a67314", "#349776", "#3b78d3", "#9a4cba")))


if __name__ == "__main__":
    main()
