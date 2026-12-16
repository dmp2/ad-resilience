"""Multiscale anatomical figures in the population atlas (AHRAv2 / symmetric MNI ICBM 2009b).

Google Earth progression: whole brain → complete, unclipped ROI → local cutaway → atlas cut face
with mapped tissue → complete native histology → linked native window, space–feature measure and
reported biological measurements.  Three products (``python -m visualization.cli anatomy``):

``placements``  glass-brain overviews and one virtual-section sheet per placement (local surfaces,
                atlas cut face, true-order exploded RGB stack) → ``<out>/anatomical``;
``montage``     project and specimen montages composed from those sheets;
``linked``      the complete-ROI linked montages (projected camera apertures, linked native windows,
                bilateral hippocampal comparison) → ``.../linked/refined/complete_roi``.

Every placement is drawn through its saved graph path; nothing is fitted here.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from PIL import Image

from . import figures_mapping as fm
from . import qnp_cases as qc
from .anatomy3d import BG, INK, aperture, cutaway, embed, pixels, screenshot, square_perimeter
from .panels import (DETAIL, MUTED, REGION, badge, camera_panel, complete_native, complete_panel, glass, header,
                     linked, mark_detail, measurement_panel, native_image, order_key, panel, regional_panel,
                     save, scale_bar, scale_note, source_slide, stack_panel, territory_legend, biological_measurements)
from .style import ATLAS_COLORS, ATLAS_REVIEW_LABELS


def shot(cases, brain=None, meshes=(), **kwargs):
    """Atlas-frame render in the checkpoint's section order (labels nudged in many-case overviews)."""
    return screenshot(cases, brain, meshes, order=qc.ORDER,
                      labels=qc.LABEL_OFFSETS if len(cases) > 4 else None, **kwargs)


# --------------------------------------------------------------------------------------
# placements: glass brain and virtual sections
# --------------------------------------------------------------------------------------

def save_overviews(cases, brain, meshes, output, spacing):
    for name, donor in (("combined", None), ("H20.33.034", "H20.33.034"), ("H20.33.043", "H20.33.043")):
        subset = [c for c in cases if donor is None or c["donor"] == donor]
        image, span = shot(subset, brain, meshes)
        fig, ax = plt.subplots(figsize=(11, 8.5), facecolor=BG)
        fig.subplots_adjust(top=.87, bottom=.16, left=.04, right=.96)
        fig.suptitle(f"QNP in template space  |  {donor or 'Both donors'}", fontsize=22, weight="bold", color=INK)
        ax.set_title(f"AHRAv2 / MNI ICBM 2009b symmetric · {spacing:g} µm center spacing · true scale", fontsize=11, color=INK)
        ax.imshow(image)
        ax.axis("off")
        scale_note(ax, image, 20, span)
        handles = [Line2D([], [], marker="o", linestyle="", color=qc.CASE_COLORS[c["roi"]],
                          label=f'{c["donor"][-3:]} {c["roi"]} · y {c["y"]:+g} mm · {c["status"].lower()}')
                   for c in subset]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .065), ncol=2, frameon=False)
        fig.text(.5, .034, "Representative hypotheses shown here · alternatives in the cut-face and review panels",
                 ha="center", color=INK, fontsize=10)
        fig.savefig(output / f"glass_brain_{name}.png", dpi=165)
        plt.close(fig)


def cortical_face(ax, case, atlas, t1, limits):
    """Atlas cut face at the case depth: template intensity with gyral territories."""
    labels, affine = atlas
    tvol, taffine = t1
    cx, cz = (np.mean(limits[:2]), np.mean(limits[2:]))
    half = max(limits[1] - limits[0], limits[3] - limits[2]) / 2
    origin, u, v = [cx, case["y"], cz], [1, 0, 0], [0, 0, 1]
    grid, axis = fm._reslice(labels, affine, origin, u, v, half)
    t, _ = fm._reslice(tvol, taffine, origin, u, v, half)
    names = ("MFG", "SFG") if case["roi"] == "DLPFC" else ("MTG", "STG", "ITG", "FuG")
    structures = {n: np.arange(int(labels.max()) + 1) == qc.CORTEX[n][0] for n in names}
    extent = (cx + axis[0] - .25, cx + axis[-1] + .25, cz + axis[0] - .25, cz + axis[-1] + .25)
    fm._overlay(ax, grid, t, extent, structures, colors={n: qc.CORTEX[n][1] for n in names})
    ix, iz = np.asarray(limits[:2]), np.asarray(limits[2:])
    ax.set(xlim=ix, ylim=iz, xlabel="MNI x (mm)", ylabel="MNI z (mm)")
    return [Patch(facecolor=qc.CORTEX[n][1], label=n) for n in names]


def hippocampal_review(case):
    from render_qnp_hippocampus_stage3 import medial_temporal_surfaces
    from review_qnp_hippocampus_stage3 import ReviewAtlas

    review = ReviewAtlas(qc.hip_job(case["donor"], case["roi"][-1]), depth=case["y"])
    return review, medial_temporal_surfaces(review)


def local_panel(case, output, cortex, t1, cortical_meshes):
    from review_qnp_hippocampus_stage3 import transport_rings
    from skimage.measure import find_contours

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.0), layout="constrained", facecolor=BG)
    fig.suptitle(f'{case["donor"]} · {case["roi"]} · {case["kind"]}\n'
                 f'{case["status"]} · {case["note"]} · anchor at MNI y {case["y"]:+g} mm',
                 weight="bold", color=INK, fontsize=13)
    hip = case["roi"].startswith("A12")
    if hip:
        atlas, surfaces = hippocampal_review(case)
        nearby = [(ATLAS_COLORS[k], mesh) for k, mesh in surfaces]
        cut = axes[1]
        atlas.anatomy(cut, case["y"], True)
        if case["rings"]:
            transport_rings(cut, case["rings"], light_halo=True)
        key = [Patch(color=ATLAS_COLORS[k], label=ATLAS_REVIEW_LABELS[k]) for k in atlas.present_codes(case["y"])
               if k in (60, 62, 63, 756, 758, 638, 641)]
    else:
        nearby = [(color, mesh) for name, color, mesh in cortical_meshes
                  if (name in ("MFG", "SFG")) == (case["roi"] == "DLPFC")]
        if "anchor_xyz" in case:
            xyz = case["anchor_xyz"]
        else:
            (rgb, tissue, px, origin), map_xy = case["layers"][case["anchor"]]
            r, c = np.where(tissue)
            points = map_xy(np.column_stack([c[::25] * px[1], r[::25] * px[0]]) + origin)
            xyz = np.column_stack([points[:, 0], np.full(len(points), case["y"]), points[:, 1]])
        lo, hi = xyz.min(0) - 9, xyz.max(0) + 9
        cut = axes[1]
        key = cortical_face(cut, case, cortex, t1, (lo[0], hi[0], lo[2], hi[2]))
        if not case["layers"]:
            cut.scatter(xyz[:, 0], xyz[:, 2], s=2, c="#773b61", alpha=.42, linewidths=0)
    sign = 1 if case["roi"] == "A12 R" else -1
    eye = (sign * .65, 1.6, .55)
    # Open the atlas at the reviewed plane and look toward the posterior cut surface.
    image, span = shot([case], meshes=cutaway(nearby, plane_y=case["y"]), eye=eye, front=True)
    axes[0].imshow(image)
    axes[0].set_title("Mapped RGB and atlas surfaces" if case["layers"] else "Archived mapped tissue area")
    axes[0].axis("off")
    scale_note(axes[0], image, 10, span)
    if case["layers"] and not hip:
        (_, tissue, px, origin), mapper = case["layers"][case["anchor"]]
        for ring in find_contours(tissue, .5):
            if len(ring) < 20:
                continue
            xy = mapper(ring[:, ::-1] * px[::-1] + origin)
            cut.plot(*xy.T, color="#42243a", linewidth=.9, alpha=.8)
    cut.set_title("Atlas cut face · saved anchor depth")
    if key:
        cut.legend(handles=key, loc="lower left", ncol=2, fontsize=6.5, framealpha=.8)
    ax = axes[2]
    if len(case["layers"]) > 1:
        image, span = shot([case], eye=(-1.9, .84, .66), expand=qc.EXPANSION)
        ax.imshow(image)
        ax.set_title(f"Mapped RGB stack · {qc.EXPANSION}× depth")
        scale_note(ax, image, 10, span)
        ax.set_xlabel(" → ".join(s for s in qc.ORDER if s in case["layers"]), color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
    elif case["roi"] == "DLPFC" and "tag" not in case:
        path = qc.DLPFC / case["donor"] / "anatomical_review/multistain_3d.png"
        with Image.open(path) as archived:
            w, h = archived.size
            ax.imshow(archived.crop((int(.50 * w), int(.08 * h), int(.99 * w), int(.48 * h))))
        ax.set_title("Archived NeuN RGB / HALO · +25.5 mm")
        ax.axis("off")
    else:
        note = ("Candidate shown from saved tissue samples\nSee the archived RGB review for +25.5 mm"
                if case["roi"] == "DLPFC" else "Independent stain placement\nCommon A12-R map withheld")
        ax.text(.5, .5, note, ha="center", va="center", color=INK)
        ax.axis("off")
    tag = case.get("tag", "representative")
    fig.savefig(output / f'{case["donor"]}_{case["roi"].replace(" ", "_")}_{tag}.png', dpi=150)
    plt.close(fig)


def render_placements(output, bundle=qc.DEFAULT_INPUT, spacing_um=5.):
    """Glass-brain overviews and virtual-section sheets of every saved placement."""
    if output.resolve() == bundle.resolve():
        raise ValueError("write the anatomical figures to a separate directory from the saved input bundle")
    metadata = qc.read(bundle / "selected_paths.json")
    if tuple(metadata["order"]) != qc.ORDER:
        raise ValueError("saved geometry uses a different stain order")
    local = output / "virtual_sections"
    local.mkdir(parents=True, exist_ok=True)
    atlas = qc.atlas_setup()
    cases, alternates = qc.atlas_cases(atlas, spacing_um, bundle, alternatives=True)
    cases.sort(key=lambda c: (c["donor"], qc.ROI_ORDER.index(c["roi"])))
    labels, affine = atlas["labels"], atlas["affine"]
    from .anatomy3d import surface

    coarse = labels[::2, ::2, ::2]
    sampled = affine @ np.diag([2, 2, 2, 1])
    brain = surface(coarse > 0, sampled, smooth_iter=30, crop=False).decimate(.50)
    cortical_meshes = qc.cortical_meshes(atlas)
    medial, med_affine = qc.atlas_data("brodmann")
    med_sample = medial[::2, ::2, ::2]
    hip_meshes = [(ATLAS_COLORS[code], surface(med_sample == code, med_affine @ np.diag([2, 2, 2, 1]),
                                               smooth_iter=30, crop=False))
                  for code in (60, 62, 63, 756, 758)]
    save_overviews(cases, brain, [(c, m) for _, c, m in cortical_meshes] + hip_meshes, output, spacing_um)
    t1 = qc.atlas_data("icbm2009b_symmetric_template")
    both = cases + alternates
    for case in both:
        local_panel(case, local, (labels, affine), t1, cortical_meshes)
    entries = [{k: c[k] for k in ("donor", "roi", "kind", "status", "anchor", "y", "note", "graph", "sections")}
               | {"tag": c.get("tag", "representative"), "rgb_stains": list(c["layers"]),
                  "depth_mm": {s: (qc.ORDER.index(s) - qc.ORDER.index(c["anchor"])) * c["spacing"]
                               for s in c["sections"]}} for c in both]
    (output / "selected_paths.json").write_text(json.dumps(dict(
        checkpoint=metadata["checkpoint"], frame=qc.TEMPLATE, center_spacing_um=spacing_um,
        thickness_um=qc.THICKNESS_UM, order=qc.ORDER, stack_normal_mni=[0, -1, 0],
        cutting_direction="hypothetical", close_up_depth_factor=qc.EXPANSION, placements=entries),
        indent=2) + "\n")


# --------------------------------------------------------------------------------------
# montage composed from the placement sheets
# --------------------------------------------------------------------------------------

def crop(path, bounds):
    with Image.open(path) as image:
        w, h = image.size
        x0, y0, x1, y1 = bounds
        return image.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h))).convert("RGB")


def archived_panel(case, name, anatomical=qc.DEFAULT_INPUT / "anatomical"):
    # Panel bounds on the saved 2160 × 750 anatomical figures, including in-panel scale bars.
    bounds = {"local": (0, .172, .329, .878), "cut": (.330, .132, .670, .989),
              "stack": (.696, .189, .993, .875), "mapped_rgb": (.672, .224, 1, .843)}
    return crop(anatomical / "virtual_sections" / f"{qc.slug(case)}_{case['tag']}.png", bounds[name])


def tissue(ax, case, letter, *, detail=False):
    """Native RGB / HALO panel of a montage (A12 stage-4 sheet, DLPFC review, or MTG maps)."""
    from . import scene

    donor, roi, stain = case["donor"], case["roi"], case["anchor"]
    if roi.startswith("A12"):
        path = qc.STAGE4_NATIVE / f"{donor}-A12-{stain}_{roi[-1]}.png"
        bounds = (.337, .164, .669, .939) if detail else (0, .146, .331, .939)
        title = f"{stain} · CA and dentate detail" if detail else f"{stain} · native RGB / HALO"
        panel(ax, f"{letter}  {title}", crop(path, bounds))
    elif roi == "DLPFC":
        if detail and not case["rgb_stains"]:
            panel(ax, f"{letter}  NeuN · archived mapped RGB / HALO", archived_panel(case, "mapped_rgb"))
            return
        # The native review's upper row is NeuN, LFB, AT.
        bounds = (0, .061, .337, .496) if detail else (.337, .071, .666, .496)
        source = qc.DLPFC / donor / "native_rgb_halo.png"
        panel(ax, f"{letter}  {'NeuN · native RGB / HALO' if detail else 'LFB · native RGB'}",
              crop(source, bounds))
    else:
        from prepare_qnp_section_particles import LAYER_ORDER
        from .panels import LAYER_COLORS

        job = scene.qnp_job(scene.load_project_config(), f"{donor}_MTG")
        stain = "NEUN" if detail else "LFB"
        maps = scene.load_qnp_map(job, stain)
        raster = maps["rgb"]
        ax.imshow(raster.array, extent=raster.extent)
        mask = maps["mask"].array
        rows, cols = mask.nonzero()
        x0, y0 = raster.origin
        px, py = raster.px
        ax.set(xlim=(x0 + cols.min() * px - 1, x0 + cols.max() * px + 1),
               ylim=(y0 + rows.max() * py + 1, y0 + rows.min() * py - 1))
        if stain == "NEUN" and "layers" in maps:
            labels = maps["layers"].array
            # HALO raster and RGB share the same saved pixel grid.
            halo = {name: labels == n for n, name in enumerate(LAYER_ORDER, start=1)}
            for name, region in halo.items():
                if region.any():
                    ax.contour(x0 + px * np.arange(region.shape[1]), y0 + py * np.arange(region.shape[0]), region,
                               levels=[.5], linewidths=.65, colors=[LAYER_COLORS[name]])
        scale_bar(ax, 5)
        panel(ax, f"{letter}  {'NeuN · native RGB / HALO' if detail else 'LFB · native RGB'}")


def montage_specimen(out, case, manifest, view):
    fig = plt.figure(figsize=(15.5, 10), facecolor=BG)
    header(fig, f"{case['donor']}  /  {case['roi']}", f"{qc.status(case)}  |  {case['kind']}  |  MNI y {case['y']:+g} mm")
    grid = fig.add_gridspec(2, 3, left=.047, right=.953, top=.834, bottom=.084, wspace=.17, hspace=.30)
    glass(fig.add_subplot(grid[0, 0]), view, "A  Template placement")
    panel(fig.add_subplot(grid[0, 1]), "B  Local anatomy and mapped tissue", archived_panel(case, "local"))
    panel(fig.add_subplot(grid[0, 2]), "C  Atlas cut face", archived_panel(case, "cut"))
    stack_panel(grid[1, 0], fig, case, manifest, "D", archived_panel(case, "stack"))
    tissue(fig.add_subplot(grid[1, 1]), case, "E")
    tissue(fig.add_subplot(grid[1, 2]), case, "F", detail=True)
    fig.text(.047, .032, f"{case['note']}  ·  {manifest['center_spacing_um']:g} µm center spacing  ·  "
             f"{manifest['thickness_um']:g} µm nominal thickness  ·  caudal cutting direction assumed",
             fontsize=9, color=MUTED)
    fig.savefig(out / f"{qc.slug(case)}.png", dpi=170)
    plt.close(fig)


def montage_overview(out, primary, manifest, view):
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
        ax.text(.05 + i * .49, .95, f"H20.33.{donor}", va="top", color=INK, weight="bold", fontsize=10)
        ax.text(.05 + i * .49, .68, "    ".join(lines[:2]) + "\n" + "    ".join(lines[2:]),
                va="top", color=MUTED, fontsize=9, linespacing=1.5)
    ax.text(.05, .01, "C  Conditional   ·   U  Unresolved, exploratory", color=MUTED, fontsize=9)
    ax = fig.add_subplot(left[2])
    panel(ax, "Working sequence")
    order_key(ax, manifest["order"], y=.49)
    ax.text(.5, .035, "5 µm spacing and thickness · one plane per duplex", color=MUTED,
            ha="center", transform=ax.transAxes, fontsize=9)
    right = outer[1].subgridspec(4, 3, height_ratios=(.14, 1, .14, 1), hspace=.17, wspace=.12)
    for row, key in enumerate(("H20.33.034_A12_L", "H20.33.043_MTG")):
        case = next(p for p in primary if qc.slug(p) == key)
        head = fig.add_subplot(right[2 * row, :])
        head.axis("off")
        name = "034 left A12 crop" if row == 0 else "043 MTG · A7 block"
        tag = "Conditional tail placement" if row == 0 else "Unresolved · representative exploratory hypothesis"
        head.text(0, .46, f"{name}  /  {tag}  /  y {case['y']:+g} mm", fontweight="semibold", color=INK, fontsize=13)
        r = 2 * row + 1
        letter = "BCD" if row == 0 else "EFG"
        panel(fig.add_subplot(right[r, 0]), f"{letter[0]}  Atlas cut face", archived_panel(case, "cut"))
        panel(fig.add_subplot(right[r, 1]), f"{letter[1]}  RGB stack · {manifest['close_up_depth_factor']}× depth",
              archived_panel(case, "stack"))
        tissue(fig.add_subplot(right[r, 2]), case, letter[2], detail=row == 1)
    fig.text(.047, .034, "True scale in template view  ·  caudal cutting direction assumed  ·  "
             "A12 left and right are regional crops from the same slide series", color=MUTED, fontsize=10)
    fig.savefig(out / "project_overview.png", dpi=180)
    plt.close(fig)


def montage_alternatives(out, primary, choices):
    cases = [primary, *choices]
    fig = plt.figure(figsize=(4.5 * len(cases), 8.5), facecolor=BG)
    header(fig, f"{primary['donor']}  /  {primary['roi']} alternatives",
           "Unresolved · separate exploratory hypotheses from the saved review")
    grid = fig.add_gridspec(2, len(cases), left=.047, right=.953, top=.832, bottom=.069, wspace=.12, hspace=.23)
    for i, case in enumerate(cases):
        name = case["note"] if i else "Representative · " + case["note"]
        panel(fig.add_subplot(grid[0, i]), f"{chr(65 + i)}  {name}\nMNI y {case['y']:+g} mm", archived_panel(case, "local"))
        panel(fig.add_subplot(grid[1, i]), "Atlas cut face", archived_panel(case, "cut"))
    fig.savefig(out / f"{qc.slug(primary)}_alternatives.png", dpi=165)
    plt.close(fig)


def render_montage(output, manifest):
    entries = manifest["placements"]
    primary = [p for p in entries if p["tag"] == "representative"]
    _, brain, cases = qc.saved_cases(manifest, primary)
    views = {"combined": shot(cases, brain, front=True),
             **{qc.slug(case): shot([case], brain, front=True) for case in cases}}
    (output / "specimens").mkdir(parents=True, exist_ok=True)
    (output / "alternatives").mkdir(exist_ok=True)
    montage_overview(output, primary, manifest, views["combined"])
    for case in primary:
        montage_specimen(output / "specimens", case, manifest, views[qc.slug(case)])
        group = [p for p in entries if qc.slug(p) == qc.slug(case) and p["tag"] != "representative"]
        if group:
            montage_alternatives(output / "alternatives", case, group)


# --------------------------------------------------------------------------------------
# linked complete-ROI montages
# --------------------------------------------------------------------------------------

def complete_and_local(cases, territories, local_meshes, eye, focus, local_focus, *, window=(1800, 1350)):
    """Complete unclipped ROI view and the local cutaway view sharing one viewing direction."""
    region = shot(cases, meshes=local_meshes, front=True, eye=eye, camera_points=local_focus,
                  return_camera=True, orient=True, window_size=window)
    complete = full_view(cases, territories, eye, focus=focus, window=window)
    return complete, region


def full_view(cases, territories, eye, *, focus=None, window=(1800, 1350)):
    meshes = [t["render"] for t in territories.values()]
    if focus is None:
        focus = np.vstack([m.points for _, m, _ in meshes])
    return shot(cases, meshes=meshes, eye=eye, front=True, camera_points=focus,
                return_camera=True, orient=True, window_size=window)


def support_world(data):
    return np.vstack([data["mapped"], data["mapped_border"]])


def case_geometry(case, saved, cortex_mesh, territories):
    data = qc.load_native(case, saved)
    if case["roi"].startswith("A12"):
        review, surfaces = hippocampal_review(case)
        longitudinal = {k: m for k, m in surfaces if k in (60, 62, 63)}
        meshes = [(ATLAS_COLORS[k], m) for k, m in surfaces if k not in longitudinal]
    else:
        review, longitudinal = None, {}
        frontal = case["roi"] == "DLPFC"
        meshes = [(c, m) for name, c, m in cortex_mesh if (name in ("MFG", "SFG")) == frontal]
    points = data["mapped"][:, [0, 2]]
    support = np.vstack([points, data["mapped_border"][:, [0, 2]]])
    lo, hi = support.min(0), support.max(0)
    face = np.vstack([lo - 6., hi + 6.])
    outside = [embed(square_perimeter(face), depth) for depth in (case["y"] - 5, case["y"] + 5)]
    meshes += [(ATLAS_COLORS[code], mesh) for code, mesh in longitudinal.items()]
    eye = qc.VIEW_EYES[case["roi"]]
    # The complete ROI view is unclipped; only the explicitly local cutaway clips its surfaces.
    complete_focus = np.vstack([*(t["render"][1].points for t in territories.values()), support_world(data)])
    complete, region = complete_and_local([case], territories, cutaway(meshes, plane_y=case["y"]), eye,
                                          complete_focus, np.vstack(outside))
    tissue_edges = [embed(data["to_plane"](ring), case["y"])
                    for ring in sorted(data["tissue"], key=len, reverse=True)[:4]]
    data.update(face=face, review=review, plane=embed(square_perimeter(face), case["y"]),
                region=region, complete=complete, territories=territories, tissue_edges=tissue_edges)
    return data


def coronal(ax, case, data, atlas, t1, title):
    from review_qnp_hippocampus_stage3 import transport_rings

    lo, hi = data["face"]
    review = data["review"]
    if review is not None:
        review.local = (lo[0], hi[0], lo[1], hi[1])
        review.anatomy(ax, case["y"], True)
        if case["rings"]:
            transport_rings(ax, case["rings"], light_halo=True)
        key = [Rectangle((0, 0), 1, 1, fc=ATLAS_COLORS[i], label=ATLAS_REVIEW_LABELS[i])
               for i in review.present_codes(case["y"]) if i in (60, 62, 63, 638, 641, 756, 758)]
    else:
        key = cortical_face(ax, case, atlas, t1, (lo[0], hi[0], lo[1], hi[1]))
        scale_bar(ax, 5)
    for ring in data["tissue"]:
        ax.plot(*data["to_plane"](ring).T, color="#283f50", lw=.75)
    if case["roi"] == "MTG":
        for rings, color in data["annotations"].values():
            for ring in rings:
                ax.plot(*data["to_plane"](ring).T, color=color, lw=.7, alpha=.8)
    if data["rgb"] is None:
        xz = data["mapped"][:, [0, 2]]
        ax.scatter(*xz.T, s=1.6, c="#844c73", alpha=.4, linewidths=0, rasterized=True)
    mark_detail(ax, data["mapped_border"][:, [0, 2]])
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal",
           xlabel="MNI x (mm) · L− / R+", ylabel="MNI z (mm)")
    ax.tick_params(labelsize=7)
    ax.xaxis.label.set_size(8)
    ax.yaxis.label.set_size(8)
    if key:
        ax.legend(handles=key, fontsize=6, ncols=2, loc="lower left", framealpha=.86)
    ax.set_title(title, loc="left", fontsize=11, weight="semibold", color=INK)


def linked_specimen(out, saved, case, manifest, whole, data, atlas, t1):
    hip = saved["roi"].startswith("A12")
    fig = plt.figure(figsize=(23, 13), facecolor=BG)
    header(fig, f"{saved['donor']}  /  {saved['roi']}",
           f"{qc.status(saved)}  |  {saved['kind']}  |  {saved['anchor']} anchor at MNI y {saved['y']:+g} mm")
    rows = fig.add_gridspec(2, 1, height_ratios=(1.18, 1), left=.054, right=.958,
                            top=.834, bottom=.122, hspace=.38)
    top = rows[0].subgridspec(1, 4, width_ratios=(.77, 1.47, 1.22, .99), wspace=.18)
    left = top[0].subgridspec(2, 1, height_ratios=(1.05, 1), hspace=.35)
    a = fig.add_subplot(left[0])
    b, c, cut = [fig.add_subplot(top[i]) for i in (1, 2, 3)]
    camera_panel(a, whole, "A  Template placement", 20)
    badge(a, whole, np.mean(data["mapped"], axis=0), 1, REGION)
    title = "B  Complete ipsilateral formation" if hip else (
        "B  Complete MTG" if saved["roi"] == "MTG" else "B  Frontal territories")
    complete_panel(b, data, title)
    b.text(.99, .97, "1", transform=b.transAxes, color=REGION, weight="bold", fontsize=12,
           ha="right", va="top")
    regional_panel(c, data, "C  Local anatomy · posterior cutaway")
    coronal(cut, case, data, atlas, t1, "D  Coronal face · mapped anchor")
    viewport = pixels(data["complete"], aperture(data["region"]))
    linked(b, c, viewport[np.argmax(viewport[:, 0])], dest=(0, .60))
    plane = pixels(data["region"], data["plane"])
    linked(c, cut, plane[np.argmax(plane[:, 0])], dest=(0, .66))
    if saved["roi"] == "DLPFC":
        b.text(.5, -.08, "Gyral and Brodmann territories shown independently", transform=b.transAxes,
               color=MUTED, fontsize=8, ha="center")
    stack_panel(left[1], fig, saved, manifest, "S", archived_panel(saved, "stack") if len(saved["rgb_stains"]) > 1 else None,
                compact=True)

    bottom = rows[1].subgridspec(1, 4, width_ratios=(1.24, 1., 1., 1.09), wspace=.29)
    if hip:
        native = bottom[0].subgridspec(2, 1, height_ratios=(4.15, 1), hspace=.29)
        d = fig.add_subplot(native[0])
        source_slide(fig.add_subplot(native[1]), data["crop_meta"])
    else:
        d = fig.add_subplot(bottom[0])
    e, f = [fig.add_subplot(bottom[i]) for i in (1, 2)]
    title = "Complete native crop" if hip else "Complete native section" if data["rgb"] is not None else "Complete native LFB support"
    complete_native(d, data, f"E  {title}")
    if data["rgb"] is None:
        native_image(e, data, data["window"], show_rgb=False)
        e.set_title("F  LFB tissue-area zoom", loc="left", fontsize=11, weight="semibold")
        panel(f, "G  NeuN · archived mapped RGB", archived_panel(saved, "mapped_rgb"),
              detail="Different stain · exploratory context")
    else:
        show_interface = saved["roi"] == "MTG"
        native_image(e, data, data["window"], show_interface=show_interface)
        native_image(f, data, data["window"], show_rgb=False, show_interface=show_interface)
        if show_interface:
            e.text(.5, -.24, "Dashed: saved gray–white likelihood midpoint",
                   ha="center", transform=e.transAxes, fontsize=7, color=MUTED)
        e.set_title(f"F  {data['cue']} · RGB" + (" / HALO" if data["annotations"] else ""),
                    loc="left", fontsize=11, weight="semibold")
        f.set_title(f"G  {data['feature']}", loc="left", fontsize=11, weight="semibold")
        f.set_ylabel("")
    if data["rgb"] is not None:
        f.legend(handles=[Patch(fc=color, label=name) for color, name in zip(data["colors"], data["feature_labels"])],
                 loc="upper center", bbox_to_anchor=(.5, -.21), ncols=2, frameon=False, fontsize=7)
    linked(d, e, data["border"].max(0), color=DETAIL, dest=(0, .60))
    measurement_panel(fig, bottom[3], data["biology"], hip)

    fig.text(.054, .047, "A→B→C  Matched orientation · B  Mapped tissue outlined or sampled · C  Virtual cutaway · D↔E  Saved map of the orange window",
             color=REGION, fontsize=9)
    detail = "E→F  Same native window" if data["rgb"] is None else "E→F/G  Same native bounds and scale for the detail panels"
    fig.text(.054, .028, detail, color=DETAIL, fontsize=9)
    fig.text(.957, .036, "5 µm centers / 5 µm nominal thickness · one plane per duplex · caudal direction hypothetical",
             ha="right", color=MUTED, fontsize=8.5)
    fig.text(.957, .019, "Stack key · shaded anchor · dashed slots unshown", ha="right",
             color=MUTED, fontsize=7.5)
    save(fig, out / qc.slug(saved))


def linked_project(out, manifest, combined, results, atlas, t1):
    fig = plt.figure(figsize=(25, 15), facecolor=BG)
    header(fig, "From whole brain to complete anatomy and sampled tissue",
           "Eight investigated placements · three anatomical examples · AHRAv2 / symmetric MNI ICBM 2009b")
    grid = fig.add_gridspec(3, 5, width_ratios=(1.24, 1.56, 1.19, 1.03, 1.05),
                            left=.04, right=.975, top=.831, bottom=.095, hspace=.43, wspace=.25)
    main = fig.add_subplot(grid[:2, 0])
    camera_panel(main, combined, "All placements · true scale", 20)
    for row, (name, color) in enumerate(qc.EXEMPLARS.items(), 1):
        saved, case, data = results[name]
        offset = {1: (-31, 21), 2: (15, -22), 3: (17, 24)}[row]
        badge(main, combined, np.mean(data["mapped"], axis=0), row, color, offset=offset)
        complete, local, cut, native = [fig.add_subplot(grid[row - 1, i]) for i in (1, 2, 3, 4)]
        title = {1: "Complete left hippocampus", 2: "Complete left MTG", 3: "Left frontal territories"}[row]
        complete_panel(complete, data, f"{row}  {title}")
        regional_panel(local, data, "Local anatomy · cutaway")
        coronal(cut, case, data, atlas, t1, f"Atlas face · y {saved['y']:+g} mm")
        complete_native(native, data, f"{saved['anchor']} · native " + ("crop" if data["crop_meta"] else "section"))
        viewport = pixels(data["complete"], aperture(data["region"]))
        linked(complete, local, viewport[np.argmax(viewport[:, 0])], dest=(0, .6))
        cut.set_ylabel("")
        native.set_ylabel("")
        state = "Conditional" if saved["status"] == "Conditional" else "Unresolved · exploratory"
        complete.text(0., -.10, f"{saved['donor']} · {state}", transform=complete.transAxes,
                      color=color, fontsize=9, va="top")
    key = fig.add_subplot(grid[-1, 0])
    panel(key, "Section order hypothesis")
    order_key(key, manifest["order"], y=.59)
    key.text(.5, .18, "5 µm centers and nominal thickness\nOne plane per duplex · caudal direction hypothetical",
             ha="center", color=MUTED, fontsize=9)
    fig.text(.04, .035, "Each solid frame projects the linked local camera. Dashed frames mark coronal cuts. Orange tracks the native tissue window. "
             "Whole-brain and regional viewpoints may differ.", fontsize=10, color=MUTED)
    save(fig, out / "project_overview_linked")


def bilateral_comparison(out, results, anatomy):
    territories = {f"{side}:{name}": value for side in ("L", "R")
                   for name, value in anatomy[f"A12 {side}"].items()}
    groups = [[entry for entry in results.values() if entry[0]["donor"].endswith(donor)
               and entry[0]["roi"].startswith("A12")] for donor in ("034", "043")]
    focus = np.vstack([*(t["render"][1].points for t in territories.values()),
                       *(support_world(entry[2]) for group in groups for entry in group)])
    eye = (0., .74, 1.)
    fig = plt.figure(figsize=(15.5, 8.2), facecolor=BG)
    header(fig, "Bilateral hippocampal sampling",
           "Complete AHRAv2 head, body and tail · identical viewing direction and scale for both donors")
    grid = fig.add_gridspec(1, 2, left=.048, right=.952, top=.82, bottom=.16, wspace=.14)
    records = {}
    for i, group in enumerate(groups):
        donor = group[0][0]["donor"]
        view = full_view([entry[1] for entry in group], territories, eye, focus=focus)
        ax = fig.add_subplot(grid[i])
        camera_panel(ax, view, donor, 10)
        territory_legend(ax, {n: t for n, t in anatomy["A12 L"].items()})
        captions = []
        for saved, case, data in sorted(group, key=lambda entry: entry[0]["roi"]):
            side = saved["roi"][-1]
            badge(ax, view, data["mapped"].mean(0), side, REGION, offset=(11 if side == "L" else -11, 15))
            state = "conditional" if saved["status"] == "Conditional" else "unresolved exploratory"
            captions.append(f"{side} · {saved['anchor']} at y {case['y']:+g} mm · {state}")
        ax.text(.5, -.065, "   |   ".join(captions), transform=ax.transAxes, ha="center",
                color=MUTED, fontsize=9)
        records[donor] = {"camera": view[2], "aperture_xyz_mm": aperture(view).tolist(),
                          "anchor_slugs": [qc.slug(entry[0]) for entry in group]}
    fig.text(.048, .043, "L and R are separately mapped crops from the same six A12 slides within each donor.",
             color=MUTED, fontsize=10)
    save(fig, out / "hippocampal_bilateral_comparison")
    (out / "bilateral_cameras.json").write_text(json.dumps(records, indent=2) + "\n")


def render_linked(out, manifest, only=None):
    """Complete-ROI linked montages; ``only`` restricts to specimen slugs (no project figures)."""
    entries = manifest["placements"]
    primary = [p for p in entries if p["tag"] == "representative"]
    atlas, brain, cases = qc.saved_cases(manifest, primary)
    t1 = qc.atlas_data("icbm2009b_symmetric_template")
    labels, affine = atlas["labels"], atlas["affine"]
    meshes = qc.cortical_meshes(atlas)
    anatomy = qc.full_anatomy((labels, affine), qc.atlas_data("brodmann"))
    (out / "specimens").mkdir(parents=True, exist_ok=True)
    by_slug = {qc.slug(c): c for c in cases}
    records, results = {}, {}
    for saved in primary:
        name = qc.slug(saved)
        if only and name not in only:
            continue
        case = by_slug[name]
        territories = anatomy[saved["roi"]]
        data = case_geometry(case, saved, meshes, territories)
        data["biology"] = biological_measurements(saved, data)
        whole = shot([case], brain, front=True, eye=qc.VIEW_EYES[saved["roi"]], return_camera=True)
        linked_specimen(out / "specimens", saved, case, manifest, whole, data, (labels, affine), t1)
        records[name] = dict(anchor=saved["anchor"], y_mni_mm=case["y"], status=saved["status"],
                             selected_path=saved["sections"][saved["anchor"]]["path"],
                             source_samples=data["source"], native_detail_bounds_xy_mm=data["window"].tolist(),
                             mapped_detail_perimeter_xyz_mm=data["mapped_border"].tolist(),
                             coronal_bounds_xz_mm=data["face"].tolist(), regional_camera=data["region"][2],
                             whole_camera=whole[2], regional_aperture_xyz_mm=aperture(data["region"]).tolist(),
                             complete_roi_camera=data["complete"][2],
                             complete_roi_aperture_xyz_mm=aperture(data["complete"]).tolist(),
                             local_aperture_projected_in_complete_pixels=pixels(
                                 data["complete"], aperture(data["region"])).tolist(),
                             complete_roi_atlas={k: {kk: v for kk, v in t.items() if kk != "render"}
                                                 for k, t in territories.items()},
                             cue=data["cue"], model_source=data["model_source"],
                             model_representation=data["feature"], biological_measurements=data["biology"],
                             projected_regional_aperture_in_whole_pixels=pixels(whole, aperture(data["region"])).tolist(),
                             native_source_slide=data["crop_meta"]["source_wsi"] if data["crop_meta"] else None)
        if name in qc.EXEMPLARS or saved["roi"].startswith("A12"):
            results[name] = (saved, case, data)
    if not only:
        combined = shot(cases, brain, front=True, eye=qc.OVERVIEW_EYE, return_camera=True)
        linked_project(out, manifest, combined, results, (labels, affine), t1)
        bilateral_comparison(out, results, anatomy)
        for name in qc.EXEMPLARS:
            data = results[name][2]
            records[name]["project_aperture_in_whole_pixels"] = pixels(combined, aperture(data["complete"])).tolist()
            records[name]["project_whole_camera"] = combined[2]
    (out / "zoom_regions.json").write_text(json.dumps(records, indent=2) + "\n")
