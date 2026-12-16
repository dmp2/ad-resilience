"""Coordinate-based insets for the QNP montage composer."""

import json
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.colors import to_rgb
from matplotlib.patches import ConnectionPatch, Patch, Polygon, Rectangle
from omics import xlsx
from preprocess.qnp_particles import read_slide
import numpy as np

import compose_qnp_multiscale_montages as montage
import render_qnp_checkpoint_placements as placements
from prepare_qnp_section_particles import LAYER_ORDER
from qnp_hippocampus_stage1_qc import APPEARANCE_COLORS, discs, mixtures, scale_bar, section_inputs
from qnp_hippocampus_stage3_style import HALO_COLORS
from render_qnp_hippocampus_stage3 import medial_temporal_surfaces, scale_note, surface
from review_qnp_hippocampus_stage3 import ReviewAtlas, transport_rings
from skimage.measure import find_contours

REGION = "#14687d"
DETAIL = "#a8441e"
EYE = (-1., 1.5, .56)
MASS_COLORS = np.array([to_rgb("#a14d83"), to_rgb("#526d91")])
EXEMPLARS = {"H20.33.034_A12_L": "#14687d", "H20.33.034_MTG": "#9e481f",
             "H20.33.034_DLPFC": "#77488d"}


def contour(mask, px, origin):
    rings = find_contours(np.pad(mask, 1), .5, positive_orientation="low")
    return [(ring[:, ::-1]-1) * px[::-1] + origin for ring in rings if len(ring) >= 20]


def square_perimeter(limits, n=2):
    lo, hi = np.asarray(limits)
    corners = np.array([lo, [hi[0], lo[1]], hi, [lo[0], hi[1]], lo])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    return np.vstack([*(p + (q-p)*t for p, q in zip(corners[:-1], corners[1:])), lo])


def embed(xz, y):
    return np.column_stack([xz[:, 0], np.full(len(xz), y), xz[:, 1]])


def camera_basis(camera):
    normal = np.asarray(camera["direction"])
    right = np.cross(-normal, [0., 0., 1.])
    right /= np.linalg.norm(right)
    return right, np.cross(right, -normal)


def pixels(view, xyz):
    img, span, camera = view
    h, w = img.shape[:2]
    right, up = camera_basis(camera)
    delta = xyz - np.asarray(camera["focal_point_mm"])
    return np.column_stack([w/2 + delta @ right * h/span, h/2 - delta @ up * h/span])


def aperture(view):
    img, span, camera = view
    h, w = img.shape[:2]
    right, up = camera_basis(camera)
    half = np.array([w/h, 1.]) * span/2
    return camera["focal_point_mm"] + square_perimeter((-half, half)) @ np.stack([right, up])


def linked(source, target, point, *, color=REGION, dest=(0., .5)):
    source.figure.add_artist(ConnectionPatch(
        xyA=point, xyB=dest, coordsA=source.transData, coordsB=target.transAxes,
        color=color, lw=.95, alpha=.73, clip_on=False, zorder=8))


def outline(ax, xy, color, *, linestyle="-", width=1.3):
    ax.add_patch(Polygon(xy, closed=True, fill=False, ec=color, lw=width,
                         ls=linestyle, zorder=7))


def load_native(case, saved):
    donor, roi, anchor = case["donor"], case["roi"], case["anchor"]
    annotations, crop_meta, interfaces = {}, None, []
    model_path, feature_labels = None, None
    if roi.startswith("A12"):
        path = Path(saved["sections"][anchor]["source"])
        with np.load(path) as a:
            if "source_qnp_xy_mm" in a:
                native, mass, mapped = a["source_qnp_xy_mm"], a["source_mass_mm2"], a["mapped_mni_xyz_mm"]
            else:
                native, mass, mapped = a["target_X_qnp"], a["target_nu"], a["target_inverse_MNI"]
        _, cx, _, historic = section_inputs(f"{donor}-A12-{anchor}_{roi[-1]}")
        crop_meta = cx
        px = np.asarray(cx["pixel_size_mm_rc"])
        names = np.asarray(historic["annotation_names"]).astype(str)
        annotations = {key: (contour(mask, px, np.zeros(2)), HALO_COLORS[key.rsplit("-", 1)[0]])
                       for key, mask in zip(names, historic["annotation_masks"])}
        cue = next((key for key in annotations if key.startswith("DG-") and annotations[key][0]), None)
        colors = APPEARANCE_COLORS
        feature, feature_labels = "Fitted OD area", ("OD 1", "OD 2", "OD 3", "OD 4")
        if "fixed_scan" in saved["note"]:
            job = placements.hip_job(donor, roi[-1])
            feature_xy, feature_mass, _ = job.target_scan(anchor, .5)
            names = ("Formation", "EC")
            feature_labels = names[:feature_mass.shape[1]]
            colors = np.array([to_rgb("#27788f"), to_rgb("#ab548b")])[:len(feature_labels)]
            feature = "Fixed-scan HALO area"
            model_path = job.particles / "sections" / job.crop_id(anchor) / "halo" / "joint_0.5mm.npz"
    elif roi == "MTG":
        config = placements.scene.load_project_config()
        job = placements.scene.qnp_job(config, f"{donor}_MTG")
        path = job["_particle_dir"] / f"{job['_slides'][anchor].stem}_tissue_classes_500um.npz"
        with np.load(path) as a:
            native, mass = a["X"][:, :2], a["nu_Sub"]
        mapped = embed(case["layers"][anchor][1](native), case["y"])
        maps = placements.scene.load_qnp_map(job, anchor)
        p_wm = maps["p_wm"]
        masked = np.where(maps["mask"].array, p_wm.array, np.nan)
        interfaces = [ring[:, ::-1] * p_wm.px + p_wm.origin
                      for ring in find_contours(masked, .5) if len(ring) >= 20]
        raster = maps.get("layers")
        if raster is not None:
            annotations = {key: (contour(raster.array == i, raster.px[::-1], raster.origin),
                                 montage.LAYER_COLORS[key]) for i, key in enumerate(LAYER_ORDER, 1)}
        cue = "L1" if "L1" in annotations and annotations["L1"][0] else None
        colors, feature = MASS_COLORS, "NeuN gray–white area"
        if donor.endswith("034"):
            model_path = job["_aligned_dir"] / "consensus_NEUN_LFB_AT_tissue_classes_500um.npz"
            with np.load(model_path) as a:
                feature_xy, feature_mass = a["X"][:, :2], a["nu_Sub"]
            feature = "Consensus gray–white area"
    else:
        path = next((placements.DLPFC / donor / "anatomical_review").glob(
            "lfb_·_frontal_support_LFB_+20.5.npz" if donor.endswith("034") else
            "lfb_·_best_tested_plane_LFB_+25.5.npz"))
        with np.load(path) as a:
            native, mass, mapped = a["source_qnp_xy_mm"], a["source_mass_mm2"], a["mapped_mni_xyz_mm"]
            matrix = a["slide_xy1_to_mni_xyz1_mm"]
        cue = None
        colors, feature = MASS_COLORS, "LFB gray–white area"

    if case["layers"]:
        raster, to_plane = case["layers"][anchor]
        rgb, mask, px, origin = raster
        tissue = contour(mask, np.asarray(px), origin)
    else:
        rgb, px, origin, tissue = None, None, None, []
        def to_plane(points):
            return (np.column_stack([points, np.ones(len(points))]) @ matrix.T)[:, [0, 2]]

    # A stable anatomical cue within one observed section. Use the aggregate tissue samples
    # if the selected anchor has no HALO annotation.
    if roi == "DLPFC":
        white = mass[:, 1] / np.maximum(mass.sum(1), 1e-12)
        mixed = native[(white > .30) & (white < .70)]
        src = mixed if len(mixed) else native
        cue = "Gray–white transition" if len(mixed) else None
    else:
        src = np.vstack(annotations[cue][0]) if cue else native
    center = np.percentile(src, 50, axis=0)
    center = src[np.argmin(np.linalg.norm(src-center, axis=1))]
    if roi == "DLPFC" and cue:
        center = src[np.argmin(np.linalg.norm(src-np.median(native, axis=0), axis=1))]
    half = np.clip(np.ptp(native, axis=0).max() * .18, 2.5, 4.5)
    window = np.vstack([center-half, center+half])
    border = square_perimeter(window, 35)
    mapped_border = embed(to_plane(border), case["y"])
    return dict(rgb=rgb, px=px, origin=origin, tissue=tissue, annotations=annotations,
                native=native, mass=mass, mapped=mapped, to_plane=to_plane, window=window,
                border=border, mapped_border=mapped_border, colors=colors, feature=feature,
                cue=cue or "sampled tissue", source=str(path), crop_meta=crop_meta,
                feature_xy=feature_xy if model_path is not None else native,
                feature_mass=feature_mass if model_path is not None else mass,
                feature_labels=feature_labels or ("Gray", "White"), model_source=str(model_path or path),
                interfaces=interfaces)


HIP_CODES = (60, 62, 63)
FRONTAL_AREAS = {
    "BA8": ((516, 517, 518), "#778448"),
    "BA9": ((520, 521), "#9975aa"),
    "BA9/46": ((523, 524), "#c486a2"),
    "BA46": ((525, 526, 527), "#b57c46"),
}


def full_surfaces(labels, affine, definitions, side):
    """Mesh full ipsilateral atlas labels and retain their native voxel extents."""
    x = affine[0, 3] + affine[0, 0] * np.arange(labels.shape[0])
    hemisphere = (x < 0 if side == "L" else x > 0)[:, None, None]
    territories = {}
    for name, codes, color, alpha in definitions:
        lut = np.zeros(int(labels.max()) + 1, dtype=bool)
        lut[list(codes)] = True
        mask = lut[labels] & hemisphere
        mesh = surface(mask, affine)
        if mesh.n_cells > 100_000:
            mesh = mesh.decimate(1 - 100_000 / mesh.n_cells)
        territories[name] = {
            "render": (color, mesh, alpha),
            "atlas_ids": list(codes), "side": side,
            "native_voxels": int(mask.sum()), "surface_bounds_mni_mm": list(mesh.bounds),
        }
    return territories


def full_anatomy(cortex, brodmann):
    def cortical(names, opacities):
        return [(name, (placements.CORTEX[name][0],), placements.CORTEX[name][1], alpha)
                for name, alpha in zip(names, opacities)]

    mtg = full_surfaces(*cortex, cortical(("MTG", "STG", "ITG", "FuG"), (.28, .08, .09, .065)), "L")
    frontal = full_surfaces(*cortex, cortical(("MFG", "SFG"), (.15, .15)), "L")
    frontal.update(full_surfaces(*brodmann,
                                 [(n, ids, color, .19) for n, (ids, color) in FRONTAL_AREAS.items()], "L"))
    hip_defs = [(placements.ATLAS_REVIEW_LABELS[k], (k,), placements.ATLAS_COLORS[k], .32) for k in HIP_CODES]
    hips = {side: full_surfaces(*brodmann, hip_defs, side) for side in ("L", "R")}
    return {"MTG": mtg, "DLPFC": frontal, **{f"A12 {side}": meshes for side, meshes in hips.items()}}


def view_eye(roi):
    if roi == "MTG":
        return (-1.65, .75, .58)
    if roi == "DLPFC":
        return (-1.3, 1.15, .88)
    return (1.1 if roi.endswith("R") else -1.1, .71, .73)


def full_view(cases, territories, eye, *, focus=None):
    meshes = [t["render"] for t in territories.values()]
    if focus is None:
        focus = np.vstack([m.points for _, m, _ in meshes])
    return placements.screenshot(cases, meshes=meshes, eye=eye, front=True, camera_points=focus,
                                 return_camera=True, orient=True, window_size=(1800, 1350))


def support_world(data):
    return np.vstack([data["mapped"], data["mapped_border"]])


def case_geometry(case, saved, cortex_mesh, territories):
    data = load_native(case, saved)
    if case["roi"].startswith("A12"):
        review = ReviewAtlas(placements.hip_job(case["donor"], case["roi"][-1]), depth=case["y"])
        surfaces = medial_temporal_surfaces(review)
        longitudinal = {k: m for k, m in surfaces if k in (60, 62, 63)}
        meshes = [(placements.ATLAS_COLORS[k], m) for k, m in surfaces if k not in longitudinal]
    else:
        review, longitudinal = None, {}
        frontal = case["roi"] == "DLPFC"
        meshes = [(c, m) for name, c, m in cortex_mesh if (name in ("MFG", "SFG")) == frontal]
    clip = [(c, m.clip(normal=(0, 1, 0), origin=(0, case["y"], 0), invert=True)) for c, m in meshes]
    points = data["mapped"][:, [0, 2]]
    support = np.vstack([points, data["mapped_border"][:, [0, 2]]])
    lo, hi = support.min(0), support.max(0)
    face = np.vstack([lo-6., hi+6.])
    outside = [embed(square_perimeter(face), depth) for depth in (case["y"]-5, case["y"]+5)]
    clip.extend((placements.ATLAS_COLORS[code], mesh.clip(
        normal=(0, 1, 0), origin=(0, case["y"], 0), invert=True)) for code, mesh in longitudinal.items())
    eye = view_eye(case["roi"])
    # The next ROI view is complete; only this explicitly local cutaway clips its surfaces.
    region = placements.screenshot([case], meshes=[(c, m) for c, m in clip if m.n_points],
                                   front=True, eye=eye, camera_points=np.vstack(outside),
                                   return_camera=True, orient=True, window_size=(1800, 1350))
    complete_focus = np.vstack([*(t["render"][1].points for t in territories.values()), support_world(data)])
    complete = full_view([case], territories, eye, focus=complete_focus)
    tissue_edges = [embed(data["to_plane"](ring), case["y"])
                    for ring in sorted(data["tissue"], key=len, reverse=True)[:4]]
    data.update(face=face, review=review, plane=embed(square_perimeter(face), case["y"]),
                region=region, complete=complete, territories=territories, tissue_edges=tissue_edges)
    return data


def coronal(ax, case, data, atlas, t1, title):
    lo, hi = data["face"]
    review = data["review"]
    if review is not None:
        review.local = (lo[0], hi[0], lo[1], hi[1])
        review.anatomy(ax, case["y"], True)
        if case["rings"]:
            transport_rings(ax, case["rings"], light_halo=True)
        key = [Rectangle((0,0), 1, 1, fc=placements.ATLAS_COLORS[i], label=placements.ATLAS_REVIEW_LABELS[i])
               for i in review.present_codes(case["y"]) if i in (60, 62, 63, 638, 641, 756, 758)]
    else:
        key = placements.cortical_face(ax, case, atlas, t1, (lo[0], hi[0], lo[1], hi[1]))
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
    ax.set_title(title, loc="left", fontsize=11, weight="semibold", color=montage.INK)


def native_image(ax, data, bounds, *, show_rgb=True, show_interface=False):
    lo, hi = bounds
    rgb = data["rgb"]
    if show_rgb and rgb is not None:
        dy, dx = data["px"]
        ox, oy = data["origin"]
        h, w = rgb.shape[:2]
        ax.imshow(rgb, extent=(ox-dx/2, ox+(w-.5)*dx, oy+(h-.5)*dy, oy-dy/2), origin="upper")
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


def mark_detail(ax, points):
    outline(ax, points, DETAIL, width=1.65)
    x, y = points[np.argmin(points[:, 0])]
    ax.annotate("ROI", (x, y), xytext=(2, 3), textcoords="offset points", va="bottom",
                color="white", fontsize=6, weight="bold",
                bbox=dict(fc=DETAIL, ec="none", pad=1.4), zorder=9)


def camera_panel(ax, view, title, mm):
    img, span, _ = view
    montage.panel(ax, title, img)
    scale_note(ax, img, mm, span, position=(.88, .12) if mm == 20 else (.88, .92))


def save(fig, name):
    for extension in (".png", ".pdf"):
        fig.savefig(name.parent / (name.name + extension), dpi=195)
    plt.close(fig)


def badge(ax, view, world, number, color, *, offset=(12, 12)):
    xy, = pixels(view, np.asarray(world)[None, :])
    ax.scatter(*xy, s=38, facecolor="none", edgecolor=color, lw=1.6, zorder=10)
    ax.annotate(str(number), xy, xytext=offset, textcoords="offset points", ha="center",
                va="center", color="white", fontsize=9, weight="bold", zorder=11,
                bbox=dict(boxstyle="circle,pad=.28", fc=color, ec="white", lw=.9),
                arrowprops=dict(arrowstyle="-", color=color, lw=1, shrinkB=4))


def regional_panel(ax, data, title):
    camera_panel(ax, data["region"], title, 10)
    outline(ax, pixels(data["region"], data["plane"]), REGION, linestyle="--")


def territory_legend(ax, territories):
    handles = [Patch(fc=t["render"][0], label=name.split(":")[-1]) for name, t in territories.items()]
    ax.legend(handles=handles, loc="upper left", ncols=3, fontsize=8, frameon=True, framealpha=.75,
              handlelength=1.25, columnspacing=.85, borderpad=.25)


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


def complete_native(ax, data, title):
    lo, hi = data["native"].min(0), data["native"].max(0)
    if data["tissue"]:
        xy = np.vstack(data["tissue"])
        lo, hi = np.minimum(lo, xy.min(0)), np.maximum(hi, xy.max(0))
    native_image(ax, data, np.vstack([np.minimum(lo, data["window"][0])-1,
                                      np.maximum(hi, data["window"][1])+1]))
    mark_detail(ax, data["border"])
    ax.set_title(title, loc="left", fontsize=12, weight="semibold", color=montage.INK)



def source_slide(ax, cx):
    slide = read_slide(cx["source_wsi"])
    dy, dx = slide.px_mm
    h, w = slide.rgb.shape[:2]
    ax.imshow(slide.rgb, extent=(0, w*dx, h*dy, 0))
    box = np.asarray(cx["crop_baseline_bounds_xy"]) * slide.mpp_baseline_um/1000
    outline(ax, square_perimeter(box), REGION, width=1.4)
    ax.set_axis_off()
    ax.text(1.04, .58, "Paired A12 source slide", transform=ax.transAxes, va="center",
            fontsize=8, color=montage.MUTED)


@lru_cache(maxsize=3)
def biological_table(tab):
    book = next(Path("data/raw/sea-ad").glob("*_specimen_metadata/*quantitative-neuropathology*.xlsx"))
    return book, xlsx.read_records(book, tab)


def biological_measurements(saved, data):
    hip = saved["roi"].startswith("A12")
    tab = "Hip-MEC" if hip else "MTG" if saved["roi"] == "MTG" else "DFC"
    source, rows = biological_table(tab)
    if hip:
        side = saved["roi"][-1]
        region_names = [f"{name}-{side}" for name in ("CA1", "CA2", "CA3", "CA4", "DG", "Sub")]
        labels = ["CA1", "CA2", "CA3", "CA4", "DG", "Sub"]
        pathology = "GFAP" if saved["anchor"] == "GFAP" else "AT8"
    else:
        region_names = list(placements.scene.QNP_TABLE_LAYERS)
        labels = list(placements.scene.QNP_TABLE_LAYERS.values())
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
        colors = [HALO_COLORS.get("SB" if l == "Sub" else l, "#4d8092") if hip else montage.LAYER_COLORS[l]
                  for l in labels]
        ax.bar(pos, values, width=.64, color=colors, alpha=.83)
        for x, region_label in zip(pos, labels):
            if region_label == biology["highlighted"]:
                ax.axvspan(x-.44, x+.44, color=DETAIL, alpha=.09, zorder=0)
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
                    fontsize=8, color=montage.MUTED)


def specimen(out, saved, case, manifest, whole, data, atlas, t1):
    hip = saved["roi"].startswith("A12")
    fig = plt.figure(figsize=(23, 13), facecolor=montage.BG)
    montage.header(fig, f"{saved['donor']}  /  {saved['roi']}",
                   f"{montage.status(saved)}  |  {saved['kind']}  |  {saved['anchor']} anchor at MNI y {saved['y']:+g} mm")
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
               color=montage.MUTED, fontsize=8, ha="center")
    montage.stack_panel(left[1], fig, saved, manifest, "S", compact=True)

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
        montage.panel(f, "G  NeuN · archived mapped RGB", montage.archived_panel(saved, "mapped_rgb"),
                      detail="Different stain · exploratory context")
    else:
        show_interface = saved["roi"] == "MTG"
        native_image(e, data, data["window"], show_interface=show_interface)
        native_image(f, data, data["window"], show_rgb=False, show_interface=show_interface)
        if show_interface:
            e.text(.5, -.24, "Dashed: saved gray–white likelihood midpoint",
                   ha="center", transform=e.transAxes, fontsize=7, color=montage.MUTED)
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
             ha="right", color=montage.MUTED, fontsize=8.5)
    fig.text(.957, .019, "Stack key · shaded anchor · dashed slots unshown", ha="right",
             color=montage.MUTED, fontsize=7.5)
    save(fig, out / montage.slug(saved))


def project(out, manifest, combined, results, atlas, t1):
    fig = plt.figure(figsize=(25, 15), facecolor=montage.BG)
    montage.header(fig, "From whole brain to complete anatomy and sampled tissue",
                   "Eight investigated placements · three anatomical examples · AHRAv2 / symmetric MNI ICBM 2009b")
    grid = fig.add_gridspec(3, 5, width_ratios=(1.24, 1.56, 1.19, 1.03, 1.05),
                           left=.04, right=.975, top=.831, bottom=.095, hspace=.43, wspace=.25)
    main = fig.add_subplot(grid[:2, 0])
    camera_panel(main, combined, "All placements · true scale", 20)
    for row, (slug, color) in enumerate(EXEMPLARS.items(), 1):
        saved, case, data = results[slug]
        offset = {1: (-31, 21), 2: (15, -22), 3: (17, 24)}[row]
        badge(main, combined, np.mean(data["mapped"], axis=0), row, color, offset=offset)
        complete, local, cut, native = [fig.add_subplot(grid[row-1, i]) for i in (1, 2, 3, 4)]
        name = {1: "Complete left hippocampus", 2: "Complete left MTG", 3: "Left frontal territories"}[row]
        complete_panel(complete, data, f"{row}  {name}")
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
    montage.panel(key, "Section order hypothesis")
    montage.order_key(key, manifest, y=.59)
    key.text(.5, .18, "5 µm centers and nominal thickness\nOne plane per duplex · caudal direction hypothetical",
             ha="center", color=montage.MUTED, fontsize=9)
    fig.text(.04, .035, "Each solid frame projects the linked local camera. Dashed frames mark coronal cuts. Orange tracks the native tissue window. "
             "Whole-brain and regional viewpoints may differ.", fontsize=10, color=montage.MUTED)
    save(fig, out / "project_overview_linked")


def bilateral_comparison(out, results, anatomy):
    territories = {f"{side}:{name}": value for side in ("L", "R")
                   for name, value in anatomy[f"A12 {side}"].items()}
    groups = [[entry for entry in results.values() if entry[0]["donor"].endswith(donor)
               and entry[0]["roi"].startswith("A12")] for donor in ("034", "043")]
    focus = np.vstack([*(t["render"][1].points for t in territories.values()),
                       *(support_world(entry[2]) for group in groups for entry in group)])
    eye = (0., .74, 1.)
    fig = plt.figure(figsize=(15.5, 8.2), facecolor=montage.BG)
    montage.header(fig, "Bilateral hippocampal sampling",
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
                color=montage.MUTED, fontsize=9)
        records[donor] = {"camera": view[2], "aperture_xyz_mm": aperture(view).tolist(),
                          "anchor_slugs": [montage.slug(entry[0]) for entry in group]}
    fig.text(.048, .043, "L and R are separately mapped crops from the same six A12 slides within each donor.",
             color=montage.MUTED, fontsize=10)
    save(fig, out / "hippocampal_bilateral_comparison")
    (out / "bilateral_cameras.json").write_text(json.dumps(records, indent=2) + "\n")


def linked_montages(out, manifest, primary, only=None):
    atlas, brain, cases = montage.saved_cases(manifest, primary)
    t1 = placements.atlas_data("icbm2009b_symmetric_template")
    labels, affine = atlas["labels"], atlas["affine"]
    sampled = affine @ np.diag([2, 2, 2, 1])
    coarse = labels[::2, ::2, ::2]
    left = sampled[0, 3] + sampled[0, 0] * np.arange(coarse.shape[0]) < 0
    meshes = [(name, color, placements.fm._surface((coarse == code) & left[:, None, None], sampled))
              for name, (code, color) in placements.CORTEX.items()]
    anatomy = full_anatomy((labels, affine), placements.atlas_data("brodmann"))
    (out / "specimens").mkdir(parents=True, exist_ok=True)
    by_slug = {montage.slug(c): c for c in cases}
    records, results = {}, {}
    for saved in primary:
        slug = montage.slug(saved)
        if only and slug not in only:
            continue
        case = by_slug[slug]
        territories = anatomy[saved["roi"]]
        data = case_geometry(case, saved, meshes, territories)
        data["biology"] = biological_measurements(saved, data)
        whole = placements.screenshot([case], brain, front=True, eye=view_eye(saved["roi"]), return_camera=True)
        specimen(out / "specimens", saved, case, manifest, whole, data, (labels, affine), t1)
        records[slug] = dict(anchor=saved["anchor"], y_mni_mm=case["y"], status=saved["status"],
                             selected_path=saved["sections"][saved["anchor"]]["path"],
                             source_samples=data["source"], native_detail_bounds_xy_mm=data["window"].tolist(),
                             mapped_detail_perimeter_xyz_mm=data["mapped_border"].tolist(),
                             coronal_bounds_xz_mm=data["face"].tolist(), regional_camera=data["region"][2],
                             whole_camera=whole[2], regional_aperture_xyz_mm=aperture(data["region"]).tolist(),
                             complete_roi_camera=data["complete"][2],
                             complete_roi_aperture_xyz_mm=aperture(data["complete"]).tolist(),
                             local_aperture_projected_in_complete_pixels=pixels(
                                 data["complete"], aperture(data["region"])).tolist(),
                             complete_roi_atlas={name: {k: v for k, v in t.items() if k != "render"}
                                                 for name, t in territories.items()},
                             cue=data["cue"], model_source=data["model_source"],
                             model_representation=data["feature"], biological_measurements=data["biology"],
                             projected_regional_aperture_in_whole_pixels=pixels(whole, aperture(data["region"])).tolist(),
                             native_source_slide=data["crop_meta"]["source_wsi"] if data["crop_meta"] else None)
        if slug in EXEMPLARS or saved["roi"].startswith("A12"):
            results[slug] = (saved, case, data)
    if not only:
        combined = placements.screenshot(cases, brain, front=True, eye=EYE, return_camera=True)
        project(out, manifest, combined, results, (labels, affine), t1)
        bilateral_comparison(out, results, anatomy)
        for slug in EXEMPLARS:
            data = results[slug][2]
            records[slug]["project_aperture_in_whole_pixels"] = pixels(combined, aperture(data["complete"])).tolist()
            records[slug]["project_whole_camera"] = combined[2]
    (out / "zoom_regions.json").write_text(json.dumps(records, indent=2) + "\n")
