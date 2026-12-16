#!/usr/bin/env python3
"""Standard 3D compositions of archived hippocampal crop-to-MNI mappings."""

import argparse
import os
from pathlib import Path
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import pyvista as pv
from matplotlib.patches import Patch
from scipy import ndimage as ndi
from skimage.measure import marching_cubes

from map_qnp_hippocampus import MappingJob, STAINS
from map_qnp_hippocampus_stage3 import ANCHORS, OUTPUT, ROOT, read
from prepare_qnp_hippocampus import halo_contours, image_plot, save_figure, write_json
from qnp_hippocampus_rigid import apply
from qnp_hippocampus_stage1_qc import loaded, scale_bar, section_inputs
from qnp_hippocampus_stage3_style import ATLAS_COLORS, ATLAS_REVIEW_LABELS, HALO_COLORS, HALO_STYLES, palette_review
from qnp_hippocampus_xiv_stage2 import NativeFit, world
from render_mtg_multimodal_3d import _fit_biological_camera, add_section_outline
from review_qnp_hippocampus_stage3 import ReviewAtlas, transport_rings
from section_mapping.alignment import Similarity2D

STAIN_COLORS = dict(zip(STAINS, ("#2166ac", "#a66500", "#7b3f95", "#ac3300", "#008578", "#444444")))
IMAGE_BORDER_COLOR = "#2a78d6"
IMAGE_BORDER_WIDTH = 3.
IMAGE_GRID_SIZE = 41
VIEWS = {"Oblique": np.array([-.65, 1.6, .55]), "Oblique lateral": np.array([-1., .22, .24])}


def surface(mask, affine):
    bounds = np.where(mask)
    if not len(bounds[0]):
        return None
    lo = [int(i.min()) for i in bounds]
    hi = [int(i.max()) + 1 for i in bounds]
    part = np.pad(mask[tuple(slice(a, b) for a, b in zip(lo, hi))], 1)
    vertices, faces, _, _ = marching_cubes(part.astype(np.uint8), level=.5)
    vertices = vertices + np.asarray(lo) - 1
    vertices = vertices @ affine[:3, :3].T + affine[:3, 3]
    return pv.PolyData(vertices, np.column_stack((np.full(len(faces), 3), faces)))


def scene(job, brain, regions, local, view="Oblique"):
    plot = pv.Plotter(off_screen=True, window_size=(1040, 780))
    plot.set_background("#fafbfc")
    plot.add_mesh(brain, color="#9ca7b6", opacity=.027 if local else .105, smooth_shading=True)
    for code, mesh in regions:
        plot.add_mesh(mesh, color=ATLAS_COLORS[code], opacity=.17 if code in job.hip else .075,
                      smooth_shading=True)
    axes = pv.AxesAssemblySymmetric(x_label=("R", "L"), y_label=("A", "P"), z_label=("S", "I"),
                                    label_size=22, label_color="#243247", label_position=1.12)
    plot.add_orientation_widget(axes, interactive=False, viewport=(0., 0., .21, .23))
    points = np.asarray(brain.points if not local else np.concatenate([mesh.points for _, mesh in regions]))
    direction = VIEWS[view] * ([1, 1, 1] if job.side == "L" else [-1, 1, 1])
    _fit_biological_camera(plot, points, direction, margin=1.22)
    if local:
        plot.camera.parallel_scale = 38.
    # The camera's parallel scale is half the vertical view in mm.
    return plot


def render_pixels(plot):
    pixels = plot.screenshot(return_img=True)
    plot.close()
    return pixels


def image_grid(shape):
    h, w = shape
    return np.meshgrid(np.linspace(-.5, w - .5, IMAGE_GRID_SIZE),
                       np.linspace(-.5, h - .5, IMAGE_GRID_SIZE))


def image_perimeter_index(shape):
    """Indices of the texture mesh boundary in crop order, without duplicate corners."""
    grid = np.arange(np.prod(shape)).reshape(shape)
    return np.concatenate((grid[0, :-1], grid[:-1, -1], grid[-1, :0:-1], grid[:0:-1, 0]))


def crop_perimeter(shape, px):
    c, r = image_grid(shape)
    edge = image_perimeter_index(c.shape)
    return np.column_stack((c.ravel()[edge] * px[1], r.ravel()[edge] * px[0]))


def draw_image_border(plot, xyz, color=IMAGE_BORDER_COLOR):
    add_section_outline(plot, xyz, color, line_width=IMAGE_BORDER_WIDTH)


def image_border_key():
    return plt.Line2D([], [], color=IMAGE_BORDER_COLOR, linewidth=IMAGE_BORDER_WIDTH, label="QNP image border")


def textured_section(plot, rgb, tissue, px, apply_map, y, *, border=True, name=None, world_map=None):
    h, w = tissue.shape
    rgba = np.dstack((rgb, tissue.astype(np.uint8) * 255))
    # The 2-D texture is attached to a sampled native inverse. Triangle interpolation
    # is exact for a similarity and approximates a nonlinear inverse between samples.
    cc, rr = image_grid(tissue.shape)
    xy = np.column_stack((cc.ravel() * px[1], rr.ravel() * px[0]))
    xyz = world(apply_map(xy), y) if world_map is None else world_map(xy)
    q = np.arange(cc.size).reshape(cc.shape)
    corners = np.stack((q[:-1, :-1], q[:-1, 1:], q[1:, 1:], q[1:, :-1]), axis=-1).reshape(-1, 4)
    mesh = pv.PolyData(xyz, np.column_stack((np.full(len(corners), 4), corners)))
    mesh.active_texture_coordinates = np.column_stack(((cc.ravel() + .5) / w, 1 - (rr.ravel() + .5) / h))
    texture = pv.numpy_to_texture(rgba)
    texture.interpolate = True
    plot.add_mesh(mesh, texture=texture, lighting=False, name=name)
    if border:
        draw_image_border(plot, xyz[image_perimeter_index(cc.shape)])
    return xyz


def ring_lines(plot, rings):
    for label, polygons in rings.items():
        for ring in polygons:
            points = np.asarray(ring["xyz_mni"])
            line = pv.lines_from_points(points, close=True)
            actor = plot.add_mesh(line, color=HALO_COLORS[label.rsplit("-", 1)[0]], line_width=2., lighting=False)
            actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()
            actor.mapper.SetRelativeCoincidentTopologyLineOffsetParameters(0, -10)


def transform_rings(rings, apply_map, depth):
    """Use the RGB inverse for the crop vertices and check saved geometry."""
    records = [ring for polygons in rings.values() for ring in polygons]
    if not records:
        return rings, 0.
    crop = [np.asarray(ring["xy_crop_mm"], dtype=float) for ring in records]
    mapped = world(apply_map(np.concatenate(crop)), depth)
    archived = np.concatenate([ring["xyz_mni"] for ring in records])
    discrepancy = float(np.linalg.norm(mapped - archived, axis=1).max())
    if discrepancy > .001:
        raise ValueError(f"Saved HALO and RGB mapping differ by {discrepancy:.5g} mm")
    rings = {label: [dict(ring) for ring in polygons] for label, polygons in rings.items()}
    for ring, points in zip((r for v in rings.values() for r in v),
                            np.split(mapped, np.cumsum([len(a) for a in crop])[:-1]), strict=True):
        ring["xyz_mni"] = points
    return rings, discrepancy


def scale_note(ax, img, mm, span, position=(.88, .92)):
    h, w = img.shape[:2]
    x, y = position[0] * w, position[1] * h
    length = mm * h / span
    ax.plot([x - length, x], [y, y], color="#202b36", linewidth=2)
    ax.text(x - length / 2, y - 8, f"{mm:g} mm", ha="center", va="bottom", fontsize=9)


def principal(atlas, brain, regions, stain, directory, label, output, scan=None):
    job = atlas.job
    if scan:
        pose = Similarity2D.from_dict(scan["scan_pose"])
        depth = scan["y_mm"]
        inverse = pose.section_to_moving
        _, _, selected = job.plane(depth)
        selected = set(selected) & set(job.hip + (job.ec if job.context else []))
    else:
        fit = read(directory / "fit.json")
        pose = Similarity2D.from_dict(fit["affine_summary_qnp_to_mni_plane"])
        depth = fit["y_mm"]
        inverse = NativeFit(job).load_inverse(directory)
        selected = set(fit["source_label_ids"])
    native, crop, rgb, historical = section_inputs(job.crop_id(stain), particles=job.particles)
    step = max(1, int(max(rgb.shape[:2]) / 750))
    native_rgb = rgb[::step, ::step]
    px = np.asarray(crop["pixel_size_mm_rc"])
    halo_path = (directory if not scan else directory / stain) / "mapped_halo.json"
    rings = read(halo_path) if halo_path.exists() else {}
    rings, discrepancy = transform_rings(rings, inverse, depth)
    images, scales = [], []
    for local, view in ((False, "Oblique"), (True, "Oblique"), (True, "Oblique lateral")):
        plot = scene(job, brain, regions, local, view)
        xyz = textured_section(plot, rgb, native["tissue"], px, inverse, depth)
        ring_lines(plot, rings)
        plot.reset_camera_clipping_range()
        scales.append(2 * plot.camera.parallel_scale)
        images.append(render_pixels(plot))
    fig = plt.figure(figsize=(23, 6.3), layout="constrained")
    layout = fig.add_gridspec(2, 5, height_ratios=(1., .24))
    axes = [fig.add_subplot(layout[0, i]) for i in range(5)]
    footer_halo = fig.add_subplot(layout[1, :3])
    footer_atlas = fig.add_subplot(layout[1, 3:])
    for footer in (footer_halo, footer_atlas):
        footer.set_axis_off()
    fig.suptitle(f"{job.name.replace('_', '-')} · {stain} · MNI y {depth:g} mm · scale {pose.scale:.2f} · {label}")
    for ax, img, title, mm, span in zip(axes, images, ("Template context", "Mapped section · oblique",
                                                       "Mapped section · oblique lateral"), (20, 10, 10), scales):
        ax.imshow(img)
        ax.set_title(title)
        ax.set_axis_off()
        scale_note(ax, img, mm, span)
    ax = axes[3]
    image_plot(ax, native_rgb, px * step)
    masks = dict(zip(historical["annotation_names"], historical["annotation_masks"]))
    halo_contours(ax, masks, px, step, palette=HALO_COLORS, linestyles=HALO_STYLES)
    ax.set(title="Native RGB / HALO", xlabel="Crop x (mm)", ylabel="Crop y (mm)")
    scale_bar(ax, 5)
    atlas.anatomy(axes[4], depth, True)
    transport_rings(axes[4], rings, light_halo=True)
    axes[4].set_title("Brodmann at mapped depth")
    codes = atlas.present_codes(depth)
    atlas_handles = [Patch(color=ATLAS_COLORS[code],
                           label=f"{code} {ATLAS_REVIEW_LABELS[code]}" + (" *" if code in selected else ""))
                     for code in codes]
    halo_handles = [plt.Line2D([], [], color=HALO_COLORS[name.rsplit("-", 1)[0]],
                              ls=HALO_STYLES[name.rsplit("-", 1)[0]], label=name) for name in masks]
    footer_halo.legend(handles=[image_border_key(), *halo_handles], title="QNP image and HALO outlines", loc="upper center",
                       ncol=4, fontsize=8, frameon=False)
    footer_atlas.legend(handles=atlas_handles, title="Brodmann in this field · * used by mapping", loc="upper center",
                        ncol=4, fontsize=8, frameon=False)
    name = f"{job.name}_{stain}_{label.lower().replace(' ', '_')}_{depth:+g}"
    save_figure(fig, output / (name + ".png"))
    return {"fit": str(directory), "y_mm": depth, "scale": pose.scale, "sample_grid_world_extent_mm":
            [xyz.min(0).tolist(), xyz.max(0).tolist()], "camera_heights_mm": scales,
            "image_border_world_mm": xyz[image_perimeter_index((IMAGE_GRID_SIZE, IMAGE_GRID_SIZE))].tolist(),
            "rgb_and_halo_reconstruction_max_error_mm": discrepancy, "atlas_codes_in_local_plane": codes,
            "mapping_label_ids": sorted(map(int, selected)), "native_halo_labels": list(masks)}


def multistain(job, brain, regions, root, kind, output, crops):
    con = read(root / "consolidation.json")
    native_fit = NativeFit(job)
    if con["status"] == "reference_based":
        reference_inverse = (Similarity2D.from_dict(con["scan_pose"]).section_to_moving if "scan_pose" in con
                             else native_fit.load_inverse(Path(con["reference_inverse_model"])))
    panels = []
    for mode in ("Independent candidates", "Common reference map"):
        if mode.startswith("Common") and con["status"] != "reference_based":
            continue
        layers = []
        for stain in getattr(job, "all_stains", STAINS):
            crop = crops[job.crop_id(stain)]
            r0, r1, c0, c1 = crop["crop_level_bounds_rc_half_open"]
            border = crop_perimeter((r1 - r0, c1 - c0), crop["pixel_size_mm_rc"])
            if mode.startswith("Common"):
                a = loaded(root / "reference_based" / f"{stain}.npz")
                points = a["mapped_mni_xyz_mm"]
                border = world(reference_inverse(apply(border, a["crop_to_reference_crop_mm"])), con["reference_y_mm"])
            else:
                if kind == "routine":
                    profile = root / stain / "independent.json"
                    if not profile.exists():
                        continue
                    row = read(profile)["modes"]["independent"]["best"]
                    depth = row["y_mm"]
                    inverse = Similarity2D.from_dict(row["pose"]).section_to_moving
                    particles = MappingJob.section(job, stain)
                    points = world(inverse(particles["X"][:, :2]), depth)
                    layers.append((stain, points, world(inverse(border), depth)))
                    continue
                profiles = sorted((root / stain).glob("matched_rigid*/fit.json"))
                if profiles:
                    prior = con.get("reference_y_mm")
                    chosen = min(profiles, key=lambda p: (abs(read(p)["y_mm"] - prior) if prior is not None else 0,
                                                          read(p)["scores"]["primary_end"]))
                else:
                    options = sorted((job.output / stain).glob("similarity*/fit.json"))
                    if not options:
                        continue
                    prior = con.get("reference_y_mm")
                    candidate_rows = [read(p) for p in options]
                    chosen = (min(options, key=lambda p: abs(read(p)["y_mm"]-prior)) if prior is not None
                              else options[int(np.argmin([r["scores"]["primary_end"] for r in candidate_rows]))])
                depth = read(chosen)["y_mm"]
                inverse = native_fit.load_inverse(chosen.parent)
                border = world(inverse(border), depth)
                if chosen in profiles:
                    section = job.section(stain)
                    points = world(inverse(section["X"][:, :2]), depth)
                else:
                    points = loaded(chosen.parent / "mappings.npz")["target_inverse_MNI"]
            layers.append((stain, points, border))
        panels.append((mode, layers))
    fig, axes = plt.subplots(len(VIEWS), len(panels), figsize=(7 * len(panels), 10.5),
                             squeeze=False, layout="constrained")
    fallback = ""
    if kind == "stage3":
        separator = "\n" if len(panels) == 1 else " · "
        fallback = separator + "Stage 2 candidates where Stage 3 was unavailable"
    fig.suptitle(f"{job.name.replace('_', '-')} · {kind} · one MNI frame{fallback}")
    for row, view in enumerate(VIEWS):
        for ax, (mode, layers) in zip(axes[row], panels):
            plot = scene(job, brain, regions, True, view)
            for stain, points, border in layers:
                color = STAIN_COLORS.get(stain, "#555555")
                plot.add_points(points, color=color, point_size=4, opacity=.57)
                draw_image_border(plot, border, color=color)
            span = plot.camera.parallel_scale * 2
            img = render_pixels(plot)
            ax.imshow(img)
            title = f"{mode} · {view.lower()}"
            if row == 0:
                if mode.startswith("Common"):
                    title += f"\nShared reference plane at MNI y {con['reference_y_mm']:g} mm"
                else:
                    title += "\nMNI y (mm)  " + "   ".join(f"{s} {b[0, 1]:g}" for s, _, b in layers)
            ax.set_title(title, fontsize=10)
            ax.set_axis_off()
            scale_note(ax, img, 10, span)
    visible = {stain for _, layers in panels for stain, _, _ in layers}
    fig.legend(handles=[plt.Line2D([], [], color=STAIN_COLORS.get(stain, "#555555"),
                                     linewidth=IMAGE_BORDER_WIDTH, label=stain)
                        for stain in getattr(job, "all_stains", STAINS) if stain in visible],
               title="Stain particles and their image borders", loc="outside lower center", ncol=6, frameon=False)
    save_figure(fig, output / f"{job.name}_{kind}_multistain.png")


def medial_temporal_surfaces(atlas):
    """Full Brodmann context in an ipsilateral display crop, independent of fitting support."""
    job = atlas.job
    i, j, k = np.nonzero(np.isin(job.restricted, job.hip))
    y = atlas.image.affine[1, 3] + .5 * np.arange(atlas.values.shape[1])
    indices = []
    for axis, voxels, bounds, pad in zip((atlas.x, y, atlas.z), (i, j, k), job.axes, (13., 8., 13.)):
        selected = np.flatnonzero((axis >= bounds[voxels.min()] - pad) & (axis <= bounds[voxels.max()] + pad))
        indices.append(slice(selected[0], selected[-1] + 1))
    local = atlas.values[tuple(indices)]
    affine = atlas.image.affine.copy()
    affine[:3, 3] += affine[:3, :3] @ [sl.start for sl in indices]
    x = atlas.x[indices[0]]
    side = x < 0 if job.side == "L" else x > 0
    regions = []
    for code in ATLAS_REVIEW_LABELS:
        if code == 220:
            continue
        mask = (local == code) & side[:, None, None]
        if mask.any():
            regions.append((code, surface(mask, affine)))
    return regions


def brain_envelope(job):
    full = nib.load(job.atlas_cfg["brodmann"])
    grid = np.asanyarray(full.dataobj)[::4, ::4, ::4] > 0
    envelope = ndi.binary_fill_holes(ndi.binary_closing(grid, iterations=2))
    display_affine = full.affine.copy()
    display_affine[:3, :3] *= 4
    return surface(envelope, display_affine).smooth(n_iter=25, relaxation_factor=.18).decimate(.35)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT / "3d")
    parser.add_argument("--preview", action="store_true", help="Render only the H20.33.034-L GFAP review and its Stage 3 comparison.")
    args = parser.parse_args()
    output = args.output_dir
    manifest = read(ROOT.parent / "section_manifest.json")
    crops = {crop["id"]: crop for slide in manifest for crop in slide["crops"]}
    brain = None
    rendered = {}
    for (donor, side), (stain, y, informative) in ANCHORS.items():
        if args.preview and (donor, side) != ("H20.33.034", "L"):
            continue
        job = MappingJob(donor, side, reuse_restricted=True)
        atlas = ReviewAtlas(job)
        if brain is None:
            brain = brain_envelope(job)
        regions = medial_temporal_surfaces(atlas)
        initial = job.output / stain / f"supervised_full_y{y:+06.1f}"
        fits = [(stain, initial, "Stage 2 similarity")]
        if job.name == "H20.33.034_L":
            fits.append((stain, job.output / stain / "nonlinear_y-036.5", "Stage 2 nonlinear reference"))
        if job.name == "H20.33.043_R":
            fits.append(("I6", job.output / "I6" / "supervised_full_y-012.5", "Stage 2 unresolved similarity"))
        stage3 = ROOT / job.name
        scan_reference = None
        if (stage3 / "consolidation.json").exists():
            decision = read(stage3 / "consolidation.json")
            if "scan_pose" in decision:
                scan_reference = decision
            elif decision.get("reference"):
                fits.append((decision["reference"], stage3 / decision["reference"] / decision["directory"],
                             "Stage 3 common reference"))
        for folder in sorted((stage3 / stain).glob("matched_rigid*/fit.json")):
            if any(folder.parent == path for _, path, _ in fits):
                continue
            fits.append((stain, folder.parent, "Stage 3 matched rigid"))
        for independent_stain in informative:
            if independent_stain == stain:
                continue
            options = sorted((stage3 / independent_stain).glob("matched_rigid*/fit.json"))
            if options:
                native = min(options, key=lambda p: read(p)["scores"]["primary_end"])
                fits.append((independent_stain, native.parent, "Stage 3 independent rigid"))
        if args.preview:
            fits = [fit for fit in fits if fit[2] == "Stage 2 nonlinear reference"]
        rendered[job.name] = [principal(atlas, brain, regions, s, path, label, output) for s, path, label in fits]
        if scan_reference:
            rendered[job.name].append(principal(atlas, brain, regions, scan_reference["reference"],
                                                stage3 / "reference_based", "Stage 3 scan reference",
                                                output, scan=scan_reference))
        if not args.preview:
            multistain(job, brain, regions, job.output, "stage2", output, crops)
        if (stage3 / "consolidation.json").exists():
            multistain(job, brain, regions, stage3, "stage3", output, crops)
    write_json(output / "scene_provenance.json", rendered)
    write_json(output / "cvd_palette_review.json", palette_review())
    write_json(output / "anatomical_color_key.json", {
        "Brodmann": {c: {"label": ATLAS_REVIEW_LABELS[c], "color": ATLAS_COLORS[c]} for c in ATLAS_REVIEW_LABELS},
        "HALO": {n: {"color": color, "line": HALO_STYLES[n]} for n, color in HALO_COLORS.items()},
        "appearance": "Section-local OD classes use the separate QNP appearance palette.",
    })


if __name__ == "__main__":
    main()
