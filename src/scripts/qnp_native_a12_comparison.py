"""Linked comparison of the two saved 034 right A12 placements in acquired FLAIR."""

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
from scipy.ndimage import map_coordinates

from qnp_linked_panels import (
    aperture, badge, camera_panel, complete_native, embed, load_native, native_image, outline,
    pixels, save, scale_bar, square_perimeter,
)
from render_qnp_checkpoint_placements import screenshot
from render_qnp_donor_native import EYE, MEDIAL_CONTEXT, donor_surface, mesh, roi_meshes, same_at_observations
from render_qnp_hippocampus_stage3 import image_grid
from review_qnp_donor_native import DEFINITIONS, read, transform_points, write
from section_mapping import transform_graph as tg

ROUTES = ("Posterior via AHRAv2", "Direct FLAIR body")
REVIEW = ("conditional atlas placement + unresolved transfer", "unresolved MRI candidate")
ROUTE_COLORS = ("#24658a", "#9a4766")
HORN_COLOR = "#61b8c9"


def sample(image, xyz, order=1):
    voxel = nib.affines.apply_affine(np.linalg.inv(image.affine), xyz)
    return map_coordinates(np.asarray(image.dataobj, dtype=np.float32), voxel.T, order=order,
                           mode="constant", cval=0)


def weighted_summary(values, weights):
    order = np.argsort(values)
    cumulative = (np.cumsum(weights[order]) - weights[order] / 2) / weights.sum()
    return dict(zip(("mean", "p05", "median", "p95"), map(float, [
        np.average(values, weights=weights), *np.interp((.05, .5, .95), cumulative, values[order])
    ])))


def tissue_projection(ax, view, rings, color):
    for ring in rings:
        ax.plot(*pixels(view, ring).T, color=color, lw=1.05, alpha=.9)


def image_panel(ax, values, labels, axes, bounds, contrast, title, *, rings=(), detail=None):
    extent = tuple(edge for a in axes for edge in (a[0] - (a[1] - a[0]) / 2, a[-1] + (a[1] - a[0]) / 2))
    ax.imshow(values, extent=extent,
              origin="lower", cmap="gray", vmin=contrast[0], vmax=contrast[1], interpolation="nearest")
    for ids, image, color in labels:
        mask = np.isin(image, ids)
        if mask.any() and not mask.all():
            ax.contour(*axes, mask, levels=[.5], colors=[color], linewidths=.95)
    for ring, color in rings:
        ax.plot(*ring.T, color=color, lw=.85)
    if detail is not None:
        outline(ax, detail, "#efad57", linestyle="--", width=1.)
    ax.set(xlim=bounds[:, 0], ylim=bounds[:, 1], aspect="equal")
    ax.set_title(title, fontsize=10, loc="left", weight="semibold")
    ax.tick_params(labelsize=7)
    scale_bar(ax, 5)


def lgn_views(output, flair, gyral, lgn_xyz):
    """Landmark inspection at one scanner-RAS point in the acquired volume."""
    center = lgn_xyz.mean(0)
    fig, axs = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    fig.suptitle("H20.33.034 right A12  |  LGN landmark check in acquired FLAIR", fontsize=16, weight="bold")
    views = []
    for plane, dims, axis_name in (
            ("Coronal", [0, 2], ("R", "S")), ("Sagittal", [1, 2], ("A", "S")),
            ("Axial", [0, 1], ("R", "A"))):
        fixed = ({0, 1, 2} - set(dims)).pop()
        bounds = np.array([center[dims] - 11, center[dims] + 11])
        axes = [np.linspace(lo, hi, 101) for lo, hi in bounds.T]
        u, v = np.meshgrid(*axes)
        shape = u.shape
        world = np.broadcast_to(center, (u.size, 3)).copy()
        world[:, dims] = np.column_stack((u.ravel(), v.ravel()))
        intensity = sample(flair, world).reshape(shape)
        label = sample(gyral, world, order=0).reshape(shape)
        views.append((plane, axis_name, fixed, bounds, axes, intensity, label))
    contrast = np.percentile(np.concatenate([v[-2].ravel() for v in views]), (2, 99))
    for column, (plane, axis_name, fixed, bounds, axes, intensity, label) in enumerate(views):
        for row in range(2):
            ax = axs[row, column]
            overlays = [((174,), label, MEDIAL_CONTEXT[0][2]), ((262,), label, HORN_COLOR)] if row else []
            title = (f"{plane} FLAIR · {'RAS'[fixed]} {center[fixed]:+.1f} mm" if row == 0
                     else "Transfer · LGN (gold) and horn (cyan)")
            image_panel(ax, intensity, overlays, axes, bounds, contrast, title)
            ax.set(xlabel=f"{axis_name[0]} (mm)", ylabel=f"{axis_name[1]} (mm)")
    save(fig, output / "lgn_landmark_check")
    return center


def render_comparison(folder, old, saved):
    source = folder / "A12_R"
    output = source / "native_hypothesis_comparison"
    output.mkdir(parents=True, exist_ok=True)
    graph_file = source / "transform_graph.json"
    graph = read(graph_file)
    direct_ids = graph["selected_native_paths"]["AT"][:-1]
    registration = tg.edge_index(graph)[graph["selected_native_paths"]["AT"][-1]]
    # ANTs resolves the backwards point evaluation explicitly. The on-disk graph stays intact.
    inverse = {**registration, "id": "registration:mni_to_native:point_evaluation",
               "from": registration["to"], "to": registration["from"]}
    inverse_graph = {**graph, "edges": [*graph["edges"], inverse]}

    def atlas_to_native(xyz):
        return tg.compose(inverse_graph, [inverse["id"]], xyz, purpose="exploratory",
                          resolvers={inverse["kind"]: lambda _: lambda p: transform_points(folder, p, False)})["points"]

    def direct(xy):
        return tg.compose(graph, direct_ids, xy, purpose="exploratory")["points"]

    def posterior(xy):
        return atlas_to_native(embed(old["layers"]["AT"][1](xy), old["y"]))

    (atlas_posterior, atlas_body), area, previous, current = same_at_observations(folder, saved)
    with np.load(current) as via:
        xy = via["section_xy_mm"]
        mass = via["source_mass_mm2"]
        body_xyz = direct(xy)
        np.testing.assert_allclose(body_xyz, via["native_ras_mm"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(transform_points(folder, body_xyz), atlas_body, atol=1e-5, rtol=0)
    posterior_xyz = atlas_to_native(atlas_posterior)
    np.testing.assert_allclose(posterior(xy), posterior_xyz, atol=.001, rtol=0)
    centers = np.array([np.average(xyz, axis=0, weights=area) for xyz in (posterior_xyz, body_xyz)])
    delta = body_xyz - posterior_xyz
    centered = posterior_xyz - centers[0]
    normal = np.linalg.svd(centered * np.sqrt(area[:, None]), full_matrices=False)[2][-1]
    plane_error = np.abs(centered @ normal)
    roundtrip = np.linalg.norm(transform_points(folder, posterior_xyz) - atlas_posterior, axis=1)

    record = read(folder / "registration.json")
    flair = nib.load(record["flair"])
    gyral = nib.load(folder / "native_gyral.nii.gz")
    brodmann = nib.load(folder / "native_brodmann.nii.gz")
    gyral_ids = np.asarray(gyral.dataobj, dtype=np.int16)
    lgn_xyz = nib.affines.apply_affine(gyral.affine, np.argwhere(gyral_ids == 174))
    lgn_center = lgn_views(output, flair, gyral, lgn_xyz)

    rois = roi_meshes(folder, "A12_R")
    rois.append(("Temporal horn", HORN_COLOR, mesh(gyral_ids == 262, gyral.affine)))
    surfaces = [(color, surf, .34 if name in ("head", "body", "tail", "LGN") else .16)
                for name, color, surf in rois]
    anatomy = {name: color for name, color, _ in rois}
    data = load_native(old, saved)
    raster, _ = old["layers"]["AT"]
    _, mask, px, origin = raster
    c, r = image_grid(mask.shape)
    texture_xy = np.stack((c * px[1], r * px[0]), axis=-1) + origin
    rings = sorted(data["tissue"], key=len, reverse=True)[:5]
    tissue_xy = np.vstack(rings)
    bounds = np.array([tissue_xy.min(0) - 4, tissue_xy.max(0) + 4])
    axes = [np.linspace(lo, hi, int(np.ceil((hi - lo) / .18)) + 1) for lo, hi in bounds.T]
    u, v = np.meshgrid(*axes)
    chart_xy = np.column_stack((u.ravel(), v.ravel()))
    detail = square_perimeter(data["window"], n=20)
    maps = (posterior, direct)
    sheets = np.array([f(texture_xy.reshape(-1, 2)).reshape(*c.shape, 3) for f in maps])
    chart_world = np.array([f(chart_xy) for f in maps])
    sampled = np.array([sample(flair, world).reshape(u.shape) for world in chart_world])
    contrast = np.percentile(sampled[sampled > 0], (5, 96))
    cases = [{**old, "roi": name, "layers": {"AT": old["layers"]["AT"]},
              "world_maps": {"AT": f}, "anchor_xyz": xyz}
             for name, f, xyz in zip(("Posterior", "Body"), maps, (posterior_xyz, body_xyz))]
    whole = screenshot(cases, brain=donor_surface(folder), front=True, eye=EYE, return_camera=True,
                       window_size=(1050, 950))
    full_focus = np.vstack([*(s.points for _, s, _ in surfaces), posterior_xyz, body_xyz])
    full = screenshot(cases, meshes=surfaces, eye=EYE, front=True, camera_points=full_focus,
                      return_camera=True, orient=True, window_size=(1450, 960))

    fig = plt.figure(figsize=(21, 15), facecolor="#fafbfc")
    fig.suptitle("H20.33.034  |  Right A12 · competing placements in donor FLAIR",
                 x=.053, ha="left", y=.975, fontsize=23, weight="semibold")
    fig.text(.053, .944, "One AT section, two saved correspondence hypotheses  •  Scanner RAS in 3D  •  "
                         "229 identical observations with unchanged source area weights", fontsize=11)
    layout = fig.add_gridspec(3, 4, left=.05, right=.975, top=.909, bottom=.075, hspace=.32, wspace=.25,
                              height_ratios=(1.25, 1, 1))
    a = fig.add_subplot(layout[0, 0])
    b = fig.add_subplot(layout[0, 1:3])
    camera_panel(a, whole, "A  Right donor hemisphere", 30)
    camera_panel(b, full, "B  Complete hippocampal head, body and tail", 10)
    b.legend(handles=[Patch(fc=color, label=name if name.isupper() else name.capitalize())
                      for name, color, _ in rois], ncols=4, fontsize=8, loc="upper right",
             bbox_to_anchor=(1.16, .99), title="Atlas-transferred anatomy", title_fontsize=8, framealpha=.89)
    for name, color, surf in rois[:3]:
        xy_label, = pixels(full, np.mean(surf.points, axis=0)[None, :])
        offset = {"head": (22, 11), "body": (23, 20), "tail": (-27, -5)}[name]
        b.annotate(name.capitalize(), xy_label, xytext=offset, textcoords="offset points", color="#263e50",
                   fontsize=9, weight="semibold", ha="center",
                   bbox=dict(fc="#fafbfc", ec="none", alpha=.85, pad=1.3),
                   arrowprops=dict(arrowstyle="-", lw=.9, color=color))
    at = fig.add_subplot(layout[0, 3])
    complete_native(at, data, "C  Complete native AT and HALO")
    half = np.max([np.abs(points - center).max(0) for points, center in
                   zip((posterior_xyz, body_xyz), centers)], axis=0) + [7, 7, 7]
    cameras = []
    for i, (case, center, f, name, status, color) in enumerate(
            zip(cases, centers, maps, ROUTES, REVIEW, ROUTE_COLORS)):
        for ax, view in ((a, whole), (b, full)):
            badge(ax, view, center, i + 1, color, offset=(-15, 14) if i == 0 else (17, 10))
        mapped_rings = [f(ring) for ring in rings]
        tissue_projection(b, full, mapped_rings, color)
        # Identical camera aperture relative to each centroid; local crops apply to anatomy only.
        focus = center + half * np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
        clip = np.column_stack([center - half, center + half]).ravel()
        local_surfaces = []
        for c0, surf, opacity in surfaces:
            cropped = surf.clip_box(clip, invert=False)
            if cropped.n_cells:
                local_surfaces.append((c0, cropped, opacity))
        local = screenshot([case], meshes=local_surfaces, eye=EYE, front=True, camera_points=focus,
                           return_camera=True, orient=True, window_size=(900, 800))
        cameras.append({"camera": local[2], "aperture_ras_mm": aperture(local).tolist(),
                        "cutaway_bounds_ras_mm": clip.tolist(), "parallel_span_mm": local[1]})
        ax = fig.add_subplot(layout[i + 1, 0])
        camera_panel(ax, local, f"{i+1}a  {name}", 10)
        tissue_projection(ax, local, mapped_rings, color)
        outline(ax, pixels(local, f(detail)), "#a8441e", linestyle="--")
        ax.text(.5, -.02, status, ha="center", va="top", transform=ax.transAxes, fontsize=8, color=color)
        labels_b = sample(brodmann, chart_world[i], order=0).reshape(u.shape)
        labels_g = sample(gyral, chart_world[i], order=0).reshape(u.shape)
        labels = [(ids, labels_b, anatomy[key]) for key, ids in DEFINITIONS["A12_R"].items()]
        labels.extend([((174,), labels_g, anatomy["LGN"]), ((262,), labels_g, HORN_COLOR)])
        for j, overlays in enumerate(([], labels)):
            ax = fig.add_subplot(layout[i + 1, j + 1])
            panels = ("Acquired FLAIR · surface sample" if i == 0 else "Acquired FLAIR · coronal sample",
                      "Same FLAIR · transfer and tissue")
            image_panel(ax, sampled[i], overlays, axes, bounds, contrast, f"{i+1}{'bc'[j]}  {panels[j]}",
                        rings=[(r, color) for r in rings] if j else (), detail=detail if j else None)
            ax.invert_yaxis()
            ax.set(xlabel="AT crop x (mm)", ylabel="AT crop y (mm) ↓" if j == 0 else None)
        ax = fig.add_subplot(layout[i + 1, 3])
        native_image(ax, data, data["window"])
        ax.set_title(f"{i+1}d  Same native AT window · RGB + HALO", fontsize=10, loc="left", weight="semibold")
    fig.text(.05, .028, "Dashed window links the same native AT region through both 3D paths and the acquired FLAIR. "
                         "FLAIR sampling panels use native histology coordinates and matched grayscale. "
                         "See the LGN figure for scanner-orthogonal views.", fontsize=9, color="#435b6a")
    save(fig, output / "comparative_montage")

    np.savez_compressed(output / "comparison_geometry.npz", section_xy_mm=xy, source_mass_mm2=mass,
                        posterior_mni_ras_mm=atlas_posterior, body_mni_ras_mm=atlas_body,
                        posterior_native_ras_mm=posterior_xyz, body_native_ras_mm=body_xyz,
                        body_minus_posterior_ras_mm=delta, texture_xy_mm=texture_xy,
                        texture_native_ras_mm=sheets, chart_xy_mm=chart_xy.reshape(*u.shape, 2),
                        chart_native_ras_mm=chart_world.reshape(2, *u.shape, 3),
                        chart_flair=sampled, detail_xy_mm=detail,
                        detail_native_ras_mm=np.array([f(detail) for f in maps]))
    stats = {axis: weighted_summary(values, area) for axis, values in zip(("ML_R", "AP_A", "SI_S"), delta.T)}
    stats["distance"] = weighted_summary(np.linalg.norm(delta, axis=1), area)
    write(output / "comparison.json", {
        "coordinate_system": "donor scanner RAS millimetres",
        "delta_definition": "direct MRI minus posterior via AHRAv2",
        "paths": {"conditional_direct_atlas": saved["sections"]["AT"]["path"],
                  "posterior_transport": {"inverse_of": registration["id"], "registration": str(folder / "registration.json"),
                                          "point_artifacts": record["native_to_atlas_image_transform_list"],
                                          "acceptance": registration["acceptance"]},
                  "unresolved_mri": {k: v for k, v in tg.select_path(graph, direct_ids, "exploratory").items() if k != "steps"},
                  "native_graph": str(graph_file)},
        "samples": {"n": len(xy), "total_source_area_mm2": float(area.sum()),
                    "direct_atlas_source": str(previous), "direct_native_source": str(current)},
        "centroids_native_ras_mm": dict(zip(ROUTES, centers.tolist())),
        "centroids_mni_ras_mm": dict(zip(ROUTES, [np.average(p, axis=0, weights=area).tolist()
                                                for p in (atlas_posterior, atlas_body)])),
        "sample_AP_ranges_mm": {name: [float(p[:, 1].min()), float(p[:, 1].max())]
                                for name, p in zip(ROUTES, (posterior_xyz, body_xyz))},
        "area_weighted_disagreement_mm": stats,
        "posterior_best_plane_absolute_residual_mm": {**weighted_summary(plane_error, area), "max": float(plane_error.max())},
        "posterior_atlas_native_roundtrip_mm": weighted_summary(roundtrip, area),
        "lgn_transfer": {"centroid_native_ras_mm": lgn_center.tolist(),
                         "AP_range_of_voxel_centers_mm": [float(lgn_xyz[:, 1].min()), float(lgn_xyz[:, 1].max())]},
        "flair_source": record["flair"], "acquired_voxel_spacing_mm": list(map(float, flair.header.get_zooms())),
        "flair_chart_bounds_at_crop_mm": bounds.tolist(), "flair_gray_limits": contrast.tolist(),
        "detail_bounds_at_crop_mm": data["window"].tolist(), "detail_HALO_cue": data["cue"],
        "camera_whole": whole[2], "camera_complete": full[2], "local_cutaways": cameras,
        "unclipped_transferred_bounds_native_ras_mm": {name: list(surf.bounds) for name, _, surf in rois},
        "acquisition_hypothesis": graph["acquisition"]["relative_geometry"],
        "nominal_section_thickness_um": 5,
    })
