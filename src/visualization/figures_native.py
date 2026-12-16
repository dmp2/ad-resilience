"""Multiscale anatomical figures in a donor-native MRI reference (scanner RAS mm).

The same progression as the atlas figures, with the reference's two kinds of anatomy kept apart:
complete surfaces and cut-face contours are *atlas-transferred* labels, while FLAIR-only panels show
the *observed* acquired contrast.  Three products (``python -m visualization.cli anatomy``):

``native``         per-donor overview and one sheet per mapped region (hemisphere envelope → complete
                   ROI → local anatomy → FLAIR cut face → exploded specimen stack → native windows →
                   native candidate profiles and the common-frame comparison with the direct atlas route);
``native-roi``     the linked complete-ROI review of a right A12 mapping, with the LGN-level faces and,
                   where both routes exist, the same observations through the direct atlas path;
``compare-paths``  two saved transformation paths of the same section in one reference frame: the
                   conditional atlas route transported back into the scan versus the direct MRI route,
                   with the acquired FLAIR sampled along both (possibly nonplanar) transported surfaces.

Inputs: a reference directory (``registration.json``, transferred labels, ``mri_support.nii.gz``) and
a mapping run directory (``candidates.json``, ``transform_graph.json``, ``anchor_mapping.npz``,
``cut_faces.npz``, ``specimen_sections/``).  Legacy layout: run = reference / <MTG|DLPFC|A12_R>.
"""

from __future__ import annotations


import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from matplotlib.transforms import Affine2D
from scipy.ndimage import map_coordinates

from section_mapping import transform_graph as tg
from section_mapping.donor_mri import read_json as read, registration_resolver, require_transport, transform_points
from section_mapping.regional_records import write_json as write

from . import qnp_cases as qc
from .anatomy3d import aperture, contour, cutaway, embed, image_grid, label_surfaces, pixels, screenshot, square_perimeter
from .figures_anatomy import full_view
from .panels import (badge, biological_measurements, camera_panel, candidate_profiles, complete_native, linked,
                     mark_detail, measurement_panel, native_image, outline, project_rings, save, scale_bar)

ROUTES = ("Posterior via AHRAv2", "Direct FLAIR body")
REVIEW = ("conditional atlas placement + unresolved transfer", "unresolved MRI candidate")
ROUTE_COLORS = ("#24658a", "#9a4766")


def shot(cases, brain=None, meshes=(), **kwargs):
    return screenshot(cases, brain, meshes, order=qc.ORDER, **kwargs)


def native_shot(cases, meshes, focus, window, brain=None):
    return shot(cases, brain=brain, meshes=meshes, eye=qc.NATIVE_EYE, camera_points=focus, front=True,
                return_camera=True, orient=True, window_size=window)


def stack_view(case, run, window=(750, 600)):
    return shot([qc.specimen_stack(case, run)], eye=qc.NATIVE_EYE, expand=qc.EXPANSION, return_camera=True,
                window_size=window)


def cut_face(ax, run, key, case, data, title, *, overlay=True, bounds=None, anterior=None, show_tissue=True):
    """Acquired FLAIR at a native coronal face; ``overlay`` adds transferred contours and mapped tissue."""
    with np.load(run / "cut_faces.npz") as cut:
        x, y, z = (cut[k] for k in ("x", "y", "z"))
        depth = case["y"] if anterior is None else anterior
        i = np.argmin(np.abs(y - depth))
        flair = cut["flair"][:, i, :]
        gyral = cut["gyral"][:, i, :]
        labels = cut["brodmann"][:, i, :] if key == "A12_R" else gyral
    lo, hi = np.percentile(flair[flair > 0], [4, 99.5])
    dx, dz = (x[1] - x[0]) / 2, (z[1] - z[0]) / 2
    ax.imshow(flair.T, extent=[x[0] - dx, x[-1] + dx, z[0] - dz, z[-1] + dz],
              origin="lower", cmap="gray", vmin=lo, vmax=hi)
    if overlay:
        colors = qc.HIP_COLORS if key == "A12_R" else qc.NATIVE_COLORS
        masks = [(np.isin(labels, codes), color) for codes, color in zip(qc.native_definitions(key).values(), colors)]
        if key == "A12_R":
            masks.extend((np.isin(gyral, codes), color) for _, codes, color in qc.MEDIAL_CONTEXT)
        for mask, color in masks:
            if mask.any():
                ax.contour(x, z, mask.T, [.5], colors=[color], linewidths=.9)
    anchor = case["anchor"]
    if overlay and show_tissue and anchor in case["layers"]:
        (rgb, tissue, px, origin), apply = case["layers"][anchor]
        oy, ox = px
        det = apply(np.array([[0, 0], [1, 0], [0, 1]]))
        a, b = det[1:] - det[0]
        transform = Affine2D.from_values(*a, *b, *det[0])
        extent = (origin[0] - ox / 2, origin[0] + (rgb.shape[1] - .5) * ox,
                  origin[1] + (rgb.shape[0] - .5) * oy, origin[1] - oy / 2)
        ax.imshow(rgb, extent=extent, origin="upper", alpha=tissue.astype(float) * .60,
                  transform=transform + ax.transData)
    elif overlay and show_tissue:
        ax.scatter(*case["anchor_xyz"][:, [0, 2]].T, s=2, alpha=.55, c="#ffbde1")
    if overlay and show_tissue and anchor in case["layers"] and data is not None:
        mark_detail(ax, case["layers"][anchor][1](data["border"]))
    crop = case["anchor_xyz"][:, [0, 2]]
    lower, upper = (crop.min(0) - 7, crop.max(0) + 7) if bounds is None else bounds
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal",
           title=title, xlabel="Native R (mm)", ylabel="Native S (mm)")
    scale_bar(ax, 5)


def common_frame(ax, previous, new):
    # The native map has been transported to MNI only for this comparison.
    later = new["mni_ras_mm"]
    for array, label, color in ((previous, "direct AHRAv2", "#365e83"),
                                (later, "MRI path via SyN", "#b95e37")):
        ax.scatter(array[:, 0], array[:, 1], color=color, s=2, alpha=.45, label=label)
    ax.legend(fontsize=7, loc="best")
    ax.set(aspect="equal", xlabel="MNI R (mm)", ylabel="MNI A (mm)", title="Common frame · axial")
    ax.axvline(0, lw=.6, color="#9699a0")


# --------------------------------------------------------------------------------------
# per-region sheets and donor overview
# --------------------------------------------------------------------------------------

def render_specimen(reference, run, key, brain, whole, old, saved, case, archive):
    # Reuse the complete-ROI data contract for the original RGB, HALO and archived
    # space–feature samples. The cut face uses the native path.
    native = qc.load_native(old, saved)
    if case["anchor"] in case["layers"]:
        native["mapped_border"] = case["layers"][case["anchor"]][1](native["border"])
    rois = qc.roi_meshes(reference, key)
    surfaces = [(c, m, .28 if i == 0 else .14) for i, (_, c, m) in enumerate(rois)]
    positions = np.vstack([m.points for _, _, m in rois] + [case["anchor_xyz"]])
    complete = native_shot([case], surfaces, positions, (750, 600))
    bounds = np.array([case["anchor_xyz"].min(0) - 7, case["anchor_xyz"].max(0) + 7]).T.ravel()
    local = shot([case], meshes=cutaway([(c, m, .24) for _, c, m in rois], box=bounds), eye=qc.NATIVE_EYE,
                 front=True, return_camera=True, orient=True, window_size=(750, 600))
    stack = stack_view(case, run) if case["layers"] else shot([case], eye=qc.NATIVE_EYE, expand=qc.EXPANSION,
                                                              return_camera=True, window_size=(750, 600))
    fig = plt.figure(figsize=(19, 13))
    grid = fig.add_gridspec(3, 4, left=.055, right=.98, top=.88, bottom=.08, hspace=.46, wspace=.42)
    status = "exploratory right hippocampus" if key == "A12_R" else "right-side comparison · likely contralateral"
    fig.suptitle(f"{case['donor']} · {key.replace('_', ' ')} · {status}\n"
                 "Native scanner RAS · AHRAv2 ROI contours transferred into MRI", fontsize=17)
    for i, (view, title, bar) in enumerate(((whole, "MRI-derived hemisphere envelope", 30),
                                            (complete, "Complete ROI", 10),
                                            (local, "Local anatomy", 5))):
        ax = fig.add_subplot(grid[0, i])
        camera_panel(ax, view, title, bar)
        if i == 1:
            ax.legend(handles=[Patch(facecolor=c, label=n) for n, c, _ in rois], loc="upper right", fontsize=7)
    cut_face(fig.add_subplot(grid[0, 3]), run, key, case, native, f"FLAIR cut face · A {case['y']:+.1f} mm")
    stack_axis = fig.add_subplot(grid[1, 0])
    stack_title = "Specimen RGB · depth expanded ×600" if case["layers"] else "Archived LFB area samples"
    camera_panel(stack_axis, stack, stack_title, 5)
    if case["layers"]:
        stack_axis.text(.5, -.05, " → ".join(case["layers"]), transform=stack_axis.transAxes,
                        ha="center", va="top", fontsize=8)
    native_title = (f"Complete native {case['anchor']}" if native["rgb"] is not None
                    else "Archived LFB area · native slide")
    complete_native(fig.add_subplot(grid[1, 1]), native, native_title)
    detail = fig.add_subplot(grid[1, 2])
    native_image(detail, native, native["window"], show_interface=True)
    detail.set_title("Linked histology window")
    ax = fig.add_subplot(grid[1, 3])
    native_image(ax, native, native["window"], show_rgb=False)
    ax.set_title(native["feature"])
    common_frame(fig.add_subplot(grid[2, 0]), old.get("anchor_xyz", native["mapped"]), archive)
    profile_ax = fig.add_subplot(grid[2, 1])
    candidates = read(run / "candidates.json")
    candidate_profiles(profile_ax, candidates, "Native plane candidates", "Censored varifold score")
    if candidates["prior_y_mm"]:
        profile_ax.axvspan(*candidates["prior_y_mm"], color="#ec7936", alpha=.14)
    biology = biological_measurements(saved, native)
    measurement_panel(fig, grid[2, 2:], biology, key == "A12_R")
    fig.savefig(run / "multiscale.png", dpi=165)
    fig.savefig(run / "multiscale.pdf")
    plt.close(fig)
    write(run / "render_geometry.json", {"native_window_mm": native["window"].tolist(),
          "native_window_source": native["source"], "stack_stains": list(case["layers"]),
          "hypothetical_spacing_mm": .005, "exploded_stack_depth_factor": qc.EXPANSION})


def atlas_reference_cases(manifest_path):
    """Representative atlas cases (native rasters + direct atlas samples) and their manifest entries."""
    manifest = read(manifest_path)
    primary = [p for p in manifest["placements"] if p["tag"] == "representative"]
    _, _, archived = qc.saved_cases(manifest, primary)
    return manifest, primary, archived


def render_native(native_root, donors, manifest_path, keys=("MTG", "DLPFC", "A12_R")):
    """Per-region sheets and the donor overview, for every region with a mapping run."""
    _, primary, archived = atlas_reference_cases(manifest_path)
    fig, project = plt.subplots(1, len(donors), figsize=(7 * len(donors), 5.5), squeeze=False, layout="constrained")
    for column, donor in enumerate(donors):
        reference = native_root / donor
        brain = qc.donor_surface(reference)
        groups = {}
        for key in keys:
            run = reference / key
            if not (run / "anchor_mapping.npz").is_file():
                continue
            old = qc.source_sections(archived, donor, key)
            saved = qc.source_sections(primary, donor, key)
            case, archive = qc.native_case(run, old)
            groups[key] = run, old, saved, case, archive
        whole = shot([group[3] for group in groups.values()], brain=brain, eye=qc.NATIVE_EYE,
                     front=True, return_camera=True, window_size=(950, 750))
        camera_panel(project[0, column], whole, f"{donor} · right hemisphere · native RAS", 30)
        for key, (run, old, saved, case, archive) in groups.items():
            render_specimen(reference, run, key, brain, whole, old, saved, case, archive)
    fig.suptitle("SEA-AD donor postmortem FLAIR · right A12 candidates and likely contralateral cortical comparisons")
    fig.savefig(native_root / "project_overview.png", dpi=170)
    fig.savefig(native_root / "project_overview.pdf")
    plt.close(fig)


# --------------------------------------------------------------------------------------
# right A12 complete-ROI review
# --------------------------------------------------------------------------------------

def matched_at_views(fig, slots, run, saved, case):
    """The same AT observations through the direct atlas route and the MRI route, one camera."""
    xyz, area, previous, current = qc.same_at_observations(run, saved)
    b = qc.atlas_data("brodmann")
    g = qc.atlas_data("gyral")
    definitions = [(n, ids, c, .26) for (n, ids), c in zip(list(qc.native_definitions("A12_R").items())[:3], qc.HIP_COLORS)]
    surfaces = label_surfaces(*b, definitions, "R")
    surfaces.update(label_surfaces(*g, [("LGN", (174,), qc.MEDIAL_CONTEXT[0][2], .30)], "R"))
    focus = np.vstack([*(t["render"][1].points for t in surfaces.values()), *xyz])
    colors = ("#2d658a", "#974666")
    titles = ("Direct AHRAv2 · conditional", "Via native FLAIR · exploratory")
    centers = []
    for i, points in enumerate(xyz):
        sample_case = {**case, "layers": {}, "anchor_xyz": points,
                       "masses": np.column_stack([area, np.zeros_like(area)])}
        view = full_view([sample_case], surfaces, qc.NATIVE_EYE, focus=focus)
        ax = fig.add_subplot(slots[i])
        camera_panel(ax, view, titles[i], 10)
        ax.scatter(*pixels(view, points).T, s=3, c=colors[i], linewidths=0, alpha=.65)
        centers.append(np.average(points, axis=0, weights=area))
    ax = fig.add_subplot(slots[2])
    for points, title, color in zip(xyz, titles, colors):
        ax.scatter(points[:, 1], points[:, 2], s=3, c=color, alpha=.60, label=title)
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set(title=f"Same {len(area)} AT samples · MNI sagittal", xlabel="MNI A (mm)", ylabel="MNI S (mm)", aspect="equal")
    return {"previous_samples": str(previous), "mri_path_samples": str(current),
            "observations": len(area), "common_frame": saved["sections"]["AT"]["path"]["to"],
            "direct_path": saved["sections"]["AT"]["path"],
            "mri_path": read(run / "anchor_mapping.json")["path"],
            "area_weighted_centroids_mni_mm": [c.tolist() for c in centers]}


def render_right_a12(reference, run, output, brain, old, saved, case, archive):
    key = "A12_R"
    output.mkdir(parents=True, exist_ok=True)
    data = qc.load_native(old, saved)
    feature = archive["source_mass_mm2"]
    data.update(feature_xy=archive["section_xy_mm"], feature_mass=feature,
                colors=np.array([to_rgb(qc.HIP_COLORS[1]), to_rgb(qc.HIP_COLORS[3])])[:feature.shape[1]])
    rois = qc.roi_meshes(reference, key)
    surfaces = [(c, m, .31 if i < 3 else .35 if n == "LGN" else .11)
                for i, (n, c, m) in enumerate(rois)]
    points = case["anchor_xyz"]
    apply = case["layers"][case["anchor"]][1]
    xz = np.vstack([points[:, [0, 2]], apply(data["border"])])
    lo, hi = xz.min(0) - 7, xz.max(0) + 7
    plane = square_perimeter((lo, hi))
    y = case["y"]
    camera_points = np.vstack([embed(plane, y - 4), embed(plane, y + 4)])
    clip_box = (lo[0] - 2, hi[0] + 2, y - 12, y, lo[1] - 2, hi[1] + 2)
    lg = next((m for n, _, m in rois if n == "LGN"), None)
    complete_focus = np.vstack([*(m.points for _, m, _ in surfaces), points])
    whole = shot([case], brain=brain, eye=qc.NATIVE_EYE, front=True, return_camera=True)
    complete = native_shot([case], surfaces, complete_focus, (1450, 1080))
    local = native_shot([case], cutaway(surfaces, box=clip_box), camera_points, (1250, 940))
    graph = read(run / "transform_graph.json")
    stack = stack_view(case, run)
    has_pair = case["donor"].endswith("034")
    fig = plt.figure(figsize=(23, 16 if has_pair else 13), facecolor="#fafbfc")
    fig.suptitle(f"{case['donor']} · right A12 · unresolved ipsilateral MRI-guided hypothesis\n"
                 "Scanner RAS · transferred AHRAv2 anatomy and observed postmortem FLAIR",
                 fontsize=17, fontweight="semibold", y=.973)
    rows = fig.add_gridspec(4 if has_pair else 3, 4, left=.05, right=.975, top=.900, bottom=.065,
                            hspace=.46, wspace=.34, height_ratios=[1.10, 1, .90] + ([1] if has_pair else []))
    a = fig.add_subplot(rows[0, 0])
    b = fig.add_subplot(rows[0, 1:3])
    c = fig.add_subplot(rows[0, 3])
    camera_panel(a, whole, "A  Right FLAIR hemisphere", 30)
    badge(a, whole, points.mean(0), 1, "#14687d")
    camera_panel(b, complete, "B  Complete right medial temporal anatomy", 10)
    camera_panel(c, local, "C  Local posterior cutaway", 10)
    if lg is not None:
        position, = pixels(complete, np.asarray(lg.center)[None, :])
        b.annotate("Transferred LGN", position, xytext=(14, 13), textcoords="offset points",
                   color="#925f19", fontsize=8, arrowprops={"arrowstyle": "-", "color": "#925f19"})
    (_, tissue, px, origin), _ = case["layers"][case["anchor"]]
    for ring in sorted(contour(tissue, np.asarray(px), origin), key=len, reverse=True)[:4]:
        b.plot(*pixels(complete, embed(apply(ring), y)).T, color="#7d3555", lw=1.15)
    local_frame = pixels(complete, aperture(local))
    outline(b, local_frame, "#14687d")
    linked(b, c, local_frame[np.argmax(local_frame[:, 0])])
    outline(c, pixels(local, embed(plane, y)), "#14687d", linestyle="--")
    b.legend(handles=[Patch(fc=color, label=name) for name, color, _ in rois], ncols=4,
             loc="upper left", fontsize=8, title="Atlas-transferred labels", title_fontsize=8)
    cut_face(fig.add_subplot(rows[1, 0]), run, key, case, data,
             f"D  FLAIR alone · A {y:+.1f} mm", overlay=False, bounds=(lo, hi))
    cut_face(fig.add_subplot(rows[1, 1]), run, key, case, data,
             "E  Same FLAIR face · transferred labels and tissue", bounds=(lo, hi))
    complete_native(fig.add_subplot(rows[1, 2]), data, f"F  Complete native {case['anchor']} right crop")
    ax = fig.add_subplot(rows[1, 3])
    native_image(ax, data, data["window"])
    ax.set_title("G  Matching native RGB and HALO")
    ax = fig.add_subplot(rows[2, 0])
    native_image(ax, data, data["window"], show_rgb=False)
    ax.set_title("H  Saved MRI-fit HALO area")
    ax.legend(handles=[Patch(fc=color, label=label) for color, label in
                       zip(data["colors"], ("Formation", "EC"))], fontsize=7, frameon=False)
    stack_ax = fig.add_subplot(rows[2, 1])
    camera_panel(stack_ax, stack, "S  Exploratory stack · depth ×600", 5)
    stack_ax.text(.5, -.07, " → ".join(case["layers"]), transform=stack_ax.transAxes, ha="center", fontsize=8)
    with np.load(run / "cut_faces.npz") as cut:
        lgn = cut["gyral"] == 174
        plane_index = int(lgn.sum(axis=(0, 2)).argmax())
        lgn_y = float(cut["y"][plane_index])
        lgn_x, lgn_z = np.where(lgn[:, plane_index, :])
        lgn_support = np.column_stack([cut["x"][lgn_x], cut["z"][lgn_z]])
    lgn_bounds = (lgn_support.min(0) - 5, lgn_support.max(0) + 5)
    lgn_panels = rows[2, 2].subgridspec(1, 2, wspace=.27)
    for col, title in enumerate((f"LGN level · A {lgn_y:+.1f}", "Transferred LGN in gold")):
        ax = fig.add_subplot(lgn_panels[col])
        cut_face(ax, run, key, case, data, title, overlay=bool(col), bounds=lgn_bounds,
                 anterior=lgn_y, show_tissue=False)
        ax.set_title(title, fontsize=9)
        ax.tick_params(labelsize=7)
        ax.xaxis.label.set_size(7)
        ax.yaxis.label.set_size(7)
        if col:
            ax.set_ylabel("")
            ax.tick_params(labelleft=False)
    measurement_panel(fig, rows[2, 3], biological_measurements(saved, data), True, label="I")
    metadata = {"native_window_mm": data["window"].tolist(), "native_cut_face_A_mm": y,
                "complete_camera": complete[2], "local_camera": local[2],
                "local_aperture_native_mm": aperture(local).tolist(), "reference_cut_xz_mm": [lo.tolist(), hi.tolist()],
                "graph": str(run / "transform_graph.json"),
                "lgn_reference_cut_A_mm": lgn_y, "lgn_cut_xz_mm": [v.tolist() for v in lgn_bounds],
                "exploratory_stack_stains": list(case["layers"]),
                "unclipped_transferred_bounds": {n: list(m.bounds) for n, _, m in rois},
                "acquisition": graph["acquisition"]["relative_geometry"], "exploded_stack_depth_factor": qc.EXPANSION}
    if has_pair:
        metadata["same_AT_observations"] = matched_at_views(fig, [rows[3, i] for i in range(3)], run, saved, case)
        ax = fig.add_subplot(rows[3, 3])
        candidate_profiles(ax, read(run / "candidates.json"), "Archived native candidates", "Saved score",
                           legend_frame=False)
    fig.text(.05, .024, "Complete surfaces and cut-face contours are atlas transfers. FLAIR alone shows acquired contrast. "
             "Orange links the mapped cut face to native histology.",
             fontsize=10, color="#435b6a")
    save(fig, output / "multiscale")
    write(output / "render_geometry.json", metadata)


def render_native_roi(native_root, donors, manifest_path, runs=None):
    """Linked complete-ROI review of each donor's right A12 mapping (``runs``: {donor: run dir})."""
    _, primary, archived = atlas_reference_cases(manifest_path)
    for donor in donors:
        reference = native_root / donor
        run = (runs or {}).get(donor, reference / "A12_R")
        old = qc.source_sections(archived, donor, "A12_R")
        saved = qc.source_sections(primary, donor, "A12_R")
        case, archive = qc.native_case(run, old)
        render_right_a12(reference, run, run / "complete_roi", qc.donor_surface(reference), old, saved, case, archive)


# --------------------------------------------------------------------------------------
# alternative transformation paths, and MRI sampled along transported surfaces
# --------------------------------------------------------------------------------------

def sample(image, xyz, order=1):
    """Volume values at world points (nonplanar surfaces welcome)."""
    voxel = nib.affines.apply_affine(np.linalg.inv(image.affine), xyz)
    return map_coordinates(np.asarray(image.dataobj, dtype=np.float32), voxel.T, order=order,
                           mode="constant", cval=0)


def weighted_summary(values, weights):
    order = np.argsort(values)
    cumulative = (np.cumsum(weights[order]) - weights[order] / 2) / weights.sum()
    return dict(zip(("mean", "p05", "median", "p95"), map(float, [
        np.average(values, weights=weights), *np.interp((.05, .5, .95), cumulative, values[order])
    ])))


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


def lgn_views(output, flair, gyral, lgn_xyz, donor):
    """Landmark inspection at one scanner-RAS point in the acquired volume."""
    center = lgn_xyz.mean(0)
    fig, axs = plt.subplots(2, 3, figsize=(12, 8), layout="constrained")
    fig.suptitle(f"{donor} right A12  |  LGN landmark check in acquired FLAIR", fontsize=16, weight="bold")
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
            overlays = [((174,), label, qc.MEDIAL_CONTEXT[0][2]), ((262,), label, qc.HORN_COLOR)] if row else []
            title = (f"{plane} FLAIR · {'RAS'[fixed]} {center[fixed]:+.1f} mm" if row == 0
                     else "Transfer · LGN (gold) and horn (cyan)")
            image_panel(ax, intensity, overlays, axes, bounds, contrast, title)
            ax.set(xlabel=f"{axis_name[0]} (mm)", ylabel=f"{axis_name[1]} (mm)")
    save(fig, output / "lgn_landmark_check")
    return center


def render_comparison(reference, run, old, saved, stain="AT"):
    """Direct MRI path vs the conditional atlas path transported back into the scan, same observations.

    The only figure that transports points itself; it needs the reference's registration backend.
    """
    require_transport(reference)
    output = run / "native_hypothesis_comparison"
    output.mkdir(parents=True, exist_ok=True)
    graph_file = run / "transform_graph.json"
    graph = read(graph_file)
    direct_ids = graph["selected_native_paths"][stain][:-1]
    registration = tg.edge_index(graph)[graph["selected_native_paths"][stain][-1]]
    # The reference's saved registration evaluates the backwards point map explicitly
    # (whatever backend estimated it). The on-disk graph stays intact.
    inverse = {**registration, "id": "registration:mni_to_native:point_evaluation",
               "from": registration["to"], "to": registration["from"]}
    inverse_graph = {**graph, "edges": [*graph["edges"], inverse]}

    def atlas_to_native(xyz):
        return tg.compose(inverse_graph, [inverse["id"]], xyz, purpose="exploratory",
                          resolvers={inverse["kind"]: registration_resolver(reference, to_atlas=False)})["points"]

    def direct(xy):
        return tg.compose(graph, direct_ids, xy, purpose="exploratory")["points"]

    def posterior(xy):
        return atlas_to_native(embed(old["layers"][stain][1](xy), old["y"]))

    (atlas_posterior, atlas_body), area, previous, current = qc.same_at_observations(run, saved)
    with np.load(current) as via:
        xy = via["section_xy_mm"]
        mass = via["source_mass_mm2"]
        body_xyz = direct(xy)
        np.testing.assert_allclose(body_xyz, via["native_ras_mm"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(transform_points(reference, body_xyz), atlas_body, atol=1e-5, rtol=0)
    posterior_xyz = atlas_to_native(atlas_posterior)
    np.testing.assert_allclose(posterior(xy), posterior_xyz, atol=.001, rtol=0)
    centers = np.array([np.average(xyz, axis=0, weights=area) for xyz in (posterior_xyz, body_xyz)])
    delta = body_xyz - posterior_xyz
    centered = posterior_xyz - centers[0]
    normal = np.linalg.svd(centered * np.sqrt(area[:, None]), full_matrices=False)[2][-1]
    plane_error = np.abs(centered @ normal)
    roundtrip = np.linalg.norm(transform_points(reference, posterior_xyz) - atlas_posterior, axis=1)

    record = read(reference / "registration.json")
    flair = nib.load(record["flair"])
    gyral = nib.load(reference / "native_gyral.nii.gz")
    brodmann = nib.load(reference / "native_brodmann.nii.gz")
    gyral_ids = np.asarray(gyral.dataobj, dtype=np.int16)
    lgn_xyz = nib.affines.apply_affine(gyral.affine, np.argwhere(gyral_ids == 174))
    lgn_center = lgn_views(output, flair, gyral, lgn_xyz, old["donor"])

    rois = qc.roi_meshes(reference, "A12_R")
    rois.append(("Temporal horn", qc.HORN_COLOR, qc.mesh(gyral_ids == 262, gyral.affine)))
    surfaces = [(color, surf, .34 if name in ("head", "body", "tail", "LGN") else .16)
                for name, color, surf in rois]
    anatomy = {name: color for name, color, _ in rois}
    data = qc.load_native(old, saved)
    raster, _ = old["layers"][stain]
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
    # The acquired FLAIR sampled along each transported (possibly nonplanar) section surface.
    chart_world = np.array([f(chart_xy) for f in maps])
    sampled = np.array([sample(flair, world).reshape(u.shape) for world in chart_world])
    contrast = np.percentile(sampled[sampled > 0], (5, 96))
    cases = [{**old, "roi": name, "layers": {stain: old["layers"][stain]},
              "world_maps": {stain: f}, "anchor_xyz": xyz}
             for name, f, xyz in zip(("Posterior", "Body"), maps, (posterior_xyz, body_xyz))]
    whole = shot(cases, brain=qc.donor_surface(reference), front=True, eye=qc.NATIVE_EYE, return_camera=True,
                 window_size=(1050, 950))
    full_focus = np.vstack([*(s.points for _, s, _ in surfaces), posterior_xyz, body_xyz])
    full = native_shot(cases, surfaces, full_focus, (1450, 960))

    fig = plt.figure(figsize=(21, 15), facecolor="#fafbfc")
    fig.suptitle(f"{old['donor']}  |  Right A12 · competing placements in donor FLAIR",
                 x=.053, ha="left", y=.975, fontsize=23, weight="semibold")
    fig.text(.053, .944, f"One {stain} section, two saved correspondence hypotheses  •  Scanner RAS in 3D  •  "
                         f"{len(xy)} identical observations with unchanged source area weights", fontsize=11)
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
    complete_native(at, data, f"C  Complete native {stain} and HALO")
    half = np.max([np.abs(points - center).max(0) for points, center in
                   zip((posterior_xyz, body_xyz), centers)], axis=0) + [7, 7, 7]
    cameras = []
    for i, (case, center, f, name, review, color) in enumerate(
            zip(cases, centers, maps, ROUTES, REVIEW, ROUTE_COLORS)):
        for ax, view in ((a, whole), (b, full)):
            badge(ax, view, center, i + 1, color, offset=(-15, 14) if i == 0 else (17, 10))
        mapped_rings = [f(ring) for ring in rings]
        project_rings(b, full, mapped_rings, color)
        # Identical camera aperture relative to each centroid; local crops apply to anatomy only.
        focus = center + half * np.array(np.meshgrid(*[[-1, 1]] * 3)).reshape(3, -1).T
        clip = np.column_stack([center - half, center + half]).ravel()
        local = native_shot([case], cutaway(surfaces, box=clip), focus, (900, 800))
        cameras.append({"camera": local[2], "aperture_ras_mm": aperture(local).tolist(),
                        "cutaway_bounds_ras_mm": clip.tolist(), "parallel_span_mm": local[1]})
        ax = fig.add_subplot(layout[i + 1, 0])
        camera_panel(ax, local, f"{i + 1}a  {name}", 10)
        project_rings(ax, local, mapped_rings, color)
        outline(ax, pixels(local, f(detail)), "#a8441e", linestyle="--")
        ax.text(.5, -.02, review, ha="center", va="top", transform=ax.transAxes, fontsize=8, color=color)
        labels_b = sample(brodmann, chart_world[i], order=0).reshape(u.shape)
        labels_g = sample(gyral, chart_world[i], order=0).reshape(u.shape)
        labels = [(ids, labels_b, anatomy[key]) for key, ids in qc.native_definitions("A12_R").items()]
        labels.extend([((174,), labels_g, anatomy["LGN"]), ((262,), labels_g, qc.HORN_COLOR)])
        for j, overlays in enumerate(([], labels)):
            ax = fig.add_subplot(layout[i + 1, j + 1])
            panels = ("Acquired FLAIR · surface sample" if i == 0 else "Acquired FLAIR · coronal sample",
                      "Same FLAIR · transfer and tissue")
            image_panel(ax, sampled[i], overlays, axes, bounds, contrast, f"{i + 1}{'bc'[j]}  {panels[j]}",
                        rings=[(r, color) for r in rings] if j else (), detail=detail if j else None)
            ax.invert_yaxis()
            ax.set(xlabel=f"{stain} crop x (mm)", ylabel=f"{stain} crop y (mm) ↓" if j == 0 else None)
        ax = fig.add_subplot(layout[i + 1, 3])
        native_image(ax, data, data["window"])
        ax.set_title(f"{i + 1}d  Same native {stain} window · RGB + HALO", fontsize=10, loc="left", weight="semibold")
    fig.text(.05, .028, f"Dashed window links the same native {stain} region through both 3D paths and the acquired FLAIR. "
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
        "paths": {"conditional_direct_atlas": saved["sections"][stain]["path"],
                  "posterior_transport": {"inverse_of": registration["id"], "registration": str(reference / "registration.json"),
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


def compare_paths(native_root, donor, bundle, manifest_path, run=None):
    """Compare the saved direct atlas and MRI paths of a donor's right A12 anchor."""
    manifest = read(manifest_path)
    primary = [p for p in manifest["placements"] if p["tag"] == "representative"]
    saved = qc.source_sections(primary, donor, "A12_R")
    checkpoint = read(bundle / "selected_paths.json")
    block = next(b for b in checkpoint["blocks"] if b["label"].startswith(donor[-3:]) and "right" in b["label"])
    old = next(qc.prior_cases(bundle, manifest["center_spacing_um"], None, blocks=[block]))
    reference = native_root / donor
    render_comparison(reference, run or reference / "A12_R", old, saved)
