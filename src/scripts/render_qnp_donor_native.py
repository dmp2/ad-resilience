#!/usr/bin/env python3
"""Render linked native MRI and QNP views from the saved exploratory paths."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import Affine2D
from matplotlib.patches import Patch
import nibabel as nib
from nibabel.processing import resample_from_to
from scipy import ndimage as ndi
import numpy as np

from compose_qnp_multiscale_montages import saved_cases
from inspect_qnp_donor_mri import DONORS
from map_qnp_donor_native import DEFINITIONS, ROOT, STAIN_ORDER, read, write
from qnp_linked_panels import (
    FRONTAL_AREAS, aperture, badge, biological_measurements, camera_panel, complete_native,
    contour, embed, full_surfaces, full_view, linked, load_native, mark_detail, measurement_panel,
    native_image, outline, pixels, save, square_perimeter,
)
from render_qnp_checkpoint_placements import ATLAS_COLORS, atlas_data, hip_raster, screenshot
from render_qnp_hippocampus_stage3 import surface
from matplotlib.colors import to_rgb
from review_qnp_donor_native import BASELINE, COLORS
from section_mapping import transform_graph as tg

EYE = (1.55, .7, .55)
HIP_COLORS = (*[ATLAS_COLORS[k] for k in (60, 62, 63)], "#ad779c")
MEDIAL_CONTEXT = (("LGN", (174,), "#c78530"),
                  ("Parahippocampal gyri", (52, 53), "#7d8a78"),
                  ("Ambiens gyrus", (55,), "#a3997b"))


def mesh(mask, affine, limit=85_000):
    result = surface(mask, affine)
    if result is not None and result.n_cells > limit:
        result = result.decimate(1 - limit/result.n_cells)
    return result


def donor_surface(folder):
    image = nib.load(folder / "mri_support.nii.gz")
    support = np.asarray(image.dataobj, dtype=bool)
    warped = folder / "native_gyral.nii.gz"
    if warped.is_file():
        guide = np.asarray(resample_from_to(nib.load(warped), image, order=0).dataobj) > 0
        support &= ndi.distance_transform_edt(~guide) <= 5
    return mesh(support, image.affine)


def roi_meshes(folder, region):
    image = nib.load(folder / ("native_brodmann.nii.gz" if region == "A12_R" else "native_gyral.nii.gz"))
    labels = np.asarray(image.dataobj, dtype=np.int16)
    definitions = dict(DEFINITIONS[region])
    result = []
    colors = HIP_COLORS if region == "A12_R" else COLORS
    for (name, codes), color in zip(definitions.items(), colors):
        m = mesh(np.isin(labels, codes), image.affine)
        if m is not None:
            result.append((name, color, m))
    if region == "A12_R":
        gyral = nib.load(folder / "native_gyral.nii.gz")
        ids = np.asarray(gyral.dataobj, dtype=np.int16)
        for name, codes, color in MEDIAL_CONTEXT:
            m = mesh(np.isin(ids, codes), gyral.affine)
            if m is not None:
                result.append((name, color, m))
    if region == "DLPFC":
        brodmann = nib.load(folder / "native_brodmann.nii.gz")
        ids = np.asarray(brodmann.dataobj, dtype=np.int16)
        for name, (codes, color) in FRONTAL_AREAS.items():
            m = mesh(np.isin(ids, codes), brodmann.affine)
            if m is not None:
                result.append((name, color, m))
    return result


def source_sections(cases, donor, region):
    roi = region.replace("_", " ")
    return next(case for case in cases if case["donor"] == donor and case["roi"] == roi)


def mapped_case(folder, region, old):
    output = folder / region
    record = read(output / "anchor_mapping.json")
    graph = read(output / "transform_graph.json")
    data = np.load(output / "anchor_mapping.npz")
    anchor = record["anchor"]
    layers = {}
    for stain in STAIN_ORDER:
        path = graph["selected_native_paths"].get(stain)
        if path is None or record["aligned_stains"].get(stain) == "rejected":
            continue

        def apply(points, path=path[:-1]):
            return tg.compose(graph, path, points, purpose="exploratory")["points"][:, [0, 2]]

        if stain in old["layers"]:
            layers[stain] = (old["layers"][stain][0], apply)
        elif region == "A12_R" and (output / "specimen_sections" / f"{stain}.npz").is_file():
            layers[stain] = (hip_raster(old["donor"], "R", stain), apply)
    masses = data["source_mass_mm2"]
    if masses.shape[1] == 1:
        masses = np.column_stack([masses[:, 0], np.zeros(len(masses))])
    case = {**old, "anchor": anchor, "anchor_xyz": data["native_ras_mm"], "masses": masses,
            "layers": layers, "spacing": .005, "y": record["pose"]["y_mm"]}
    return case, data


def cut_face(ax, folder, region, case, data, title, *, overlay=True, bounds=None, anterior=None, show_tissue=True):
    with np.load(folder / region / "cut_faces.npz") as cut:
        x, y, z = (cut[k] for k in ("x", "y", "z"))
        depth = case["y"] if anterior is None else anterior
        i = np.argmin(np.abs(y - depth))
        flair = cut["flair"][:, i, :]
        gyral = cut["gyral"][:, i, :]
        labels = cut["brodmann"][:, i, :] if region == "A12_R" else gyral
    lo, hi = np.percentile(flair[flair > 0], [4, 99.5])
    dx, dz = (x[1]-x[0])/2, (z[1]-z[0])/2
    ax.imshow(flair.T, extent=[x[0]-dx, x[-1]+dx, z[0]-dz, z[-1]+dz],
              origin="lower", cmap="gray", vmin=lo, vmax=hi)
    if overlay:
        colors = HIP_COLORS if region == "A12_R" else COLORS
        masks = [(np.isin(labels, codes), color) for codes, color in zip(DEFINITIONS[region].values(), colors)]
        if region == "A12_R":
            masks.extend((np.isin(gyral, codes), color) for _, codes, color in MEDIAL_CONTEXT)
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
        extent = (origin[0] - ox/2, origin[0] + (rgb.shape[1]-.5)*ox,
                  origin[1] + (rgb.shape[0]-.5)*oy, origin[1] - oy/2)
        ax.imshow(rgb, extent=extent, origin="upper", alpha=tissue.astype(float)*.60,
                  transform=transform + ax.transData)
    elif overlay and show_tissue:
        ax.scatter(*case["anchor_xyz"][:, [0, 2]].T, s=2, alpha=.55, c="#ffbde1")
    if overlay and show_tissue and anchor in case["layers"] and data is not None:
        mark_detail(ax, case["layers"][anchor][1](data["border"]))
    crop = case["anchor_xyz"][:, [0, 2]]
    lower, upper = (crop.min(0)-7, crop.max(0)+7) if bounds is None else bounds
    ax.set(xlim=(lower[0], upper[0]), ylim=(lower[1], upper[1]), aspect="equal",
           title=title, xlabel="Native R (mm)", ylabel="Native S (mm)")
    from qnp_hippocampus_stage1_qc import scale_bar
    scale_bar(ax, 5)


def comparison(ax, previous, new):
    # The native map has been transported to MNI only for this comparison.
    later = new["mni_ras_mm"]
    for array, label, color in ((previous, "direct AHRAv2", "#365e83"),
                                (later, "MRI path via SyN", "#b95e37")):
        ax.scatter(array[:, 0], array[:, 1], color=color, s=2, alpha=.45, label=label)
    ax.legend(fontsize=7, loc="best")
    ax.set(aspect="equal", xlabel="MNI R (mm)", ylabel="MNI A (mm)", title="Common frame · axial")
    ax.axvline(0, lw=.6, color="#9699a0")


def render_specimen(folder, region, brain, whole, old, saved, case, archive):
    output = folder / region
    # Reuse the previous complete-ROI data contract for the original RGB,
    # HALO and archived space–feature samples. The cut face uses the new path.
    native = load_native(old, saved)
    if case["anchor"] in case["layers"]:
        native["mapped_border"] = case["layers"][case["anchor"]][1](native["border"])
    rois = roi_meshes(folder, region)
    surfaces = [(c, m, .28 if i == 0 else .14) for i, (_, c, m) in enumerate(rois)]
    positions = np.vstack([m.points for _, _, m in rois] + [case["anchor_xyz"]])
    complete = screenshot([case], meshes=surfaces, eye=EYE, camera_points=positions,
                          front=True, return_camera=True, orient=True, window_size=(750, 600))
    bounds = np.array([case["anchor_xyz"].min(0) - 7, case["anchor_xyz"].max(0) + 7]).T.ravel()
    local_surfaces = [(c, m.clip_box(bounds, invert=False), .24) for _, c, m in rois]
    local_surfaces = [(c, m, alpha) for c, m, alpha in local_surfaces if m.n_cells]
    local = screenshot([case], meshes=local_surfaces, eye=EYE, front=True,
                       return_camera=True, orient=True, window_size=(750, 600))
    stack_case = case
    if case["layers"]:
        graph = read(output / "transform_graph.json")
        specimen_layers = {}
        for stain, (raster, _) in case["layers"].items():
            graph_path = graph["selected_native_paths"][stain][:2]

            def in_specimen(points, path=graph_path):
                return tg.compose(graph, path, points, purpose="exploratory")["points"][:, :2]

            specimen_layers[stain] = (raster, in_specimen)
        stack_case = {**case, "layers": specimen_layers, "y": 0.}
    stack = screenshot([stack_case], eye=EYE, expand=600, return_camera=True,
                       orient=False, window_size=(750, 600))
    fig = plt.figure(figsize=(19, 13))
    grid = fig.add_gridspec(3, 4, left=.055, right=.98, top=.88, bottom=.08, hspace=.46, wspace=.42)
    status = "exploratory right hippocampus" if region == "A12_R" else "right-side comparison · likely contralateral"
    fig.suptitle(f"{case['donor']} · {region.replace('_', ' ')} · {status}\n"
                 "Native scanner RAS · AHRAv2 ROI contours transferred into MRI", fontsize=17)
    for i, (view, title, bar) in enumerate(((whole, "MRI-derived hemisphere envelope", 30),
                                            (complete, "Complete ROI", 10),
                                            (local, "Local anatomy", 5))):
        ax = fig.add_subplot(grid[0, i])
        camera_panel(ax, view, title, bar)
        if i == 1:
            ax.legend(handles=[Patch(facecolor=c, label=n) for n, c, _ in rois], loc="upper right", fontsize=7)
    cut_face(fig.add_subplot(grid[0, 3]), folder, region, case, native,
             f"FLAIR cut face · A {case['y']:+.1f} mm")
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
    comparison(fig.add_subplot(grid[2, 0]), old.get("anchor_xyz", native["mapped"]), archive)
    profile_ax = fig.add_subplot(grid[2, 1])
    candidates = read(output / "candidates.json")
    for stain, detail in candidates["stains"].items():
        profile_ax.plot([r["y_mm"] for r in detail["fine_candidates"]],
                        [r["score"] for r in detail["fine_candidates"]], ".-", label=stain)
    if candidates["prior_y_mm"]:
        profile_ax.axvspan(*candidates["prior_y_mm"], color="#ec7936", alpha=.14)
    profile_ax.legend(fontsize=8)
    profile_ax.set(title="Native plane candidates", xlabel="Native A (mm)", ylabel="Censored varifold score")
    biology = biological_measurements(saved, native)
    measurement_panel(fig, grid[2, 2:], biology, region == "A12_R")
    fig.savefig(output / "multiscale.png", dpi=165)
    fig.savefig(output / "multiscale.pdf")
    plt.close(fig)
    write(output / "render_geometry.json", {"native_window_mm": native["window"].tolist(),
          "native_window_source": native["source"], "stack_stains": list(case["layers"]),
          "hypothetical_spacing_mm": .005, "exploded_stack_depth_factor": 600})



def same_at_observations(folder, saved):
    previous = Path(saved["sections"]["AT"]["source"])
    current = folder / "A12_R/specimen_sections/AT.npz"
    with np.load(previous) as direct, np.load(current) as via:
        np.testing.assert_array_equal(direct["source_qnp_xy_mm"], via["section_xy_mm"])
        np.testing.assert_array_equal(direct["source_mass_mm2"], via["source_mass_mm2"])
        xyz = [direct["mapped_mni_xyz_mm"], via["mni_ras_mm"]]
        area = via["source_mass_mm2"].sum(axis=1)
    return xyz, area, previous, current


def matched_at_views(fig, slots, folder, saved, case):
    xyz, area, previous, current = same_at_observations(folder, saved)
    b = atlas_data("brodmann")
    g = atlas_data("gyral")
    definitions = [(n, ids, c, .26) for (n, ids), c in zip(list(DEFINITIONS["A12_R"].items())[:3], HIP_COLORS)]
    surfaces = full_surfaces(*b, definitions, "R")
    surfaces.update(full_surfaces(*g, [("LGN", (174,), MEDIAL_CONTEXT[0][2], .30)], "R"))
    focus = np.vstack([*(t["render"][1].points for t in surfaces.values()), *xyz])
    colors = ("#2d658a", "#974666")
    titles = ("Direct AHRAv2 · conditional", "Via native FLAIR · exploratory")
    centers = []
    for i, points in enumerate(xyz):
        sample_case = {**case, "layers": {}, "anchor_xyz": points,
                       "masses": np.column_stack([area, np.zeros_like(area)])}
        view = full_view([sample_case], surfaces, EYE, focus=focus)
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
            "mri_path": read(folder / "A12_R/anchor_mapping.json")["path"],
            "area_weighted_centroids_mni_mm": [c.tolist() for c in centers]}


def render_right_a12(folder, output, brain, old, saved, case, archive):
    region = "A12_R"
    output.mkdir(parents=True, exist_ok=True)
    data = load_native(old, saved)
    feature = archive["source_mass_mm2"]
    data.update(feature_xy=archive["section_xy_mm"], feature_mass=feature,
                colors=np.array([to_rgb(HIP_COLORS[1]), to_rgb(HIP_COLORS[3])])[:feature.shape[1]])
    rois = roi_meshes(folder, region)
    surfaces = [(c, m, .31 if i < 3 else .35 if n == "LGN" else .11)
                for i, (n, c, m) in enumerate(rois)]
    points = case["anchor_xyz"]
    apply = case["layers"][case["anchor"]][1]
    xz = np.vstack([points[:, [0, 2]], apply(data["border"])])
    lo, hi = xz.min(0)-7, xz.max(0)+7
    plane = square_perimeter((lo, hi))
    y = case["y"]
    camera_points = np.vstack([embed(plane, y-4), embed(plane, y+4)])
    clip_box = (lo[0]-2, hi[0]+2, y-12, y, lo[1]-2, hi[1]+2)
    cutaway = [(c, m.clip_box(clip_box, invert=False), alpha) for c, m, alpha in surfaces]
    cutaway = [(c,m,alpha) for c,m,alpha in cutaway if m.n_cells]
    lg = next((m for n, _, m in rois if n=="LGN"), None)
    complete_focus = np.vstack([*(m.points for _, m, _ in surfaces), points])
    whole = screenshot([case], brain=brain, eye=EYE, front=True, return_camera=True)
    complete = screenshot([case], meshes=surfaces, eye=EYE, camera_points=complete_focus, front=True,
                          return_camera=True, orient=True, window_size=(1450, 1080))
    local = screenshot([case], meshes=cutaway, eye=EYE, camera_points=camera_points, front=True,
                       return_camera=True, orient=True, window_size=(1250, 940))
    source = folder / region
    graph = read(source / "transform_graph.json")
    specimen_layers = {}
    for stain, (raster, _) in case["layers"].items():
        def in_specimen(xy, path=graph["selected_native_paths"][stain][:2]):
            return tg.compose(graph, path, xy, purpose="exploratory")["points"][:, :2]
        specimen_layers[stain] = (raster, in_specimen)
    stack = screenshot([{**case, "layers": specimen_layers, "y": 0.}], eye=EYE, expand=600,
                       return_camera=True, window_size=(750, 600))
    has_pair = case["donor"].endswith("034")
    fig = plt.figure(figsize=(23, 16 if has_pair else 13), facecolor="#fafbfc")
    fig.suptitle(f"{case['donor']} · right A12 · unresolved ipsilateral MRI-guided hypothesis\n"
                 "Scanner RAS · transferred AHRAv2 anatomy and observed postmortem FLAIR",
                 fontsize=17, fontweight="semibold", y=.973)
    rows = fig.add_gridspec(4 if has_pair else 3, 4, left=.05, right=.975, top=.900, bottom=.065,
                           hspace=.46, wspace=.34, height_ratios=[1.10, 1, .90]+([1] if has_pair else []))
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
    linked(b, c, local_frame[np.argmax(local_frame[:,0])])
    outline(c, pixels(local, embed(plane, y)), "#14687d", linestyle="--")
    b.legend(handles=[Patch(fc=color, label=name) for name,color,_ in rois], ncols=4,
             loc="upper left", fontsize=8, title="Atlas-transferred labels", title_fontsize=8)
    cut_face(fig.add_subplot(rows[1, 0]), folder, region, case, data,
             f"D  FLAIR alone · A {y:+.1f} mm", overlay=False, bounds=(lo, hi))
    cut_face(fig.add_subplot(rows[1, 1]), folder, region, case, data,
             "E  Same FLAIR face · transferred labels and tissue", bounds=(lo, hi))
    complete_native(fig.add_subplot(rows[1, 2]), data, f"F  Complete native {case['anchor']} right crop")
    ax = fig.add_subplot(rows[1, 3])
    native_image(ax, data, data["window"])
    ax.set_title("G  Matching native RGB and HALO")
    ax = fig.add_subplot(rows[2, 0])
    native_image(ax, data, data["window"], show_rgb=False)
    ax.set_title("H  Saved MRI-fit HALO area")
    ax.legend(handles=[Patch(fc=color, label=label) for color,label in
                       zip(data["colors"], ("Formation", "EC"))], fontsize=7, frameon=False)
    stack_ax = fig.add_subplot(rows[2, 1])
    camera_panel(stack_ax, stack, "S  Exploratory stack · depth ×600", 5)
    stack_ax.text(.5, -.07, " → ".join(case["layers"]), transform=stack_ax.transAxes, ha="center", fontsize=8)
    with np.load(source / "cut_faces.npz") as cut:
        lgn = cut["gyral"] == 174
        plane_index = int(lgn.sum(axis=(0, 2)).argmax())
        lgn_y = float(cut["y"][plane_index])
        lgn_x, lgn_z = np.where(lgn[:, plane_index, :])
        lgn_support = np.column_stack([cut["x"][lgn_x], cut["z"][lgn_z]])
    lgn_bounds = (lgn_support.min(0)-5, lgn_support.max(0)+5)
    lgn_panels = rows[2, 2].subgridspec(1, 2, wspace=.27)
    for col, title in enumerate((f"LGN level · A {lgn_y:+.1f}", "Transferred LGN in gold")):
        ax = fig.add_subplot(lgn_panels[col])
        cut_face(ax, folder, region, case, data, title, overlay=bool(col), bounds=lgn_bounds,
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
                "graph": str(source / "transform_graph.json"),
                "lgn_reference_cut_A_mm": lgn_y, "lgn_cut_xz_mm": [v.tolist() for v in lgn_bounds],
                "exploratory_stack_stains": list(case["layers"]),
                "unclipped_transferred_bounds": {n: list(m.bounds) for n, _, m in rois},
                "acquisition": graph["acquisition"]["relative_geometry"], "exploded_stack_depth_factor": 600}
    if has_pair:
        metadata["same_AT_observations"] = matched_at_views(fig, [rows[3, i] for i in range(3)], folder, saved, case)
        ax = fig.add_subplot(rows[3, 3])
        for stain, rec in read(source / "candidates.json")["stains"].items():
            ax.plot([r["y_mm"] for r in rec["fine_candidates"]],
                    [r["score"] for r in rec["fine_candidates"]], ".-", label=stain)
        ax.legend(fontsize=8, frameon=False)
        ax.set(title="Archived native candidates", xlabel="Native A (mm)", ylabel="Saved score")
    fig.text(.05, .024, "Complete surfaces and cut-face contours are atlas transfers. FLAIR alone shows acquired contrast. "
             "Orange links the mapped cut face to native histology.",
             fontsize=10, color="#435b6a")
    save(fig, output / "multiscale")
    write(output / "render_geometry.json", metadata)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--donor", choices=DONORS, action="append")
    parser.add_argument("--right-a12-review", action="store_true",
                        help="write the linked right A12 review alongside the original figures")
    parser.add_argument("--compare-right-a12", action="store_true",
                        help="compare the saved 034 right A12 paths in scanner RAS")
    args = parser.parse_args()
    manifest = read(BASELINE / "anatomical/selected_paths.json")
    primary = [p for p in manifest["placements"] if p["tag"] == "representative"]
    if args.compare_right_a12:
        from qnp_native_a12_comparison import render_comparison
        from render_qnp_checkpoint_placements import prior_cases

        donor = "H20.33.034"
        saved = source_sections(primary, donor, "A12_R")
        checkpoint = read(BASELINE / "selected_paths.json")
        block = next(b for b in checkpoint["blocks"] if b["label"].startswith("034") and "right" in b["label"])
        old = next(prior_cases(BASELINE, manifest["center_spacing_um"], None, blocks=[block]))
        render_comparison(args.output_dir / donor, old, saved)
        return
    _, _, archived = saved_cases(manifest, primary)
    donors = args.donor or DONORS
    fig, project = plt.subplots(1, len(donors), figsize=(7 * len(donors), 5.5), squeeze=False, layout="constrained")
    for column, donor in enumerate(donors):
        folder = args.output_dir / donor
        brain = donor_surface(folder)
        if args.right_a12_review:
            region = "A12_R"
            old = source_sections(archived, donor, region)
            saved = source_sections(primary, donor, region)
            case, archive = mapped_case(folder, region, old)
            render_right_a12(folder, folder / region / "complete_roi", brain, old, saved, case, archive)
            continue
        groups = {}
        for region in DEFINITIONS:
            if not (folder / region / "anchor_mapping.npz").is_file():
                continue
            old = source_sections(archived, donor, region)
            saved = source_sections(primary, donor, region)
            case, archive = mapped_case(folder, region, old)
            groups[region] = old, saved, case, archive
        whole = screenshot([group[2] for group in groups.values()], brain=brain, eye=EYE,
                           front=True, return_camera=True, window_size=(950, 750))
        camera_panel(project[0, column], whole, f"{donor} · right hemisphere · native RAS", 30)
        for region, (old, saved, case, archive) in groups.items():
            render_specimen(folder, region, brain, whole, old, saved, case, archive)
    if args.right_a12_review:
        plt.close(fig)
        return
    fig.suptitle("SEA-AD donor postmortem FLAIR · right A12 candidates and likely contralateral cortical comparisons")
    fig.savefig(args.output_dir / "project_overview.png", dpi=170)
    fig.savefig(args.output_dir / "project_overview.pdf")
    plt.close(fig)


if __name__ == "__main__":
    main()
