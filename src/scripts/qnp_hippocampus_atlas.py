"""Atlas representation and unpaired QNP/atlas QC for hippocampal preprocessing."""

from __future__ import annotations

import csv
import json
import yaml

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from PIL import Image
from scipy import ndimage as ndi

from config_setup.project_config import resolve_path
from prepare_qnp_hippocampus import COLORS, SUBFIELDS, image_plot, legend, overlay, particle_plot, save_figure, write_json
from preprocess.qnp_hippocampus import crop_transform, halo_polygons, rasterize
from preprocess.qnp_particles import read_slide
from section_mapping.atlas import project
from section_mapping.measures import grid_initialization

HIPP_COLORS = {60: "#eab35e", 62: "#ab7636", 63: "#784b20"}
CONTEXT_COLORS = {48: "#9c978e", 52: "#acbfcf", 53: "#7da8bb", 55: "#62819b", 105: "#996a5a",
                  111: "#b97864", 220: "#dbdedc", 231: "#54a79a", 233: "#75b39e", 234: "#75b39e",
                  235: "#75b39e", 763: "#b087a3", 1829: "#25857e"}
PROJECTIONS = ("hippocampal_formation_coarse", "entorhinal_cortex_coarse", "other_context")
PROJECTION_COLORS = np.array([to_rgb(c) for c in ("#b07737", COLORS["EC"], "#c7c6c1")])
CORRESPONDENCE = {
    "CA1": ("Cornu Ammonis 1", "60 / 62 / 63", "many-to-one; approximate", "Coarse formation union only"),
    "CA2": ("Cornu Ammonis 2", "60 / 62 / 63", "many-to-one; approximate", "Coarse formation union only"),
    "CA3": ("Cornu Ammonis 3", "60 / 62 / 63", "many-to-one; approximate", "Coarse formation union only"),
    "CA4": ("Cornu Ammonis 4 / hilus region", "60 / 62 / 63", "many-to-one; approximate", "Coarse formation union only"),
    "DG": ("Dentate gyrus sampling ROI", "60 / 62 / 63", "many-to-one; approximate", "Coarse formation union only"),
    "SB": ("Subiculum sampling ROI", "60 / 62 / 63", "many-to-one; approximate", "Coarse formation union only"),
    "EC": ("Entorhinal cortex sampling ROI", "749–753, 755–758 (Brodmann)", "approximate", "Fixed Brodmann EC union"),
    "TEC": ("Transentorhinal cortex sampling ROI (interpreted)", "", "unavailable", "Keep label; no fixed projection"),
}


def fixed_projection(codes, hippocampus, entorhinal):
    matrix = np.zeros((len(codes), len(PROJECTIONS)), dtype=np.uint8)
    groups = np.select([np.isin(codes, hippocampus), np.isin(codes, entorhinal)], [0, 1], default=2)
    matrix[np.arange(len(codes)), groups] = 1
    return matrix.T


def qnp_projection():
    """Positive-only unions for display and future review, with TEC outside the projection."""
    matrix = np.zeros((len(SUBFIELDS), 2), dtype=np.uint8)
    matrix[:6, 0] = 1
    matrix[SUBFIELDS.index("EC"), 1] = 1
    return matrix.T


def write_correspondence(output):
    write_json(output / "fixed_correspondence.json", {"qnp_names": SUBFIELDS, "qnp_matrix": qnp_projection().tolist(),
               "matched_names": PROJECTIONS[:2], "matrix_orientation": "destination_by_source",
               "status": "approximate aggregate projections for review"})
    with (output / "halo_atlas_correspondence.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["original_halo_label", "meaning", "atlas_label_ids", "correspondence", "fixed_projection"])
        for label, row in CORRESPONDENCE.items():
            for side in (("L",) if label == "TEC" else ("L", "R")):
                writer.writerow([f"{label}-{side}", *row])


def label_palette(terms, codes, entorhinal):
    shades = plt.get_cmap("RdPu")(np.linspace(.34, .82, len(entorhinal)))[:, :3]
    color_map = {**HIPP_COLORS, **CONTEXT_COLORS, 0: "#ffffff"}
    color_map.update(dict(zip(entorhinal, shades)))
    return np.array([to_rgb(color_map.get(int(code), terms.get(int(code), {}).get("color_hex_triplet") or "#888888"))
                     for code in codes])


def atlas_mask_bounds(labels, affine, codes):
    boxes = ndi.find_objects(labels)
    result = {}
    voxel_volume = abs(np.linalg.det(affine[:3, :3]))
    for code in codes:
        result[int(code)] = {side: {"voxels": 0, "volume_mm3": 0., "min_xyz_mm": None, "max_xyz_mm": None}
                             for side in ("L", "R", "midline")}
        box = boxes[code - 1] if code <= len(boxes) else None
        if box is None:
            continue
        mask = labels[box] == code
        origin = np.array([s.start for s in box])
        x = affine[0, 0] * (np.arange(mask.shape[0]) + origin[0]) + affine[0, 3]
        for side, select in (("L", x < 0), ("R", x > 0), ("midline", x == 0)):
            indices = np.flatnonzero(select)
            if not len(indices):
                continue
            local = mask[indices[0]:indices[-1] + 1]
            count = int(local.sum())
            if not count:
                continue
            axes = [np.flatnonzero(local.any(axis=tuple(i for i in range(3) if i != axis))) for axis in range(3)]
            offset = origin + [indices[0], 0, 0]
            world = nib.affines.apply_affine(affine, np.array([[a[0] for a in axes], [a[-1] for a in axes]]) + offset)
            result[int(code)][side] = {"voxels": count, "volume_mm3": count * voxel_volume,
                                       "min_xyz_mm": world[0].tolist(), "max_xyz_mm": world[1].tolist()}
    return result


def surface_qc(labels, affine, path, hippocampus, entorhinal):
    from visualization.figures_mapping import _surface

    fig, axes = plt.subplots(1, 2, figsize=(13, 6), subplot_kw={"projection": "3d"}, layout="constrained")
    meshes = []
    names = {60: "Head", 62: "Body", 63: "Tail"}
    for codes, name, color, alpha in [*(([code], names[code], HIPP_COLORS[code], .82) for code in hippocampus),
                                      (entorhinal, "Entorhinal cortex", COLORS["EC"], .25),
                                      ([1829, 231], "Alveus and fimbria", "#268a7a", .68)]:
        mask = np.isin(labels, codes)
        if mask.any():
            mesh = _surface(mask, affine)
            triangles = mesh.points[mesh.faces.reshape(-1, 4)[:, 1:]]
            meshes.append((triangles, color, alpha, name))
    points = np.concatenate([m[0].reshape(-1, 3) for m in meshes])
    for ax, view in zip(axes, ((36, -70), (13, -160))):
        for triangles, color, alpha, _ in meshes:
            ax.add_collection3d(Poly3DCollection(triangles, facecolor=color, alpha=alpha, linewidth=0))
        for axis, low, high in zip("xyz", points.min(axis=0), points.max(axis=0)):
            getattr(ax, f"set_{axis}lim")(low - 2, high + 2)
        ax.set_box_aspect(np.ptp(points, axis=0) + 4)
        ax.view_init(*view)
        ax.set(xlabel="MNI x (mm) · L− / R+", ylabel="MNI y (mm)", zlabel="MNI z (mm)")
    fig.suptitle("AHRAv2 bilateral hippocampus and medial temporal context")
    fig.legend(handles=[Patch(color=color, label=name) for _, color, _, name in meshes],
               loc="outside lower center", ncol=5, frameon=False)
    save_figure(fig, path)


def plane_qc(labels, affine, y_index, roi, codes, terms, config, output, path):
    grid = labels[:, y_index, :].T
    x = np.arange(labels.shape[0]) * affine[0, 0] + affine[0, 3]
    z = np.arange(labels.shape[2]) * affine[2, 2] + affine[2, 3]
    y = float(y_index * affine[1, 1] + affine[1, 3])
    x_roi, z_roi = roi
    local = grid[z_roi, x_roi]
    x_local, z_local = x[x_roi], z[z_roi]
    xx, zz = np.meshgrid(x_local, z_local)
    row, col = np.nonzero(local)
    area = float(abs(affine[0, 0] * affine[2, 2]))
    palette = label_palette(terms, codes, config["entorhinal_codes"])
    indices = np.searchsorted(codes, local[row, col])
    nu = np.zeros((len(row), len(codes) - 1), dtype=np.float32)
    nu[np.arange(len(row)), indices - 1] = area
    X = np.column_stack((xx[row, col], zz[row, col], np.zeros(len(row))))
    matrix = fixed_projection(codes[1:], config["hippocampus_codes"], config["entorhinal_codes"])
    projection = project(nu, matrix)
    Z, masses = grid_initialization(X, nu, 1.0)
    np.testing.assert_allclose(masses.sum(axis=0), nu.sum(axis=0))
    np.testing.assert_allclose(projection.sum(axis=1), nu.sum(axis=1))
    projection_grid = np.ones((*local.shape, 3))
    projection_grid[row, col] = PROJECTION_COLORS[np.argmax(projection, axis=1)]
    np.savez_compressed(output, X=X, X_world=np.column_stack([X[:, 0], np.full(len(X), y), X[:, 1]]),
                        nu_Anat=nu, nu_Tissue=nu.sum(axis=1)[:, None], atlas_label_ids=codes[1:],
                        anatomical_feature_names=np.asarray([terms.get(int(c), {}).get("name", f"code {c}") for c in codes[1:]]),
                        fixed_projection=matrix, nu_Projected=projection, projection_names=PROJECTIONS,
                        X_compressed=np.column_stack([Z, np.zeros(len(Z))]), nu_Anat_compressed=masses,
                        nu_Projected_compressed=project(masses, matrix), full_plane_labels=grid, roi_plane_labels=local,
                        roi_x_mm=x_local, roi_z_mm=z_local, y_mm=y, mass_units="mm^2",
                        coordinate_space="MNI x,z (mm); y fixed at y_mm")
    half = np.sqrt(area) / 2

    def extent(xs, zs):
        return xs[0] - half, xs[-1] + half, zs[0] - half, zs[-1] + half

    fig, axs = plt.subplots(2, 3, figsize=(15, 9), layout="constrained")
    fig.suptitle(f"{path.parent.name} · MNI y = {y:g} mm · illustrative coronal section")
    full_extent = extent(x, z)
    limits = extent(x_local, z_local)
    axs[0, 0].imshow(palette[np.searchsorted(codes, grid)], origin="lower", extent=full_extent)
    axs[0, 0].add_patch(plt.Rectangle((limits[0], limits[2]), limits[1] - limits[0], limits[3] - limits[2],
                                     fill=False, ec="#292929", lw=.7))
    axs[0, 1].imshow(palette[np.searchsorted(codes, local)], origin="lower", extent=limits)
    axs[0, 2].imshow(projection_grid, origin="lower", extent=limits)
    particle_plot(axs[1, 0], {"X": X, "features": nu}, "features", palette[1:], limits, 18)
    particle_plot(axs[1, 1], {"X": X, "features": projection}, "features", PROJECTION_COLORS, limits, 18)
    particle_plot(axs[1, 2], {"X": Z, "features": masses}, "features", palette[1:], limits, 18)
    titles = ("Full coronal labels", "Medial temporal context", "Fixed coarse projection", "Canonical particles · 0.5 mm",
              "Projected particles · 0.5 mm", "Canonical compression · 1 mm")
    for ax, title in zip(axs.flat, titles):
        ax.set(title=title, xlabel="MNI x · L− / R+ (mm)", ylabel="MNI z (mm)")
    context_key = {**HIPP_COLORS, 1829: CONTEXT_COLORS[1829], 231: CONTEXT_COLORS[231],
                   220: CONTEXT_COLORS[220], 52: CONTEXT_COLORS[52], 53: CONTEXT_COLORS[53]}
    key = [Patch(color=color, label=terms[code]["name"].replace(" (unspecified region)", ""))
           for code, color in context_key.items() if np.any(local == code)]
    if np.isin(local, config["entorhinal_codes"]).any():
        key.append(Patch(color=COLORS["EC"], label="Entorhinal cortex (projection)"))
    fig.legend(handles=key, loc="outside lower center", ncol=4, frameon=False)
    save_figure(fig, path)
    return {"y_mm": y, "array_index_y": int(y_index), "roi_extent_xz_mm": list(limits),
            "dense_count": len(X), "compressed_count": len(Z), "atlas_area_mm2": float(nu.sum())}


def build_atlas(output, qc, config):
    with open(config["terminology"]) as stream:
        terms = {int(row["annotation_value"]): row for row in csv.DictReader(stream) if row["annotation_value"].isdigit()}
    checked = {code: terms[code]["name"] for code in config["hippocampus_codes"] + config["entorhinal_codes"]}
    write_correspondence(output)
    for name in ("gyral", "brodmann"):
        destination = output / name
        destination.mkdir(parents=True, exist_ok=True)
        img = nib.load(config[name]); affine = img.affine
        if not np.allclose(affine[:3, :3], np.eye(3) * .5):
            raise ValueError(f"Expected axis-aligned 500 µm AHRAv2 affine, got {affine}")
        labels = np.asanyarray(img.dataobj)
        # Count in bounded chunks rather than expanding the entire voxel image to int64.
        counts = np.zeros(int(labels.max()) + 1, dtype=np.int64)
        for chunk in np.array_split(labels, 20, axis=2):
            counts += np.bincount(chunk.ravel().astype(np.int64), minlength=len(counts))
        codes = np.flatnonzero(counts)
        hip = np.isin(labels, config["hippocampus_codes"])
        slab_indices = np.flatnonzero(hip.any(axis=(0, 2)))
        planes = slab_indices[np.rint(np.linspace(.10, .90, 5) * (len(slab_indices) - 1)).astype(int)]
        xx, yy, zz = np.nonzero(hip)
        context_roi = (slice(max(0, xx.min() - 24), xx.max() + 25),
                       slice(max(0, yy.min() - 14), yy.max() + 15),
                       slice(max(0, zz.min() - 24), zz.max() + 25))
        local = labels[context_roi]
        local_affine = affine.copy()
        local_affine[:3, 3] = nib.affines.apply_affine(affine, [s.start for s in context_roi])
        nib.save(nib.Nifti1Image(local, local_affine), destination / "canonical_labels.nii.gz")
        matrix = fixed_projection(codes[1:], config["hippocampus_codes"], config["entorhinal_codes"])
        np.savez_compressed(destination / "canonical_one_hot_lookup.npz", atlas_label_ids=codes[1:],
                            code_to_one_hot=np.eye(len(codes) - 1, dtype=np.uint8), fixed_projection=matrix,
                            projection_names=PROJECTIONS)
        represented = config["hippocampus_codes"] + config["entorhinal_codes"] + config["context_codes"]
        report = atlas_mask_bounds(labels, affine, represented)
        records = [plane_qc(labels, affine, index, (context_roi[0], context_roi[2]), codes, terms, config,
                            destination / f"coronal_{i}.npz", qc / name / f"coronal_{i}.png")
                   for i, index in enumerate(planes, start=1)]
        surface_qc(local, local_affine, qc / f"{name}_bilateral_3d.png", config["hippocampus_codes"], config["entorhinal_codes"])
        write_json(destination / "manifest.json", {"source_nifti": config[name], "source_terminology": config["terminology"],
                   "world_space": "AHRAv2 MNI RAS mm", "crop_voxels_xyz": [[int(s.start), int(s.stop)] for s in context_roi],
                   "voxel_affine": local_affine.tolist(), "canonical_codes": {int(c): {
                       "identifier": terms.get(int(c), {}).get("identifier"), "name": terms.get(int(c), {}).get("name"),
                       "source_volume_voxels": int(counts[c])} for c in codes[1:]}, "checked_labels": checked,
                   "terminology_only_in_hippocampal_range": {c: terms[c]["name"] for c in range(764, 825)
                                                            if c in terms and c not in codes},
                   "bilateral_spatial_extent_world": report, "representative_planes": records})
        print(f"AHRAv2 {name}: five coronal planes and bilateral geometry", flush=True)


def comparison(derivatives, qc):
    manifests = sorted(derivatives.glob("H*/*/manifest.json"))
    records = [json.loads(path.read_text()) for path in manifests]
    write_json(derivatives / "section_manifest.json", records)
    write_correspondence(derivatives / "atlas")
    fields = ("area_mm2", "on_tissue_fraction", "positive_rings", "negative_rings")
    with (derivatives / "annotation_qc.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["slide", "label", "halo_fit", *fields])
        for record in records:
            stem = record["public_section_identifier"]
            fit = "known_180_degree_halo_frame_corrected" if record.get("halo_rotation_180") else "see_overlay"
            for label, stats in record["annotation_stats"].items():
                writer.writerow([stem, label, fit, *(stats[field] for field in fields)])
    if records:
        figure, axes = plt.subplots((len(records) + 2) // 3, 3, squeeze=False, figsize=(15, 13), layout="constrained")
        figure.suptitle("Original hippocampal QNP whole-slide overviews · native scan x and y (mm)")
        for ax in axes.flat:
            ax.set_visible(False)
        corrected_slides = []
        for ax, record in zip(axes.flat, records):
            slide = read_slide(record["file"])
            ax.set_visible(True)
            image_plot(ax, slide.rgb[::5, ::5], np.asarray(slide.px_mm) * 5)
            ax.set_title(record["public_section_identifier"])
            if record.get("halo_rotation_180"):
                corrected_slides.append((record, slide))
        save_figure(figure, qc / "original_wsi_overviews.png")
        if corrected_slides:
            verify_halo_frames(corrected_slides, qc / "halo_coordinate_frames.png")
    for donor in sorted(p for p in derivatives.glob("H*") if p.is_dir()):
        slides = sorted(donor.glob("*A12-*"))
        if not slides:
            continue
        fig, axs = plt.subplots(len(slides), 2, figsize=(11, len(slides) * 3.15), squeeze=False, layout="constrained")
        fig.suptitle(f"{donor.name} · slide-local hippocampal histology and HALO")
        for slide, pair in zip(slides, axs):
            for side, ax in zip(("L", "R"), pair):
                stem = slide / f"{slide.name}_{side}"
                try:
                    section_overlay(ax, stem)
                except FileNotFoundError:
                    ax.text(.5, .5, "Laterality unresolved", transform=ax.transAxes, ha="center")
                ax.set_title(f"{slide.name} · {side}")
        legend(fig, set(SUBFIELDS))
        save_figure(fig, qc / f"{donor.name}_hemispheres.png")

    fig, axs = plt.subplots(4, 4, figsize=(16, 13), layout="constrained")
    fig.suptitle("Native NeuN sections and illustrative atlas planes · independent coordinates")
    examples = sorted(derivatives.glob("H*/*-NEUN/*_[LR].png"))
    for stem, ax, projected in zip(examples, axs[0], axs[1]):
        section_overlay(ax, stem.with_suffix(""))
        ax.set_title(stem.stem)
        with np.load(stem.with_name(f"{stem.stem}_dense.npz")) as archive:
            limits = (*ax.get_xlim(), *ax.get_ylim())
            particle_plot(projected, {"X": archive["X"], "nu": project(archive["nu_Annot"], qnp_projection())},
                          "nu", PROJECTION_COLORS[:2], limits, 32)
            projected.set_title("Positive HALO unions · 0.25 mm")
    for row, variant in zip(axs[2:], ("gyral", "brodmann")):
        for ax, index in zip(row, (1, 2, 4, 5)):
            with np.load(derivatives / "atlas" / variant / f"coronal_{index}.npz") as plane:
                x, z = plane["roi_x_mm"], plane["roi_z_mm"]
                limits = (x[0] - .25, x[-1] + .25, z[0] - .25, z[-1] + .25)
                particle_plot(ax, {"X": plane["X"], "nu": plane["nu_Projected"]}, "nu", PROJECTION_COLORS, limits, 9)
                ax.set_title(f"{variant.capitalize()} · y = {float(plane['y_mm']):g} mm")
    handles = [Patch(color=COLORS[label], label=label) for label in SUBFIELDS]
    handles += [Patch(color=PROJECTION_COLORS[0], label="Coarse hippocampal union"),
                Patch(color=PROJECTION_COLORS[2], label="Other atlas context")]
    fig.legend(handles=handles, loc="outside lower center", ncol=5, frameon=False)
    save_figure(fig, qc / "qnp_atlas_comparison.png")
    resolution_comparison(examples, qc / "neun_resolution_comparison.png")


def verify_halo_frames(slides, path):
    figure, axes = plt.subplots(len(slides), 2, squeeze=False, figsize=(13, len(slides) * 4), layout="constrained")
    figure.suptitle("Documented HALO coordinate-frame correction · the WSI stays in its native orientation")
    names = set()
    for (record, slide), pair in zip(slides, axes):
        polygons = halo_polygons(record["annotation_files"])
        names.update(name.split("-")[0] for name in polygons)
        rgb = slide.rgb[::3, ::3]
        transform = crop_transform(slide.baseline_shape, rgb.shape[:2])
        frames = (np.eye(3), np.asarray(record["halo_to_native_baseline_xy"]))
        for ax, frame, title in zip(pair, frames, ("HALO frame ignored", "HALO converted to native pixels")):
            overlay(ax, rgb, rasterize(polygons, rgb.shape[:2], transform @ frame), np.asarray(slide.px_mm) * 3)
            ax.set_title(f"{record['public_section_identifier']} · {title}")
    legend(figure, names)
    save_figure(figure, path)


def resolution_comparison(examples, path):
    """Expose sparse high-OD and narrow-label mass that mixture colors can hide."""
    if not examples:
        return
    fig, axs = plt.subplots(len(examples), 4, squeeze=False, figsize=(13, len(examples) * 3), layout="constrained")
    fig.suptitle("NeuN resolution comparison · CA2, DG and high optical density")
    labels = [SUBFIELDS.index(name) for name in ("CA2", "DG")]
    palette = np.array([to_rgb(COLORS[name]) for name in ("CA2", "DG")] + [to_rgb("#303135")])
    for stem, axes in zip(examples, axs):
        section_overlay(axes[0], stem.with_suffix(""))
        limits = (*axes[0].get_xlim(), *axes[0].get_ylim())
        axes[0].set_title(stem.stem)
        for key, ax, title in zip(("dense", "reference", "compressed"), axes[1:], ("0.25 mm", "0.5 mm", "1 mm")):
            with np.load(stem.with_name(f"{stem.stem}_{key}.npz")) as archive:
                # Offset no particles. The high-OD layer is a translucent black area marker.
                particle_plot(ax, {"X": archive["X"], "nu": archive["nu_Annot"][:, labels]}, "nu", palette[:2], limits, 38)
                od = archive["nu_All"][:, 6:].sum(axis=1)
                ax.scatter(*archive["X"][:, :2].T, s=75 * od, c=[palette[2]], alpha=.55, linewidths=0)
                ax.set_title(title)
    fig.legend(handles=[Patch(color=COLORS[k], label=k) for k in ("CA2", "DG")]
                        + [Patch(color=palette[2], label="OD bins 6–7")], loc="outside lower center", ncol=3, frameon=False)
    save_figure(fig, path)


def section_overlay(ax, stem):
    with np.load(stem.parent / f"{stem.name}_maps.npz") as maps:
        masks = dict(zip(maps["annotation_names"], maps["annotation_masks"]))
    with np.load(stem.parent / f"{stem.name}_dense.npz") as archive:
        px = json.loads(str(archive["meta_json"]))["pixel_size_mm_rc"]
    with Image.open(stem.parent / f"{stem.name}.png") as image:
        overlay(ax, np.asarray(image), masks, px, step=3)


def atlas_inputs(config, specimen, run):
    root = resolve_path(config, specimen["atlas_root"]) if "atlas_root" in specimen else run / "atlas"
    config_path = resolve_path(config, specimen["preparation_config"])
    settings = yaml.safe_load(config_path.read_text())["atlas"]
    for key in ("brodmann", "gyral", "terminology"):
        settings[key] = str(resolve_path(config, settings[key]))
    return root, settings


def prepare_atlas(config, specimen, run):
    root, atlas = atlas_inputs(config, specimen, run)
    required = [root / "brodmann" / name for name in ("canonical_labels.nii.gz", "manifest.json")]
    if all(path.is_file() for path in required):
        return
    if "atlas_root" in specimen:
        raise FileNotFoundError(f"Configured atlas cache is incomplete: {root}")
    build_atlas(root, run / "qc" / "atlas", atlas)
