#!/usr/bin/env python3
"""Prepare native-orientation bilateral QNP hippocampal sections and atlas QC."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib.colors import to_rgb
from matplotlib.patches import Patch
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import remove_small_objects

from dense_image_utils import fit_intensity_transform
from preprocess.qnp_hippocampus import (
    COLORS, OD_BINS, SUBFIELDS, add_nearby_fragments, add_reviewed_anchors, component_evidence,
    compress_section, crop_transform, halo_polygons, halo_to_native_baseline, rasterize, section_particles,
    split_reviewed_contact, transform_xy,
)
from preprocess.qnp_particles import gm_wm_membership, optical_density, read_slide, structural_feature, tissue_mask
from section_mapping.regional_records import write_json

PROJECT = Path(__file__).resolve().parents[2]
REGION = "hippocampus-medial-entorhinal-cortex"
DONORS = ("H20.33.034", "H20.33.043")
RAW_ROOT = Path("data/raw/sea-ad/qnp")
DERIVATIVES = Path("data/derivatives/sea-ad/qnp/hippocampus")
QC_ROOT = Path("results/qc/qnp/hippocampus")
SCALES = {"dense": .25, "reference": .5, "compressed": 1.0}
SIDE_COLORS = {"L": "#dd4466", "R": "#008db6", None: "#f3ae40"}


def inventory(acquire=False, *, donors=DONORS, region=REGION, project=PROJECT):
    """Use the cached SEA-AD object inventory and existing verified downloader."""
    from qnp.download import BUCKET, download_one, plan

    raw = Path(project) / RAW_ROOT
    specimens = {(region, donor) for donor in donors}
    with (raw / "manifest.csv").open() as stream:
        objects = [row for row in csv.DictReader(stream) if tuple(row["key"].split("/")[:2]) in specimens]
    for row in objects:
        row["size_bytes"] = int(row["size_bytes"])
        row["used_for_preprocessing"] = Path(row["key"]).suffix in {".svs", ".annotations", ".csv"}
        item = plan(row, project) if row["used_for_preprocessing"] else None
        relative = Path(*row["key"].split("/")[:2], *row["key"].split("/")[3:])
        row["local_path"] = str(RAW_ROOT / relative if project == PROJECT else raw / relative)
        row["source_url"] = BUCKET + row["key"]
        row["present_and_size_verified"] = ((raw / relative).exists()
                                            and (raw / relative).stat().st_size == row["size_bytes"])
        if acquire and item is not None and item.action == "download":
            row["download"] = item
    downloads = [row.pop("download") for row in objects if "download" in row]
    if downloads:
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda item: download_one(item, BUCKET), downloads))
        return inventory(donors=donors, region=region, project=project)
    return objects


def mask_box(mask):
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    return slice(int(rows[0]), int(rows[-1]) + 1), slice(int(cols[0]), int(cols[-1]) + 1)


def padded_bounds(boxes, padding, shape):
    rows, cols = zip(*boxes)
    return (max(0, min(s.start for s in rows) - padding), min(shape[0], max(s.stop for s in rows) + padding),
            max(0, min(s.start for s in cols) - padding), min(shape[1], max(s.stop for s in cols) + padding))


def image_plot(ax, image, px_mm, **kwargs):
    dy, dx = px_mm
    h, w = image.shape[:2]
    ax.imshow(image, origin="upper", extent=(-dx / 2, (w - .5) * dx, (h - .5) * dy, -dy / 2), **kwargs)
    ax.set_aspect("equal")


def legend(fig, names):
    if names:
        fig.legend(handles=[Patch(color=COLORS[n], label=n) for n in SUBFIELDS if n in names],
                   loc="outside lower center", ncol=len(names), frameon=False)


def overlay(ax, rgb, annotations, px_mm, step=1):
    image_plot(ax, rgb[::step, ::step], np.asarray(px_mm) * step)
    halo_contours(ax, annotations, px_mm, step)


def halo_contours(ax, annotations, px_mm, step=1, *, palette=None, linestyles=None):
    """Draw array row and column centers in the same native crop frame as RGB."""
    colors = COLORS if palette is None else palette
    for name, mask in annotations.items():
        sampled = mask[::step, ::step]
        if np.any(sampled) and not np.all(sampled):
            label = name.rsplit("-", 1)[0]
            ax.contour(np.arange(0, mask.shape[1], step) * px_mm[1],
                       np.arange(0, mask.shape[0], step) * px_mm[0], sampled,
                       levels=[.5], colors=[colors[label]], linewidths=1.,
                       linestyles="solid" if linestyles is None else linestyles[label])


def particle_plot(ax, particles, field, palette, limits, marker_scale):
    """Area encodes mass as in figures_qnp's particle scatter panels."""
    area = particles[field].sum(axis=1)
    keep = area > 0
    rgb = particles[field][keep] @ palette / area[keep, None]
    ax.scatter(*particles["X"][keep, :2].T, s=marker_scale * area[keep], c=np.clip(rgb, 0, 1),
               marker="s", linewidths=0, rasterized=True)
    ax.set(xlim=limits[:2], ylim=limits[2:], aspect="equal")


def save_figure(fig, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, pil_kwargs={"compress_level": 3})
    plt.close(fig)


def section_qc(path, identifier, rgb, mask, p_wm, categories, annotations, px_mm, particles):
    fig, axs = plt.subplots(4, 4, figsize=(15, 13), layout="constrained")
    fig.suptitle(f"{identifier} · native scan orientation · x and y in mm")
    step = max(1, rgb.shape[1] // 850)
    px = np.asarray(px_mm) * step
    mask_display = mask[::step, ::step]
    image_plot(axs[0, 0], rgb[::step, ::step], px)
    image_plot(axs[0, 1], mask_display, px, cmap="gray", vmin=0, vmax=1)
    fit = np.ma.masked_where(~mask_display, p_wm[::step, ::step])
    im = axs[0, 2]
    image_plot(im, fit, px, cmap="coolwarm", vmin=0, vmax=1)
    fig.colorbar(im.images[0], ax=im, fraction=.035, ticks=[0, 1])
    im = axs[0, 3]
    image_plot(im, np.ma.masked_where(~mask_display, categories[::step, ::step]), px,
               cmap=plt.get_cmap("viridis", OD_BINS), vmin=-.5, vmax=OD_BINS - .5)
    fig.colorbar(im.images[0], ax=im, fraction=.035, ticks=[0, OD_BINS - 1])
    for ax, title in zip(axs[0], ("Histology", "Tissue support", "GM/WM reference · p(WM)", "Total OD categories")):
        ax.set_title(title)
    limits = (0, rgb.shape[1] * px_mm[1], rgb.shape[0] * px_mm[0], 0)
    fields = ("nu_Tissue", "nu_Sub", "nu_All", "nu_Annot")
    palettes = (np.array([[.17, .18, .21]]), plt.get_cmap("coolwarm")([0., 1.])[:, :3],
                plt.get_cmap("viridis")(np.linspace(0, 1, OD_BINS))[:, :3],
                np.array([to_rgb(COLORS[label]) for label in SUBFIELDS]))
    for row, (resolution, archive) in enumerate(particles.items(), start=1):
        for ax, field, palette, title in zip(axs[row], fields, palettes, ("Tissue", "GM/WM", "OD", "HALO")):
            particle_plot(ax, archive, field, palette, limits, 30)
            if field == "nu_Annot":
                for name, mask_label in annotations.items():
                    ax.contour(np.arange(0, rgb.shape[1], step) * px_mm[1],
                               np.arange(0, rgb.shape[0], step) * px_mm[0], mask_label[::step, ::step],
                               levels=[.5], colors=[COLORS[name.split("-")[0]]], linewidths=.3, alpha=.45)
            ax.set_title(f"{title} · {SCALES[resolution]:g} mm")
    legend(fig, {name.split("-")[0] for name in annotations})
    save_figure(fig, path)


def process_slide(path, annotation_paths, config, *, derivatives=DERIVATIVES,
                  qc=QC_ROOT, region=REGION):
    from qnp.montage import ROTATE_180
    from wsi_pipeline.segmentation.component_qc import label_components_left_to_right

    slide = read_slide(path, int(config["pyramid_level"]))
    review = config.get("slide_review", {}).get(path.stem, {})
    shape = slide.rgb.shape[:2]
    matrix = crop_transform(slide.baseline_shape, shape)
    rotated_halo = review.get("halo_rotation_180", (region, path.stem) in ROTATE_180)
    halo_to_native = halo_to_native_baseline(slide.baseline_shape, rotated_halo)
    polygons = halo_polygons(annotation_paths)
    annotations = rasterize(polygons, shape, matrix @ halo_to_native)
    od, background = optical_density(slide.rgb)
    od = od.astype(np.float32)
    mask, diagnostics = tissue_mask(od, slide.pixel_area_mm2, **config["hippocampus_mask"])
    total_od = od.sum(axis=-1)
    if "min_total_od" in review:
        mask &= ndi.gaussian_filter(total_od, diagnostics["smooth_px"]) > review["min_total_od"]
        min_size = round(config["hippocampus_mask"]["min_object_mm2"] / slide.pixel_area_mm2)
        mask = remove_small_objects(mask, min_size)
    diagnostics["final_area_mm2"] = float(mask.sum() * slide.pixel_area_mm2)
    component_image, _ = label_components_left_to_right(mask)
    anchors = review.get("anchors", {})
    if review.get("watershed_anchors"):
        component_image = split_reviewed_contact(component_image, mask, slide.px_mm, anchors)
    component_image, evidence = component_evidence(component_image, mask, annotations, slide.pixel_area_mm2)
    add_reviewed_anchors(component_image, evidence, anchors)
    add_nearby_fragments(component_image, evidence, slide.px_mm)
    transform = fit_intensity_transform(total_od, mask, {"normalization": "robust_minmax"})
    categories = np.minimum(OD_BINS - 1, (OD_BINS * np.clip(transform.forward(total_od), 0, 1)).astype(np.uint8))
    mean_pitch = np.mean(slide.px_mm)
    settings = config["stains"][slide.stain]
    feature = structural_feature(od, slide.rgb, settings["feature"], config["smoothing_um"] / 1000 / mean_pitch)
    del od, total_od
    white, membership = gm_wm_membership(feature, mask, settings["wm_high"], config["membership_softness"],
                                         config["membership_edge_exclusion_um"] / 1000 / mean_pitch)
    del feature
    section_dir = derivatives / slide.donor / path.stem
    figure_dir = qc / slide.donor
    section_dir.mkdir(parents=True, exist_ok=True)

    fig, axs = plt.subplots(1, 3, figsize=(17, 6), layout="constrained")
    fig.suptitle(f"{path.stem} · native scan orientation · x and y in mm")
    overlay(axs[0], slide.rgb, annotations, slide.px_mm, step=3)
    axs[0].set_title("WSI overview · tissue and HALO outlines" if annotations else "WSI overview · tissue outlines")
    component_boxes = ndi.find_objects(component_image)
    for component, record in evidence.items():
        rows, cols = component_boxes[component - 1]
        record["bbox_level_rc"] = [rows.start, rows.stop, cols.start, cols.stop]
        if record["tissue_mm2"] >= .3 or record["hemisphere"]:
            rr, cc = np.nonzero(component_image[rows, cols] == component)
            r, c = np.array([rows.start + rr.mean(), cols.start + cc.mean()]) * slide.px_mm
            side = record["hemisphere"]
            axs[0].text(c, r, f"{component} · {side or '?'}", color="white", weight="bold", fontsize=8,
                        bbox={"facecolor": SIDE_COLORS[side], "edgecolor": "none", "pad": 2})

    groups = {side: [i for i, rec in evidence.items() if rec["hemisphere"] == side] for side in ("L", "R")}
    groups = {side: ids for side, ids in groups.items() if ids}
    # Preserve each unanchored or conflicting object in independently reviewable crops.
    groups.update({f"unassigned_C{i:02d}": [i] for i, rec in evidence.items() if rec["hemisphere"] is None})
    annotation_stats = {name: {"area_mm2": float(m.sum() * slide.pixel_area_mm2),
                               "on_tissue_fraction": float((m & mask).sum() / max(1, m.sum())),
                               "positive_rings": sum(not hole for _, hole in polygons[name]),
                               "negative_rings": sum(hole for _, hole in polygons[name])}
                        for name, m in annotations.items()}
    raw_frame_summary = {}
    if rotated_halo:
        for name, raw in rasterize(polygons, shape, matrix).items():
            raw_frame_summary[name] = float((raw & mask).sum() / max(1, raw.sum()))
    if annotations:
        overlap = sum(annotations.values(), start=np.zeros(shape, dtype=np.uint8))
        annotation_union, annotation_overlap = map(lambda z: float(z.sum() * slide.pixel_area_mm2),
                                                    (overlap > 0, overlap > 1))
        del overlap
    else:
        annotation_union = annotation_overlap = 0.0

    crops = []
    annotation_boxes = {name: mask_box(m) for name, m in annotations.items() if m.any()}
    for side, ids in groups.items():
        side_masks = {name: m for name, m in annotations.items() if name.endswith(f"-{side}")}
        boxes = [component_boxes[i - 1] for i in ids] + [annotation_boxes[n] for n in side_masks if n in annotation_boxes]
        r0, r1, c0, c1 = padded_bounds(boxes, round(.45 / mean_pitch), shape)
        crop = np.s_[r0:r1, c0:c1]
        crop_mask = np.isin(component_image[crop], ids)
        ident = f"{path.stem}_{side}"
        rgb = slide.rgb[crop].copy()
        if side in {"L", "R"}:
            other_side = "R" if side == "L" else "L"
            rgb[np.isin(component_image[crop], groups.get(other_side, []))] = 255
        Image.fromarray(rgb).save(section_dir / f"{ident}.png", compress_level=2)
        crop_matrix = crop_transform(slide.baseline_shape, shape, (r0, c0))
        halo_matrix = crop_matrix @ halo_to_native
        local = {name: m[crop] for name, m in side_masks.items()}
        if local:
            write_json(section_dir / f"{ident}_annotations.json", {
                "coordinate_space": "crop level pixel xy, top-left origin", "halo_to_crop": halo_matrix.tolist(),
                "annotations": {name: [{"xy": transform_xy(xy, halo_matrix).tolist(), "negative_roa": hole}
                                       for xy, hole in polygons[name]] for name in local},
            })
        crop_mm = np.diag([slide.px_mm[1], slide.px_mm[0], 1.]) @ crop_matrix
        section = {"id": ident, "source_wsi": str(path), "hemisphere": side if side in {"L", "R"} else None,
                   "component_ids": ids, "crop_level_bounds_rc_half_open": [r0, r1, c0, c1],
                   "crop_baseline_bounds_xy": transform_xy(np.array([[c0, r0], [c1, r1]]),
                                                            np.linalg.inv(matrix)).tolist(),
                   "pixel_size_mm_rc": list(slide.px_mm), "baseline_to_crop_xy": crop_matrix.tolist(),
                   "crop_to_baseline_xy": np.linalg.inv(crop_matrix).tolist(), "baseline_to_crop_mm": crop_mm.tolist(),
                   "halo_to_crop_xy": halo_matrix.tolist(), "crop_to_halo_xy": np.linalg.inv(halo_matrix).tolist(),
                   "label_names": list(local), "annotation_available": bool(local),
                   "halo_fit": ("known_180_degree_halo_frame_corrected" if rotated_halo else "see_overlay")
                               if local else "unavailable",
                   "laterality_evidence": [evidence[i]["evidence"] for i in ids],
                   "rgb_crop_policy": "native rectangular crop; tissue assigned to the opposite side set to white",
                   "tissue_mm2": float(crop_mask.sum() * slide.pixel_area_mm2)}
        crops.append(section)
        # Keep all unassigned RGB and masks. Feature QC covers reviewable tissue bodies;
        # small isolated objects remain in the manifest and can be examined at crop scale.
        np.savez_compressed(section_dir / f"{ident}_maps.npz", mask=crop_mask,
                            p_wm=white[crop].astype(np.float16), od_category=categories[crop],
                            annotation_names=np.asarray(tuple(local), dtype=str),
                            annotation_masks=np.stack(list(local.values())) if local else np.empty((0, *crop_mask.shape), bool))
        if not local and section["tissue_mm2"] < 1.:
            continue
        planes = np.stack([local.get(f"{label}-{side}", np.zeros_like(crop_mask)) for label in SUBFIELDS])
        particles = {name: section_particles(crop_mask, slide.px_mm, white[crop], categories[crop], planes, spacing)
                     for name, spacing in SCALES.items() if name != "compressed"}
        particles["compressed"] = compress_section(particles["dense"], SCALES["compressed"])
        channel_names = [f"{label}-{side}" for label in SUBFIELDS] if side in {"L", "R"} else SUBFIELDS
        section["particles"] = {}
        for name, archive in particles.items():
            section["particles"][name] = {"count": len(archive["X"]),
                                         "area_mm2": float(archive["nu_Tissue"].sum()),
                                         "bin_mm_row_col": archive["bin_mm_row_col"].tolist()}
            np.savez_compressed(section_dir / f"{ident}_{name}.npz", **archive,
                                anatomical_feature_names=np.asarray(channel_names),
                                annotation_available=np.asarray([name in local for name in channel_names]),
                                tissue_feature_names=np.asarray(["tissue"]),
                                structural_feature_names=np.asarray(["gray_reference", "white_reference"]),
                                stain_feature_names=np.asarray([f"{slide.stain}_total_OD_{k}" for k in range(OD_BINS)]),
                                coordinate_space="qnp_crop_mm_xy_y_down", mass_units="mm^2",
                                meta_json=json.dumps(section))
        section["annotation_support_mm2"] = float(particles["dense"]["annotation_support_mm2"].sum())
        section["observed_halo_p_wm"] = {label: float(white[crop][m & crop_mask].mean())
                                         for label, m in local.items() if np.any(m & crop_mask)}
        section_qc(figure_dir / f"{ident}_features.png", ident, rgb, crop_mask, white[crop],
                   categories[crop], local, slide.px_mm, particles)
        if side in {"L", "R"}:
            ax = axs[1 if side == "L" else 2]
            overlay(ax, rgb, local, slide.px_mm, step=2)
            dy, dx = slide.px_mm
            ax.contour(np.arange(0, crop_mask.shape[1], 2) * dx, np.arange(0, crop_mask.shape[0], 2) * dy,
                       crop_mask[::2, ::2], levels=[.5], colors=[SIDE_COLORS[side]], linewidths=.45, alpha=.55)
            axs[0].contour(np.arange(0, shape[1], 3) * dx, np.arange(0, shape[0], 3) * dy,
                           np.isin(component_image[::3, ::3], ids), levels=[.5],
                           colors=[SIDE_COLORS[side]], linewidths=.45, alpha=.65)
            note = " · gross-morphology laterality; no HALO" if anchors else ""
            if rotated_halo:
                note = " · corrected HALO frame"
            ax.set_title(ident + note, fontsize=10)
    for index, side in enumerate(("L", "R"), start=1):
        if side not in groups:
            axs[index].axis("off")
            axs[index].text(.5, .5, f"{side} unresolved\nSee unassigned tissue crops", ha="center", va="center")
    legend(fig, {name.split("-")[0] for name in annotations})
    save_figure(fig, figure_dir / f"{path.stem}_separation.png")
    record = {**slide.describe(), "region": region, "public_section_identifier": path.stem,
              "independent_serial_section_number": None, "annotation_files": list(map(str, annotation_paths)),
              "annotation_coordinate_space": "Aperio level-0 pixel grid rotated 180 degrees relative to native WSI"
                                             if rotated_halo else "native Aperio level-0 WSI pixels, x right, y down",
              "halo_rotation_180": rotated_halo, "halo_to_native_baseline_xy": halo_to_native.tolist(),
              "raw_halo_on_tissue_fraction_if_frame_ignored": raw_frame_summary, "slide_review": review,
              "background_rgb": background, "mask_diagnostics": diagnostics, "gmwm_diagnostics": membership,
              "od_transform": transform.as_dict(), "components": evidence, "crops": crops,
              "annotation_stats": annotation_stats, "annotation_union_mm2": annotation_union,
              "annotation_overlap_mm2": annotation_overlap}
    write_json(section_dir / "manifest.json", record)
    print(f"{path.stem}: {len(groups)} crops, {len(polygons)} HALO labels", flush=True)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("inventory", "sections", "atlas", "comparison", "all"), default="all")
    parser.add_argument("--acquire", action="store_true", help="Download missing WSIs and vectors from the cached inventory")
    parser.add_argument("--slide", action="append", help="Process only this WSI stem (repeatable)")
    args = parser.parse_args()
    config = yaml.safe_load(Path("configs/qnp_hippocampus.yaml").read_text())
    project_config = yaml.safe_load(Path("configs/project_config.yaml").read_text())["qnp_section_defaults"]
    if args.stage in {"inventory", "sections", "all"}:
        objects = inventory(args.acquire)
        write_json(DERIVATIVES / "inventory.json", objects)
    if args.stage in {"sections", "all"}:
        for row in objects:
            path = Path(row["local_path"])
            if path.suffix != ".svs" or (args.slide and path.stem not in args.slide):
                continue
            vectors = [Path(obj["local_path"]) for obj in objects if obj["key"].split("/")[2] == path.stem
                       and obj["key"].endswith(".annotations")]
            missing = [p for p in [path, *vectors] if not p.exists()]
            if missing:
                raise FileNotFoundError(f"{path.stem}: rerun with --acquire for {missing}")
            process_slide(path, vectors, {**project_config, **config})
    if args.stage in {"atlas", "all"}:
        from qnp_hippocampus_atlas import build_atlas

        build_atlas(DERIVATIVES / "atlas", QC_ROOT / "atlas", config["atlas"])
    if args.stage in {"comparison", "all"}:
        from qnp_hippocampus_atlas import comparison

        comparison(DERIVATIVES, QC_ROOT)


if __name__ == "__main__":
    main()
