#!/usr/bin/env python3
"""Audit native coordinates and anatomical occupancy without changing archived fits."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import yaml
from matplotlib.patches import Patch
from PIL import Image
from scipy import ndimage as ndi

from map_qnp_hippocampus import HALO_FORMATION, MappingJob
from prepare_qnp_hippocampus import DERIVATIVES, QC_ROOT, halo_contours, image_plot, save_figure, write_json
from preprocess.qnp_hippocampus import SUBFIELDS, crop_transform, halo_polygons, halo_to_native_baseline, rasterize, transform_xy
from preprocess.qnp_particles import pixel_affine, read_slide
from qnp.montage import ROTATE_180
from qnp_hippocampus_stage1_qc import loaded, scale_bar, section_inputs
from qnp_hippocampus_stage3_style import ATLAS_COLORS, HALO_COLORS, HALO_STYLES
from reconcile_qnp_hippocampus import REFERENCE_MM, indexed_reference
from section_mapping.alignment import Similarity2D
from section_mapping.atlas import voxel_labels
from section_mapping.measures import grid_initialization

ROOT = DERIVATIVES / "stage4"
QC = QC_ROOT / "stage4"
GROUPS = {
    "Hippocampus": (60, 62, 63), "Entorhinal": tuple(range(747, 759)),
    "BA35": (636, 637, 638), "BA36": (639, 640, 641),
    "Parahippocampal": (643, 644, 645, 763), "Tracts": (1829, 231),
}
DEPTHS = {"H20.33.034_L": (-36.5, -36.), "H20.33.034_R": (-40.5, -41.),
          "H20.33.043_L": (-14., -15., -16.), "H20.33.043_R": (-12.5, -14.5, -16.)}


def read(path):
    return json.loads(path.read_text())


def csv_table(name, records):
    with (ROOT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def label_overlays(ax, rgb, masks, px, step=1):
    image_plot(ax, rgb[::step, ::step], np.asarray(px) * step)
    halo_contours(ax, masks, px, step, palette=HALO_COLORS, linestyles=HALO_STYLES)
    ax.set(xlabel="Crop x (mm)", ylabel="Crop y (mm)")
    scale_bar(ax, 2)


def show_section(ident, rgb, masks, tissue, px):
    fig, ax = plt.subplots(1, 3, figsize=(13.8, 4.9), layout="constrained")
    fig.suptitle(ident)
    label_overlays(ax[0], rgb, masks, px, step=2)
    ax[0].set_title("Native RGB and crop-frame HALO")
    label_overlays(ax[1], rgb, masks, px)
    forms = [m for name, m in masks.items() if name.rsplit("-", 1)[0] in ("CA2", "CA3", "CA4", "DG")]
    if forms:
        row, col = np.nonzero(np.logical_or.reduce(forms))
        dy, dx = px
        ax[1].set(xlim=(max(0., col.min()*dx-.55), min(rgb.shape[1]*dx, col.max()*dx+.55)),
                  ylim=(min(rgb.shape[0]*dy, row.max()*dy+.55), max(0., row.min()*dy-.55)))
        ax[1].set_title("CA2–4 and dentate architecture")
    else:
        ax[1].set_title("Native detail · HALO unavailable")
    rgb_mask = np.full((*tissue.shape, 3), 255, dtype=np.uint8)
    rgb_mask[tissue] = 222
    for name, mask in masks.items():
        color = HALO_COLORS[name.rsplit("-", 1)[0]].lstrip("#")
        rgb_mask[mask & tissue] = [int(color[i:i+2], 16) for i in (0, 2, 4)]
    label_overlays(ax[2], rgb_mask, masks, px, step=2)
    ax[2].set_title("Observed raster and polygon footprint")
    handles = [Patch(color=HALO_COLORS[n.rsplit("-", 1)[0]], label=n) for n in masks]
    if handles:
        fig.legend(handles=handles, loc="outside lower center", ncol=8, frameon=False)
    save_figure(fig, QC / "native" / f"{ident}.png")


def gfap_control(rgb, masks, px):
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.7), layout="constrained")
    fig.suptitle("H20.33.034-L GFAP · same RGB and raster in both panels")
    step = 2
    dy, dx = np.asarray(px) * step
    sample = rgb[::step, ::step]
    image_plot(axes[0], sample, (dy, dx))
    for label, mask in masks.items():
        name = label.rsplit("-", 1)[0]
        axes[0].contour(mask[::step, ::step], [.5], origin="upper",
                        extent=(0, sample.shape[1]*dx, 0, sample.shape[0]*dy),
                        colors=[HALO_COLORS[name]], linewidths=1., linestyles=HALO_STYLES[name])
    axes[0].set(title="Archived Stage 3 contour path", xlabel="Crop x (mm)", ylabel="Crop y (mm)")
    scale_bar(axes[0])
    label_overlays(axes[1], rgb, masks, px, step=step)
    axes[1].set_title("Shared native row/column coordinates")
    fig.legend(handles=[Patch(color=HALO_COLORS[k.split("-")[0]], label=k) for k in masks],
               loc="outside lower center", ncol=6, frameon=False)
    save_figure(fig, QC / "GFAP_coordinate_root_cause.png")


def audit_sections():
    results, labels, expected_rings = [], [], {}
    slides = read(DERIVATIVES / "section_manifest.json")
    for record in slides:
        source = read_slide(record["file"], record["level"])
        raw = halo_polygons(record["annotation_files"])
        rotated = (record["region"], record["public_section_identifier"]) in ROTATE_180
        assert rotated == record.get("halo_rotation_180", False), record["file"]
        correction = halo_to_native_baseline(source.baseline_shape, rotated)
        np.testing.assert_allclose(correction, record.get("halo_to_native_baseline_xy", np.eye(3)))
        pyramid = crop_transform(source.baseline_shape, source.rgb.shape[:2])
        raw_native = rasterize(raw, source.rgb.shape[:2], pyramid @ correction)
        for crop in (c for c in record["crops"] if c["hemisphere"] in ("L", "R")):
            ident, side = crop["id"], crop["hemisphere"]
            native, manifest, rgb, historic = section_inputs(ident)
            tissue = native["tissue"]
            px = np.asarray(manifest["pixel_size_mm_rc"])
            area = float(np.prod(px))
            np.testing.assert_allclose(px, source.px_mm)
            r0, r1, c0, c1 = crop["crop_level_bounds_rc_half_open"]
            cut = np.s_[r0:r1, c0:c1]
            same_rgb = (rgb == source.rgb[cut]).all(axis=2)
            white = (rgb == 255).all(axis=2)
            assert np.all(same_rgb | (white & ~tissue)), ident
            assert np.array_equal(tissue, historic["mask"])
            assert np.array_equal(native["appearance_labels"] > 0, tissue)
            np.testing.assert_allclose(native["pixel_to_mm"], pixel_affine(px))
            matrix = crop_transform(source.baseline_shape, source.rgb.shape[:2], (r0, c0))
            np.testing.assert_allclose(matrix @ correction, crop.get("halo_to_crop_xy", crop["baseline_to_crop_xy"]))
            np.testing.assert_allclose(matrix, crop["baseline_to_crop_xy"])
            np.testing.assert_allclose(np.diag([px[1], px[0], 1.]) @ matrix, crop["baseline_to_crop_mm"])
            masks = dict(zip(historic["annotation_names"], historic["annotation_masks"]))
            assert set(masks) == {name for name in raw if name.endswith("-" + side)}
            expected = np.zeros(tissue.shape, np.uint8)
            union = np.sum(list(masks.values()), axis=0) if masks else np.zeros_like(tissue)
            stored = None
            if masks:
                stored = read(Path(str(native["source_crop"])).with_name(ident + "_annotations.json"))
                np.testing.assert_allclose(stored["halo_to_crop"], matrix @ correction)
            components, _ = ndi.label(tissue, structure=np.ones((3, 3), int))
            expected_rings[ident] = {}
            for n, label in enumerate(SUBFIELDS, 1):
                name = f"{label}-{side}"
                rings = raw.get(name, ())
                mask = masks.get(name, np.zeros_like(tissue))
                if rings:
                    assert np.array_equal(mask, raw_native[name][cut]), (ident, name)
                    for (xy, hole), saved in zip(rings, stored["annotations"][name], strict=True):
                        np.testing.assert_allclose(transform_xy(xy, matrix @ correction), saved["xy"], rtol=0, atol=1e-9)
                        assert saved["negative_roa"] == hole
                    expected_rings[ident][name] = [np.asarray(r["xy"]) * px[::-1] for r in stored["annotations"][name]]
                    expected[mask & tissue & (union == 1)] = n
                observed = mask & tissue
                counts = np.bincount(components[observed])
                row, col = np.nonzero(observed)
                labels.append({"section": ident, "label": name, "present": bool(rings),
                               "positive_rings": sum(not hole for _, hole in rings),
                               "negative_rings": sum(hole for _, hole in rings),
                               "crop_raster_area_mm2": float(mask.sum() * area),
                               "observed_area_mm2": float(observed.sum() * area),
                               "observed_fraction": float(observed.sum()/mask.sum()) if mask.any() else None,
                               "mean_x_mm": float(col.mean()*px[1]) if len(row) else None,
                               "mean_y_mm": float(row.mean()*px[0]) if len(row) else None,
                               "dominant_observed_component": int(counts.argmax()) if len(counts) else None,
                               "dominant_component_fraction": float(counts.max()/observed.sum()) if len(counts) else None})
            assert np.array_equal(expected, native["halo_labels"])
            assert np.array_equal(union > 0, native["halo_union"])
            assert np.array_equal(union > 1, native["halo_conflict"])
            product = DERIVATIVES / "stage1" / "sections" / ident
            formation = np.isin(expected, [SUBFIELDS.index(k) + 1 for k in HALO_FORMATION])
            for family, indexed, n_channels in (("appearance", native["appearance_labels"], 4), ("halo", expected, 8)):
                for file in sorted((product / family).glob("joint_*mm.npz")):
                    archive = loaded(file)
                    mass = np.bincount(indexed.ravel(), minlength=n_channels+1)[1:] * area
                    meta = json.loads(str(archive["metadata_json"]))
                    np.testing.assert_allclose(meta["reference_feature_mass_mm2"], mass, rtol=0, atol=1e-9)
                    np.testing.assert_allclose(archive["nu_initial"].sum(0), mass, rtol=0, atol=1e-9)
            donor, _, stain = ident.split("-")
            stain = stain.rsplit("_", 1)[0]
            for file in (DERIVATIVES / "stage3" / f"{donor}_{side}" / stain / "matched_od").glob("joint_*mm.npz"):
                a = loaded(file)
                relevant = [m for name, m in masks.items() if name.rsplit("-",1)[0] in HALO_FORMATION or name.startswith("EC-")]
                restricted = np.logical_or.reduce(relevant) & tissue
                mass = np.bincount(native["appearance_labels"][restricted], minlength=5)[1:] * area
                np.testing.assert_allclose(a["nu_initial"].sum(0), mass, rtol=0, atol=1e-9)
            results.append({"id": ident, "wsi": record["file"], "bounds_rc": [r0,r1,c0,c1],
                            "halo_rotation_180": rotated, "labels": sorted(masks),
                            "pyramid_shape_rc": list(source.rgb.shape[:2]), "area_mm2": float(tissue.sum()*area),
                            "intentional_whitened_pixels": int((~same_rgb).sum()),
                            "formation_exclusive_area_mm2": float(formation.sum()*area)})
            show_section(ident, rgb, masks, tissue, px)
            if ident == "H20.33.034-A12-GFAP_L":
                gfap_control(rgb, masks, px)
            print(ident, sorted(masks), flush=True)
    return results, labels, expected_rings


def audit_transported_rings(expected):
    reports = []
    for stage in ("stage2", "stage3"):
        for path in sorted((DERIVATIVES / stage).glob("H20*/**/mapped_halo.json")):
            local = path.relative_to(DERIVATIVES / stage)
            donor, side = local.parts[0].rsplit("_", 1)
            stain = local.parts[2] if local.parts[1] == "reference_based" else local.parts[1]
            identifier = f"{donor}-A12-{stain}_{side}"
            data = read(path)
            assert set(data) == set(expected[identifier]), path
            for label, rings in data.items():
                for current, initial in zip(rings, expected[identifier][label], strict=True):
                    np.testing.assert_allclose(current["xy_crop_mm"], initial, rtol=0, atol=1e-9)
                    xyz = np.asarray(current["xyz_mni"])
                    assert np.isfinite(xyz).all() and np.ptp(xyz[:, 1]) < 1e-8, path
            reports.append(str(path))
    return reports


def contact_sheets():
    directory = QC / "native"
    for donor in ("H20.33.034", "H20.33.043"):
        for side in ("L", "R"):
            canvas = Image.new("RGB", (1500, 930), "white")
            for n, path in enumerate(sorted(directory.glob(f"{donor}-A12-*_{side}.png"))):
                with Image.open(path) as im:
                    detail = im.crop((0, 0, int(im.width * .66), int(im.height * .91))).convert("RGB")
                detail.thumbnail((744, 306))
                canvas.paste(detail, (n % 2 * 750, n // 2 * 310))
            canvas.save(directory / f"{donor}_{side}_contact_sheet.png")


def audit_numeric_frame():
    """Verify the physical particle grid and the archived passenger composition."""
    archived_grids, outline_chains = [], []
    for record in read(DERIVATIVES / "section_manifest.json"):
        for c in (c for c in record["crops"] if c["hemisphere"] in ("L", "R")):
            ident = c["id"]
            native, crop, _, historic = section_inputs(ident)
            px = crop["pixel_size_mm_rc"]
            stage1 = DERIVATIVES / "stage1" / "sections" / ident
            donor, _, key = ident.split("-")
            stain, side = key.rsplit("_", 1)
            stage3 = DERIVATIVES / "stage3" / f"{donor}_{side}" / stain / "matched_od"
            families = [(stage1 / "appearance", native["appearance_labels"], 4),
                        (stage1 / "halo", native["halo_labels"], 8)]
            if stage3.exists():
                fields = [m for name, m in zip(historic["annotation_names"], historic["annotation_masks"])
                          if name.rsplit("-", 1)[0] in (*HALO_FORMATION, "EC")]
                restricted = np.logical_or.reduce(fields) & native["tissue"]
                families.append((stage3, np.where(restricted, native["appearance_labels"], 0), 4))
            for destination, labels, n in families:
                archives = sorted(destination.glob("joint_*mm.npz"))
                if not archives:
                    continue
                xyz, mass, _ = indexed_reference(labels, px, n, REFERENCE_MM)
                active = mass.sum(0) > 0
                for archive in archives:
                    stored = loaded(archive)
                    info = json.loads(str(stored["metadata_json"]))
                    initial, feature_mass = grid_initialization(xyz, mass[:, active], info["nominal_grid_spacing_mm"])
                    np.testing.assert_allclose(stored["X_initial"][:, :2], initial, rtol=0, atol=1e-9)
                    np.testing.assert_allclose(stored["nu_initial"][:, active], feature_mass, rtol=0, atol=1e-9)
                    delta = np.linalg.norm(stored["X"][:, :2] - initial, axis=1)
                    archived_grids.append({"file": str(archive), "max_joint_displacement_mm": float(delta.max())})
    for stage in ("stage2", "stage3"):
        for path in sorted((DERIVATIVES / stage).glob("H20*/consolidation.json")):
            consolidation = read(path)
            if consolidation["status"] != "reference_based":
                continue
            poses = read(path.with_name("outline_poses.json"))["stain_to_neun_crop_mm"]
            anchor = np.linalg.inv(poses[consolidation["reference"]])
            for stain, entry in consolidation["stains"].items():
                expected = anchor @ poses[stain]
                np.testing.assert_allclose(entry["matrix_3x3"], expected, rtol=0, atol=1e-10)
                stored = loaded(path.parent / "reference_based" / f"{stain}.npz")
                np.testing.assert_allclose(stored["crop_to_reference_crop_mm"], expected, rtol=0, atol=1e-10)
                outline_chains.append({"file": str(path), "stain": stain})
    write_json(ROOT / "numeric_frame_checks.json", {"particle_archives": archived_grids, "outline_compositions": outline_chains})


def atlas_profiles():
    cfg = yaml.safe_load(Path("configs/qnp_hippocampus.yaml").read_text())["atlas"]
    vol = nib.load(cfg["brodmann"])
    grid = np.asanyarray(vol.dataobj)
    x, y, z = [np.arange(n)*vol.affine[i,i] + vol.affine[i,3] for i,n in enumerate(grid.shape)]
    area = abs(vol.affine[0,0]*vol.affine[2,2])
    with open(cfg["terminology"], newline="") as f:
        terms = {int(r["annotation_value"]): r["name"] for r in csv.DictReader(f) if r["annotation_value"].isdigit()}
    observed, full, extent, cases = {}, [], [], []
    codes = [code for group in GROUPS.values() for code in group]
    for side, select in (("L", x<0), ("R", x>0)):
        local = grid[select]
        atlas = {}
        for code in codes:
            profile = (local == code).sum(axis=(0, 2)) * area
            atlas[code] = profile
            yy = y[profile > 0]
            extent.append({"hemisphere": side, "code": code, "label": terms.get(code),
                           "voxel_count": int(profile.sum()/area), "min_y_mm": float(yy.min()) if len(yy) else None,
                           "max_y_mm": float(yy.max()) if len(yy) else None})
            full.extend({"hemisphere": side, "y_mm": float(depth), "code": code, "label": terms.get(code),
                         "area_mm2": float(a)} for depth, a in zip(y, profile))
        observed[side] = atlas
        for case, depths in DEPTHS.items():
            if not case.endswith(side):
                continue
            for depth in depths:
                i = int(np.argmin(abs(y-depth)))
                measures = {group: float(sum(atlas[c][i] for c in values)) for group, values in GROUPS.items()}
                cases.append({"case": case, "y_mm": depth, **measures,
                              "occupied_codes": [c for c in codes if atlas[c][i] > 0]})
    csv_table("brodmann_plane_occupancy.csv", full)
    csv_table("brodmann_label_extents.csv", extent)
    write_json(ROOT / "candidate_atlas_context.json", cases)
    fig, axes = plt.subplots(4, 2, figsize=(13, 11), sharex=True, layout="constrained")
    for col, (side, atlas) in enumerate(observed.items()):
        for ax, groups in zip(axes[:, col], (("Hippocampus",), ("Entorhinal",), ("BA35", "BA36"), ("Parahippocampal", "Tracts"))):
            for n, key in enumerate(groups):
                for code in GROUPS[key]:
                    if np.any(atlas[code]):
                        ax.plot(y, atlas[code], label=str(code), color=ATLAS_COLORS.get(code), linestyle=("-", "--")[n])
            for case, depths in DEPTHS.items():
                if case.endswith(side):
                    ax.axvline(depths[0] if "034" in case else -15, lw=.7, color=".5", alpha=.65)
            ax.set(title=f"{side} · {' / '.join(groups)}", ylabel="Coronal area (mm²)", xlim=(-50, 5))
            ax.legend(ncol=5, fontsize=7, frameon=False)
        axes[-1,col].set_xlabel("MNI y (mm) · posterior to anterior")
    save_figure(fig, QC / "brodmann_ap_occupancy.png")
    return extent, cases


def crosswalk():
    rows = [
        {"native_halo": name, "coarse_group": "Hippocampal formation", "brodmann_ids": "60;62;63",
         "use": "Positive coarse group. No voxel-resolved subfield target."} for name in HALO_FORMATION]
    rows += [
        {"native_halo":"EC", "coarse_group":"Entorhinal cortex", "brodmann_ids":"749;750;751;752;753;755;756;757;758",
         "use":"Approximate coarse group only where positively annotated. Code 753 is BA34. No discrete BA28-labelled mask."},
        {"native_halo":"TEC", "coarse_group":"Transentorhinal sampling region", "brodmann_ids":"637;638",
         "use":"Approximate BA35 context only. BA36 (640, 641) is a neighboring context check. No exact projection or fit constraint."},
    ]
    csv_table("anatomical_crosswalk.csv", rows)


def review_medial_temporal_candidates():
    """Read-only holdout and relative-position checks on the existing calibrated poses."""
    rows = []
    cfg = yaml.safe_load(Path("configs/qnp_hippocampus.yaml").read_text())["atlas"]
    anatomical = nib.load(cfg["brodmann"])
    atlas = {"labels": np.asanyarray(anatomical.dataobj), "affine": anatomical.affine}
    for side in ("L", "R"):
        job = MappingJob("H20.33.043", side, reuse_restricted=True)
        case = DERIVATIVES / "stage3" / job.name
        for archive in sorted(case.glob("*/profiles.json")):
            stain = archive.parent.name
            target = job.section(stain, "halo")
            features = {n.rsplit("-", 1)[0]: w for n, w in zip(target["feature_names"], target["nu"].T)}
            profiles = {row["y_mm"]: row for row in read(archive)["modes"]["fixed"]["fine"]}
            for y in DEPTHS[job.name]:
                if y not in profiles:
                    continue
                pose = Similarity2D.from_dict(profiles[y]["pose"])
                xz = pose.section_to_moving(target["X"][:, :2])
                code = voxel_labels(atlas, np.column_stack((xz[:, 0], np.full(len(xz), y), xz[:, 1])))
                frac = lambda w, ids: float(w[np.isin(code, ids)].sum()/w.sum()) if w.sum() else None
                z = {n: float(np.average(xz[:, 1], weights=w)) for n, w in features.items() if w.sum()}
                rows.append({"case": job.name, "stain": stain, "y_mm": y, "scale": pose.scale,
                             "fixed_scan_score": profiles[y]["score"], "ec_in_atlas_ec": frac(features["EC"], job.ec),
                             "ec_minus_subiculum_z_mm": z["EC"]-z["SB"],
                             "tec_in_ba35_context_only": frac(features["TEC"], [637, 638]),
                             "tec_in_ba36_context_only": frac(features["TEC"], [639, 640, 641])})
    csv_table("paired_anatomy_candidate_review.csv", rows)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    results, labels, expected = audit_sections()
    contact_sheets()
    csv_table("section_halo_inventory.csv", labels)
    rings = audit_transported_rings(expected)
    write_json(ROOT / "coordinate_integrity.json", {"sections": results, "archived_halo_mapping_files_checked": rings,
                                                     "native_frame": "crop x right, y down; pixel centers at integer row/column indices"})
    audit_numeric_frame()
    atlas_profiles()
    crosswalk()
    review_medial_temporal_candidates()


if __name__ == "__main__":
    main()
