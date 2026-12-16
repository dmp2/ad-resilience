#!/usr/bin/env python3
"""Inspect donor MRI registrations and compose exploratory native QNP paths."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import yaml
from nibabel.processing import resample_from_to

from inspect_qnp_donor_mri import ACT_ROOT, DONORS, scan_path
from map_qnp_donor_native import (DEFINITIONS, FRONTAL, QNP, ROOT, STAIN_ORDER,
                                 landmark_domains, read, section, write)
from section_mapping import transform_graph as tg
from section_mapping.alignment import Similarity2D
from section_mapping.regional_records import alignment_edge_status

BASELINE = Path("results/analysis/qnp_checkpoint_placements")
REFERENCE = "mni_icbm2009b_symmetric"
COLORS = ("#ec7936", "#3889ac", "#79a76c", "#bc69b3", "#e7c54f", "#6e9da2")


def transform_points(folder, points, to_atlas=True):
    import ants
    import pandas as pd

    run = read(folder / "registration.json")
    direction = "atlas_to_native" if to_atlas else "native_to_atlas"
    names = run[f"{direction}_image_transform_list"]
    paths = [str(folder / name) for name in names]
    lps = np.array([-1, -1, 1])
    table = pd.DataFrame(np.asarray(points) * lps, columns=list("xyz"))
    placed = ants.apply_transforms_to_points(3, table, paths,
                                            whichtoinvert=[name.endswith(".mat") and to_atlas for name in names])
    return placed[list("xyz")].to_numpy() * lps


def registration_qc(folder, donor):
    flair = nib.load(scan_path(ACT_ROOT, donor))
    gy = nib.load(folder / "native_gyral.nii.gz")
    brod = nib.load(folder / "native_brodmann.nii.gz")
    gvalues = np.asarray(gy.dataobj, dtype=np.int16)
    vox = np.array(np.nonzero(gvalues > 0)).T[::16]
    points = nib.affines.apply_affine(gy.affine, vox)
    low = np.floor(points.min(0)) - 8
    high = np.ceil(points.max(0)) + 8
    affine = np.eye(4)
    affine[:3, 3] = low
    native = (tuple((high - low + 1).astype(int)), affine)
    axes = [np.arange(size) + origin for size, origin in zip(native[0], low)]
    intensity = resample_from_to(flair, native, order=1).get_fdata(dtype=np.float32)
    gyral = np.asarray(resample_from_to(gy, native, order=0).dataobj, dtype=np.int16)
    brodmann = np.asarray(resample_from_to(brod, native, order=0).dataobj, dtype=np.int16)
    cuts = np.percentile(points, [12, 27, 42, 57, 72, 87], axis=0)
    vmin, vmax = np.percentile(intensity[gyral > 0], [1, 99.5])
    fig, panels = plt.subplots(3, 6, figsize=(18, 10), layout="constrained")
    for axis, row in enumerate(panels):
        u, v = [i for i in range(3) if i != axis]
        for ax, cut in zip(row, cuts[:, axis]):
            i = np.argmin(np.abs(axes[axis] - cut))
            ax.imshow(np.take(intensity, i, axis=axis).T, cmap="gray", origin="lower",
                      extent=[axes[u][0], axes[u][-1], axes[v][0], axes[v][-1]], vmin=vmin, vmax=vmax)
            g = np.take(gyral, i, axis=axis)
            b = np.take(brodmann, i, axis=axis)
            for mask, color in [(g > 0, "#e7e3aa"), *[(g == code, color) for code, color in
                                    zip((30, 5, 4, 174, 222, 223), COLORS)],
                                    *[(b == code, color) for code, color in zip((60, 62, 63), COLORS[2:])]]:
                if np.any(mask):
                    ax.contour(axes[u], axes[v], mask.T, [.5], colors=[color], linewidths=.65)
            normal = "RAS"[axis]
            ax.set(title=f"{normal} {axes[axis][i]:+.0f} mm", xlabel=f"{'RAS'[u]} (mm)", ylabel=f"{'RAS'[v]} (mm)")
            ax.tick_params(labelsize=7)
    fig.suptitle(f"{donor} · FLAIR in native scanner RAS\nAHRAv2-transferred outlines: MTG, MFG/SFG, LGN, AC, CC and hippocampal head/body/tail", fontsize=15)
    fig.savefig(folder / "atlas_transfer_qc.png", dpi=150)
    plt.close(fig)
    sample = points[::max(1, len(points)//500)]
    atlas_points = transform_points(folder, sample)
    recovery = transform_points(folder, atlas_points, to_atlas=False)
    d = np.linalg.norm(sample - recovery, axis=1)
    support = np.asarray(resample_from_to(nib.load(folder / "mri_support.nii.gz"), native, order=0).dataobj, bool)
    template_mask = gyral > 0
    cerebral = template_mask & (np.abs(intensity) > 0)
    overlap = support & cerebral
    write(folder / "point_transport_qc.json", {"count": len(sample),
          "round_trip_mm_median_p95_max": [float(np.median(d)), float(np.percentile(d, 95)), float(d.max())],
          "support_dice": float(2 * overlap.sum() / (support.sum() + cerebral.sum())),
          "roi_support_fraction": {name: float(support[labels].mean())
                                   for name, labels in {"MTG": gyral == 30, "MFG": gyral == 5,
                                                        "SFG": gyral == 4, "LGN": gyral == 174,
                                                        "hippocampal formation": np.isin(brodmann, (60, 62, 63))}.items()
                                   if np.any(labels)}})


def landmark_qc(folder, donor):
    settings = yaml.safe_load(Path("configs/project_config.yaml").read_text())
    rule = settings["qnp_section_defaults"]["atlas_scan"]["stacking"]["landmark_slab"]
    domains = landmark_domains(folder, rule)
    write(folder / "acquisition_domains.json", domains)
    image = nib.load(scan_path(ACT_ROOT, donor))
    labels = nib.load(folder / "native_gyral.nii.gz")
    support = nib.load(folder / "mri_support.nii.gz")
    atlas_points = domains["landmarks"]
    fig, panels = plt.subplots(1, 3, figsize=(13, 4.3), layout="constrained")
    descriptions = [
        ("LGN anterior appearance", "LGN and MTG slab envelope", 174,
         domains["MTG_lgn_rule"]["search_interval"]["y_mm"], COLORS[0]),
        ("anterior commissure", "AC and diagnostic MFG envelope", 222,
         domains["DLPFC_diagnostic_ac_y_mm"], COLORS[1]),
        ("corpus callosum", "CC and anterior frontal envelope", 223,
         domains["DLPFC_anterior_cc_y_mm"], COLORS[2]),
    ]
    for ax, (name, title, code, interval, color) in zip(panels, descriptions):
        landmark = atlas_points[name]
        center = np.array(landmark["centroid_mm"] if name == "LGN anterior appearance"
                          else landmark["medial_quartile_centroid_ras_mm"])
        y, z = center[1:]
        low_y, high_y = min(y - 18, min(interval) - 7), max(y + 18, max(interval) + 7)
        if name == "corpus callosum":
            high_y = max(interval) + 8
        spacing = .8
        grid = np.diag([spacing] * 3 + [1.])
        grid[:3, 3] = [center[0], low_y, z - 24]
        shape = (1, int((high_y - low_y)/spacing)+1, 61)
        flair = resample_from_to(image, (shape, grid), order=1).get_fdata(dtype=np.float32)[0]
        label = np.asarray(resample_from_to(labels, (shape, grid), order=0).dataobj)[0]
        tissue = np.asarray(resample_from_to(support, (shape, grid), order=0).dataobj, bool)[0]
        a_axis = low_y + spacing * np.arange(shape[1])
        s_axis = z - 24 + spacing * np.arange(shape[2])
        vmin, vmax = np.percentile(flair[tissue], (2, 99)) if tissue.any() else np.percentile(flair, (2, 99))
        ax.imshow(flair.T, cmap="gray", origin="lower", vmin=vmin, vmax=vmax,
                  extent=(a_axis[0], a_axis[-1], s_axis[0], s_axis[-1]))
        ax.axvspan(*sorted(interval), color=color, alpha=.22)
        if (label == code).any():
            ax.contour(a_axis, s_axis, (label == code).T, [.5], colors=[color], linewidths=1.25)
        ax.scatter(y, z, s=19, facecolor=color, edgecolor="white", lw=.5)
        ax.set(title=f"{title}\nR {center[0]:+.1f} mm", xlabel="Native A (mm)", ylabel="Native S (mm)")
    fig.suptitle(f"{donor} · atlas-transferred landmark proposals on native FLAIR")
    fig.savefig(folder / "acquisition_landmarks.png", dpi=160)
    plt.close(fig)



def alignment(donor, region, anchor):
    if region == "A12_R":
        path = QNP / "hippocampus/stage3" / f"{donor}_R" / "outline_poses.json"
        raw = read(path)["stain_to_neun_crop_mm"]
        matrices = {s: (f"{donor}-A12-{s}", np.asarray(raw[s]), "conditional")
                    for s in STAIN_ORDER if s in raw}
        matrices.setdefault("NEUN", (f"{donor}-A12-NEUN", np.eye(3), "accepted"))
    else:
        path = (FRONTAL / donor if region == "DLPFC" else
                QNP / "particles/middle-temporal-gyrus" / donor / "aligned") / "transforms.json"
        raw = read(path)
        matrices = {s: (e["slide"], np.asarray(e["slide_mm_to_local_mm"]),
                        ("accepted" if alignment_edge_status(e) == "accepted" else "rejected")) for s, e in raw["edges"].items()}
        matrices[raw["reference_stain"]] = (raw["reference_slide"], np.eye(3), "accepted")
    to_anchor = np.linalg.inv(matrices[anchor][1]) if region != "MTG" else np.eye(3)
    anchor_state = matrices[anchor][2]
    result = {}
    for stain, (stem, matrix, state) in matrices.items():
        if stain == anchor:
            state = "accepted"
        elif region != "MTG" and anchor_state == "rejected":
            state = "rejected"
        result[stain] = stem, to_anchor @ matrix, state
    return result, path


def placement_edge(identifier, specimen, mri, anchor, row, artifact):
    pose = Similarity2D.from_dict(row["pose"])
    transform = np.eye(4)
    transform[np.ix_([0, 2], [0, 1])] = pose.matrix
    transform[[0, 2], 2] = 0
    transform[1, :3] = [0, 0, -1]
    transform[[0, 2], 3] = -pose.matrix @ pose.tau
    transform[1, 3] = row["y_mm"]
    return {"id": identifier, "from": specimen, "to": mri, "kind": "affine_3d",
            "matrix_4x4": transform.tolist(), "provenance": "computed", "acceptance": "unresolved",
            "artifact": str(artifact), "anchor": anchor, "score": row["score"],
            "description": "in-plane similarity at sampled native coronal face and hypothetical AP stack normal"}


def native_graph(folder, donor, region, anchor, row):
    matrices, align_path = alignment(donor, region, anchor)
    mri = f"donor_native_3d:{donor}_99"
    specimen, block, nodes = f"specimen:{region}", f"{donor}:{region}", {}
    nodes[mri] = {"kind": "donor_native_3d", "dim": 3, "units": "mm", "orientation": "RAS"}
    nodes[specimen] = {"kind": "specimen_3d", "dim": 3, "units": "mm"}
    nodes[REFERENCE] = {"kind": "reference_3d", "dim": 3, "units": "mm", "orientation": "RAS"}
    edges, paths, sections, channels, depths = [], {}, {}, {}, {}
    for s, (stem, matrix, state) in matrices.items():
        slide, frame = f"qnp_slide_mm:{stem}", f"aligned:{s}"
        nodes[slide] = {"kind": "slide_2d", "dim": 2, "units": "mm", "section": stem}
        nodes[frame] = {"kind": "section_common_2d", "dim": 2, "units": "mm"}
        depth = {"status": "assumed", "value": (STAIN_ORDER.index(s) - STAIN_ORDER.index(anchor)) * .005}
        depths[stem] = depth
        sections[stem] = {"space": slide, "block": block, "nominal_thickness_um": {"status": "assumed", "value": 5}}
        channels[s] = {"section": stem, "measure": {"mass": "sampled_section_area_mm2"}}
        edges.append({"id": f"align:{s}", "from": slide, "to": frame, "kind": "affine_2d",
                      "matrix_3x3": matrix.tolist(), "provenance": "inherited", "acceptance": state,
                      "condition": "saved inter-stain alignment and inherited review", "artifact": str(align_path)})
        edges.append({"id": f"stack:{s}", "from": frame, "to": specimen, "kind": "stack_embedding",
                      "depth_mm": depth, "provenance": "assumed", "acceptance": "conditional",
                      "condition": "illustrative 5 µm serial geometry in the aligned specimen frame"})
        paths[s] = [f"align:{s}", f"stack:{s}", "fit:section_to_native", "registration:native_to_mni"]
    placement = placement_edge("fit:section_to_native", specimen, mri, anchor, row,
                               folder / region / "candidates.json")
    edges.append(placement)
    edges.append({"id": "registration:native_to_mni", "from": mri, "to": REFERENCE, "kind": "nonlinear_3d",
                  "provenance": "computed", "acceptance": "unresolved", "runtime": "ANTs LPS point transport",
                  "artifact": str(folder / "registration.json")})
    operations = {
        "reuse_alignments": {"op": "align_sections_2d", "status": "implemented", "observations": list(channels)},
        "embed_sections": {"op": "embed_stack", "status": "implemented", "sections": list(sections),
                           "depends_on": ["reuse_alignments"]},
        "search_native_faces": {"op": "localize_planes", "status": "implemented", "observations": [anchor],
                                "estimates": {"anchor_map": [anchor]}, "from": specimen, "to": mri,
                                "depends_on": ["embed_sections"]},
        "inherit_anchor": {"op": "inherit_placement", "status": "implemented", "observations": list(channels),
                           "uses": {"anchor_map": list(channels)}, "depends_on": ["search_native_faces"]},
        "register_mri_reference": {"op": "register_volume", "status": "prospective", "from": mri, "to": REFERENCE,
                                   "external_realization": "ANTs SyN, see saved registration edge"},
    }
    doc = {"nodes": nodes, "edges": edges, "acquisition": {
        "donor": donor, "blocks": {block: {"membership": {"status": "inferred", "value": list(sections)}}},
        "sections": sections, "channels": channels,
        "relative_geometry": {"depth_mm": depths, "spacing_um": {"status": "assumed", "value": 5},
                              "cutting_direction": {"status": "assumed", "value": "caudal"},
                              "order": {"status": "unknown"},
        "order_hypotheses": [{"status": "hypothesis", "source": "illustrative checkpoint geometry",
                              "sections": [matrices[stain][0] for stain in STAIN_ORDER if stain in matrices]}]},
        "paired_crops": "A12_L and A12_R share slide identifiers. Relative mounting placement is unverified."
        if region == "A12_R" else None},
        "requested": {"topology": "anchor_first", "parameters": {"anchor_map": {"kind": "placement"}},
                      "operations": operations,
                      "mappings": [{"from": f"qnp_slide_mm:{stem}", "to": REFERENCE,
                                    "through": ["reuse_alignments", "embed_sections", "search_native_faces",
                                                "inherit_anchor", "register_mri_reference"]}
                                   for stem in sections]},
        "selected_native_paths": paths,
        "previous_direct_atlas_paths": str(BASELINE / "anatomical/selected_paths.json"),
    }
    return tg.check(tg.normalize(doc)), paths, matrices


def compose_case(folder, donor, region):
    output = folder / region
    candidates = read(output / "candidates.json")
    anchor = {"MTG": "NEUN", "DLPFC": "LFB", "A12_R": "AT" if donor.endswith("034") else "GFAP"}[region]
    row = candidates["stains"][anchor]["best"]
    doc, paths, matrices = native_graph(folder, donor, region, anchor, row)
    chosen = next(edge for edge in doc["edges"] if edge["id"] == "fit:section_to_native")
    alternatives = candidates["stains"][anchor]["fine_candidates"]
    for alternative in alternatives:
        if alternative["y_mm"] == row["y_mm"]:
            continue
        doc["edges"].append(placement_edge(
            f"candidate:{anchor}:{alternative['y_mm']:+.1f}", chosen["from"], chosen["to"],
            anchor, alternative, output / "candidates.json"))
    write(output / "transform_graph.json", tg.check(tg.normalize(doc)))
    x, mass, source = section(donor, region, anchor, True)
    # The saved MTG anchor measure already uses the NeuN common frame.
    native = tg.compose(doc, paths[anchor][:-1], x, purpose="exploratory")["points"]
    mni = transform_points(folder, native)
    np.savez_compressed(output / "anchor_mapping.npz", section_xy_mm=x, source_mass_mm2=mass,
                        native_ras_mm=native, mni_ras_mm=mni)
    maps = output / "specimen_sections"
    maps.mkdir(exist_ok=True)
    for stain, (stem, _, state) in matrices.items():
        if state == "rejected" or region == "DLPFC":
            continue
        if region == "A12_R":
            source_path = QNP / "hippocampus/stage1/sections" / f"{stem}_R/appearance/joint_0.5mm.npz"
            mass_key = "nu"
        else:
            source_path = QNP / "particles/middle-temporal-gyrus" / donor / f"{stem}_tissue_classes_500um.npz"
            mass_key = "nu_Sub"
        if not source_path.is_file():
            continue
        with np.load(source_path) as samples:
            xy, area = samples["X"][:, :2], samples[mass_key]
        transport = tg.compose(doc, paths[stain][:-1], xy, purpose="exploratory")
        native_ras = transport["points"]
        specimen_xyz = tg.compose(doc, paths[stain][:2], xy, purpose="exploratory")["points"]
        np.savez_compressed(maps / f"{stain}.npz", section_xy_mm=xy, source_mass_mm2=area,
                            specimen_xyz_mm=specimen_xyz, native_ras_mm=native_ras,
                            mni_ras_mm=transform_points(folder, native_ras))
    total = mass.sum(1)
    volume = nib.load(folder / ("native_brodmann.nii.gz" if region == "A12_R" else "native_gyral.nii.gz"))
    from section_mapping.atlas import voxel_labels
    label_ids = voxel_labels({"labels": np.asarray(volume.dataobj, dtype=np.int16),
                             "affine": volume.affine}, native)
    landing = {name: float(total[np.isin(label_ids, codes)].sum() / total.sum())
               for name, codes in DEFINITIONS[region].items()}
    landing["outside_transferred_labels"] = float(total[label_ids == 0].sum() / total.sum())
    coherence = {}
    for stain, result in candidates["stains"].items():
        if stain == anchor:
            continue
        best = result["best"]
        other_pose = Similarity2D.from_dict(best["pose"])
        reference_points = x
        if region == "A12_R":
            reference_points = nib.affines.apply_affine(np.linalg.inv(matrices[stain][1]), x)
        alternative = other_pose.section_to_moving(reference_points)
        d = np.linalg.norm(alternative - native[:, [0, 2]], axis=1)
        coherence[stain] = {"delta_native_A_mm": best["y_mm"] - row["y_mm"],
                            "median_in_plane_displacement_mm": float(np.median(d))}
    write(output / "anchor_mapping.json", {
        "anchor": anchor, "pose": row, "source": str(source), "atlas_frame": REFERENCE,
        "centroid_native_ras_mm": np.average(native, axis=0, weights=total).tolist(),
        "centroid_mni_ras_mm": np.average(mni, axis=0, weights=total).tolist(),
        "transported_label_landing_fractions": landing,
        "native_status": ("unresolved ipsilateral MRI-guided hypothesis" if region == "A12_R"
                          else "likely contralateral MRI-guided comparison under historical ACT laterality"),
        "path": paths[anchor],
        "aligned_stains": {s: status for s, (_, _, status) in matrices.items()},
        "independent_anchor_agreement": coherence,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--donor", choices=DONORS, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--region", choices=tuple(DEFINITIONS))
    group.add_argument("--landmarks-only", action="store_true")
    args = parser.parse_args()
    folder = args.output_dir / args.donor
    if args.region:
        compose_case(folder, args.donor, args.region)
    else:
        if not args.landmarks_only:
            registration_qc(folder, args.donor)
        landmark_qc(folder, args.donor)


if __name__ == "__main__":
    main()
