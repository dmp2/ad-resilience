#!/usr/bin/env python3
"""Render the Stage 2 anatomical review from existing archives."""

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

from map_qnp_hippocampus import HALO_FORMATION, QC, STAINS, MappingJob
from prepare_qnp_hippocampus import halo_contours, image_plot, save_figure, write_json
from preprocess.qnp_hippocampus import COLORS
from qnp_hippocampus_stage1_qc import discs, loaded, mixtures, scale_bar, section_inputs
from qnp_hippocampus_stage2_qc import AtlasFigures
from section_mapping.alignment import Similarity2D
from section_mapping.atlas import voxel_labels


PANEL_CASES = {
    ("H20.33.034", "L"): (("GFAP", -36.5),),
    ("H20.33.034", "R"): (("AT", -40.5),),
    ("H20.33.043", "L"): (("AT", -16.),),
    ("H20.33.043", "R"): (("GFAP", -14.5), ("I6", -12.5)),
}
INFORMATIVE_STAIN_DEPTHS = {
    "H20.33.034_L": {"GFAP": -36.5, "AT": -36.5, "ASYN": -36.5},
    "H20.33.034_R": {"GFAP": -41., "AT": -40.5, "I6": -41.},
    "H20.33.043_L": {"AT": -16., "I6": -15., "ASYN": -17.},
}
ATLAS_LEGEND = {
    60: "Hippocampal head", 62: "Hippocampal body", 63: "Hippocampal tail",
    220: "Forebrain white matter", 638: "Caudal area 35", 641: "Caudal area 36",
    753: "Medial intermediate EC", 756: "Caudal EC", 758: "Laterocaudal EC",
    1829: "Alveus", 231: "Fimbria",
}


def read(path):
    return json.loads(path.read_text())


def candidate(job, stain, stage, depth):
    return job.output / stain / f"{stage}_y{depth:+06.1f}"


def geometry(mask, spacing_rc):
    row, col = np.nonzero(mask)
    if not len(row):
        return None
    dy, dx = spacing_rc
    return {"width_mm": float((np.ptp(col) + 1) * dx), "height_mm": float((np.ptp(row) + 1) * dy),
            "area_mm2": float(len(row) * dx * dy)}


def read_section(job, stain):
    native, crop, rgb, historic = section_inputs(f"{job.donor}-A12-{stain}_{job.side}")
    px = np.asarray(crop["pixel_size_mm_rc"])
    labels = dict(zip(historic["annotation_names"], historic["annotation_masks"]))
    tissue = native["tissue"]
    dimensions = {"tissue": geometry(tissue, px)}
    positive = {}
    for name, fields in (("formation", HALO_FORMATION), ("entorhinal", ("EC",)), ("transentorhinal", ("TEC",))):
        masks = [mask for key, mask in labels.items() if key.rsplit("-", 1)[0] in fields]
        if masks:
            positive[name] = np.logical_or.reduce(masks) & tissue
        dimensions[name] = geometry(positive[name], px) if masks else None
    step = max(1, int(max(rgb.shape[:2]) / 850))
    downsampled = {name: mask[::step, ::step] for name, mask in labels.items()}
    return (rgb[::step, ::step], downsampled, tissue[::step, ::step], px * step,
            (px, tissue, positive.get("formation")), dimensions)


def histology(ax, section, *, palette=None, styles=None):
    rgb, labels, tissue, px, _, _ = section
    image_plot(ax, rgb, px)
    halo_contours(ax, labels, px, palette=palette, linestyles=styles)
    ax.contour(np.arange(tissue.shape[1]) * px[1], np.arange(tissue.shape[0]) * px[0],
               tissue, [.5], colors=["#333333"], linewidths=.55, alpha=.75)
    h, w = np.array(tissue.shape) * px
    # Fixed 22 mm field for direct comparison, centered on each native crop.
    limits = (w / 2 - 11, w / 2 + 11, h / 2 + 11, h / 2 - 11)
    ax.set(xlim=limits[:2], ylim=limits[2:], xlabel="Crop x (mm)", ylabel="Crop y (mm)")
    scale_bar(ax, 5)
    return limits


def plot_rings(ax, rings, start=None):
    for name, polygons in rings.items():
        for ring in polygons:
            xy = (np.asarray(ring["xyz_mni"])[:, [0, 2]] if start is None
                  else start.section_to_moving(ring["xy_crop_mm"]))
            linestyle = "--" if ring["negative_roa"] else "-"
            ax.plot(*xy.T, linestyle, color="#222222", lw=1.9, alpha=.7)
            ax.plot(*xy.T, linestyle, color=COLORS[name.rsplit("-", 1)[0]], lw=1.05)


def label_key(fig, atlas, include_halo=False, labels=None):
    labels = ATLAS_LEGEND if labels is None else labels
    handles = [Patch(color=atlas.palette[np.searchsorted(atlas.codes, c)], label=name)
               for c, name in labels.items()]
    if include_halo:
        handles.extend(Patch(color=color, label=f"HALO {name}") for name, color in COLORS.items())
    fig.legend(handles=handles, loc="outside lower center", ncol=7, fontsize=8, frameon=False)


def atlas_dimensions(job, depth):
    plane = job.labels[:, job.plane_index(depth), :].T
    side = job.axes[0] < 0 if job.side == "L" else job.axes[0] > 0
    return {name: geometry(np.isin(plane, codes) & side, (job.spacing, job.spacing))
            for name, codes in (("formation", job.hip), ("entorhinal", job.ec))}


def anatomy_metrics(job, stain, depth, pose=None, report=None):
    if pose is None:
        landing = report["halo_landing"]
    else:
        halo = job.section(stain, "halo")
        xz = pose.section_to_moving(halo["X"][:, :2])
        points = np.column_stack((xz[:, 0], np.full(len(xz), depth), xz[:, 1]))
        codes = voxel_labels({"labels": job.labels, "affine": job.affine}, points)
        landing = {name: {str(code): float(m[codes == code].sum() / m.sum())
                          for code in np.unique(codes[m > 0])}
                   for name, m in zip(halo["feature_names"], halo["nu"].T) if m.sum() > 0}
    formation = {name: sum(m.get(str(code), 0) for code in job.hip)
                 for name, m in landing.items() if name.rsplit("-", 1)[0] in HALO_FORMATION}
    ec = landing.get(f"EC-{job.side}")
    return {"formation_by_halo_label": formation, "formation_mean": float(np.mean(list(formation.values()))),
            "entorhinal": sum(ec.get(str(code), 0) for code in job.ec) if ec else None}


def forward_coverage(xy, mass, section):
    px, tissue, formation = section[-2]
    row, col = np.rint(xy[:, ::-1] / px).astype(int).T
    valid = (row >= 0) & (row < tissue.shape[0]) & (col >= 0) & (col < tissue.shape[1])
    row, col = row[valid], col[valid]
    proportion = lambda mask: float(mass[valid][mask[row, col]].sum() / mass.sum())
    return {"atlas_formation_mass_in_acquired_tissue": proportion(tissue),
            "atlas_formation_mass_in_halo_formation": proportion(formation)}


def paired_fit(atlas, stain, depth, section):
    job = atlas.job
    supervised = candidate(job, stain, "supervised_full", depth)
    report = read(supervised / "fit.json")
    start = Similarity2D.from_dict(report["start_pose"])
    archives = [(report, loaded(supervised / "mappings.npz"), read(supervised / "mapped_halo.json"))]
    nonlinear = candidate(job, stain, "nonlinear", depth)
    if (nonlinear / "fit.json").exists():
        archives.append((read(nonlinear / "fit.json"), loaded(nonlinear / "mappings.npz"),
                         read(nonlinear / "mapped_halo.json")))
    initial = archives[0]
    fig, axes = plt.subplots(2, 4, figsize=(16, 9), layout="constrained")
    fig.suptitle(f"{job.name.replace('_', '-')} · {stain} · MNI y {depth:g} mm")
    histology(axes[0, 0], section)
    axes[0, 0].set_title("Native RGB and HALO")
    atlas.anatomy(axes[1, 0], depth, False)
    x0, x1, z0, z1 = atlas.local
    axes[1, 0].add_patch(Rectangle((x0, z0), x1-x0, z1-z0, fill=False, ec="#171717", lw=1.3))
    axes[1, 0].set_title("Brodmann context and local field")
    metrics = {"initial": {"scale": start.scale,
                           "outline_score": report["scores"]["outline_start"],
                           "primary_score": report["scores"]["primary_start"],
                           **anatomy_metrics(job, stain, depth, pose=start)}}
    stages = ["Scan initialization", "Supervised similarity", "Nonlinear"]
    for col, ((fit, a, rings), title) in enumerate(zip([initial, *archives], stages), 1):
        forward, inverse = axes[:, col]
        limits = histology(forward, section)
        init = col == 1
        palette = atlas.palette[np.searchsorted(atlas.codes, a["atlas_label_ids"])]
        mass = a["atlas_native_nu"] / start.scale**2 if init else a["atlas_forward_nu"]
        w, colors = mixtures(mass, palette)
        xy = a["atlas_initial_qnp" if init else "atlas_forward_qnp"]
        discs(forward, xy, w, colors, limits, radius_scale=.27)
        scale = start.scale if init else fit["affine_summary_qnp_to_mni_plane"]["scale"]
        atlas.anatomy(inverse, depth, True)
        plot_rings(inverse, rings, start if init else None)
        name = ("initial", "similarity", "nonlinear")[col - 1]
        if not init:
            metrics[name] = {
                "scale": scale, "outline_score": fit["scores"]["outline_end"],
                "primary_score": fit["scores"]["primary_end"],
                "support_fraction_above_half": fit["support"]["fraction_above_half"],
                "jacobian_quantiles": fit["jacobian_plane_flow_quantiles"],
                "inverse_roundtrip_max_mm": fit["inverse_roundtrip_max_mm"],
                "stop": fit["stop"], **anatomy_metrics(job, stain, depth, report=fit)}
        coverage = forward_coverage(xy, mass[:, np.isin(a["atlas_label_ids"], job.hip)].sum(1), section)
        metrics[name].update(coverage)
        forward.set_title(f"{title} · scale {scale:.2f}\n"
                          f"{coverage['atlas_formation_mass_in_halo_formation']:.0%} in HALO formation · "
                          f"{coverage['atlas_formation_mass_in_acquired_tissue']:.0%} in tissue", fontsize=10)
        inverse.set_title(f"HALO in Brodmann · {metrics[name]['formation_mean']:.0%} formation landing", fontsize=10)
    if len(archives) == 1:
        axes[0, 3].set_title("Localization unresolved")
        for ax in axes[:, 3]:
            ax.axis("off")
    label_key(fig, atlas, include_halo=True)
    name = f"{job.name}_{stain}"
    save_figure(fig, QC / "anatomical_review" / f"{name}_mapping.png")
    return {"stain": stain, "depth_mm": depth, "qnp_mm": section[-1], "atlas_mm": atlas_dimensions(job, depth),
            "stages": metrics}, archives


def neighbors(atlas, depths, output=None, labels=None):
    # The block-level comparisons bracket the selected plane, then show its native-grid neighbors.
    fig, axes = plt.subplots(len(depths), 5, figsize=(15, 3.6 * len(depths)), squeeze=False, layout="constrained")
    fig.suptitle(f"{atlas.job.name.replace('_', '-')} · posterior to anterior")
    for row, (stain, depth) in zip(axes, depths):
        for ax, offset in zip(row, (-2., -.5, 0., .5, 2.)):
            y = depth + offset
            atlas.anatomy(ax, y, True)
            ax.set_title(f"{y:g} mm" + (f" · {stain} saved candidate" if offset == 0 else ""))
    label_key(fig, atlas, labels=labels)
    if output is None:
        output = QC / "anatomical_review" / f"{atlas.job.name}_neighboring_planes.png"
    save_figure(fig, output)


def multistain(atlas, consolidation):
    job = atlas.job
    dest = job.output / "reference_based"
    depth = consolidation["reference_y_mm"]
    fig, axes = plt.subplots(3, 6, figsize=(20, 10), layout="constrained")
    fig.suptitle(f"{job.name.replace('_', '-')} · common map via {consolidation['reference']} · MNI y {depth:g} mm")
    for col, stain in enumerate(STAINS):
        ax0, ax1, ax2 = axes[:, col]
        histology(ax0, read_section(job, stain))
        ax0.set_title(stain + (" · HALO unavailable" if stain == "LFB" else ""))
        shared = loaded(dest / f"{stain}.npz")
        atlas.transported(ax1, depth, shared["mapped_mni_xyz_mm"], shared["source_mass_mm2"],
                          dest / stain / "mapped_halo.json")
        ax1.set_title("Common map")
        preferred = INFORMATIVE_STAIN_DEPTHS[job.name].get(stain)
        if preferred is not None:
            folder = candidate(job, stain, "supervised_full", preferred)
            label = "Supervised similarity"
        else:
            entries = [r for r in consolidation["stains"][stain]["independent"]
                       if r["directory"].startswith("similarity_y")]
            reference_near = min(entries, key=lambda r: abs(r["y_mm"] - depth))
            preferred = reference_near["y_mm"]
            folder = job.output / stain / reference_near["directory"]
            label = "Nearest appearance candidate"
        a = loaded(folder / "mappings.npz")
        atlas.transported(ax2, preferred, a["target_inverse_MNI"], a["target_nu"], folder / "mapped_halo.json")
        ax2.set_title(f"{label}\nMNI y {preferred:g} mm")
    label_key(fig, atlas, include_halo=True)
    save_figure(fig, QC / "anatomical_review" / f"{job.name}_multistain.png")


def deformation(reviewed):
    fig, axes = plt.subplots(len(reviewed), 3, figsize=(12, 3.5 * len(reviewed)), layout="constrained")
    fig.suptitle("Nonlinear review · native planar flow · dashed inverse-error reference at 0.5 mm")
    for (name, archive), (map_ax, distribution_ax, error_ax) in zip(reviewed.items(), axes):
        fit, a, _ = archive
        src, dst, jac = a["grid_source_plane"], a["grid_forward_plane"], a["grid_jacobian"]
        v = map_ax.pcolormesh(src[..., 0], src[..., 1], jac, cmap="coolwarm", vmin=0, vmax=3, shading="nearest")
        init = Similarity2D.from_dict(fit["start_pose"])
        global_fit = Similarity2D.from_dict(fit["affine_summary_qnp_to_mni_plane"])
        pred = init.section_to_moving(global_fit.moving_to_section(src.reshape(-1, 2))).reshape(src.shape)
        sl = np.s_[::4, ::4]
        map_ax.quiver(*src[sl].reshape(-1, 2).T, *(dst - pred)[sl].reshape(-1, 2).T, color="#151515",
                      angles="xy", scale_units="xy", scale=1, width=.005)
        map_ax.set(title=f"{name} · Jacobian and residual", aspect="equal", xlabel="MNI x (mm)", ylabel="MNI z (mm)")
        fig.colorbar(v, ax=map_ax, extend="max", shrink=.8)
        vals = np.sort(jac.ravel())
        distribution_ax.plot(vals, (np.arange(len(vals)) + 1) / len(vals))
        distribution_ax.axvline(1, color=".5", linestyle="--")
        distribution_ax.set(xlim=(0, 4.5), ylim=(0, 1), xlabel="Jacobian determinant", ylabel="Grid fraction")
        error = fit["inverse_roundtrip_max_mm"]
        error_ax.barh([0], [error], height=.33, color="#46668d")
        error_ax.scatter([error], [0], color="#25354a", zorder=3)
        error_ax.axvline(.5, color=".5", linestyle="--")
        error_ax.set(xlim=(0, 4), ylim=(-.5, .5), yticks=[], xlabel="Maximum round-trip error (mm)",
                     title=f"{error:.4g} mm")
    save_figure(fig, QC / "anatomical_review" / "nonlinear_deformation.png")


def main():
    summaries, reviewed = {}, {}
    for (donor, side), entries in PANEL_CASES.items():
        job = MappingJob(donor, side, reuse_restricted=True)
        atlas = AtlasFigures(job)
        # One 30 × 28 mm unilateral field per hemisphere, shared across review panels and depths.
        centers = []
        for _, depth in entries:
            i, k = np.nonzero(np.isin(job.restricted[:, job.plane_index(depth), :], job.hip))
            centers.append([np.mean(job.axes[0][i]), np.mean(job.axes[2][k])])
        x, z = np.mean(centers, axis=0)
        if job.context:
            z -= 4.
        atlas.local = (x - 15, x + 15, z - 14, z + 14)
        for stain, depth in entries:
            name = f"{job.name}_{stain}"
            summaries[name], archive = paired_fit(atlas, stain, depth, read_section(job, stain))
            if len(archive) > 1:
                reviewed[name] = archive[-1]
        neighbors(atlas, entries)
        consolidation = read(job.output / "consolidation.json")
        if consolidation["status"] == "reference_based":
            multistain(atlas, consolidation)
    deformation(reviewed)
    output = QC / "anatomical_review"
    write_json(output / "review_metrics.json", summaries)
    with (output / "physical_dimensions.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("case", "y_mm", "space", "compartment", "width_mm", "height_mm", "area_mm2"))
        for case, attrs in summaries.items():
            for space in ("qnp_mm", "atlas_mm"):
                for name, geometry_mm in attrs[space].items():
                    if geometry_mm:
                        writer.writerow((case, attrs["depth_mm"], space, name, *geometry_mm.values()))


if __name__ == "__main__":
    main()
