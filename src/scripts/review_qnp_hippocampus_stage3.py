#!/usr/bin/env python3
"""Compare archived and anatomically matched Stage 3 placements in physical frames."""

import argparse
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from map_qnp_hippocampus import STAINS
from map_qnp_hippocampus_stage3 import ANCHORS, OUTPUT, MatchedJob, delta_angle, read
from prepare_qnp_hippocampus import save_figure, write_json
from qnp_hippocampus_stage1_qc import APPEARANCE_COLORS, discs, loaded, mixtures
from qnp_hippocampus_stage2_qc import AtlasFigures
from qnp_hippocampus_stage3_style import ATLAS_COLORS, ATLAS_REVIEW_LABELS, HALO_COLORS, HALO_STYLES, SIMULATIONS, simulate
from review_qnp_hippocampus_stage2 import anatomy_metrics, forward_coverage, histology, neighbors, read_section
from section_mapping.alignment import Similarity2D
from section_mapping.stacking import noise_delta, window

MODE_COLORS = {"independent": "#777777", "fixed": "#0072b2", "narrow": "#b96000"}


class ReviewAtlas(AtlasFigures):
    def __init__(self, job, depth=None):
        super().__init__(job)
        self.palette = .29 * self.palette + .71 * np.mean(self.palette, axis=1, keepdims=True)
        self.palette = .35 * self.palette + .65 * np.array([1., 1., 1.])
        for code, color in ATLAS_COLORS.items():
            if code in job.codes:
                self.palette[np.searchsorted(self.codes, code)] = to_rgb(color)
        if depth is None:
            _, depth, _ = ANCHORS[job.donor, job.side]
        i, k = np.nonzero(np.isin(job.restricted[:, job.plane_index(depth), :], job.hip))
        x = job.axes[0][i].mean()
        z = job.axes[2][k].mean() - (5. if job.context else 0.)
        self.local = (x - 16, x + 16, z - 16, z + 16)

    def anatomy(self, ax, y, local):
        super().anatomy(ax, y, local)
        if not local:
            return
        iy = int(round((y - self.image.affine[1, 3]) / .5))
        plane = self.values[:, iy, :]
        x0, x1, z0, z1 = self.local
        for code in self.job.ec:
            i, k = np.nonzero((plane == code) & ((self.x >= x0) & (self.x <= x1))[:, None]
                              & ((self.z >= z0) & (self.z <= z1)))
            if len(i) >= 12:
                ax.text(self.x[i].mean(), self.z[k].mean(), str(code), color="#1f2630", fontsize=6,
                        ha="center", va="center", bbox={"facecolor": "white", "alpha": .66, "pad": .4, "edgecolor": "none"})

    def present_codes(self, y):
        j = int(round((y - self.image.affine[1, 3]) / .5))
        x0, x1, z0, z1 = self.local
        sx = (self.x >= x0) & (self.x <= x1)
        sz = (self.z >= z0) & (self.z <= z1)
        present = set(np.unique(self.values[:, j, :][np.ix_(sx, sz)]))
        return [c for c in ATLAS_REVIEW_LABELS if c in present]


def profiles(job, output=None):
    names = [stain for stain in job.stains if (job.output / stain / "profiles.json").exists()]
    if not names:
        return {}
    fig, axes = plt.subplots(2, len(names), figsize=(5 * len(names), 6.6), squeeze=False, layout="constrained")
    fig.suptitle(f"{job.name.replace('_', '-')} · equivalent anatomical support")
    data = {stain: read(job.output / stain / "profiles.json")["modes"] for stain in names}
    summaries = {}
    for mode in MODE_COLORS:
        delta = noise_delta({stain: {r["y_mm"]: r["score"] for r in values[mode]["coarse"]}
                             for stain, values in data.items()})["delta"] if len(data) > 1 else None
        summaries[mode] = {"delta": delta, "stains": {}}
        for stain, (score, scale) in zip(names, axes.T):
            profile = data[stain][mode]
            rows = profile["fine"]
            group = {r["y_mm"]: r["score"] for r in rows}
            status = window(group, delta, .5) if delta is not None else None
            summaries[mode]["stains"][stain] = {"best": profile["best"], "tolerance_window": status}
            for ax, fn in [(score, lambda row: row["score"]), (scale, lambda row: row["pose"]["scale"])]:
                ax.scatter([r["y_mm"] for r in profile["coarse"]], [fn(r) for r in profile["coarse"]],
                           s=18, facecolor="none", edgecolor=MODE_COLORS[mode], alpha=.55)
                ax.scatter([r["y_mm"] for r in rows], [fn(r) for r in rows],
                           s=12, color=MODE_COLORS[mode], label=mode)
                ax.scatter(profile["best"]["y_mm"], fn(profile["best"]), s=45, color=MODE_COLORS[mode], marker="D")
                ax.set(xlabel="MNI y (mm)")
            score.set(title=stain, ylabel="Anatomical footprint score")
            scale.set(ylabel="Scale · atlas mm / crop mm", ylim=(.75, 1.55))
    axes[0, 0].legend(frameon=False, fontsize=8)
    save_figure(fig, (output or job.qc) / "depth_and_scale.png")
    return summaries


def transport_rings(ax, rings, pose=None, *, light_halo=False):
    for name, polygons in rings.items():
        label = name.rsplit("-", 1)[0]
        for ring in polygons:
            points = (np.asarray(ring["xyz_mni"])[:, [0, 2]] if pose is None
                      else pose.section_to_moving(ring["xy_crop_mm"]))
            style = "--" if ring["negative_roa"] else HALO_STYLES[label]
            casing = "#fffef4" if light_halo else "#212329"
            ax.plot(*points.T, color=HALO_COLORS[label], linestyle=style, linewidth=1.2,
                    path_effects=[path_effects.withStroke(linewidth=2.4, foreground=casing, alpha=.9)])


def panel_specs(job, stain, y):
    prior = job.previous / stain
    suffix = f"{y:+06.1f}"
    initial = prior / ("supervised_full_y" + suffix)
    it = read(initial / "fit.json")
    old_pose = Similarity2D.from_dict(it["start_pose"])
    rows = [("Stage 2 scan", initial, old_pose)]
    rows.extend((label, prior / (stage + suffix), None) for stage, label in
                (("similarity_y", "Stage 2 full OD"), ("supervised_full_y", "Stage 2 supervised"),
                 ("nonlinear_y", "Stage 2 nonlinear"))
                if (prior / (stage + suffix) / "fit.json").exists())
    match_dir = job.output / stain
    profile = match_dir / "profiles.json"
    if profile.exists():
        fixed = read(profile)["modes"]["fixed"]
        fixed_y = fixed["best"]["y_mm"]
        baseline = next((r for r in fixed["fine"] if r["y_mm"] == y), fixed["best"])
        rows.append(("Stage 3 fixed-scale scan", initial, Similarity2D.from_dict(baseline["pose"]), baseline["y_mm"]))
        if fixed_y != baseline["y_mm"]:
            rows.append(("Stage 3 best fixed scan", initial, Similarity2D.from_dict(fixed["best"]["pose"]), fixed_y))
        decision_path = job.output / "consolidation.json"
        decision = read(decision_path) if decision_path.exists() else {}
        if decision.get("reference") == stain and "scan_pose" in decision and decision["y_mm"] not in (baseline["y_mm"], fixed_y):
            rows.append(("Stage 3 common scan", initial, Similarity2D.from_dict(decision["scan_pose"]), decision["y_mm"]))
        for depth in dict.fromkeys([baseline["y_mm"], fixed_y]):
            for stage, label in (("matched_rigid", "Stage 3 matched"), ("matched_od_only", "Stage 3 OD only")):
                folder = match_dir / f"{stage}_y{depth:+06.1f}"
                if (folder / "fit.json").exists():
                    rows.append((label, folder, None))
    return rows


def compare(job, atlas, stain, y, output=None):
    section = read_section(job, stain)
    specs = panel_specs(job, stain, y)
    cols = len(specs)
    fig, axes = plt.subplots(2, cols, figsize=(3.2 * cols, 7.4), layout="constrained")
    fig.suptitle(f"{job.name.replace('_', '-')} · {stain} · atlas→native RGB and HALO→Brodmann")
    report = {}
    atlas_visible = set()
    for spec, (forward, inverse) in zip(specs, axes.T):
        title, folder, pose = spec[:3]
        fit = read(folder / "fit.json")
        depth = spec[3] if len(spec) == 4 else fit["y_mm"]
        atlas_visible.update(atlas.present_codes(depth))
        atlas.anatomy(inverse, depth, True)
        limits = histology(forward, section, palette=HALO_COLORS, styles=HALO_STYLES)
        a = loaded(folder / "mappings.npz")
        rings = read(folder / "mapped_halo.json")
        if pose is None:
            scale = fit["affine_summary_qnp_to_mni_plane"]["scale"]
            x, mass, codes = a["atlas_forward_qnp"], a["atlas_forward_nu"], a["atlas_label_ids"]
            metrics = anatomy_metrics(job, stain, depth, report=fit)
            metrics.update({"saved_common_formation_score": fit["scores"]["primary_end"],
                            "inverse_roundtrip_max_mm": fit["inverse_roundtrip_max_mm"],
                            "jacobian_quantiles": fit["jacobian_plane_flow_quantiles"],
                            "censoring": fit["support"]})
        else:
            scale = pose.scale
            if title.startswith("Stage 3"):
                points, mass, codes = job.plane(depth)
            else:
                points, mass, codes = a["atlas_X_plane"], a["atlas_native_nu"], a["atlas_label_ids"]
            x, mass = pose.moving_to_section(points), mass / scale**2
            metrics = anatomy_metrics(job, stain, depth, pose=pose)
        metrics.update(forward_coverage(x, mass[:, np.isin(codes, job.hip)].sum(1), section))
        if job.context:
            tec = fit["halo_landing"].get(f"TEC-{job.side}", {}) if pose is None else {}
            if tec:
                metrics["withheld_tec_mass_in_areas_35_36"] = sum(tec.get(str(code), 0) for code in (637, 638, 640, 641))
            halo = job.section(stain, "halo")
            names = [n.rsplit("-", 1)[0] for n in halo["feature_names"]]
            weights = halo["nu"]
            qnp = halo["X"][:, :2]
            # Use saved transported polygons for the endpoint and the exact
            # initialization for the scan. EC remains a coarse atlas comparator.
            if pose is None:
                ec = rings.get(f"EC-{job.side}", [])
                sb = rings.get(f"SB-{job.side}", [])
                if ec and sb:
                    ring_center = lambda entries: np.concatenate([np.asarray(r["xyz_mni"]) for r in entries
                                                                  if not r["negative_roa"]]).mean(0)
                    metrics["halo_ec_minus_subiculum_z_mm"] = float(ring_center(ec)[2] - ring_center(sb)[2])
            elif weights[:, names.index("EC")].sum() and weights[:, names.index("SB")].sum():
                means = [np.average(qnp, axis=0, weights=weights[:, names.index(n)]) for n in ("EC", "SB")]
                positions = pose.section_to_moving(means)
                metrics["halo_ec_minus_subiculum_z_mm"] = float(positions[0, 1] - positions[1, 1])
            p, nu, atlas_codes = job.plane(depth)
            groups = [nu[:, np.isin(atlas_codes, ids)].sum(1) for ids in (job.ec, job.hip)]
            if all(g.sum() > 0 for g in groups):
                metrics["atlas_ec_minus_formation_z_mm"] = float(np.average(p[:, 1], weights=groups[0]) -
                                                                 np.average(p[:, 1], weights=groups[1]))
        metrics.update({"scale": scale, "y_mm": depth, "archive": str(folder)})
        report[f"{title} at {depth:g}"] = metrics
        weights, hues = mixtures(mass, atlas.palette[np.searchsorted(atlas.codes, codes)])
        discs(forward, x, weights, hues, limits, radius_scale=.25)
        transport_rings(inverse, rings, pose)
        forward.set_title(f"{title}\ny {depth:g} mm · scale {scale:.2f}", fontsize=9)
        inverse.set_title(f"{metrics['formation_mean']:.0%} inverse formation landing", fontsize=9)
    handles = [Patch(color=ATLAS_COLORS[c], label=f"Brodmann {c} {name}")
               for c, name in ATLAS_REVIEW_LABELS.items() if c in atlas_visible]
    names = {name.rsplit("-", 1)[0] for name in section[1]}
    handles.extend(Line2D([], [], color=c, linestyle=HALO_STYLES[n], label=f"HALO {n}")
                   for n, c in HALO_COLORS.items() if n in names)
    fig.legend(handles=handles, loc="outside lower center", frameon=False, ncol=7, fontsize=7)
    save_figure(fig, (output or job.qc) / f"{stain}_matching_comparison.png")
    return report


def support_panel(job, atlas, stain, depth, output=None):
    section = read_section(job, stain)
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.5), layout="constrained")
    fig.suptitle(f"{job.name.replace('_', '-')} · {stain} · fitting support at MNI y {depth:g} mm")
    limits = histology(axes[0], section, palette=HALO_COLORS, styles=HALO_STYLES)
    axes[0].set_title("Acquired tissue and HALO outlines")
    a = job.section(stain)
    _, labels, _, _, _, _ = section
    selected = {k: v for k, v in labels.items() if k.rsplit("-", 1)[0] not in ("EC", "TEC") or
                (job.context and k.rsplit("-", 1)[0] == "EC")}
    rgb, _, tissue, px, full, dimensions = section
    histology(axes[1], (rgb, selected, tissue, px, full, dimensions), palette=HALO_COLORS, styles=HALO_STYLES)
    w, hue = mixtures(a["nu"], APPEARANCE_COLORS)
    discs(axes[1], a["X"], w, hue, limits, radius_scale=.32)
    axes[1].set_title("Joint OD particles in positive support")
    axes[1].legend(handles=[Patch(color=c, label=f"OD {i}") for i, c in enumerate(APPEARANCE_COLORS, 1)],
                   title="Section-local appearance", fontsize=7, loc="lower left")
    atlas.anatomy(axes[2], depth, True)
    x, nu, codes = job.plane(depth)
    w, hue = mixtures(nu, atlas.palette[np.searchsorted(atlas.codes, codes)])
    discs(axes[2], x, w, hue, atlas.local, radius_scale=.48)
    axes[2].set_title("Selected Brodmann source")
    fits = sorted((job.output / stain).glob("matched_rigid*/fit.json"))
    if fits:
        p = min(fits, key=lambda p: abs(read(p)["y_mm"] - depth))
        a = loaded(p.parent / "mappings.npz")
        artist = axes[3].scatter(*a["atlas_forward_qnp"].T, c=a["support"], cmap="viridis", s=9, vmin=0, vmax=1)
        axes[3].set(xlim=limits[:2], ylim=limits[2:], aspect="equal", title="Native relative censoring",
                    xlabel="Crop x (mm)", ylabel="Crop y (mm)")
        fig.colorbar(artist, ax=axes[3], shrink=.65)
    save_figure(fig, (output or job.qc) / "matching_support.png")


def orientation_audit(job):
    rows = []
    for stain in STAINS:
        center, flip = job.orient(stain)
        for path in sorted((job.previous / stain).glob("similarity*/fit.json")):
            fit = read(path)
            pose = fit["affine_summary_qnp_to_mni_plane"]
            theta = float(delta_angle(pose["theta_deg"], center))
            rows.append({"stain": stain, "y_mm": fit["y_mm"], "archived_scale": pose["scale"],
                         "rotation_from_outline_propagated_branch_deg": theta, "reflection_changed": pose["flip"] != flip,
                         "opposing_rotation": abs(theta) > 90.})
    return rows


def palette_swatches(output=OUTPUT):
    groups = [("Brodmann", {str(k): v for k, v in ATLAS_COLORS.items()}), ("HALO", HALO_COLORS)]
    fig, axes = plt.subplots(2, 1, figsize=(16, 5.5), layout="constrained")
    for (title, colors), ax in zip(groups, axes):
        rgb = np.array([to_rgb(c) for c in colors.values()])
        ax.imshow(np.stack((rgb, *(simulate(rgb, m) for m in SIMULATIONS.values()))), aspect="auto")
        ax.set(title=title, xticks=np.arange(len(rgb)), xticklabels=list(colors),
               yticks=[0, 1, 2], yticklabels=["Original", "Protan", "Deutan"])
    save_figure(fig, output / "palette_cvd_check.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    output = parser.parse_args().output_dir
    summaries = {}
    for (donor, side), (stain, y, _) in ANCHORS.items():
        job = MatchedJob(donor, side)
        existing = job.output / "outline_poses.json"
        if job.outlines is None and existing.exists():
            job.outlines = read(existing)
        atlas = ReviewAtlas(job)
        dest = output / job.name
        summary = {"localization": profiles(job, dest), "orientation_audit": orientation_audit(job)}
        summary["anatomy"] = {stain: compare(job, atlas, stain, y, dest)}
        if job.name == "H20.33.043_R":
            summary["anatomy"]["I6"] = compare(job, atlas, "I6", -12.5, dest)
        support_panel(job, atlas, stain, y, dest)
        decision_path = job.output / "consolidation.json"
        decision = read(decision_path) if decision_path.exists() else {}
        depth = decision.get("reference_y_mm", y)
        entries = [(stain, depth)]
        if job.name == "H20.33.043_R":
            entries.append(("I6", -12.5))
        visible = {code for _, y in entries for offset in (-2., -.5, 0., .5, 2.)
                   for code in atlas.present_codes(y + offset)}
        labels = {code: f"{code} {label}" for code, label in ATLAS_REVIEW_LABELS.items() if code in visible}
        neighbors(atlas, entries, dest / "brodmann_neighbors.png", labels=labels)
        summaries[job.name] = summary
    palette_swatches(output)
    write_json(output / "anatomical_review.json", summaries)


if __name__ == "__main__":
    main()
