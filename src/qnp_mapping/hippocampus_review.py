"""Hippocampal anatomical review: physical-frame atlas figures, passenger-map composition, consolidation.

``AtlasFigures`` draws the restricted Brodmann atlas in physical frames; ``ReviewAtlas`` adds the
desaturated review palette and EC labels (formerly ``review_qnp_hippocampus_stage3``);
``consolidate`` composes the
reviewed reference and its passengers (formerly ``qnp_hippocampus_stage2_qc``).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Patch

from qnp_mapping.hippocampus_job import STAINS
from qnp_mapping.hippocampus_preparation import image_plot, overlay, save_figure, write_json
from preprocess.qnp_hippocampus import COLORS
from qnp_mapping.hippocampus_atlas import label_palette
from qnp_mapping.hippocampus_rigid import apply, matrix, prepare_pair
from qnp_mapping.hippocampus_sections import loaded, section_inputs
from visualization.panels import APPEARANCE_COLORS, discs, mixtures, scale_bar
from qnp_mapping.hippocampus_native_fit import NativeFit, world
from section_mapping.regional_records import relative_affine
from section_mapping.alignment import Similarity2D
from visualization.style import ATLAS_COLORS, ATLAS_REVIEW_LABELS, HALO_COLORS, HALO_STYLES


class AtlasFigures:
    def __init__(self, job):
        self.job = job
        self.image = nib.load(job.atlas_cfg["brodmann"])
        self.values = np.asanyarray(self.image.dataobj)
        with open(job.atlas_cfg["terminology"], newline="") as handle:
            terms = {int(row["annotation_value"]): row for row in csv.DictReader(handle) if row["annotation_value"].isdigit()}
        self.codes = np.asarray([0, *sorted(job.codes)])
        self.palette = label_palette(terms, self.codes, job.ec)
        self.x = self.image.affine[0, 3] + .5 * np.arange(self.values.shape[0])
        self.z = self.image.affine[2, 3] + .5 * np.arange(self.values.shape[2])
        ix, _iy, iz = np.nonzero(job.restricted)
        self.local = (job.axes[0][ix.min()] - 3, job.axes[0][ix.max()] + 3,
                      job.axes[2][iz.min()] - 3, job.axes[2][iz.max()] + 3)

    def write_color_key(self):
        x0, x1, z0, z1 = self.local
        sx = (self.x >= x0) & (self.x <= x1)
        sz = (self.z >= z0) & (self.z <= z1)
        sy = [self.job.plane_index(y) for y in self.job.ys]
        local_codes = set(np.unique(self.values[np.ix_(sx, sy, sz)]))
        source_codes = set(np.unique(self.job.restricted)) - {0}
        with (self.job.qc / "brodmann_color_key.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["atlas_code", "anatomical_name", "color_hex", "in_local_crop", "in_registration_source"])
            for code, rgb in zip(self.codes, self.palette):
                writer.writerow([code, self.job.codes.get(code, "Background"), to_hex(rgb),
                                 code in local_codes, code in source_codes])

    def anatomy(self, ax, y, local):
        j = int(round((y - self.image.affine[1, 3]) / .5))
        row = self.values[:, j, :].T
        limits = (self.x[0] - .25, self.x[-1] + .25, self.z[0] - .25, self.z[-1] + .25)
        ax.imshow(self.palette[np.searchsorted(self.codes, row)], origin="lower", extent=limits, interpolation="nearest")
        ax.set(xlabel="MNI x · L− / R+ (mm)", ylabel="MNI z (mm)")
        if local:
            ax.set(xlim=self.local[:2], ylim=self.local[2:])
        scale_bar(ax, 5 if local else 20)

    def transported(self, ax, y, points, mass, halo_path):
        self.anatomy(ax, y, True)
        w, hue = mixtures(mass, APPEARANCE_COLORS)
        discs(ax, points[:, [0, 2]], w, hue, self.local, radius_scale=.24)
        if halo_path.exists():
            for name, rings in json.loads(halo_path.read_text()).items():
                for ring in rings:
                    xy = np.asarray(ring["xyz_mni"])[:, [0, 2]]
                    ax.plot(*xy.T, "--" if ring["negative_roa"] else "-",
                            color=COLORS[name.split("-")[0]], linewidth=.65)

    def pair(self, stain, folder):
        report = json.loads((folder / "fit.json").read_text())
        a = loaded(folder / "mappings.npz")
        y = report["y_mm"]
        identifier = self.job.crop_id(stain)
        _native, crop, rgb, historic = section_inputs(identifier, particles=self.job.particles)
        step = 3
        px = np.asarray(crop["pixel_size_mm_rc"]) * step
        rgb = rgb[::step, ::step]
        region = {str(n): m[::step, ::step] for n, m in zip(historic["annotation_names"], historic["annotation_masks"])}
        limits = (0, rgb.shape[1]*px[1], rgb.shape[0]*px[0], 0)
        labels = a["atlas_label_ids"]
        palette = self.palette[np.searchsorted(self.codes, labels)]
        weights0, color0 = mixtures(a["atlas_native_nu"], palette)
        weights1, color1 = mixtures(a["atlas_forward_nu"], palette)
        fig, ax = plt.subplots(3, 4, figsize=(17, 12), layout="constrained")
        fig.suptitle(f"{identifier} · {report['transform']} · candidate MNI y {y:g} mm")
        overlay(ax[0, 0], rgb, region, px)
        scale_bar(ax[0, 0])
        ax[0, 0].set_title("Native RGB and HALO boundaries")
        for plot, coords, mass, hue, text in ((ax[0, 1], "atlas_initial_qnp", weights0, color0, "Initial atlas→crop"),
                                               (ax[0, 2], "atlas_forward_qnp", weights1, color1, "Final atlas→crop")):
            image_plot(plot, rgb, px)
            discs(plot, a[coords], mass, hue, limits, radius_scale=.29)
            plot.set_title(text)
        hist_weight, hist_hue = mixtures(a["target_nu"], APPEARANCE_COLORS)
        discs(ax[0, 3], a["target_X_qnp"], hist_weight, hist_hue, limits)
        ax[0, 3].set_title("Joint section OD particles")
        self.anatomy(ax[1, 0], y, False)
        ax[1, 0].set_title("Contextual Brodmann coronal plane")
        for plot, key, title in ((ax[1, 1], "target_inverse_initial_MNI", "Initial crop→atlas"),
                                 (ax[1, 2], "target_inverse_MNI", "Final crop→atlas")):
            self.anatomy(plot, y, True)
            xy = a[key][:, [0, 2]]
            discs(plot, xy, hist_weight, hist_hue, self.local, radius_scale=.26)
            plot.set_title(title)
        self.anatomy(ax[1, 3], y, True)
        halo_path = folder / "mapped_halo.json"
        if halo_path.exists():
            start_pose = Similarity2D.from_dict(report["start_pose"])
            for name, rings in json.loads(halo_path.read_text()).items():
                for ring in rings:
                    mni = np.asarray(ring["xyz_mni"])
                    ax[1, 3].plot(mni[:, 0], mni[:, 2], "--" if ring["negative_roa"] else "-",
                                  color=COLORS[name.split("-")[0]], linewidth=.9)
                    initial = start_pose.section_to_moving(ring["xy_crop_mm"])
                    ax[1, 1].plot(*initial.T, "--" if ring["negative_roa"] else "-",
                                  color=COLORS[name.split("-")[0]], linewidth=.55, alpha=.8)
        ax[1, 3].set_title("Final inverse HALO" if halo_path.exists() else "Slide-local HALO unavailable")
        show = ax[2, 0].scatter(*a["atlas_forward_qnp"].T, c=a["support"], s=10, vmin=0, vmax=1, cmap="viridis")
        ax[2, 0].set(xlim=limits[:2], ylim=limits[2:], aspect="equal", title="Native relative support")
        fig.colorbar(show, ax=ax[2, 0], fraction=.05)
        pred_weight, pred_hue = mixtures(a["atlas_mapped_appearance"], APPEARANCE_COLORS)
        discs(ax[2, 1], a["atlas_forward_qnp"], pred_weight, pred_hue, limits)
        ax[2, 1].set_title("Learned atlas→OD distributions")
        table = a["feature_pi"]
        denom = table.sum(1, keepdims=True)
        table = table / np.where(denom > 0, denom, 1)
        ax[2, 2].imshow(table, cmap="magma", vmin=0, vmax=1, aspect="auto")
        ax[2, 2].set(xticks=range(4), xticklabels=["OD1", "OD2", "OD3", "OD4"], yticks=range(len(labels)),
                     yticklabels=labels, title="Row-normalized feature law")
        ax[2, 2].tick_params(axis="y", labelsize=6)
        g, jac = a["grid_source_plane"], a["grid_jacobian"]
        v = ax[2, 3].pcolormesh(g[..., 0], g[..., 1], jac, shading="nearest", cmap="coolwarm", vmin=.25, vmax=2.)
        if "diffeo" in report["transform"]:
            start = Similarity2D.from_dict(report["start_pose"])
            fitted = Similarity2D.from_dict(report["affine_summary_qnp_to_mni_plane"])
            plane_global = start.section_to_moving(fitted.moving_to_section(g.reshape(-1, 2))).reshape(g.shape)
            residual = a["grid_forward_plane"] - plane_global
            sl = np.s_[::4, ::4]
            ax[2, 3].quiver(*g[sl].reshape(-1, 2).T, *residual[sl].reshape(-1, 2).T, color="#191919",
                            angles="xy", scale_units="xy", scale=1, width=.003)
        ax[2, 3].set(aspect="equal", title="Jacobian and residual vectors")
        fig.colorbar(v, ax=ax[2, 3], fraction=.05)
        handles = [Patch(color=self.palette[np.searchsorted(self.codes, c)], label=f"{c} {self.job.codes[c]}")
                   for c in self.job.hip + [220, 638, 641, 643, 644, 645, 753, 756, 1829, 231] if c in self.job.codes]
        handles.extend(Patch(color=COLORS[name], label=f"HALO {name}")
                       for name in COLORS if f"{name}-{self.job.side}" in region)
        fig.legend(handles=handles, loc="outside lower center", ncol=5, fontsize=7, frameon=False)
        save_figure(fig, self.job.qc / stain / f"{folder.name}.png")


def fits(job, stain):
    paths = sorted((job.output / stain).glob("*/fit.json"))
    return [(p.parent, json.loads(p.read_text())) for p in paths]


def outline_poses(job):
    out = job.output / "outline_poses.json"
    if out.exists():
        return json.loads(out.read_text())
    if job.name == "H20.33.034_L":
        file = job.particles / "rigid_H20.33.034_L" / "pilot.json"
        raw = json.loads(file.read_text())["stains"]
        poses = {s: r["pose"] if s == "NEUN" else r["initial"]["pose"] for s, r in raw.items()}
        result = {"source": str(file), "stain_to_neun_crop_mm": poses}
    else:
        stem = lambda s: job.particles / "sections" / job.crop_id(s)
        scores, poses = {}, {"NEUN": np.eye(3).tolist()}
        for stain in STAINS[1:]:
            score, pose = prepare_pair(stem(stain), stem("NEUN"), "tissue", [2., 1., .5])
            scores[stain], poses[stain] = score, matrix(pose).tolist()
        result = {"source": "Stage 1 MTG outline procedure, extended to this hemisphere", "scores": scores,
                  "stain_to_neun_crop_mm": poses}
    write_json(out, result)
    return result


def consolidate(job, review, *, full_section=None, draw=True):
    decision = json.loads(review.read_text()) if isinstance(review, Path) else review or {}
    if not decision.get("reference"):
        write_json(job.output / "consolidation.json", {"status": "withheld", **decision})
        write_graph(job)
        return
    stain = decision["reference"]
    folder = job.output / stain / decision["directory"]
    if "scan_pose" in decision:
        fit = {"y_mm": decision["y_mm"]}
        inverter = Similarity2D.from_dict(decision["scan_pose"]).section_to_moving
        inverse_error = None
    else:
        fit = json.loads((folder / "fit.json").read_text())
        inverter = NativeFit(job).load_inverse(folder)
        samples = loaded(folder / "mappings.npz")
        reconstructed = world(inverter(samples["target_X_qnp"]), fit["y_mm"])
        inverse_error = float(np.linalg.norm(reconstructed - samples["target_inverse_MNI"], axis=1).max())
        if inverse_error > .001:
            raise RuntimeError(f"Saved inverse for {stain} differs from the fitted map by {inverse_error:g} mm")
    poses = outline_poses(job)["stain_to_neun_crop_mm"]
    dest = job.output / "reference_based"
    dest.mkdir(exist_ok=True)
    summaries = {}
    for passenger in getattr(job, "all_stains", STAINS):
        transform = relative_affine(poses[passenger], poses[stain])
        apply_map = lambda xy: inverter(apply(xy, transform))
        section = job.section(passenger) if full_section is None else full_section(passenger)
        xy = section["X"][:, :2]
        mapped = world(apply_map(xy), fit["y_mm"])
        np.savez_compressed(dest / f"{passenger}.npz", source_qnp_xy_mm=xy, mapped_mni_xyz_mm=mapped,
                            source_mass_mm2=section["nu"], crop_to_reference_crop_mm=transform)
        halo_landing = NativeFit.transport_halo_for(job, passenger, apply_map, fit["y_mm"], dest / passenger)
        independent = []
        for candidate, test in fits(job, passenger):
            samples = loaded(candidate / "mappings.npz")
            common_on_same_support = world(apply_map(samples["target_X_qnp"]), fit["y_mm"])
            shift = np.linalg.norm(np.average(samples["target_inverse_MNI"] - common_on_same_support, axis=0,
                                              weights=samples["target_nu"].sum(1)))
            independent.append({"directory": candidate.name, "y_mm": test["y_mm"], "centroid_distance_mm": float(shift),
                                "halo_landing": test["halo_landing"]})
        summaries[passenger] = {"matrix_3x3": transform.tolist(), "halo_landing": halo_landing,
                                "center_xyz_mm": np.average(mapped, axis=0, weights=section["w"]).tolist(),
                                "independent": independent}
    write_json(job.output / "consolidation.json", {"status": "reference_based", **decision, "reference_y_mm": fit["y_mm"],
               "reference_reload_max_error_mm": inverse_error,
               "reference_inverse_model": str(folder), "stains": summaries})
    if not draw:
        write_graph(job)
        return
    atlas = AtlasFigures(job)
    fig, axes = plt.subplots(2, 3, figsize=(13, 9), layout="constrained")
    fig.suptitle(f"{job.name} · reference-based multistain correspondence via {stain}, MNI y={fit['y_mm']:g} mm")
    for passenger, ax in zip(STAINS, axes.flat):
        a = loaded(dest / f"{passenger}.npz")
        atlas.transported(ax, fit["y_mm"], a["mapped_mni_xyz_mm"], a["source_mass_mm2"],
                          dest / passenger / "mapped_halo.json")
        ax.set_title(passenger)
    save_figure(fig, job.qc / "reference_based.png")
    figure, axes = plt.subplots(2, len(STAINS), figsize=(22, 8), layout="constrained")
    figure.suptitle(f"{job.name} · nearest independently fitted plane and common {stain} reference")
    for passenger, (top, bottom) in zip(STAINS, axes.T):
        candidate, record = min(fits(job, passenger),
                                key=lambda entry: (abs(entry[1]["y_mm"] - fit["y_mm"]),
                                                   entry[1]["scores"]["primary_end"]))
        a = loaded(candidate / "mappings.npz")
        atlas.transported(top, record["y_mm"], a["target_inverse_MNI"], a["target_nu"], candidate / "mapped_halo.json")
        top.set_title(f"{passenger} · {record['y_mm']:g} mm\n{candidate.name.split('_y')[0].replace('_', ' ')}")
        a = loaded(dest / f"{passenger}.npz")
        atlas.transported(bottom, fit["y_mm"], a["mapped_mni_xyz_mm"], a["source_mass_mm2"],
                          dest / passenger / "mapped_halo.json")
        bottom.set_title(f"{passenger} via {stain} · {fit['y_mm']:g} mm")
    save_figure(figure, job.qc / "reference_vs_independent.png")
    write_graph(job)


def write_graph(job):
    base = getattr(job, "input_graph", None)
    if base is None:
        base = json.loads((job.particles / "transform_graph.json").read_text())
    through = {k for k in base["nodes"] if job.donor in k and (k.endswith(f"_{job.side}") or k.startswith(("qnp_wsi_px:", "qnp_halo_px:")))}
    nodes = {k: v for k, v in base["nodes"].items() if k in through}
    nodes["mni_icbm2009b_symmetric"] = "AHRAv2 Brodmann, MNI RAS mm"
    edges = [e for e in base["edges"] if e["from"] in nodes and e["to"] in nodes]
    for stain in getattr(job, "all_stains", STAINS):
        local = f"qnp_crop_mm:{job.crop_id(stain)}"
        for folder, result in fits(job, stain):
            plane = f"brodmann_coronal_mni_y:{result['y_mm']:g}"
            if plane not in nodes:
                nodes[plane] = "MNI x,z mm at fixed y"
                edges.append({"from": plane, "to": "mni_icbm2009b_symmetric", "type": "coronal embedding",
                              "origin_mm": [0, result["y_mm"], 0], "u_axis": [1, 0, 0], "v_axis": [0, 0, 1]})
            edges.append({"from": local, "to": plane, "type": f"native xIV {result['transform']} inverse",
                          "status": "independent candidate", "fit": str(folder / "fit.json"),
                          "mapping_samples": str(folder / "mappings.npz")})
            edges.append({"from": plane, "to": local, "type": f"native xIV {result['transform']} forward",
                          "status": "independent candidate", "trajectory": str(folder / "trajectory.pt"),
                          "mapping_samples": str(folder / "mappings.npz")})
    conso = job.output / "consolidation.json"
    if conso.exists():
        data = json.loads(conso.read_text())
        reference_type = ("outline rigid composition and fixed-scale scan pose" if "scan_pose" in data
                          else "outline rigid composition and reference inverse flow")
        for stain, result in data.get("stains", {}).items():
            local = f"qnp_crop_mm:{job.crop_id(stain)}"
            edges.append({"from": local, "to": "mni_icbm2009b_symmetric", "status": "provisional reference based",
                          "type": reference_type, "reference": data["reference"],
                          "matrix_to_reference_crop_mm": result["matrix_3x3"], "record": str(conso)})
    write_json(job.output / "transform_graph.json", {"nodes": nodes, "edges": edges})


# --------------------------------------------------------------------------------------
# review atlas and matched-search profiles
# --------------------------------------------------------------------------------------



class ReviewAtlas(AtlasFigures):
    def __init__(self, job, depth=None):
        super().__init__(job)
        self.palette = .29 * self.palette + .71 * np.mean(self.palette, axis=1, keepdims=True)
        self.palette = .35 * self.palette + .65 * np.array([1., 1., 1.])
        for code, color in ATLAS_COLORS.items():
            if code in job.codes:
                self.palette[np.searchsorted(self.codes, code)] = to_rgb(color)
        if depth is None:
            from qnp_mapping.hippocampus_matched import ANCHORS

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
