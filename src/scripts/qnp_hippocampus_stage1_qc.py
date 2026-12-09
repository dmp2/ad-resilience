"""Stage 1 section and Brodmann QC with mass-scaled physical particle discs."""

from __future__ import annotations

import csv
import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import EllipseCollection, LineCollection
from matplotlib.colors import ListedColormap, to_rgb
from matplotlib.patches import Patch
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar
from PIL import Image
import yaml

from prepare_qnp_hippocampus import DERIVATIVES, image_plot, overlay, save_figure, write_json
from preprocess.qnp_hippocampus import COLORS, SUBFIELDS
from preprocess.qnp_particles import optical_density
from qnp_hippocampus_atlas import label_palette
from reconcile_qnp_hippocampus import OUTPUT, QC, SCALES

APPEARANCE_COLORS = np.array([to_rgb(c) for c in ("#435bb2", "#ea8b36", "#2e9569", "#b75292")])
ATLAS_CONFIG = "configs/qnp_hippocampus.yaml"


def discs(ax, X, w, color, extent, *, radius_scale=.40):
    """Match xmodmap.plot.plot2d: radius ∝ sqrt(area) in physical coordinates."""
    keep = w > 0
    diameter = 2 * radius_scale * np.sqrt(w[keep])
    collection = EllipseCollection(diameter, diameter, np.zeros_like(diameter), offsets=X[keep, :2],
                                   units="xy", offset_transform=ax.transData, facecolors=color[keep],
                                   edgecolors="none", alpha=.8, rasterized=True)
    ax.add_collection(collection)
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")


def mixtures(nu, colors):
    w = nu.sum(1)
    rgb = np.divide(nu @ colors, w[:, None], out=np.zeros((len(w), 3)), where=w[:, None] > 0)
    return w, np.clip(rgb, 0., 1.)


def scale_bar(ax, mm=2):
    ax.add_artist(AnchoredSizeBar(ax.transData, mm, f"{mm:g} mm", "lower right", pad=.3,
                                  color="#262626", frameon=True, size_vertical=.045))


def loaded(path):
    with np.load(path) as data:
        return dict(data)


def section_inputs(identifier, *, particles=OUTPUT):
    product = particles / "sections" / identifier
    native = loaded(product / "native_features.npz")
    crop = json.loads(str(native["source_crop_manifest"]))
    with Image.open(str(native["source_crop"])) as image:
        rgb = np.asarray(image)
    historic = loaded(str(native["source_crop"]).removesuffix(".png") + "_maps.npz")
    return native, crop, rgb, historic


def show_cluster(ax, labels, px):
    image_plot(ax, labels, px, cmap=ListedColormap(np.vstack([[1, 1, 1], APPEARANCE_COLORS])),
               vmin=-.5, vmax=len(APPEARANCE_COLORS) + .5, interpolation="nearest")


def plot_measure(ax, archive, colors, limits, initial=False):
    points, nu = (archive["X_initial"], archive["nu_initial"]) if initial else (archive["X"], archive["nu"])
    w, rgb = mixtures(nu, colors)
    discs(ax, points, w, rgb, limits)


def feature_channels(identifier, family, product, limits, colors, names):
    active = np.flatnonzero(loaded(product / family / "joint_1mm.npz")["nu"].sum(0) > 0)
    fig, axes = plt.subplots(len(SCALES), len(active), figsize=(2.45 * len(active), 8.1),
                             layout="constrained", squeeze=False)
    fig.suptitle(f"{identifier} · {family} conditional features\nDisc area is tissue or annotated area; color strength is feature fraction")
    for row, h in zip(axes, SCALES):
        a = loaded(product / family / f"joint_{h:g}mm.npz")
        for ax, k in zip(row, active):
            fraction = a["p"][:, k, None]
            color = 1. - (1 - colors[k]) * fraction
            discs(ax, a["X"], a["w"], color, limits)
            ax.set_title(f"{names[k]} · {h:g} mm", fontsize=9)
            ax.tick_params(labelsize=7)
    save_figure(fig, QC / "sections" / f"{identifier}_{family}_channels.png")


def section_qc(identifier):
    product = OUTPUT / "sections" / identifier
    native, crop, rgb, historic = section_inputs(identifier)
    px = np.asarray(crop["pixel_size_mm_rc"])
    step = max(1, rgb.shape[1] // 700)
    pp = px * step
    xyz = (0, rgb.shape[1] * px[1], rgb.shape[0] * px[0], 0)
    audit_path = OUTPUT / "compression_audit.json"
    audit = json.loads(audit_path.read_text()).get(identifier, {}) if audit_path.exists() else {}
    fig, axes = plt.subplots(4, 5, figsize=(17, 12), layout="constrained")
    fig.suptitle(f"{identifier} · native crop coordinates in mm")
    sampled = rgb[::step, ::step]
    image_plot(axes[0, 0], sampled, pp)
    od, _ = optical_density(sampled, background_rgb=native["background_rgb"])
    mask = native["tissue"][::step, ::step]
    maximum = max(float(np.quantile(od[mask], .995)), 1e-6)
    od_view = np.clip(od / maximum, 0., 1.)
    od_view[~mask] = 1.
    image_plot(axes[0, 1], od_view, pp)
    show_cluster(axes[0, 2], native["appearance_labels"][::step, ::step], pp)
    image_plot(axes[0, 3], np.ma.masked_where(~mask, historic["p_wm"][::step, ::step]), pp,
               cmap="coolwarm", vmin=0, vmax=1)
    annotations = {n: m[::step, ::step] for n, m in zip(historic["annotation_names"], historic["annotation_masks"])}
    overlay(axes[0, 4], sampled, annotations, pp)
    titles = ("Original RGB", "RGB optical density", "One-hot OD clusters", "Historical red-OD appearance index",
              "Slide-local HALO outlines" if annotations else "H&E-LFB · HALO unavailable")
    for ax, title in zip(axes[0], titles):
        ax.set_title(title, fontsize=9)
        ax.set(xlim=xyz[:2], ylim=xyz[2:])
    scale_bar(axes[0, 0])
    hue = np.array([to_rgb(COLORS[name]) for name in SUBFIELDS])
    for row, h in zip(axes[1:], SCALES):
        a = loaded(product / "appearance" / f"joint_{h:g}mm.npz")
        meta = json.loads(str(a["metadata_json"]))
        plot_measure(row[0], a, APPEARANCE_COLORS, xyz, initial=True)
        plot_measure(row[1], a, APPEARANCE_COLORS, xyz)
        # Lines start at grid initialization and end at the optimized disc centers.
        row[2].add_collection(LineCollection(np.stack([a["X_initial"][:, :2], a["X"][:, :2]], axis=1),
                                             colors="#314460", linewidths=.35))
        row[2].set(xlim=xyz[:2], ylim=xyz[2:], aspect="equal")
        initial, final = meta["objective_history"][0], meta["objective_history"][-1]
        verified = audit.get("appearance", {}).get(f"{h:g}")
        if verified:
            initial, final = verified["start_iv_squared"], verified["end_iv_squared"]
        reference_mass, final_mass = map(np.asarray, (meta["reference_feature_mass_mm2"], meta["final_feature_mass_mm2"]))
        drift = np.divide(final_mass - reference_mass, reference_mass, out=np.zeros_like(final_mass), where=reference_mass > 0)
        row[3].axis("off")
        row[3].text(.06, .65, f"{meta['particles']} particles\nIV² {initial:.2g} → {final:.2g}\n"
                    f"Area Δ {100 * ((final_mass.sum() / reference_mass.sum()) - 1):+.3f}%\n"
                    f"Class Δ max {100 * np.max(np.abs(drift)):.2f}%\nMaximum move {meta['max_displacement_mm']:.2f} mm",
                    transform=row[3].transAxes, va="center", fontsize=9)
        halo_path = product / "halo" / f"joint_{h:g}mm.npz"
        if halo_path.exists():
            plot_measure(row[4], loaded(halo_path), hue, xyz)
        else:
            row[4].axis("off")
        for ax, title in zip(row, ("Grid initialization", "Joint OD mixture", "Displacement", "OD accounting", "Joint HALO mixture")):
            ax.set_title(f"{h:g} mm · {title}", fontsize=9)
    handles = [Patch(color=color, label=f"OD cluster {i}") for i, color in enumerate(APPEARANCE_COLORS, 1)]
    handles.extend(Patch(color=COLORS[label], label=label) for label in SUBFIELDS if f"{label}-{crop['hemisphere']}" in annotations)
    fig.legend(handles=handles, loc="outside lower center", ncol=6, frameon=False)
    save_figure(fig, QC / "sections" / f"{identifier}.png")
    feature_channels(identifier, "appearance", product, xyz, APPEARANCE_COLORS, [f"OD {i}" for i in range(1, 5)])
    if (product / "halo").exists():
        feature_channels(identifier, "halo", product, xyz, hue, SUBFIELDS)


def brodmann_qc():
    with open(ATLAS_CONFIG) as stream:
        config = yaml.safe_load(stream)["atlas"]
    with open(config["terminology"]) as stream:
        terms = {int(row["annotation_value"]): row for row in csv.DictReader(stream) if row["annotation_value"].isdigit()}
    paths = sorted((DERIVATIVES / "atlas" / "brodmann").glob("coronal_*.npz"), reverse=True)
    planes = [loaded(p) for p in paths]
    codes = np.unique(np.concatenate([p["roi_plane_labels"].ravel() for p in planes]))
    colors = label_palette(terms, codes, config["entorhinal_codes"])
    fig, axes = plt.subplots(len(planes), 4, figsize=(15, 13), layout="constrained")
    fig.suptitle("AHRAv2 Brodmann · anterior to posterior · MNI RAS mm · illustrative planes")
    for row, plane, path in zip(axes, planes, paths):
        grid = plane["roi_plane_labels"]
        x, z = plane["roi_x_mm"], plane["roi_z_mm"]
        limits = (x[0] - .25, x[-1] + .25, z[0] - .25, z[-1] + .25)
        row[0].imshow(colors[np.searchsorted(codes, grid)], origin="lower", extent=limits, interpolation="nearest")
        row[0].set_title(f"y = {float(plane['y_mm']):g} mm · full local labels")
        scale_bar(row[0], 10)
        all_codes = plane["atlas_label_ids"]
        all_palette = label_palette(terms, all_codes, config["entorhinal_codes"])
        for ax, scale in zip(row[1:], SCALES):
            a = loaded(OUTPUT / "brodmann" / path.stem / f"joint_{scale:g}mm.npz")
            plot_measure(ax, a, all_palette, limits)
            ax.set_title(f"{scale:g} mm · " + ("native optimum" if json.loads(str(a['metadata_json']))['status'] == 'exact_native_solution' else "joint"))
        for ax in row:
            ax.set(xlabel="x · L− / R+", ylabel="z")
    save_figure(fig, QC / "brodmann_coronal_sequence.png")
    entries = [{"code": int(code), "name": terms.get(int(code), {}).get("name", f"Unmapped code {code}"),
                "abbreviation": terms.get(int(code), {}).get("abbreviation"), "rgb": color.tolist(),
                "planes_y_mm": [float(p["y_mm"]) for p in planes if np.any(p["roi_plane_labels"] == code)]}
               for code, color in zip(codes, colors) if code]
    write_json(QC / "brodmann_coronal_labels.json", entries)
    f, a = plt.subplots(figsize=(19, max(4, .31 * (len(entries) // 3 + 1))), layout="constrained")
    a.axis("off")
    a.legend(handles=[Patch(color=e["rgb"], label=f"{e['code']}  {e['name']}") for e in entries], ncol=3,
             loc="center", frameon=False, fontsize=9)
    save_figure(f, QC / "brodmann_legend.png")
    return planes, codes, colors


def comparison(planes, codes, colors):
    examples = sorted((OUTPUT / "sections").glob("*-NEUN_[LR]"))
    fig, axes = plt.subplots(len(examples), 4, figsize=(13, 3.4 * len(examples)), layout="constrained", squeeze=False)
    fig.suptitle("Native NeuN, section-local OD features and positive HALO annotations")
    for row, product in zip(axes, examples):
        native, crop, rgb, historic = section_inputs(product.name)
        px = np.asarray(crop["pixel_size_mm_rc"])
        limits = (0, rgb.shape[1] * px[1], rgb.shape[0] * px[0], 0)
        step = 3
        image_plot(row[0], rgb[::step, ::step], px * step)
        scale_bar(row[0])
        show_cluster(row[1], native["appearance_labels"][::step, ::step], px * step)
        plot_measure(row[2], loaded(product / "appearance" / "joint_0.25mm.npz"), APPEARANCE_COLORS, limits)
        overlay(row[3], rgb[::step, ::step], {n: m[::step, ::step] for n, m in
                zip(historic["annotation_names"], historic["annotation_masks"])}, px * step)
        for ax, title in zip(row, (product.name, "One-hot RGB OD", "Joint 0.25 mm", "HALO subfields")):
            ax.set_title(title)
            ax.set(xlim=limits[:2], ylim=limits[2:])
    save_figure(fig, QC / "qnp_comparison.png")

    fig = plt.figure(figsize=(16, 12), layout="constrained")
    qnp_grid, atlas_grid = fig.subfigures(2, 1, height_ratios=(2, 1))
    qnp_grid.suptitle("QNP NeuN · native sections · independent physical coordinates")
    for product, axes in zip(examples, qnp_grid.subplots(2, 4).T):
        native, crop, rgb, historic = section_inputs(product.name)
        px = np.asarray(crop["pixel_size_mm_rc"])
        overlay(axes[0], rgb[::3, ::3], {name: m[::3, ::3] for name, m in
                zip(historic["annotation_names"], historic["annotation_masks"])}, px * 3)
        axes[0].set_title(product.name)
        scale_bar(axes[0])
        limits = (*axes[0].get_xlim(), *axes[0].get_ylim())
        plot_measure(axes[1], loaded(product / "appearance" / "joint_0.25mm.npz"), APPEARANCE_COLORS, limits)
        axes[1].set_title("Joint RGB OD · 0.25 mm")
    atlas_grid.suptitle("Illustrative Brodmann coronal candidates · anterior to posterior · common label key")
    for ax, plane in zip(atlas_grid.subplots(1, len(planes)), planes):
        x, z = plane["roi_x_mm"], plane["roi_z_mm"]
        ax.imshow(colors[np.searchsorted(codes, plane["roi_plane_labels"])], origin="lower",
                  extent=[x[0] - .25, x[-1] + .25, z[0] - .25, z[-1] + .25], interpolation="nearest")
        ax.set(title=f"MNI y = {float(plane['y_mm']):g} mm", xlabel="x · L− / R+", ylabel="z (mm)")
        scale_bar(ax, 10)
    save_figure(fig, QC / "qnp_brodmann_comparison.png")

    fig, rows = plt.subplots(len(examples), 5, figsize=(16, 3.1 * len(examples)), layout="constrained")
    fig.suptitle("H&E-LFB evidence and NeuN cytoarchitecture · independent physical sections")
    for product, row in zip(examples, rows):
        native, crop, rgb, historic = section_inputs(product.name)
        px = np.asarray(crop["pixel_size_mm_rc"]) * 3
        annotations = {n: m[::3, ::3] for n, m in zip(historic["annotation_names"], historic["annotation_masks"])}
        overlay(row[0], rgb[::3, ::3], annotations, px)
        show_cluster(row[1], native["appearance_labels"][::3, ::3], px)
        image_plot(row[2], np.ma.masked_where(~native["tissue"][::3, ::3], historic["p_wm"][::3, ::3]), px,
                   cmap="coolwarm", vmin=0., vmax=1.)
        other, other_crop, lfb, _ = section_inputs(product.name.replace("-NEUN_", "-LFB_"))
        lfb_px = np.asarray(other_crop["pixel_size_mm_rc"]) * 3
        image_plot(row[3], lfb[::3, ::3], lfb_px)
        show_cluster(row[4], other["appearance_labels"][::3, ::3], lfb_px)
        for ax, label in zip(row, (product.name, "NeuN RGB OD clusters", "Historical red-OD appearance index",
                                   "H&E-LFB RGB · separate cut", "H&E-LFB RGB OD clusters")):
            ax.set_title(label, fontsize=9)
    save_figure(fig, QC / "anatomy_review.png")


def render(subset):
    for product in sorted((OUTPUT / "sections").iterdir()):
        if (not subset or product.name in subset) and (product / "appearance" / "joint_0.25mm.npz").exists():
            section_qc(product.name)
    if not subset:
        comparison(*brodmann_qc())
