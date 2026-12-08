"""NeuN-anchored Stage 1 rigid pilot, using the MTG search and native xIV feature law."""

from __future__ import annotations

import contextlib
import json

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage as ndi
import torch

from config_setup.project_config import load_config
from prepare_qnp_hippocampus import image_plot, save_figure, write_json
from preprocess.qnp_hippocampus import COLORS, SUBFIELDS
from preprocess.xmodmap_compat import load_xmodmap
from qnp_hippocampus_stage1_qc import APPEARANCE_COLORS, discs, loaded, mixtures, section_inputs
from reconcile_qnp_hippocampus import OUTPUT, PILOT_PREFIX, QC, REFERENCE_MM, indexed_reference, joint
from scripts.framework_script_AtlasToSectionCrossModalBoundary import build_model, run_stages
from section_mapping.alignment import FootprintScorer, refine, search, similarity_lsq

STAINS = ("NEUN", "ASYN", "AT", "GFAP", "I6", "LFB")
FIT_LABELS = [i for i, label in enumerate(SUBFIELDS) if label not in ("CA2", "DG")]


def matrix(pose):
    affine = np.eye(3)
    affine[:2, :2] = np.linalg.inv(pose.matrix)
    affine[:2, 2] = pose.tau
    return affine


def apply(points, affine):
    return points[:, :2] @ affine[:2, :2].T + affine[:2, 2]


def prepare_pair(source, target, mode, sigmas, flip=None):
    def inputs(product, size):
        data = loaded(product / ("halo_fit" if mode == "halo" else "appearance") / f"joint_{size:g}mm.npz")
        features = data["nu"][:, FIT_LABELS] if mode == "halo" else data["w"][:, None]
        keep = features.sum(axis=1) > 0
        return data["X"][keep, :2], features[keep]

    p, mu = inputs(source, 1.)
    x, nu = inputs(target, 1.)
    pf, muf = inputs(source, .5)
    xf, nuf = inputs(target, .5)
    active = (nuf.sum(axis=0) * muf.sum(axis=0)) > 0
    coarse = FootprintScorer(x, nu[:, active], sigmas)
    fine = FootprintScorer(xf, nuf[:, active], sigmas)
    candidates = search(coarse, p, mu[:, active], thetas=np.arange(0, 360, 10.), scales=[1.],
                        flips=[False, True] if flip is None else [flip], scale_bounds=(1., 1.),
                        h=.5, blur_mm=1., refine_top=4)
    return refine(fine, pf, muf[:, active], candidates[0][1], (1., 1.), max_evals=200)


def warped(image, moving_px, target_px, shape, affine, *, order=0, cval=0):
    if image.ndim == 3:
        return np.stack([warped(image[..., c], moving_px, target_px, shape, affine, order=order, cval=cval)
                         for c in range(image.shape[-1])], axis=-1)
    to_xy = np.eye(3)
    to_xy[:2, :2] = [[0, target_px[1]], [target_px[0], 0]]
    from_xy = np.eye(3)
    from_xy[:2, :2] = [[0, 1. / moving_px[0]], [1. / moving_px[1], 0]]
    backward = from_xy @ np.linalg.inv(affine) @ to_xy
    return ndi.affine_transform(image, backward[:2, :2], offset=backward[:2, 2], output_shape=shape,
                                order=order, cval=cval)


def anatomical_metrics(moving, fixed, moving_px, fixed_px, pose):
    # Keep approximate 32-um sampling for the independent QC only.
    step = 4
    target = fixed["tissue"][::step, ::step]
    mp, fp = np.asarray(moving_px) * step, np.asarray(fixed_px) * step
    incoming = warped(moving["tissue"][::step, ::step], mp, fp, target.shape, pose)
    target_labels = fixed["halo_labels"][::step, ::step]
    source_labels = warped(moving["halo_labels"][::step, ::step], mp, fp, target.shape, pose)
    area = float(np.prod(fp))
    dice = lambda a, b: float(2 * (a & b).sum() / (a.sum() + b.sum())) if a.any() and b.any() else None
    comparable = (target_labels > 0) & (source_labels > 0)
    return {"tissue_dice": dice(target, incoming), "target_tissue_unmatched_mm2": float((target & ~incoming).sum() * area),
            "moving_visible_unmatched_mm2": float((incoming & ~target).sum() * area),
            "joint_positive_halo_support_mm2": float(comparable.sum() * area),
            "halo_dice": {name: dice(target_labels == i, source_labels == i) for i, name in enumerate(SUBFIELDS, 1)}}


def halo_training_measure(product, native, px, device):
    selected = [k + 1 for k in FIT_LABELS]
    labels = np.where(np.isin(native["halo_labels"], selected), native["halo_labels"], 0)
    X, nu, pitch = indexed_reference(labels, px, len(SUBFIELDS), REFERENCE_MM)
    joint(X, nu, product / "halo_fit", {
        "feature_names": SUBFIELDS, "native_particles": int((labels > 0).sum()), "reference_mm_rc": pitch,
        "withheld_before_compression": ["DG", "CA2"], "coordinate_space": "native crop XY mm",
    }, device, scales=(1., .5))


def fitted_native(api, source, target, affine, model, folder, device):
    S, T = source["X"][:, :2], target["X"][:, :2]
    centered = T.mean(axis=0)
    start = apply(S, affine)
    inputs = {"S": start - centered, "T": T - centered, "nu_S": source["nu"], "nu_T": target["nu"],
              "mode": "classes", "source_names": source["feature_names"], "target_names": target["feature_names"]}
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "optimizer.log").open("w") as log, contextlib.redirect_stdout(log):
        built = build_model(api, inputs, model, "r000_f0", device, torch.float32)
        stage = run_stages(api, built, [{"transform": "rigid", "steps": 30}], folder)[0]
        optimized = stage["optimized"]
        with torch.enable_grad():
            final_components = stage["loss"].loss(**optimized)
        D = api.resize_data(stage["shot"][2].detach(), built["s"], built["m"]).cpu().numpy() + centered
        pi = optimized["pi_ST"].detach().square().cpu().numpy()
        initial_pi = built["pi_init"].detach().cpu().numpy()
        residual = similarity_lsq(start, D, source["w"])
    if abs(residual["scale"] - 1) > 1e-4 or residual["residual_mm"]["max"] > .002:
        raise RuntimeError(f"Unexpected nonrigid component in native rigid fit {residual}")
    correction = np.eye(3)
    correction[:2, :2] = residual["R"]
    correction[:2, 2] = residual["b"]
    report = {"pose": (correction @ affine).tolist(), "initial_pose": affine.tolist(),
              "pi_initial": initial_pi.tolist(), "pi_final": pi.tolist(), "stop": stage["stop_reason"],
              "accepted_steps": len(stage["loss"].logs["steps"]), "components_order": ["H", "varifold", "pi_KL", "support_regularizer"],
              "initial_components": [float(v) for v in stage["loss"].log[0]],
              "final_components": [float(v.detach()) for v in final_components],
              "rigid_residual_mm": residual["residual_mm"], "native_rigid_increment_deg": residual["rotation_deg"]}
    return report


def plot_pair(stain, mov, ref, source, target, report):
    fig, axes = plt.subplots(3, 4, figsize=(15, 11), layout="constrained")
    fig.suptitle(f"H20.33.034-L · {stain} → NeuN · native crop coordinates (mm)")
    moving, m_crop, m_rgb, _ = mov
    fixed, f_crop, f_rgb, _ = ref
    mp = np.asarray(m_crop["pixel_size_mm_rc"]) * 3
    fp = np.asarray(f_crop["pixel_size_mm_rc"]) * 3
    step = 3
    target_tissue = fixed["tissue"][::step, ::step]
    target_halo = fixed["halo_labels"][::step, ::step]
    shape = target_tissue.shape
    limits = (0, shape[1] * fp[1], shape[0] * fp[0], 0)
    for row, name, solution in zip(axes, ("Outline initialization", "Joint OD rigid", "HALO-only diagnostic"),
                                   (report["initial"], report["appearance"], report.get("halo_only"))):
        if solution is None:
            for ax in row:
                ax.axis("off")
            row[0].text(.3, .5, "LFB has no HALO vectors", transform=row[0].transAxes)
            continue
        pose = np.asarray(solution["pose"])
        rgb = warped(m_rgb[::step, ::step], mp, fp, shape, pose, order=1, cval=255)
        image_plot(row[0], rgb, fp)
        image_plot(row[1], f_rgb[::step, ::step], fp)
        moved_mask = warped(moving["tissue"][::step, ::step], mp, fp, shape, pose)
        x, y = np.arange(shape[1]) * fp[1], np.arange(shape[0]) * fp[0]
        for ax in row[:2]:
            ax.contour(x, y, target_tissue, [.5], colors="cyan", linewidths=.6)
            ax.contour(x, y, moved_mask, [.5], colors="darkorange", linewidths=.6)
        row[0].set_title(name + " · moving RGB")
        row[1].set_title("NeuN RGB · cyan fixed / orange moving")
        row[2].set_title("Appearance · mapped into the NeuN feature law")
        law = np.asarray(solution.get("pi_final", report["appearance"]["pi_final"]))
        w, color = mixtures(target["nu"], APPEARANCE_COLORS)
        discs(row[2], target["X"], w, color, limits, radius_scale=.21)
        w, color = mixtures(source["nu"] @ law, APPEARANCE_COLORS)
        discs(row[2], apply(source["X"], pose), w, color, limits, radius_scale=.42)
        row[3].set_title("HALO · solid fixed / dashed moving")
        moved_halo = warped(moving["halo_labels"][::step, ::step], mp, fp, shape, pose)
        for i, label in enumerate(SUBFIELDS, 1):
            for a, style in ((target_halo, "solid"), (moved_halo, "dashed")):
                if np.any(a == i):
                    row[3].contour(x, y, a == i, [.5], colors=COLORS[label], linewidths=1.3 if label in {"DG", "CA2"} else .65,
                                   linestyles=style)
        for ax in row:
            ax.set(xlim=limits[:2], ylim=limits[2:], aspect="equal")
    save_figure(fig, QC / "rigid" / f"{stain}_to_NEUN.png")


def pilot(device):
    config = load_config("configs/project_config.yaml")
    model = config["registrations"]["ahrav2_tissue_plane_to_qnp_H20.33.034_MTG_A"]["model"]
    api = load_xmodmap(config)
    actual_device = torch.device(device)
    sigmas = model["score_sigmas_mm"]
    directory = OUTPUT / "rigid_H20.33.034_L"
    reference_id = PILOT_PREFIX + "NEUN_L"
    target_dir = OUTPUT / "sections" / reference_id
    target = loaded(target_dir / "appearance" / "joint_0.5mm.npz")
    reference = section_inputs(reference_id)
    halo_training_measure(target_dir, reference[0], reference[1]["pixel_size_mm_rc"], device)
    records = {"reference": reference_id, "model": model, "fitted_transform": "rigid", "stains": {"NEUN": {"pose": np.eye(3).tolist()}}}
    for stain in STAINS[1:]:
        name = PILOT_PREFIX + stain + "_L"
        product = OUTPUT / "sections" / name
        destination = directory / stain
        destination.mkdir(parents=True, exist_ok=True)
        moving = section_inputs(name)
        src = loaded(product / "appearance" / "joint_0.5mm.npz")
        a, b = moving[1]["pixel_size_mm_rc"], reference[1]["pixel_size_mm_rc"]
        metric = lambda pose: anatomical_metrics(moving[0], reference[0], a, b, pose)
        report_path = destination / "report.json"
        if report_path.exists():
            report = json.loads(report_path.read_text())
        else:
            ranked = [prepare_pair(product, target_dir, "tissue", sigmas, flip=flip) for flip in (False, True)]
            start_score, start_pose = min(ranked, key=lambda r: r[0])
            init = matrix(start_pose)
            appearance = fitted_native(api, src, target, init, model, destination, actual_device)
            fitted = np.asarray(appearance["pose"])
            appearance["flipped"] = bool(np.linalg.det(fitted[:2, :2]) < 0.)
            appearance["moving_to_NeuN_angle_deg"] = float(np.degrees(np.arctan2(fitted[1, 0], fitted[0, 0])))
            appearance["translation_mm"] = fitted[:2, 2].tolist()
            appearance["metrics"] = metric(fitted)
            common = FootprintScorer(target["X"], target["nu"], sigmas)
            appearance["common_mapped_score"] = common.score(apply(src["X"], fitted), src["nu"] @ np.asarray(appearance["pi_final"]))
            report = {"initial": {"pose": init.tolist(), "tissue_score": start_score, "metrics": metric(init)},
                      "opposite_hand_tissue_score": max(ranked, key=lambda r: r[0])[0], "appearance": appearance,
                      "held_out_halo_labels": ["CA2", "DG"], "halo_only": None}
        if (product / "halo").exists() and not report.get("halo_withheld_before_compression"):
            halo_training_measure(product, moving[0], a, device)
            score, pose = prepare_pair(product, target_dir, "halo", sigmas)
            report["halo_only"] = {"score": score, "pose": matrix(pose).tolist(), "metrics": metric(matrix(pose))}
            report["halo_withheld_before_compression"] = True
        plot_pair(stain, moving, reference, src, target, report)
        write_json(report_path, report)
        records["stains"][stain] = report
        print(f"{stain}: tissue Dice {report['initial']['metrics']['tissue_dice']:.3f} → "
              f"{report['appearance']['metrics']['tissue_dice']:.3f}", flush=True)
    write_json(directory / "pilot.json", records)
