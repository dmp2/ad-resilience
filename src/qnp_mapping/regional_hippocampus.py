"""Hippocampal adapter of ``map_qnp_region.py`` into AHRAv2: preparation, matched-support
localization, native fits, composition and QC (formerly ``qnp_regional_hippocampus.py``).
"""

import json
from pathlib import Path

import numpy as np
import yaml

from config_setup.project_config import resolve_path
from qnp_mapping.hippocampus_job import MappingJob
from qnp_mapping.hippocampus_matched import MatchedJob, read, scan
from qnp_mapping.hippocampus_atlas import atlas_inputs
from qnp_mapping.hippocampus_rigid import anatomical_metrics, matrix, prepare_pair
from qnp_mapping.hippocampus_review import AtlasFigures, consolidate, fits
from qnp_mapping.hippocampus_sections import loaded, section_inputs
from qnp_mapping.hippocampus_native_fit import NativeFit
from section_mapping.alignment import Similarity2D
from section_mapping.regional_records import file_sha256, similarity_candidate, write_json


def alignment(specimen, run):
    ref = specimen["alignment_reference"]
    slides = specimen["slides"]
    ref_id = crop_id(specimen, ref)
    section_root = run / "particles" / "sections"
    poses = {ref: np.eye(3).tolist()}
    scores = {}
    edges = []
    for stain in slides:
        if stain != ref:
            score, pose = prepare_pair(section_root / crop_id(specimen, stain), section_root / ref_id,
                                       "tissue", [2., 1., .5])
            scores[stain] = float(score)
            poses[stain] = matrix(pose).tolist()
        edges.append({"from": f"qnp_crop_mm:{crop_id(specimen, stain)}",
                      "to": f"qnp_crop_mm:{ref_id}", "units": "mm", "matrix_xy": poses[stain]})
    fixed, fixed_crop = section_inputs(ref_id, particles=run / "particles")[:2]
    checks = {}
    for stain in slides:
        if stain != ref:
            moving, crop = section_inputs(crop_id(specimen, stain), particles=run / "particles")[:2]
            checks[stain] = anatomical_metrics(moving, fixed, crop["pixel_size_mm_rc"], fixed_crop["pixel_size_mm_rc"],
                                               np.asarray(poses[stain]))
    result = {"reference_stain": ref, "stain_to_reference_crop_mm": poses, "scores": scores, "edges": edges,
              "independent_checks": {**checks, "note": "tissue and HALO subfield Dice at the pose (32 um sampling); "
                                                       "the pose search sees tissue only"}}
    write_json(run / "alignment" / "outline_poses.json", result)
    plot_alignment(specimen, run, poses)


def plot_alignment(specimen, run, poses):
    import matplotlib.pyplot as plt
    from qnp_mapping.hippocampus_preparation import image_plot, save_figure
    from visualization.panels import scale_bar

    reference = crop_id(specimen, specimen["alignment_reference"])
    _, crop, rgb, _ = section_inputs(reference, particles=run / "particles")
    px = np.asarray(crop["pixel_size_mm_rc"])
    fig, ax = plt.subplots(figsize=(7, 7), layout="constrained")
    image_plot(ax, rgb[::4, ::4], px * 4)
    for color_index, (stain, affine) in enumerate(poses.items()):
        data, meta, _, _ = section_inputs(crop_id(specimen, stain), particles=run / "particles")
        dy, dx = np.asarray(meta["pixel_size_mm_rc"]) * 4
        mask = data["tissue"][::4, ::4]
        paths = ax.contour(np.arange(mask.shape[1]) * dx, np.arange(mask.shape[0]) * dy,
                           mask, [.5], colors="none")
        first = True
        for xy in paths.allsegs[0]:
            if not len(xy):
                continue
            transform = np.asarray(affine)
            mapped = xy @ transform[:2, :2].T + transform[:2, 2]
            ax.plot(*mapped.T, linewidth=.8, label=stain if first else None, color=f"C{color_index}")
            first = False
        paths.remove()
    ax.legend()
    ax.set_title(f"Native outlines in the {specimen['alignment_reference']} crop frame")
    scale_bar(ax)
    save_figure(fig, run / "qc" / "alignment.png")


def crop_id(specimen, stain):
    return f"{specimen['slides'][stain]}_{specimen['hemisphere']}"


def job_for(config, specimen, run):
    fitting_support = specimen["fitting_support"]
    if fitting_support not in {"formation", "formation_and_ec"}:
        raise ValueError("Use formation or formation_and_ec as hippocampal fitting support")
    if specimen["display_context"] != "full_brodmann":
        raise ValueError("Current hippocampal QC requires the full_brodmann display context")
    atlas_root, atlas_cfg = atlas_inputs(config, specimen, run)
    settings = yaml.safe_load(resolve_path(config, specimen["fitting_config"]).read_text())
    if specimen.get("model_from_registration"):
        settings["model_from_registration"] = specimen["model_from_registration"]
    outline_path = run / "alignment" / "outline_poses.json"
    outlines = read(outline_path)
    routine = {"stains": specimen["localization_stains"], "all_stains": tuple(specimen["slides"]),
               "outlines": {"stain_to_neun_crop_mm": outlines["stain_to_reference_crop_mm"]},
               "device": specimen["device"]}
    job = MatchedJob(specimen["donor"], specimen["hemisphere"], routine=routine, config=config,
                     derivatives=run / "crops", particles=run / "particles", output_root=run / "localization",
                     qc_root=run / "qc", settings=settings, atlas_cfg=atlas_cfg, atlas_root=atlas_root,
                     context=fitting_support == "formation_and_ec", slide_stems=specimen["slides"])
    atlas_paths = [atlas_root / "brodmann" / n for n in ("canonical_labels.nii.gz", "manifest.json")]
    source_paths = [run / "crops" / "section_manifest.json", outline_path, *atlas_paths,
                    Path(atlas_cfg["brodmann"]), Path(atlas_cfg["terminology"])]
    for stain in job.stains:
        products = job.particles / "sections" / job.crop_id(stain) / "halo"
        source_paths.extend(products / f"joint_{scale:g}mm.npz" for scale in (1., .5))
    job.provenance = {str(path): file_sha256(path) for path in source_paths}
    record_path = job.output / "inputs.json"
    record = {"acquisition": str(source_paths[0]), "sha256": job.provenance,
              "atlas": {"space": "AHRAv2 MNI RAS mm", "spacing_mm": job.spacing},
              "fitting_atlas_codes": job.selected, "display_context": specimen["display_context"]}
    if record_path.is_file() and read(record_path) != record:
        raise ValueError("Localization inputs changed. Use a fresh run directory.")
    write_json(record_path, record)
    return job


def reviewed_pose(job, review):
    stain, mode, y = review["stain"], review["mode"], float(review["y_mm"])
    if stain not in job.stains:
        raise ValueError(f"{stain} did not receive independent localization")
    path = job.output / stain / ("independent.json" if mode == "independent" else "profiles.json")
    profile = read(path)["modes"][mode]["fine"]
    row = next((item for item in profile if item["y_mm"] == y), None)
    if row is None:
        raise ValueError(f"No {stain} {mode} candidate at MNI y={y:g} mm")
    if review.get("profile_sha256") != file_sha256(path):
        raise ValueError(f"Review must identify the current profile SHA-256 for {path}")
    return stain, row, Similarity2D.from_dict(row["pose"])


def calibrate(job, review):
    stain, row, pose = reviewed_pose(job, review)
    if review["mode"] != "independent":
        raise ValueError("Choose calibration from the independent depth search")
    if review.get("refinement") == "supervised_similarity":
        folder = job.output / stain / f"calibration_similarity_y{row['y_mm']:+06.1f}"
        refined = folder / "fit.json"
        if review.get("fit_sha256") != file_sha256(refined):
            raise ValueError("Review must identify the current supervised fit SHA-256")
        pose = Similarity2D.from_dict(read(refined)["affine_summary_qnp_to_mni_plane"])
    job.anchor, job.anchor_y = stain, row["y_mm"]
    job.calibration, job.common_scale = pose, min(pose.scale, 1.5)
    record = {"review": review, "pose": pose.as_dict(), "fixed_scale": job.common_scale,
              "narrow_bounds": list(job.narrow_bounds), "source_inputs": job.provenance}
    path = job.output / "calibration.json"
    if path.is_file() and read(path) != record:
        raise ValueError("Calibration changed. Use a fresh run directory for another branch.")
    write_json(path, record)


def export_candidates(job):
    candidates = []
    for stain in job.stains:
        for filename in ("independent.json", "profiles.json"):
            path = job.output / stain / filename
            if not path.is_file():
                continue
            profile_sha = file_sha256(path)
            for mode, profile in read(path)["modes"].items():
                for row in profile["fine"]:
                    candidate = similarity_candidate(stain=stain, depth_mm=row["y_mm"], score=row["score"],
                        pose=Similarity2D.from_dict(row["pose"]), source_frame=f"qnp_crop_mm:{job.crop_id(stain)}",
                        policy=mode, evidence="positive HALO on observed tissue")
                    candidates.append({**candidate, "profile": str(path), "profile_sha256": profile_sha})
    write_json(job.output / "candidates.json", candidates)


def run_mapping(config, specimen, run, stage, review):
    job = job_for(config, specimen, run)
    if stage == "locate":
        scan(job, job.stains, modes=("independent",), filename="independent.json", prepare_matched=False)
        if review:
            if review.get("decision") != "calibrate":
                raise ValueError("Localization review requires decision: calibrate")
            calibrate(job, review)
            scan(job, job.stains, modes=("fixed", "narrow"), prepare_matched=False)
        export_candidates(job)
        render(job)
    elif stage == "fit":
        action = review["decision"]
        stain, row, pose = reviewed_pose(job, review)
        if action == "calibration_fit":
            if review["mode"] != "independent":
                raise ValueError("Calibration refinement requires an independent candidate")
            prefix, transform = "calibration_similarity", "affine"
        elif action == "fit" and review["mode"] in {"fixed", "narrow"}:
            transform = review.get("transform", "rigid")
            if transform not in {"rigid", "affine", "affine+diffeo"}:
                raise ValueError("Use an existing rigid, affine or affine+diffeo transform")
            prefix = f"matched_{review['mode']}_{transform}"
        else:
            raise ValueError("Fit requires an approved calibration or calibrated candidate")
        folder = job.output / stain / f"{prefix}_y{row['y_mm']:+06.1f}"
        review_file = folder / "review.json"
        if review_file.is_file() and read(review_file) != review:
            raise ValueError("This fit has a different review. Select another run directory.")
        NativeFit(job).fit(stain, row["y_mm"], pose, transform, folder, supervised=True)
        write_json(review_file, review)
        AtlasFigures(job).pair(stain, folder)
    elif stage == "compose":
        compose(job, review)
    else:
        render(job)
        render_reference(job)


def compose(job, review):
    nodes, edges = {}, []
    for stain in job.all_stains:
        identifier = job.crop_id(stain)
        stem = job.slide_stem(stain)
        manifest = read(job.crop_path(stain).parent / "manifest.json")
        crop = next(row for row in manifest["crops"] if row["id"] == identifier)
        wsi_frame, crop_frame = f"qnp_wsi_px:{stem}", f"qnp_crop_mm:{identifier}"
        nodes[wsi_frame] = "native WSI level-0 pixel xy"
        nodes[crop_frame] = "native section mm, x right, y down"
        edges.append({"from": wsi_frame, "to": crop_frame, "matrix_3x3": crop["baseline_to_crop_mm"],
                      "type": "native crop and physical spacing", "units": ["px", "mm"]})
        if manifest["annotation_stats"]:
            halo = f"qnp_halo_px:{stem}"
            nodes[halo] = manifest["annotation_coordinate_space"]
            correction = manifest.get("halo_to_native_baseline_xy")
            if correction is None:
                if manifest.get("halo_rotation_180", False):
                    raise ValueError(f"Missing reviewed HALO orientation matrix for {stem}")
                correction = np.eye(3).tolist()
            edges.append({"from": halo, "to": wsi_frame, "matrix_3x3": correction,
                          "type": "HALO coordinate correction", "units": ["px", "px"]})
    alignment = read(job.output.parents[1] / "alignment" / "outline_poses.json")
    edges.extend({**edge, "type": "inter-stain outline alignment", "matrix_3x3": edge["matrix_xy"]}
                 for edge in alignment["edges"] if edge["from"] != edge["to"])
    job.input_graph = {"nodes": nodes, "edges": edges}
    if review["decision"] == "withhold":
        decision = {"reason": review["reason"]}
    elif review["decision"] in {"scan", "fitted"}:
        stain, row, pose = reviewed_pose(job, review)
        if review["mode"] not in {"fixed", "narrow"}:
            raise ValueError("Reference placement requires a reviewed, calibrated candidate")
        transform = review.get("transform", "rigid")
        directory = f"matched_{review['mode']}_{transform}_y{row['y_mm']:+06.1f}"
        decision = {"reference": stain, "y_mm": row["y_mm"], "directory": directory}
        if review["decision"] == "scan":
            decision["scan_pose"] = pose.as_dict()
        else:
            fit = job.output / stain / decision["directory"] / "fit.json"
            if review.get("fit_sha256") != file_sha256(fit):
                raise ValueError("Reference review must identify the current fit SHA-256")
    else:
        raise ValueError("Use decision: scan, fitted or withhold")
    decision["review"] = review
    write_json(job.output / "outline_poses.json", job.outlines)
    consolidate(job, decision, full_section=lambda stain: MappingJob.section(job, stain), draw=False)


def render(job):
    import matplotlib.pyplot as plt
    from qnp_mapping.hippocampus_preparation import save_figure

    atlas = AtlasFigures(job)
    for stain in job.stains:
        profiles = {mode: profile for name in ("independent.json", "profiles.json")
                    if (path := job.output / stain / name).is_file()
                    for mode, profile in read(path)["modes"].items()}
        if not profiles:
            continue
        fig, (scores, scales) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
        for mode, profile in profiles.items():
            rows = sorted(profile["fine"], key=lambda row: row["y_mm"])
            scores.plot([r["y_mm"] for r in rows], [r["score"] for r in rows], ".-", label=mode)
            scales.plot([r["y_mm"] for r in rows], [r["pose"]["scale"] for r in rows], ".-")
        scores.set_ylabel("Varifold score")
        scores.legend()
        scales.set(xlabel="MNI y (mm)", ylabel="Similarity scale")
        fig.suptitle(f"{job.name} {stain}")
        save_figure(fig, job.qc / f"{stain}_profiles.png")
        from preprocess.qnp_hippocampus import COLORS
        from qnp_mapping.hippocampus_preparation import overlay
        from visualization.panels import scale_bar

        _, crop, rgb, historical = section_inputs(job.crop_id(stain), particles=job.particles)
        px = np.asarray(crop["pixel_size_mm_rc"])
        fig, (native, *panels) = plt.subplots(1, 1 + len(profiles), figsize=(5 * (1 + len(profiles)), 5),
                                               layout="constrained")
        masks = dict(zip(historical["annotation_names"], historical["annotation_masks"]))
        overlay(native, rgb, masks, px, step=3)
        scale_bar(native)
        native.set_title("Native RGB and HALO")
        path = job.crop_path(stain).with_name(job.crop_id(stain) + "_annotations.json")
        polygons = read(path)["annotations"]
        for panel, (mode, profile) in zip(panels, profiles.items()):
            row = profile["best"]
            atlas.anatomy(panel, row["y_mm"], True)
            pose = Similarity2D.from_dict(row["pose"])
            for name, rings in polygons.items():
                for ring in rings:
                    xy = np.asarray(ring["xy"]) * px[::-1]
                    panel.plot(*pose.section_to_moving(xy).T, color=COLORS[name.split("-")[0]], linewidth=.8,
                               linestyle="--" if ring["negative_roa"] else "-")
            panel.set_title(f"{mode}: MNI y {row['y_mm']:g} mm")
        save_figure(fig, job.qc / f"{stain}_candidate_anatomy.png")
        for folder, _ in fits(job, stain):
            atlas.pair(stain, folder)


def render_reference(job):
    record = job.output / "consolidation.json"
    if not record.is_file():
        return
    decision = read(record)
    if decision["status"] == "withheld":
        return
    from visualization.figures_hippocampus import brain_envelope, medial_temporal_surfaces, multistain, principal
    from qnp_mapping.hippocampus_review import ReviewAtlas

    atlas = ReviewAtlas(job, depth=decision["reference_y_mm"])
    brain = brain_envelope(job)
    regions = medial_temporal_surfaces(atlas)
    output = job.qc / "3d"
    output.mkdir(parents=True, exist_ok=True)
    if "scan_pose" in decision:
        directory, scan_record = job.output / "reference_based", decision
    else:
        directory, scan_record = Path(decision["reference_inverse_model"]), None
    metadata = principal(atlas, brain, regions, decision["reference"], directory, "Reviewed reference",
                         output, scan=scan_record)
    crops = {}
    for stain in job.all_stains:
        identifier = job.crop_id(stain)
        native = loaded(job.particles / "sections" / identifier / "native_features.npz")
        crops[identifier] = json.loads(str(native["source_crop_manifest"]))
    multistain(job, brain, regions, job.output, "routine", output, crops)
    write_json(output / "reference_scene.json", metadata)
