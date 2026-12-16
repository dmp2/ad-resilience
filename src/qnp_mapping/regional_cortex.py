"""Cortical adapter (``mtg``; MTG, DLPFC) of ``map_qnp_region.py`` into AHRAv2.

``locate`` routes the stacking workflow through the configured regional and landmark priors and,
with ``--plane-scan``, also runs the oblique (pitch x yaw x y) plane scan into ``<run>/atlas_scan``;
``fit`` / ``compose`` run the reviewed stacking -> xIV hand-off and the complete multistain
transport (``fit`` also accepts a reviewed scanned plane); ``qc`` regenerates reports, the
native-fit QC and, for every fit, the post-fit anatomical evaluation (ribbon landing on the atlas
labels before and after deformation, :func:`qnp_mapping.atlas_planes.evaluate_fit`).
"""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from config_setup.project_config import resolve_path
from qnp_mapping.atlas_planes import evaluate_fit, export_scanned_plane, scan_planes, summarize_planes
from qnp_mapping.stacking_workflow import (StackContext, run_candidates, run_export_stacking, run_landmark,
                                           run_report, run_stack)
from section_mapping.alignment import Similarity2D
from section_mapping.atlas import to_world
from section_mapping.regional_records import file_sha256, similarity_candidate, write_json


def run_mapping(config, specimen, run, job, stage, review, plane_scan=None):
    priors = set(specimen.get("priors", ()))
    plain = StackContext(config, job)
    if stage == "locate":
        dependencies = [plain.aligned / "transforms.json", plain.qc_dir / "inventory.json",
                        resolve_path(config, plain.scan["annotation_nifti"])]
        dependencies.extend(plain.particle_path(stain, plain.levels[-1], "native") for stain in plain.stains)
        provenance = {"sha256": {str(path): file_sha256(path) for path in dependencies},
                      "source_space": "AHRAv2 MNI RAS mm", "priors": sorted(priors)}
        manifest = run / "localization_inputs.json"
        if manifest.is_file() and json.loads(manifest.read_text()) != provenance:
            raise ValueError("Localization inputs changed. Use a fresh run directory.")
        write_json(manifest, provenance)
        flags = SimpleNamespace(overwrite=False, families=False)
        run_stack(plain, flags, resume=True)
        export_profiles(plain)
        if priors:
            preferred = StackContext(config, job, region_prior="region_prior" in priors,
                                     landmark_slab="landmark_slab" in priors)
            if preferred.slab_cfg:
                run_landmark(preferred)
            run_stack(preferred, flags, resume=True)
            run_candidates(preferred)
            export_profiles(preferred)
        if plane_scan:
            # Global oblique localization (the stacking search is coronal); resumable, reported
            # beside the stacking candidates, never selected automatically.
            grid = resolve_path(config, job["atlas_scan"]["output_dir"]) / "plane_scores.csv"
            if plane_scan == "dense" and not grid.is_file():
                raise ValueError("--plane-scan dense re-searches basins of the grid scan: run --plane-scan grid first")
            scan_planes(config, job, dense=plane_scan == "dense")
            summarize_planes(config, job)
    elif stage == "qc":
        run_report(plain)
        for folder in plain.base_out.glob("*/candidates.json"):
            flags = set(folder.parent.name.split("__"))
            context = StackContext(config, job, region_prior="region_prior" in flags,
                                   landmark_slab="landmark_slab" in flags)
            run_report(context)
        from scripts.framework_script_AtlasToSectionCrossModalBoundary import run_registration

        for path in (run / "fits").glob("*/*/*/registration_record.json"):
            record = json.loads(path.read_text())
            args = SimpleNamespace(registration=f"{job['_name']}_{path.parent.parent.name}", stage="qc",
                                   steps=None, init=None, overwrite=False)
            run_registration(config, record, args)
            for completed in sorted(Path(record["output_dir"]).glob("init_*/COMPLETED.json")):
                evaluation = evaluate_fit(config, job["atlas_scan"], record, completed.parent)
                print(f"{completed.parent}: ribbon on atlas labels, rigid -> after xIV",
                      json.dumps({k: [round(evaluation["ribbon_landing_rigid"]["all"][k], 3),
                                      round(v, 3)] for k, v in evaluation["ribbon_landing_after_xiv"]["all"].items()}))
    else:
        run_reviewed(config, specimen, run, job, stage, review)


def export_profiles(ctx):
    from qnp_mapping.stacking_workflow import read_rows
    from qnp_mapping.atlas_planes import plane_geometry

    report = ctx.out / "report.json"
    level = json.loads(report.read_text())["final_level"]
    rows = ctx.out / f"profile_{level}.csv"
    report_sha, profile_sha = file_sha256(report), file_sha256(rows)
    comparison = ctx.out / "candidates.json"
    verdict = json.loads(comparison.read_text())["verdict"]["summary"] if comparison.is_file() else None
    records = []
    for row in read_rows(rows):
        depth = float(row["y0_mm"])
        candidate = similarity_candidate(stain=row["representation"], depth_mm=depth, score=row["score"],
            pose=Similarity2D.from_row(row), source_frame=f"qnp_local_mm:{ctx.record['reference_slide']}",
            target_frame=f"mni_plane_local_uv_mm:y={depth:g}", policy=ctx.out.name, evidence="gray/white varifold")
        origin, u, v, _ = plane_geometry(ctx.atlas, 0., 0., depth)
        records.append({**candidate, "profile_sha256": profile_sha, "report_sha256": report_sha,
                        "anatomical_status": verdict, "plane_embedding": {"origin_mm": origin.tolist(),
                        "u_axis": u.tolist(), "v_axis": v.tolist(), "target_frame": "MNI RAS mm"}})
    write_json(ctx.out / "routine_candidates.json", records)


# --------------------------------------------------------------------------------------
# reviewed hand-off and multistain transport
# --------------------------------------------------------------------------------------

def run_reviewed(config, specimen, run, job, stage, review):
    action = review["decision"]
    output = run / "reference_based"
    if stage == "compose" and action == "withhold":
        write_json(output / "consolidation.json", {"status": "withheld", "review": review})
        return
    if review.get("plane") is not None:
        if stage != "fit":
            raise ValueError("compose and the run graph follow the coronal stacking coordinate; a scanned (oblique) "
                             "plane is a localization and fit hypothesis: fit it, then evaluate it with --stage qc")
        scores = resolve_path(config, job["atlas_scan"]["output_dir"]) / "plane_scores.csv"
        if review.get("scan_sha256") != file_sha256(scores):
            raise ValueError(f"Review must identify the current SHA-256 for {scores} (scan_sha256)")
        export = export_scanned_plane(config, job, review["plane"])
        section, dest = "consensus", run / "fits" / "atlas_scan" / "consensus" / review["plane"]
    else:
        priors = set(review.get("priors", specimen.get("priors", ())))
        ctx = StackContext(config, job, region_prior="region_prior" in priors, landmark_slab="landmark_slab" in priors)
        section = review["stain"]
        candidate = review.get("candidate")
        evidence = ctx.out / ("report.json" if candidate in (None, "report") else "candidates.json")
        if review.get("profile_sha256") != file_sha256(evidence):
            raise ValueError(f"Review must identify the current SHA-256 for {evidence}")
        export = run_export_stacking(ctx, section, candidate)
        if export["stacking_handoff"]["host_anchor"] != section:
            raise ValueError("Select the independent anchor as reference and transport the passenger through it")
        dest = run / "fits" / ctx.out.name / section / (candidate or "eligible")
    if stage == "fit" or action == "fitted":
        model = config["registrations"][specimen["model_from_registration"]]
        paths = export["paths"]
        record = {**model, "source_particles": paths["source_npz"], "target_particles": paths["target_npz"],
                  "qc_strip_cells": paths["qc_points_npz"], "output_dir": str(dest)}
    if stage == "fit":
        if action != "fit":
            raise ValueError("Use decision: fit to launch native refinement")
        review_file = dest / "review.json"
        if review_file.is_file() and json.loads(review_file.read_text()) != review:
            raise ValueError("This fit has a different review. Select another run directory.")
        write_json(review_file, review)
        from scripts.framework_script_AtlasToSectionCrossModalBoundary import run_registration

        args = SimpleNamespace(registration=f"{job['_name']}_{section}", stage="support-check", steps=None,
                               init=None, overwrite=False)
        run_registration(config, record, args)
        args.stage = "single"
        run_registration(config, record, args)
        write_json(dest / "registration_record.json", record)
        return

    pose = Similarity2D.from_dict(export["similarity_qnp_local_to_plane"])
    pull_back = None
    dependency = {"profile": str(evidence), "registration_handoff": export}
    if action == "fitted":
        fit = dest / f"init_{record['reference_initialization']}"
        completed = fit / "COMPLETED.json"
        if review.get("fit_sha256") != file_sha256(completed):
            raise ValueError("Reference review must identify the current fit SHA-256")
        pull_back = native_inverse(config, record, fit)
        dependency["fit_directory"] = str(fit)
    elif action != "scan":
        raise ValueError("Use decision: scan, fitted or withhold")

    origin, u, v = (np.asarray(export["plane"][key]) for key in ("origin_mm", "u_axis", "v_axis"))

    def mapped_world(points, affine):
        local = points @ affine[:2, :2].T + affine[:2, 2]
        plane = pose.section_to_moving(local)
        if pull_back is not None:
            plane = pull_back(plane)
        return to_world(origin, u, v, plane)

    output.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for stain in ctx.stains:
        points, mass, meta = ctx.particles(stain, ctx.levels[-1], "native")
        affine = ctx.slide_to_local(stain)
        world = mapped_world(points, affine)
        file = output / f"{stain}.npz"
        np.savez_compressed(file, source_qnp_xy_mm=points, mapped_mni_xyz_mm=world, source_mass_mm2=mass,
                            slide_to_local_mm=affine)
        summaries[stain] = {"path": str(file), "source_frame": f"qnp_slide_mm:{ctx.stems[stain]}",
                            "target_frame": "MNI RAS mm", "extent": meta.get("coordinate_space")}
        ribbon = ctx.particle_dir / f"{ctx.stems[stain]}_ribbon_points.npz"
        if ribbon.is_file():
            with np.load(ribbon) as section_ribbon:
                xy = section_ribbon["X"][:, :2]
                strip_world = mapped_world(xy, affine)
                strip_file = output / f"{stain}_ribbon.npz"
                np.savez_compressed(strip_file, source_qnp_xy_mm=xy, mapped_mni_xyz_mm=strip_world,
                                    depth_from_pia_um=section_ribbon["depth_from_pia_um"])
                summaries[stain]["ribbon"] = str(strip_file)
    write_json(output / "consolidation.json", {"status": "reference_based", "review": review,
               "reference": section, "stains": summaries, **dependency})



def native_inverse(config, record, directory):
    """Rebuild the saved native Hamiltonians and use the driver's pull-back."""
    import torch
    from preprocess.xmodmap_compat import load_xmodmap
    from scripts import framework_script_AtlasToSectionCrossModalBoundary as driver

    api = load_xmodmap(config)
    model = record["model"]
    device = torch.device(model["device"])
    dtype = driver._torch_dtype(model["torch_dtype"])
    inputs = driver.load_inputs(config, record)
    chain = json.loads((directory / "transform_chain.json").read_text())
    built = driver.build_model(api, inputs, model, chain["initialization"], device, dtype)
    optimized = torch.load(directory / "optimized_variables.pt", map_location=device, weights_only=False)
    deformation = api.xmodmap.deformation
    stages = []
    for index, stage in enumerate(chain["stages"]):
        prefix = "" if len(chain["stages"]) == 1 else f"stage{index}."
        tensors = [optimized[prefix + key].detach().requires_grad_(True) for key in ("px", "pw", "qx", "qw")]
        hamiltonian = deformation.Hamiltonian(built["sigma_rkhs_unit"], tensors[2],
                                               transform=stage["transform"], **built["deformation"])
        hamiltonian.weight = built["gamma"]
        with torch.enable_grad():
            shot = deformation.Shooting(hamiltonian, nt=built["nt"])(*tensors)[-1]
        stages.append({"shot": shot, "shooting_back": deformation.ShootingBackwards(hamiltonian, nt=built["nt"])})

    def inverse(points):
        coords = (points - inputs["target_center"]) @ built["M"].T
        p = (torch.as_tensor(coords, device=device, dtype=dtype) - built["m"]) / built["s"]
        with torch.enable_grad():
            mapped, _ = driver.pull_back(stages, p, torch.ones_like(p[:, :1]))
        return api.resize_data(mapped, built["s"], built["m"]).cpu().numpy() + inputs["source_center"]

    expected = np.load(directory / "qc_points_pulled_back.npz")["X_plane"]
    observed = inverse(inputs["strip_X"] + inputs["target_center"])
    np.testing.assert_allclose(observed, expected, atol=1e-3, rtol=0)
    return inverse
