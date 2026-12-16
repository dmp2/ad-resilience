"""Reviewed MTG handoff and complete multistain transport."""

import json
from types import SimpleNamespace

import numpy as np

from map_qnp_sections import StackContext, run_export_stacking
from section_mapping.alignment import Similarity2D
from section_mapping.atlas import to_world
from section_mapping.regional_records import file_sha256, write_json


def run_reviewed(config, specimen, run, job, stage, review):
    action = review["decision"]
    output = run / "reference_based"
    if stage == "compose" and action == "withhold":
        write_json(output / "consolidation.json", {"status": "withheld", "review": review})
        return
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
    if stage == "fit" or action == "fitted":
        model = config["registrations"][specimen["model_from_registration"]]
        paths = export["paths"]
        dest = run / "fits" / ctx.out.name / section / (candidate or "eligible")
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
