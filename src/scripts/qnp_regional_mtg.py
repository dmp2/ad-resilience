"""Route routine MTG localization through the existing regional and landmark priors."""

import json
from types import SimpleNamespace

from config_setup.project_config import resolve_path
from map_qnp_sections import StackContext, run_candidates, run_landmark, run_report, run_stack
from section_mapping.alignment import Similarity2D
from section_mapping.regional_records import file_sha256, similarity_candidate, write_json


def run_mapping(config, specimen, run, job, stage, review):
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
    else:
        from qnp_regional_mtg_export import run_reviewed

        run_reviewed(config, specimen, run, job, stage, review)


def export_profiles(ctx):
    from map_qnp_sections import read_rows
    from qnp_atlas_planes import plane_geometry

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
