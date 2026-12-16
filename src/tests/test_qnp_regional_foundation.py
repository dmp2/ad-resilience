import json

import numpy as np
import pytest

from qnp_mapping.hippocampus_job import MappingJob
from map_qnp_region import mtg_job
from section_mapping.alignment import Similarity2D
from section_mapping.regional_records import open_run, relative_affine, resolve_specimen, similarity_candidate


def test_config_and_run_isolation(tmp_path):
    config = {"defaults": {"device": "cuda", "input": {"pyramid_level": 2}},
              "regions": {"hippocampus": {"adapter": "hippocampus", "input": {"mask": "region"}}},
              "jobs": {"new": {"region": "hippocampus", "donor": "new", "input": {"mask": "slide"}}}}
    specimen = resolve_specimen(config, "new")
    assert specimen["input"] == {"pyramid_level": 2, "mask": "slide"}
    run = open_run(tmp_path / "run", specimen)
    assert json.loads((run / "resolved_job.json").read_text()) == specimen
    assert open_run(run, specimen) == run
    with pytest.raises(ValueError, match="different resolved job"):
        open_run(run, {**specimen, "donor": "other"})
    alias = tmp_path / "alias"
    alias.symlink_to(run)
    with pytest.raises(ValueError, match="symlink"):
        open_run(alias, specimen)
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "report.json").write_text("{}")
    with pytest.raises(ValueError, match="new run directory"):
        open_run(archive, specimen)
    config["jobs"]["new"]["review"] = {}
    with pytest.raises(ValueError, match="separately"):
        resolve_specimen(config, "new")


def test_legacy_mtg_policy_and_regional_output_paths(tmp_path):
    config = {"qnp_section_defaults": {"stains": {"AT": {}, "NEUN": {}}, "reference_stain": "NEUN"},
              "qnp_section_inputs": {"example": {"atlas_scan": {"stacking": {"levels": ["h1.0"]}}}}}
    specimen = {"legacy_job": "example", "donor": "new", "acquisition_region": "middle-temporal-gyrus"}
    job = mtg_job(config, specimen, tmp_path)
    assert job["atlas_scan"]["stacking"]["levels"] == ["h1.0"]
    assert job["atlas_scan"]["stacking"]["output_dir"] == str(tmp_path / "localization")
    assert job["particle_dir"] == str(tmp_path / "particles")
    assert job["alignment"]["output_dir"] == str(tmp_path / "alignment")
    # A scanned-plane export writes into the run, never into the shared derivatives.
    assert job["atlas_scan"]["output_dir"] == str(tmp_path / "atlas_scan")
    assert job["atlas_scan"]["export"]["source_npz"] == str(tmp_path / "registration_inputs/planes/{plane_id}/ahrav2_tissue_plane.npz")


def test_crop_identity_and_named_transform(tmp_path):
    job = MappingJob.__new__(MappingJob)
    job.donor, job.side, job.block = "example", "R", "A9"
    job.derivatives, job.slide_stems = tmp_path, {"AT": "example-A09-AT"}
    assert job.crop_path("AT") == tmp_path / "example/example-A09-AT/example-A09-AT_R"
    assert job.crop_id("GFAP") == "example-A9-GFAP_R"
    first = np.array([[0, -1, 2], [1, 0, 3], [0, 0, 1]])
    second = np.array([[1, 0, -1], [0, -1, 4], [0, 0, 1]])
    point = np.array([5, 1, 1])
    np.testing.assert_array_equal(second @ relative_affine(first, second) @ point, first @ point)
    pose = Similarity2D(20, 1.3, True, (4, 7))
    candidate = similarity_candidate(stain="AT", depth_mm=-16, score=.125, pose=pose,
                                     source_frame=f"qnp_crop_mm:{job.crop_id('AT')}",
                                     policy="independent", evidence="positive HALO")
    assert candidate["transform"]["to"] == "mni_coronal_xz_mm:y=-16"
    np.testing.assert_array_equal(Similarity2D.from_dict(candidate["transform"]["pose"]).section_to_moving([[2, 3]]),
                                  pose.section_to_moving([[2, 3]]))


def test_review_selects_current_independent_candidate(tmp_path):
    from types import SimpleNamespace

    from qnp_mapping.regional_hippocampus import calibrate
    from section_mapping.regional_records import file_sha256

    folder = tmp_path / "GFAP"
    folder.mkdir()
    path = folder / "independent.json"
    pose = Similarity2D(205, 1.42, True, (3, 7))
    path.write_text(json.dumps({"modes": {"independent": {"fine": [{"y_mm": -36.5, "pose": pose.as_dict()}]}}}))
    job = SimpleNamespace(stains=["GFAP"], output=tmp_path, provenance={"atlas": "123"},
                          narrow_bounds=(1.349, 1.491))
    review = {"stain": "GFAP", "mode": "independent", "y_mm": -36.5, "profile_sha256": "stale"}
    with pytest.raises(ValueError, match="current profile"):
        calibrate(job, review)
    review["profile_sha256"] = file_sha256(path)
    calibrate(job, review)
    assert job.anchor_y == -36.5
    assert job.calibration.flip
    assert job.common_scale == 1.42
    stored = json.loads((tmp_path / "calibration.json").read_text())
    assert stored["source_inputs"] == job.provenance
    assert stored["review"] == review


@pytest.mark.parametrize("decision", ["scan", "fitted"])
def test_mtg_transport_uses_the_same_chain_for_particles_and_ribbon(tmp_path, monkeypatch, decision):
    from types import SimpleNamespace

    import qnp_mapping.regional_cortex as regional
    from section_mapping.regional_records import file_sha256

    points = np.array([[4, 2], [8, -3], [-1, 9]])
    mass = np.array([[1., 0.], [2., 3.], [0., 4.]])
    affine = np.array([[0, -1, 7], [1, 0, -2], [0, 0, 1]])
    context = SimpleNamespace(out=tmp_path, stains=["NEUN", "GFAP"], levels=["500um"],
                              stems={"NEUN": "ref", "GFAP": "passenger"}, particle_dir=tmp_path,
                              particles=lambda *args: (points, mass, {}),
                              slide_to_local=lambda stain: affine if stain == "GFAP" else np.eye(3))
    monkeypatch.setattr(regional, "StackContext", lambda *args, **kwargs: context)
    export = {
        "stacking_handoff": {"host_anchor": "NEUN"},
        "paths": dict(source_npz="s", target_npz="t", qc_points_npz="q"),
        "similarity_qnp_local_to_plane": Similarity2D(0, 2, False, (3, 1)).as_dict(),
        "plane": {"origin_mm": [2, -36.5, 10], "u_axis": [-1, 0, 0], "v_axis": [0, 0, 1]},
    }
    monkeypatch.setattr(regional, "run_export_stacking", lambda *args: export)
    report = tmp_path / "report.json"
    report.write_text("{}")
    np.savez(tmp_path / "passenger_ribbon_points.npz", X=points, depth_from_pia_um=[50, 10, 20])
    review = {"decision": decision, "stain": "NEUN", "profile_sha256": file_sha256(report)}
    expected = np.array([[-2, -36.5, 12], [-12, -36.5, 20], [12, -36.5, 2]])
    if decision == "fitted":
        completed = tmp_path / "fits" / tmp_path.name / "NEUN" / "eligible" / "init_r0" / "COMPLETED.json"
        completed.parent.mkdir(parents=True)
        completed.write_text("{}")
        review["fit_sha256"] = file_sha256(completed)
        monkeypatch.setattr(regional, "native_inverse", lambda *args: lambda xy: xy + [2, 3])
        expected += [-2, 0, 3]

    regional.run_reviewed({"registrations": {"model": {"reference_initialization": "r0"}}},
                          {"model_from_registration": "model"}, tmp_path, {}, "compose", review)
    with np.load(tmp_path / "reference_based" / "GFAP.npz") as archive:
        np.testing.assert_array_equal(archive["source_mass_mm2"], mass)
        np.testing.assert_array_equal(archive["mapped_mni_xyz_mm"], expected)
    with np.load(tmp_path / "reference_based" / "GFAP_ribbon.npz") as archive:
        np.testing.assert_array_equal(archive["mapped_mni_xyz_mm"], expected)
        np.testing.assert_array_equal(archive["depth_from_pia_um"], [50, 10, 20])


def test_new_mtg_job_can_use_project_defaults_without_legacy_entry(tmp_path):
    config = {"regions": {"mtg": {"adapter": "mtg", "acquisition_region": "middle-temporal-gyrus"}},
              "jobs": {"new_mtg": {"donor": "example", "region": "mtg"}}}
    specimen = resolve_specimen(config, "new_mtg")
    job = mtg_job({"qnp_section_defaults": {"atlas_scan": {"stacking": {"levels": ["500um"]}}}},
                  specimen, tmp_path)
    assert job["_name"] == "new_mtg"
    assert job["donor"] == "example"
    assert job["atlas_scan"]["stacking"]["levels"] == ["500um"]


@pytest.mark.parametrize(("stage", "review", "error"), [
    ("run", {"decision": "fit"}, "--review applies to"),
    ("compose", {"decision": "withhold"}, "requires an anatomical reason"),
    ("fit", [], "requires a decision"),
    ("locate", {"decision": "calibrate"}, "MTG reviews are used"),
])
def test_invalid_review_does_not_initialize_run(tmp_path, capsys, stage, review, error):
    from map_qnp_region import main

    path = tmp_path / "review.json"
    path.write_text(json.dumps(review))
    run = tmp_path / "run"
    with pytest.raises(SystemExit, match="2"):
        main(["--job", "H20.33.034_MTG", "--run-dir", str(run), "--stage", stage, "--review", str(path)])
    assert error in capsys.readouterr().err
    assert not run.exists()


def test_mtg_candidate_record_keeps_native_plane_frame(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from qnp_mapping.stacking_workflow import search_row, write_rows
    from qnp_mapping.regional_cortex import export_profiles

    monkeypatch.setattr("qnp_mapping.atlas_planes.plane_geometry",
                        lambda *args: (np.array([3, -25, 4]), np.array([1, 0, 0]),
                                       np.array([0, 0, 1]), np.array([0, -1, 0])))
    (tmp_path / "report.json").write_text('{"final_level": "500um"}')
    pose = Similarity2D(127, 1.12, True, (3, 7))
    rows = [search_row("500um", "NEUN", -25, .123, pose, 23)]
    write_rows(tmp_path / "profile_500um.csv", rows)
    (tmp_path / "candidates.json").write_text('{"verdict": {"summary": "primarily prior-driven"}}')
    ctx = SimpleNamespace(out=tmp_path, record={"reference_slide": "example-A7-NEUN"}, atlas=None)
    export_profiles(ctx)
    [result] = json.loads((tmp_path / "routine_candidates.json").read_text())
    assert result["anatomical_status"] == "primarily prior-driven"
    assert result["transform"]["to"] == "mni_plane_local_uv_mm:y=-25"
    np.testing.assert_array_equal(result["plane_embedding"]["origin_mm"], [3, -25, 4])
    np.testing.assert_array_equal(Similarity2D.from_dict(result["transform"]["pose"]).section_to_moving([[2, 3]]),
                                  pose.section_to_moving([[2, 3]]))


def test_cortical_qc_evaluates_every_completed_fit(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import qnp_mapping.regional_cortex as regional
    import scripts.framework_script_AtlasToSectionCrossModalBoundary as driver

    context = SimpleNamespace(base_out=tmp_path / "localization")
    monkeypatch.setattr(regional, "StackContext", lambda *args, **kwargs: context)
    monkeypatch.setattr(regional, "run_report", lambda ctx: None)
    monkeypatch.setattr(driver, "run_registration", lambda *args: None)
    evaluated = []
    landing = {"all": {"MTG": 0.5, "outside": 0.5}}

    def evaluate(config, scan, record, fit_dir):
        evaluated.append((record["output_dir"], fit_dir.name))
        return {"ribbon_landing_rigid": landing, "ribbon_landing_after_xiv": landing}

    monkeypatch.setattr(regional, "evaluate_fit", evaluate)
    fits = {"localization/NEUN/eligible": ["init_r000_f0"], "atlas_scan/consensus/p+015_w+015_y-062.5": ["init_r000_f0", "init_r001_f1"]}
    for folder, inits in fits.items():
        dest = tmp_path / "fits" / folder
        for init in inits + ["init_unfinished"]:
            (dest / init).mkdir(parents=True)
        for init in inits:
            (dest / init / "COMPLETED.json").write_text("{}")
        (dest / "registration_record.json").write_text(json.dumps({"output_dir": str(dest)}))
    regional.run_mapping({}, {}, tmp_path, {"_name": "job", "atlas_scan": {}}, "qc", None)
    assert sorted(evaluated) == sorted((str(tmp_path / "fits" / f), i) for f, inits in fits.items() for i in inits)


def test_scanned_plane_review_is_fitted_not_composed(tmp_path):
    import qnp_mapping.regional_cortex as regional

    job = {"atlas_scan": {"output_dir": str(tmp_path / "atlas_scan")}}
    (tmp_path / "atlas_scan").mkdir()
    (tmp_path / "atlas_scan" / "plane_scores.csv").write_text("representation,plane_id\n")
    review = {"decision": "scan", "plane": "p+015_w+015_y-062.5", "scan_sha256": "stale"}
    with pytest.raises(ValueError, match="coronal stacking coordinate"):
        regional.run_reviewed({}, {}, tmp_path, job, "compose", review)
    with pytest.raises(ValueError, match="scan_sha256"):
        regional.run_reviewed({}, {}, tmp_path, job, "fit", {**review, "decision": "fit"})


def test_plane_scan_applies_to_locate_only(tmp_path, capsys):
    from map_qnp_region import main

    run = tmp_path / "run"
    with pytest.raises(SystemExit, match="2"):
        main(["--job", "H20.33.034_MTG", "--run-dir", str(run), "--stage", "qc", "--plane-scan"])
    assert "--plane-scan applies to locate" in capsys.readouterr().err
    assert not run.exists()
