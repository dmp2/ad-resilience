"""Reference dispatch of the regional workflow: configuration, run identity and donor-MRI helpers."""

from pathlib import Path

import nibabel as nib
import numpy as np
import pytest
import yaml

from map_qnp_region import REFERENCE_ONLY, main
from qnp_mapping.regional_native import case_key, reference_record
from section_mapping.donor_mri import landing
from section_mapping.regional_records import resolve_specimen

CONFIG = Path(__file__).resolve().parents[2] / "configs/qnp_regions.yaml"


@pytest.fixture(scope="module")
def mapping():
    return yaml.safe_load(CONFIG.read_text())


def test_reference_record_merges_scan_settings(mapping):
    record = reference_record(mapping, "donor_flair", "H20.33.043")
    assert record["name"] == "donor_flair" and record["kind"] == "donor_mri"
    assert record["frame"] == "donor_native_3d:H20.33.043_99"
    assert record["scan"].endswith("H20.33.043_99/H20.33.043_99_FLAIR.nii")
    assert record["output"] == "results/analysis/qnp_donor_native/H20.33.043"
    assert record["initial_pose"] == {"pitch_deg": 9, "shift_mm": [-3, -8, 5]}
    assert "scans" not in record
    with pytest.raises(ValueError, match="no scan settings"):
        reference_record(mapping, "donor_flair", "H00.00.000")
    assert reference_record(mapping, "ahrav2", "H20.33.034")["frame"] == "mni_icbm2009b_symmetric"


def test_every_job_resolves_and_names_its_reference_policy(mapping):
    keys = {}
    for job in mapping["jobs"]:
        specimen = resolve_specimen(mapping, job)
        fit = specimen["reference_fit"]
        if specimen.get("hemisphere") == "L":  # the donor scans cover the right hemisphere only
            assert "anchor" not in fit, job
            continue
        assert fit["anchor"] in specimen["section_order_hypothesis"], job
        assert specimen["reference_labels"]["groups"], job
        assert "unresolved" in fit["status"] or "contralateral" in fit["status"], job
        keys[job] = case_key(specimen)
    assert keys["H20.33.034_hip_R"] == "A12_R" and keys["H20.33.043_DLPFC"] == "DLPFC"
    assert keys["H20.33.034_MTG"] == "MTG" and "H20.33.034_hip_L" not in keys


def test_reference_fields_stay_out_of_the_atlas_run_identity(mapping):
    specimen = resolve_specimen(mapping, "H20.33.034_DLPFC")
    atlas_identity = {k: v for k, v in specimen.items() if k not in REFERENCE_ONLY}
    assert specimen["adapter"] == "mtg"  # one regional workflow for every cortical region
    assert not set(REFERENCE_ONLY) & set(atlas_identity)
    assert list(atlas_identity["input"]["atlas_scan"]["fine_regions"]) == ["MFG", "SFG"]
    assert atlas_identity["input"]["atlas_scan"]["stacking"]["landmark_slab"] is None


@pytest.mark.parametrize("argv, message", [
    (["--job", "H20.33.034_MTG", "--stage", "reference"], "AHRAv2 needs no reference preparation"),
    (["--job", "H20.33.034_MTG", "--stage", "locate", "--reference", "donor_flair", "--run-dir", "x",
      "--review", "r.json"], "exploratory"),
    (["--job", "H20.33.034_hip_L", "--stage", "locate", "--reference", "donor_flair", "--run-dir", "x"],
     "covers only the R hemisphere"),
])
def test_reference_dispatch_refuses_inapplicable_requests(argv, message, tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "r.json").write_text('{"decision": "retain"}')
    with pytest.raises(SystemExit) as exit_:
        main(["--config", str(CONFIG), *argv])
    assert exit_.value.code == 2
    assert message in capsys.readouterr().err


def test_landing_reports_mass_fractions_on_transferred_labels(tmp_path):
    labels = np.zeros((4, 4, 4), dtype=np.int16)
    labels[:2] = 5
    labels[2] = 4
    path = tmp_path / "labels.nii.gz"
    nib.save(nib.Nifti1Image(labels, np.diag([2., 2., 2., 1.])), path)
    points = np.array([[0., 2., 2.], [2., 2., 2.], [4., 2., 2.], [6., 2., 2.]])
    mass = np.array([[1.], [1.], [2.], [4.]])
    fractions = landing(path, points, mass, {"MFG": [5], "SFG": [4]})
    assert fractions == pytest.approx({"MFG": .25, "SFG": .25, "outside_transferred_labels": .5})


def test_point_transport_names_the_optional_backend_only_when_needed(tmp_path, monkeypatch):
    import json
    import sys

    from section_mapping import donor_mri
    from section_mapping.ants_registration import MissingOptionalDependency

    monkeypatch.setitem(sys.modules, "ants", None)  # ANTsPyX absent
    (tmp_path / "registration.json").write_text(json.dumps({"atlas_to_native_image_transform_list": ["a.mat"]}))
    with pytest.raises(MissingOptionalDependency, match="requirements-ants.txt"):
        donor_mri.transform_points(tmp_path, np.zeros((1, 3)))
    with pytest.raises(MissingOptionalDependency):
        donor_mri.require_transport(tmp_path)
    resolver = donor_mri.registration_resolver(tmp_path)({"kind": "nonlinear_3d"})
    with pytest.raises(MissingOptionalDependency):
        resolver(np.zeros((1, 3)))
    (tmp_path / "registration.json").write_text(json.dumps({"backend": "xiv"}))
    with pytest.raises(ValueError, match="no point transport for registration backend 'xiv'"):
        donor_mri.transform_points(tmp_path, np.zeros((1, 3)))
