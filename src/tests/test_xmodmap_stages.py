"""Named-transform stages in the atlas-plane -> section xIV script (vendored xmodmap)."""

from __future__ import annotations

import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("pykeops")

SRC = Path(__file__).resolve().parents[1]
REPO = SRC.parent
sys.path[:0] = [str(SRC), str(SRC / "config_setup"), str(SRC / "preprocess")]

from preprocess.xmodmap_compat import load_xmodmap  # noqa: E402
from scripts.framework_script_AtlasToSectionCrossModalBoundary import (  # noqa: E402
    build_model,
    pull_back,
    run_stages,
    save_trajectory,
    stage_plan,
)

VENDOR = REPO / "vendor" / "xIV-LDDMM-Particle"
MODEL = {
    "csqpi": 10000.0, "csqlamb": 100.0, "lamb_init": 0.4, "eta0": 0.4472135955,
    "sigma_rkhs_mm": [2.0, 1.0], "sigma_var_mm": [2.0, 1.0], "dens_sigma_mm": 1.0,
    "gamma": 0.1, "c_rotation": 1.0, "c_translation": 1.0, "c_nonrigid": 10.0,
    "shooting_time_steps": 5, "precondition_scale": 1.0,
}


def test_stage_plan_defaults_overrides_and_names():
    api = SimpleNamespace(transforms=("rigid", "affine", "affine+diffeo"))
    assert stage_plan(api, {}, None) == [{"transform": "affine+diffeo", "steps": 150}]
    assert stage_plan(api, {"steps": 7, "transform": "rigid"}, None) == [{"transform": "rigid", "steps": 7}]
    staged = {"steps": 9, "stages": [{"transform": "rigid", "steps": 4}, {"transform": "affine+diffeo"}]}
    assert [s["steps"] for s in stage_plan(api, staged, None)] == [4, 9]
    assert [s["steps"] for s in stage_plan(api, staged, 2)] == [2, 2]
    with pytest.raises(ValueError, match="Unknown transform"):
        stage_plan(api, {"transform": "similarity"}, None)


def _two_class_section(rng):
    a, b = np.meshgrid(np.arange(0, 12, 0.5), np.arange(0, 8, 0.5), indexing="xy")
    X = np.c_[a.ravel(), b.ravel()]
    X = X[(X[:, 0] < 4) | (X[:, 1] < 3)]
    white = (X[:, 0] > 1.0) & (X[:, 0] < 2.5)
    nu = np.c_[~white, white].astype(float) * 0.25 * (1 + 0.05 * rng.random(len(X)))[:, None]
    return X - X.mean(axis=0), nu


@pytest.fixture
def xmodmap_api():
    """Vendored xmodmap; restores torch's CPU default that ``import xmodmap`` replaces."""

    if not (VENDOR / "xmodmap").is_dir():
        pytest.skip("xIV-LDDMM submodule not checked out")
    yield load_xmodmap({"_project_root": str(REPO), "software": {"xiv_lddmm_repository": str(VENDOR)}})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        torch.set_default_tensor_type(torch.FloatTensor)


def test_rigid_then_diffeo_moves_toward_target_and_pulls_back(xmodmap_api, tmp_path):
    api = xmodmap_api
    device, dtype = torch.empty(0).device, torch.float32
    rng = np.random.default_rng(0)
    S, nu_S = _two_class_section(rng)
    angle = np.deg2rad(8.0)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    T = S @ R.T + np.array([0.4, -0.3])
    inputs = {"S": S, "nu_S": nu_S, "T": T, "nu_T": nu_S.copy(), "mode": "classes",
              "source_names": ["gray_matter", "white_matter"], "target_names": ["gray_matter", "white_matter"],
              "source_meta": {"plane": {"u_axis": [1.0, 0.0, 0.0], "v_axis": [0.0, 0.0, 1.0]}}}

    built = build_model(api, inputs, MODEL, "r000_f0", device, dtype)
    plan = stage_plan(api, {"stages": [{"transform": "rigid", "steps": 5},
                                       {"transform": "affine+diffeo", "steps": 3}]}, None)
    stages = run_stages(api, built, plan, tmp_path)
    assert [s["transform"] for s in stages] == ["rigid", "affine+diffeo"]
    assert (tmp_path / "stage0_rigid").is_dir() and (tmp_path / "stage1_affine+diffeo").is_dir()

    s, m = float(built["s"]), built["m"]
    to_mm = lambda q: (q.detach() * s + m).cpu().numpy()
    S0, T0 = to_mm(built["S_tilde"]), to_mm(built["T_tilde"])
    D_rigid, D_final = to_mm(stages[0]["shot"][2]), to_mm(stages[1]["shot"][2])
    gap = lambda X: np.linalg.norm(X.mean(axis=0) - T0.mean(axis=0))
    assert gap(D_rigid) < gap(S0)

    # A rigid flow keeps inter-particle distances (up to integration error).
    pair = lambda X: np.linalg.norm(X[:50, None] - X[None, :50], axis=-1)
    assert np.allclose(pair(D_rigid), pair(S0), atol=0.02)
    assert np.isfinite(D_final).all()

    # The saved flow (mm) runs through both stages and ends at the fitted positions.
    save_trajectory(api, built, stages, torch.eye(2), tmp_path / "trajectory.pt", inputs)
    saved = torch.load(tmp_path / "trajectory.pt", weights_only=False)
    assert saved["axis_labels"] == ["x (mm)", "z (mm)"] and saved["source_names"] == ["gray matter", "white matter"]
    assert len(saved["frames"]) == 2 * (MODEL["shooting_time_steps"] + 1)
    assert saved["frame_stage"][0] == 0 and saved["frame_stage"][-1] == 1
    assert np.allclose(saved["frames"][0][0].numpy(), S0, atol=1e-4)
    assert np.allclose(saved["frames"][-1][0].numpy(), D_final, atol=1e-4)

    # Pulling the target back through both stages lands it near the source plane.
    T_back, w_back = pull_back(stages, built["T_tilde"], built["w_T"])
    T_back = to_mm(T_back)
    assert np.isfinite(T_back).all() and torch.isfinite(w_back).all()
    assert np.linalg.norm(T_back.mean(axis=0) - S0.mean(axis=0)) < gap(S0)
