"""Positive-only HALO anatomical supervision: annotation masses, xIV driver settings and term.

    PYTHONPATH=src:src/config_setup:src/preprocess pytest -q src/tests/test_anatomical_supervision.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
for entry in (REPO / "src", REPO / "src" / "config_setup", REPO / "src" / "preprocess"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

from section_mapping.atlas import project, projection_matrix  # noqa: E402
from preprocess.qnp_particles import ANNOTATION_FEATURE, NO_ANNOTATION, annotated_tissue_masses  # noqa: E402
from preprocess.qnp_particles import tissue_class_particles  # noqa: E402

@pytest.fixture(autouse=True)
def _restore_default_tensor_type():
    """``import xmodmap`` makes CUDA float32 the global default tensor type; keep it out of other test modules."""
    torch = pytest.importorskip("torch")
    before = torch.empty(0).type()
    yield
    torch.set_default_tensor_type(before)


NAMES = ["STG_gray_matter", "MTG_gray_matter", "ITG_gray_matter", "other_gray_matter", "white_matter"]
PX = (0.032, 0.032)


# --------------------------------------------------------------------------------------
# Annotation masses on the consensus particles
# --------------------------------------------------------------------------------------

def _maps(tmp_path, ribbon_on=True):
    """A 64x64 tissue square with a ribbon that covers its top half and spills off the tissue."""
    mask = np.zeros((96, 96), bool)
    mask[16:80, 16:80] = True
    ribbon = np.zeros_like(mask)
    if ribbon_on:
        ribbon[8:48, 16:80] = True               # rows 8-15 lie off the tissue
    p_wm = np.where(np.arange(96)[:, None] > 60, 0.9, 0.1) * np.ones((1, 96))
    origin = np.array([-1.5, -1.5])
    path = tmp_path / "multistain_maps_32um_local.npz"
    np.savez(path, origin_mm=origin, px_mm=np.asarray(PX), consensus_mask=mask, consensus_p_wm=p_wm.astype(np.float16),
             reference_ribbon=ribbon)
    X, nu, diagnostics = tissue_class_particles(PX, mask, p_wm, 0.5)
    X = X + np.array([origin[0], origin[1], 0.0], dtype=np.float32)
    return path, X, nu, diagnostics, mask, ribbon


def test_annotated_masses_follow_the_consensus_particles(tmp_path):
    path, X, nu, diagnostics, mask, ribbon = _maps(tmp_path)
    masses, record = annotated_tissue_masses(path, X, nu, diagnostics["downsample_factor"])
    area = PX[0] * PX[1]
    assert masses.shape == (len(X), 1)
    assert np.all(masses >= 0) and np.all(masses[:, 0] <= nu.sum(1) + 1e-9)
    assert np.isclose(masses.sum(), (mask & ribbon).sum() * area, rtol=1e-6)   # off-tissue ribbon dropped
    assert record["status"] == "annotated" and record["feature"] == ANNOTATION_FEATURE
    assert np.isclose(record["ribbon_on_consensus_tissue_fraction"], (mask & ribbon).sum() / ribbon.sum())
    assert 0 < record["particles_with_annotation"] < len(X)


def test_annotated_masses_refuse_a_different_particle_grid(tmp_path):
    path, X, nu, diagnostics, *_ = _maps(tmp_path)
    with pytest.raises(ValueError):
        annotated_tissue_masses(path, X, nu, diagnostics["downsample_factor"] * 2)
    with pytest.raises(ValueError):
        annotated_tissue_masses(path, X, nu * 1.5, diagnostics["downsample_factor"])


def test_no_ribbon_means_no_annotation(tmp_path):
    path, X, nu, diagnostics, *_ = _maps(tmp_path, ribbon_on=False)
    masses, record = annotated_tissue_masses(path, X, nu, diagnostics["downsample_factor"])
    assert masses is None and record["status"] == NO_ANNOTATION


# --------------------------------------------------------------------------------------
# Driver: settings, loading, and the term
# --------------------------------------------------------------------------------------

MODEL = {"sigma_var_mm": [4.0, 2.0, 1.0], "sigma_rkhs_mm": [4.0, 2.0], "dens_sigma_mm": 0.5, "gamma": 0.1,
         "c_rotation": 1.0, "c_translation": 1.0, "c_nonrigid": 1.0, "csqpi": 10000.0, "csqlamb": 100.0,
         "eta0": 0.4472135955, "lamb_init": 0.4, "precondition_scale": 1.0, "shooting_time_steps": 3}


def test_settings_default_to_the_original_objective_and_inherit_kernels():
    from scripts.framework_script_AtlasToSectionCrossModalBoundary import anatomical_settings

    settings = anatomical_settings({"model": MODEL})
    assert settings["weight"] == 0.0 and settings["structural_weight"] == 1.0
    assert settings["sigma_var_mm"] == MODEL["sigma_var_mm"] and settings["sigma_var_mm_from"] == "model.sigma_var_mm"
    assert settings["annotation_sigma_mm"] == MODEL["dens_sigma_mm"]
    custom = anatomical_settings({"model": MODEL, "anatomical_supervision": {"weight": 2, "sigma_var_mm": [2.0]}})
    assert custom["weight"] == 2.0 and custom["sigma_var_mm"] == [2.0]
    assert custom["sigma_var_mm_from"] == "anatomical_supervision"
    with pytest.raises(ValueError):
        anatomical_settings({"model": MODEL, "anatomical_supervision": {"lambda": 1}})
    with pytest.raises(ValueError):
        anatomical_settings({"model": MODEL, "anatomical_supervision": {"normalization": "per_start"}})


def _gyri(tmp_path, annotate_left_only=True, target_shift=(0.0, 0.0), status=None, with_annotation=True,
          unannotated_scale=1.0):
    """Source: 1 mm atlas plane, horizontal bands STG (y 10..15), MTG (0..5), ITG (-10..-5) in white matter, plus an
    'other gray' patch.  Target: a window around MTG; the MTG band is annotated (only its left half by default)."""
    g = np.arange(-20.0, 21.0)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    S = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(xx.size)])
    channel = np.full(len(S), 4)
    channel[(S[:, 1] >= 10) & (S[:, 1] <= 15)] = 0
    channel[(S[:, 1] >= 0) & (S[:, 1] <= 5)] = 1
    channel[(S[:, 1] >= -10) & (S[:, 1] <= -5)] = 2
    channel[(S[:, 0] >= 15) & (S[:, 1] <= -15)] = 3
    nu_anat = np.zeros((len(S), 5), np.float32)
    nu_anat[np.arange(len(S)), channel] = 1.0
    nu_sub = project(nu_anat, projection_matrix("gmwm", NAMES)[1])
    window = (np.abs(S[:, 0]) <= 8) & (S[:, 1] >= -3) & (S[:, 1] <= 8)
    T = S[window] + np.array([*target_shift, 0.0])
    nu_T = nu_sub[window].astype(np.float32)
    annotated = (channel[window] == 1) & ((S[window, 0] <= 0) if annotate_left_only else True)
    nu_T[~annotated] *= unannotated_scale
    names = np.asarray(["gray_matter", "white_matter"])
    np.savez(tmp_path / "source.npz", X=S, nu_Sub=nu_sub, nu_Anat=nu_anat, anatomical_feature_names=np.asarray(NAMES),
             coarse_feature_names=names,
             metadata_json=np.asarray(json.dumps({"coordinate_space": "mni_icbm2009b_symmetric_plane"})))
    meta = {"coordinate_space": "qnp_local_in_atlas_plane_mm"}
    if status:
        meta["annotation_supervision"] = {"status": status}
    extra = {}
    if with_annotation:
        extra = {"nu_Annot": (annotated[:, None] * nu_T.sum(1, keepdims=True)).astype(np.float32),
                 "annotation_feature_names": np.asarray([ANNOTATION_FEATURE])}
    np.savez(tmp_path / "target.npz", X=T, nu_Sub=nu_T, coarse_feature_names=names,
             metadata_json=np.asarray(json.dumps(meta)), **extra)
    np.savez(tmp_path / "qc.npz", X=np.zeros((1, 3)), depth_from_pia_um=np.zeros(1))
    config = {"_project_root": str(tmp_path),
              "software": {"xiv_lddmm_repository": str(REPO / "vendor" / "xIV-LDDMM-Particle")}}
    record = {"source_particles": "source.npz", "target_particles": "target.npz", "qc_strip_cells": "qc.npz",
              "target_coordinate_space": "qnp_local_in_atlas_plane_mm", "center_mode": "shared_target",
              "model": MODEL}
    return config, record


def test_load_inputs_semantics(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pykeops")
    from scripts.framework_script_AtlasToSectionCrossModalBoundary import load_inputs

    config, record = _gyri(tmp_path)
    base = load_inputs(config, record)
    assert base["anatomical_term"].startswith("off")
    assert base["anatomical"] is not None and base["anatomical"]["nu_S"].shape == (len(base["S"]), 1)
    active = load_inputs(config, {**record, "anatomical_supervision": {"weight": 1.0}})
    assert active["anatomical_term"] == "active"
    for key in ("S", "nu_S", "T", "nu_T"):          # the structural measures do not depend on the term
        assert np.array_equal(active[key], base[key])

    # A section recorded as unannotated runs the structural objective; a stale archive is an error.
    config, record = _gyri(tmp_path, status="no_annotation", with_annotation=False)
    fallback = load_inputs(config, {**record, "anatomical_supervision": {"weight": 1.0}})
    assert fallback["anatomical_term"].startswith("inactive (section has no HALO annotation)")
    config, record = _gyri(tmp_path, with_annotation=False)
    assert load_inputs(config, record)["anatomical"] is None
    with pytest.raises(ValueError):
        load_inputs(config, {**record, "anatomical_supervision": {"weight": 1.0}})


def _build(config, record, weight):
    import torch
    from preprocess.xmodmap_compat import load_xmodmap
    from scripts.framework_script_AtlasToSectionCrossModalBoundary import build_model, load_inputs

    api = load_xmodmap(config)
    torch.set_default_tensor_type(api.xmodmap.dtype)  # what the import sets; the fixture restores it
    rec = {**record, "anatomical_supervision": {"weight": weight}} if weight is not None else record
    inputs = load_inputs(config, rec)
    return api, inputs, build_model(api, inputs, MODEL, "r000_f0", torch.empty(0).device, torch.float32)


def _anatomical_value(built, shift_mm=(0.0, 0.0)):
    import torch

    term = built["terms"][0]
    shift = torch.tensor([shift_mm], dtype=built["S_tilde"].dtype, device=built["S_tilde"].device) / built["s"]
    return float(term.value(built["S_tilde"] + shift, built["w_S"]))


def test_weight_zero_builds_the_original_model(tmp_path):
    pytest.importorskip("pykeops")
    config, record = _gyri(tmp_path)
    _, _, original = _build(config, record, None)
    _, _, zero = _build(config, record, 0.0)
    _, _, active = _build(config, record, 1.0)
    assert original["terms"] == [] and zero["terms"] == [] and len(active["terms"]) == 1
    assert original["data_loss"].weight == zero["data_loss"].weight == active["data_loss"].weight == 1.0
    assert [float(b) for b in zero["data_loss"].beta] == [float(b) for b in original["data_loss"].beta]
    assert active["terms"][0].weight == 1.0 and active["terms"][0].name == "anatomical"


def test_correct_gyrus_beats_neighbours_and_unannotated_tissue_is_ignored(tmp_path):
    pytest.importorskip("pykeops")
    config, record = _gyri(tmp_path)
    _, _, built = _build(config, record, 1.0)
    complete_miss = sum(0.6 / sig for sig in built["terms"][0].loss.sigmaVar)
    correct = _anatomical_value(built)
    # Translate the atlas so that its STG (y 10..15) or its ITG (y -10..-5) lies on the annotated band (y 0..5).
    on_stg = _anatomical_value(built, (0.0, -10.0))
    on_itg = _anatomical_value(built, (0.0, 10.0))
    assert correct < 0.2 * complete_miss
    assert on_stg > 0.95 * complete_miss and on_itg > 0.95 * complete_miss

    # Scaling or reweighting unannotated tissue changes the structural term, never the anatomical one.
    (tmp_path / "rescaled").mkdir()
    config2, record2 = _gyri(tmp_path / "rescaled", unannotated_scale=0.3)
    _, _, other = _build(config2, record2, 1.0)
    assert _anatomical_value(other) == correct
    import torch
    lamb = torch.tensor(0.4 ** 0.5, dtype=built["w_S"].dtype, device=built["w_S"].device)
    structural = lambda b: float(b["data_loss"](b["S_tilde"], b["w_S"], b["zeta_S"], b["variables"]["pi_ST"] * 1e4,
                                                lamb))
    assert structural(other) != structural(built)


def test_partial_annotation_is_not_penalised_as_a_mismatch(tmp_path):
    pytest.importorskip("pykeops")
    config, record = _gyri(tmp_path, annotate_left_only=True)
    _, _, half = _build(config, record, 1.0)
    (tmp_path / "full").mkdir()
    config_full, record_full = _gyri(tmp_path / "full", annotate_left_only=False)
    _, _, full = _build(config_full, record_full, 1.0)
    complete_miss = sum(0.6 / sig for sig in half["terms"][0].loss.sigmaVar)
    # Half-annotated, correctly placed: the unannotated half of the atlas MTG is censored, not a mismatch.
    assert _anatomical_value(half) < 0.2 * complete_miss
    assert abs(_anatomical_value(half) - _anatomical_value(full)) < 0.1 * complete_miss


# --------------------------------------------------------------------------------------
# Registration QC figure
# --------------------------------------------------------------------------------------

def test_similarity_fit_recovers_scale_rotation_and_residual():
    from scripts.framework_script_AtlasToSectionCrossModalBoundary import _similarity_fit

    rng = np.random.default_rng(0)
    A = rng.normal(size=(50, 2)) * 10
    angle = np.deg2rad(12.0)
    R = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    B = 1.15 * A @ R.T + np.array([3.0, -2.0])
    fit = _similarity_fit(A, B)
    assert np.isclose(fit["scale"], 1.15) and np.isclose(fit["rotation_deg"], 12.0)
    assert not fit["reflection"] and fit["residual_rms_mm"] < 1e-9
    bent = B + np.column_stack([np.zeros(50), 0.5 * np.sin(A[:, 0])])
    assert _similarity_fit(A, bent)["residual_rms_mm"] > 0.1


def _qc_payload(anatomical=True, channels=True):
    g = np.arange(-5.0, 6.0)
    yy, xx = np.meshgrid(g, g, indexing="ij")
    S0 = np.column_stack([xx.ravel(), yy.ravel()])
    n = len(S0)
    S1, T = S0 * 1.1 + 0.5, S0[: n // 2] + 0.3
    channel = np.where(S0[:, 1] > 1, 1, np.where(S0[:, 1] < -2, 2, 4))
    values = np.eye(5)[channel]
    payload = {
        "title": "synthetic", "axis_labels": ("x (mm)", "z (mm)"), "transform_label": "similarity",
        "source_start": S0, "w_source_start": np.ones(n), "source_end": S1, "w_source_end": np.full(n, 1.21),
        "target": T, "w_target": np.ones(len(T)),
        "zeta_source": np.eye(2)[(channel == 4).astype(int)], "zeta_target": np.eye(2)[(T[:, 1] < 0).astype(int)],
        "structural_source_names": ["gray_matter", "white_matter"],
        "structural_target_names": ["gray_matter", "white_matter"],
        "structural_support_start": np.ones(n), "structural_support_end": np.linspace(0, 1, n),
        "pi_structural": np.array([[0.9, 0.1], [0.2, 0.8]]), "pi_structural_status": "learned (optimised)",
        "pi_structural_initial": np.full((2, 2), 1 / 3), "summary_lines": ["INITIAL test", "FLOW test"],
        "atlas_channels": {"names": NAMES, "values": values} if channels else None, "anatomical": None,
    }
    if anatomical:
        gx, gy = np.meshgrid(np.linspace(-6, 6, 40), np.linspace(-6, 6, 40))
        annotated = np.where(T[:, 1] > 1, 1.0, 0.0)
        payload["anatomical"] = {
            "channel_names": NAMES, "source_channels": values, "zeta_mtg": (channel == 1).astype(float),
            "target_annotated": annotated, "annotated_fraction": float(annotated.mean()),
            "mask_end": np.linspace(0, 1, n), "mask_grid": (gx, gy, (gy > 1).astype(float)),
            "landing_label": np.full(len(T), 1), "annotated_landing": {"MTG_gray_matter": 1.0},
            "in_objective": True}
    return payload


@pytest.mark.parametrize("anatomical,channels", [(True, True), (False, True), (False, False)])
def test_registration_qc_figure_renders(tmp_path, anatomical, channels):
    pytest.importorskip("pykeops")
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from preprocess.xmodmap_compat import load_xmodmap
    from visualization.xiv_trajectory import registration_qc_figure

    load_xmodmap({"_project_root": str(REPO), "software": {"xiv_lddmm_repository": "vendor/xIV-LDDMM-Particle"}})
    figure = registration_qc_figure(_qc_payload(anatomical, channels))
    # 9 spatial panels + pi matrix + text panel; all spatial panels share one frame
    assert len(figure.axes) >= 11
    spatial = figure.axes[:9]
    assert len({tuple(np.round(a.get_xlim(), 6)) for a in spatial}) == 1
    figure.savefig(tmp_path / "qc.png", dpi=60)
    plt.close(figure)


# --------------------------------------------------------------------------------------
# Censored (default) vs uncensored anatomical term
# --------------------------------------------------------------------------------------

def test_censoring_setting_defaults_to_annotation_and_validates():
    from scripts.framework_script_AtlasToSectionCrossModalBoundary import anatomical_settings

    assert anatomical_settings({"model": MODEL})["censoring"] == "annotation"
    assert anatomical_settings({"model": MODEL, "anatomical_supervision": {"censoring": "none"}})["censoring"] == "none"
    with pytest.raises(ValueError):
        anatomical_settings({"model": MODEL, "anatomical_supervision": {"censoring": "tissue"}})


def test_uncensored_term_is_the_ordinary_varifold_distance_and_has_no_plateau(tmp_path):
    pytest.importorskip("pykeops")
    import torch

    config, record = _gyri(tmp_path)
    _, _, censored = _build(config, record, 1.0)
    _, _, default = _build(config, {**record, "anatomical_supervision": {"weight": 1.0, "censoring": "annotation"}}, None)
    _, _, plain = _build(config, {**record, "anatomical_supervision": {"weight": 1.0, "censoring": "none"}}, None)
    assert censored["terms"][0].loss.censors and default["terms"][0].loss.censors and not plain["terms"][0].loss.censors
    assert _anatomical_value(default) == _anatomical_value(censored)
    # same kernels, same target measure and normalisation
    assert plain["terms"][0].loss.sigmaVar == censored["terms"][0].loss.sigmaVar
    assert [float(b) for b in plain["terms"][0].loss.beta] == [float(b) for b in censored["terms"][0].loss.beta]
    # uncensored: the atlas MTG outside the (half) annotation costs, so it is never below the censored value here
    assert _anatomical_value(plain) > _anatomical_value(censored)
    # translate the atlas 25 mm away from the annotated band: censored is flat, uncensored still has a slope
    def slope(built, t_mm):
        term = built["terms"][0]
        t = torch.tensor([[0.0, t_mm]], dtype=built["S_tilde"].dtype, device=built["S_tilde"].device,
                         requires_grad=True)
        value = term.value(built["S_tilde"] + t / built["s"], built["w_S"])
        return float(torch.autograd.grad(value, t)[0][0, 1])
    assert abs(slope(censored, -12.0)) < 1e-6
    assert slope(plain, -12.0) < 0     # moving the atlas up, back towards the band, lowers the term



# --------------------------------------------------------------------------------------
# Structural feature map: learned (default) vs fixed identity
# --------------------------------------------------------------------------------------

def test_identity_structural_map_is_exact_fixed_and_keeps_the_normalisation(tmp_path):
    pytest.importorskip("pykeops")
    import torch

    config, record = _gyri(tmp_path)
    _, _, learned = _build(config, {**record, "anatomical_supervision": {"weight": 1.0, "censoring": "none"}}, None)
    _, _, ident = _build(config, {**record, "structural_feature_map": "identity",
                                  "anatomical_supervision": {"weight": 1.0, "censoring": "none"}}, None)
    assert learned["structural_feature_map"] == "learned" and "pi_ST" in learned["to_optimize"]
    assert ident["structural_feature_map"] == "identity" and "pi_ST" not in ident["to_optimize"]
    seen = ident["variables"]["pi_ST"] * ident["precond"]["pi_ST"]          # what the data loss squares
    assert torch.equal(seen ** 2, torch.eye(2, dtype=seen.dtype, device=seen.device))
    assert not ident["variables"]["pi_ST"].requires_grad and ident["pi_loss"].weight == 0.0
    # same normalisation constant as the learned map: only pi changes
    assert [float(b) for b in ident["data_loss"].beta] == [float(b) for b in learned["data_loss"].beta]
    assert ident["terms"][0].loss.censors == [] and ident["terms"][0].pi_ST.tolist() == [[1.0]]


def test_identity_structural_map_needs_matching_features(tmp_path):
    pytest.importorskip("pykeops")
    config, record = _gyri(tmp_path)
    with np.load(tmp_path / "target.npz") as archive:
        data = dict(archive)
    data["coarse_feature_names"] = np.asarray(["class_a", "class_b"])
    np.savez(tmp_path / "target.npz", **data)
    with pytest.raises(ValueError):
        _build(config, {**record, "structural_feature_map": "identity"}, None)
    _build(config, record, None)        # the learned (cross-modal) default still accepts different feature names


# xIV driver: fixed source-feature projections (moved from test_atlas.py: they exercise the driver)

def test_xiv_source_projection(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pykeops")
    from scripts.framework_script_AtlasToSectionCrossModalBoundary import project_source_features

    rng = np.random.default_rng(1)
    nu_anat = (rng.integers(0, 5, size=(20, 5)) * 0.25).astype(np.float32)
    nu_sub = project(nu_anat, projection_matrix("gmwm", NAMES)[1])
    path = tmp_path / "plane.npz"
    np.savez(path, nu_Anat=nu_anat, nu_Sub=nu_sub, anatomical_feature_names=np.asarray(NAMES))
    with np.load(path) as archive:
        nu, names = project_source_features(archive, "gmwm")
        assert names == ["gray_matter", "white_matter"] and np.array_equal(nu, nu_sub) and nu.dtype == np.float32
        nu, names = project_source_features(archive, "mtg_gm")
        assert names == ["MTG_gray_matter"] and np.array_equal(nu[:, 0], nu_anat[:, 1])
        nu, names = project_source_features(archive, "anatomical")
        assert names == NAMES and np.array_equal(nu, nu_anat)
    np.savez(path, nu_Anat=nu_anat, nu_Sub=nu_sub + 1, anatomical_feature_names=np.asarray(NAMES))
    with np.load(path) as archive, pytest.raises(ValueError):
        project_source_features(archive, "gmwm")


def test_xiv_load_inputs_projection_keeps_particles_with_mass(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("pykeops")
    from scripts.framework_script_AtlasToSectionCrossModalBoundary import load_inputs

    # Pixel-level one-hot source: 2 MTG, 1 STG, 1 other gray, 2 white particles.
    nu_anat = np.zeros((6, 5), np.float32)
    nu_anat[[0, 1], 1] = nu_anat[2, 0] = nu_anat[3, 3] = nu_anat[[4, 5], 4] = 0.25
    S = np.column_stack([np.arange(6.0), np.zeros(6), np.zeros(6)])
    gmwm = projection_matrix("gmwm", NAMES)[1]
    np.savez(tmp_path / "source.npz", X=S, nu_Sub=project(nu_anat, gmwm), nu_Anat=nu_anat,
             anatomical_feature_names=np.asarray(NAMES), coarse_feature_names=np.asarray(["gray_matter", "white_matter"]),
             metadata_json=np.asarray(json.dumps({"coordinate_space": "mni_icbm2009b_symmetric_plane"})))
    np.savez(tmp_path / "target.npz", X=S[:3], nu_Sub=np.full((3, 2), 0.1, np.float32),
             coarse_feature_names=np.asarray(["gray_matter", "white_matter"]),
             metadata_json=np.asarray(json.dumps({"coordinate_space": "qnp_local_in_atlas_plane_mm"})))
    np.savez(tmp_path / "qc.npz", X=np.zeros((1, 3)), depth_from_pia_um=np.zeros(1))
    config = {"_project_root": str(tmp_path)}
    record = {"source_particles": "source.npz", "target_particles": "target.npz", "qc_strip_cells": "qc.npz",
              "target_coordinate_space": "qnp_local_in_atlas_plane_mm", "center_mode": "shared_target"}
    base = load_inputs(config, record)
    assert base["source_feature_projection"] is None and base["source_names"] == ["gray_matter", "white_matter"]
    same = load_inputs(config, {**record, "source_feature_projection": "gmwm"})
    assert np.array_equal(same["S"], base["S"]) and np.array_equal(same["nu_S"], base["nu_S"])
    full = load_inputs(config, {**record, "source_feature_projection": "anatomical"})
    assert np.array_equal(full["S"], base["S"]) and full["nu_S"].shape == (6, 5)
    mtg = load_inputs(config, {**record, "source_feature_projection": "mtg_gm"})
    assert mtg["source_names"] == ["MTG_gray_matter"]
    assert np.array_equal(mtg["S"], base["S"][[0, 1]]) and np.all(mtg["nu_S"] > 0)
