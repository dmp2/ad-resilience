import numpy as np

from qnp_mapping.hippocampus_rigid import warped
from qnp_mapping.hippocampus_audit import endpoints
from qnp_mapping.hippocampus_measures import fit_appearance, indexed_reference


def test_appearance_uses_only_tissue_and_its_native_area():
    rgb = np.full((9, 10, 3), 255, dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], bool)
    mask[1:9, 1:9] = True
    for i, color in enumerate(([30, 80, 90], [200, 30, 90], [120, 120, 120], [200, 210, 250])):
        rgb[1 + 2 * i:3 + 2 * i, 1:9] = color
    label, centers, size = fit_appearance(rgb, mask, [255., 255., 255.])
    np.testing.assert_array_equal(label > 0, mask)
    assert len(centers) == 4 and size == mask.sum()
    X, nu, _ = indexed_reference(label, (.02, .01), 4, .001)
    assert len(X) == mask.sum()
    np.testing.assert_array_equal((nu > 0).sum(axis=1), 1)
    np.testing.assert_allclose(nu.sum(axis=0), 16 * .02 * .01)


def test_warped_moves_xy_in_physical_units_with_anisotropic_pixels():
    image = np.zeros((9, 11), np.uint8)
    image[3, 4] = 7
    pose = np.eye(3)
    pose[:2, 2] = [.2, -.1]
    actual = warped(image, (.10, .20), (.10, .20), image.shape, pose)
    assert actual[2, 5] == 7 and actual.sum() == 7


def test_double_endpoint_audit_has_zero_exact_error():
    x = np.array([[0., 0., 0.], [1., 0., 0.]])
    w = np.eye(2)
    archive = dict(X=x, nu=w, X_initial=x + [0., .3, 0.], nu_initial=w,
                   metadata_json='{"approximation_gaussian_exp_minus_d2_over_sigma2_mm": 1, "status": "jointly_optimized"}')
    result = endpoints(x, w, {"1": archive}, "cpu")["1"]
    assert result["verified"] and result["start_iv_squared"] > .1
    assert abs(result["end_iv_squared"]) < 1e-12
