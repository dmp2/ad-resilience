import matplotlib.pyplot as plt
import numpy as np
import pytest

from qnp_mapping.hippocampus_preparation import halo_contours, image_plot
from preprocess.qnp_hippocampus import crop_transform, halo_to_native_baseline, transform_xy


def test_native_rgb_and_halo_share_asymmetric_decimated_row_centers():
    rgb = np.zeros((16, 22, 3), dtype=np.uint8)
    mask = np.zeros(rgb.shape[:2], dtype=bool)
    mask[2:6, 4:10] = True
    rgb[mask] = (255, 10, 0)
    px = np.array([.2, .3])
    fig, ax = plt.subplots()
    original_contour = ax.contour
    contours = []

    def capture(*args, **kwargs):
        contours.append(original_contour(*args, **kwargs))

    ax.contour = capture
    try:
        image_plot(ax, rgb[::2, ::2], px * 2)
        halo_contours(ax, {"CA2-L": mask}, px, step=2)
        assert ax.yaxis_inverted()
        assert ax.images[0].origin == "upper"
        np.testing.assert_allclose(np.asarray(ax.images[0].get_extent()), [-.3, 6.3, 3., -.2])
        points = contours[0].allsegs[0][0]
        np.testing.assert_allclose(points.min(0), [.9, .2])
        np.testing.assert_allclose(points.max(0), [2.7, 1.])
    finally:
        plt.close(fig)


def test_known_noncentral_rotated_wsi_landmark_reaches_native_crop_once():
    source = (300, 480)
    downsample = crop_transform(source, (75, 120), (4, 11))
    flip = halo_to_native_baseline(source, rotated_180=True)
    # HALO xy=(427, 255) is native level-0 xy=(52, 44).
    point = transform_xy(np.array([[427., 255.]]), downsample @ flip)
    np.testing.assert_array_equal(point, [[2., 7.]])
    np.testing.assert_allclose(point * [.008, .009], [[.016, .063]])


def test_asymmetric_texture_and_halo_share_saved_inverse():
    pytest.importorskip("pyvista")
    from visualization.figures_hippocampus import transform_rings
    from visualization.anatomy3d import crop_perimeter, textured_section

    class Plot:
        def add_mesh(self, mesh, **kwargs):
            if "texture" in kwargs:
                self.mesh, self.texture = mesh, kwargs["texture"]
            else:
                self.border, self.border_style = mesh, kwargs
                return self

        @property
        def mapper(self):
            return self

        def SetResolveCoincidentTopologyToPolygonOffset(self):
            pass

        def SetRelativeCoincidentTopologyLineOffsetParameters(self, factor, units):
            self.depth_offset = (factor, units)

    rgb = np.zeros((4, 7, 3), dtype=np.uint8)
    rgb[0, 1] = (255, 0, 0)
    rgb[-1, -2] = (0, 0, 255)
    inverse = lambda xy: np.asarray(xy) @ np.array([[0., -2.], [2., 0.]]) + [6., 13.]
    plot = Plot()
    tissue = rgb.any(axis=2)
    px = [.4, .3]
    xyz = textured_section(plot, rgb, tissue, px, inverse, -16.)
    top, bottom = 0, 40 * 41
    np.testing.assert_allclose(plot.mesh.active_texture_coordinates[[top, bottom]], [[0, 1], [0, 0]])
    np.testing.assert_allclose(xyz[[top, bottom]], [[5.6, -16., 13.3], [8.8, -16., 13.3]])
    pixels = np.asarray(plot.texture.to_image().active_scalars).reshape(4, 7, 4)
    np.testing.assert_array_equal(pixels[0, -2], [0, 0, 255, 255])
    np.testing.assert_array_equal(pixels[-1, 1], [255, 0, 0, 255])
    assert pixels[0, 0, 3] == 0
    edge = inverse(crop_perimeter(tissue.shape, px))
    expected = np.column_stack((edge[:, 0], np.full(len(edge), -16.), edge[:, 1]))
    np.testing.assert_allclose(plot.border.points, np.vstack([expected, expected[:1]]))
    assert plot.border_style == {"color": "#2a78d6", "line_width": 3., "lighting": False}
    assert plot.depth_offset == (0, -12)
    rings = {"CA2-L": [{"xy_crop_mm": [[.3, 0.], [.3, .4], [.6, .4]],
                       "xyz_mni": [[6., -16., 12.4], [6.8, -16., 12.4], [6.8, -16., 11.8]], "negative_roa": False}]}
    _, error = transform_rings(rings, inverse, -16.)
    assert error < 1e-12


def test_nonlinear_image_border_preserves_warped_edge_samples(monkeypatch):
    pytest.importorskip("pyvista")
    import visualization.anatomy3d as renderer

    class Plot:
        def add_mesh(self, mesh, **kwargs):
            self.mesh = mesh

    captured = []
    monkeypatch.setattr(renderer, "draw_image_border", lambda plot, points: captured.append(points))
    rgb = np.zeros((12, 20, 3), dtype=np.uint8)
    tissue = np.zeros(rgb.shape[:2], dtype=bool)
    px = [.3, .2]
    warp = lambda xy: np.column_stack((xy[:, 0], xy[:, 1] + .12 * xy[:, 0] ** 2))
    xyz = renderer.textured_section(Plot(), rgb, tissue, px, warp, -36.5)
    border, = captured
    edge = warp(renderer.crop_perimeter(tissue.shape, px))
    np.testing.assert_allclose(border[:, [0, 2]], edge)
    np.testing.assert_array_equal(border, xyz[renderer.image_perimeter_index((41, 41))])
    midpoint = border[20, 2]
    assert midpoint < (border[0, 2] + border[40, 2]) / 2
