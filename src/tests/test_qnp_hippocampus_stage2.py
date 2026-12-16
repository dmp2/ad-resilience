import numpy as np

from qnp_mapping.hippocampus_job import MappingJob


def test_restricted_plane_preserves_distinct_native_label_mass_and_mni_coordinates():
    job = MappingJob.__new__(MappingJob)
    job.affine = np.diag([.5, .5, .5, 1.])
    job.affine[:3, 3] = [-25., -36.5, -9.]
    job.spacing = .5
    job.axes = [job.affine[i, 3] + np.arange(n) * .5 for i, n in enumerate((3, 2, 2))]
    job.restricted = np.zeros((3, 2, 2), dtype=int)
    job.restricted[0, 0, :] = [62, 63]
    job.restricted[2, 0, 1] = 62
    job.restricted[1, 1, 0] = 60

    points, mass, codes = job.plane(-36.5)

    np.testing.assert_array_equal(codes, [62, 63])
    np.testing.assert_array_equal(points, [[-25., -9.], [-25., -8.5], [-24., -8.5]])
    np.testing.assert_array_equal(mass, [[.25, 0], [0, .25], [.25, 0]])


def test_approximate_halo_projection_uses_feature_names_and_excludes_tec():
    job = MappingJob.__new__(MappingJob)
    job.context = True
    archive = {
        "X": np.array([[1., 2., 0.], [2., 3., 0.], [3., 4., 0.]]),
        "feature_names": ["TEC-L", "CA4-L", "EC-L", "DG-L", "SB-L", "CA1-L", "CA2-L", "CA3-L"],
        "nu": np.array([[9., 1., 4., 3., 1., 2., 2., 3.], [2., 0., 0., 0., 0., 0., 0., 0.],
                        [0., 0., 2., 0., 0., 0., 0., 0.]]),
    }
    job.section = lambda *_args, **_kwargs: archive

    xy, mass, _ = job.target_scan("NEUN", .5)
    np.testing.assert_array_equal(xy, [[1., 2.], [3., 4.]])
    np.testing.assert_array_equal(mass, [[12., 4.], [0., 2.]])
    xy, mass, _ = job.target_scan("NEUN", .5, include_context=False)
    np.testing.assert_array_equal(xy, [[1., 2.]])
    np.testing.assert_array_equal(mass, [[12.]])
