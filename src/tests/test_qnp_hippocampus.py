import numpy as np
import pytest

from preprocess.qnp_hippocampus import (
    SUBFIELDS, add_nearby_fragments, add_reviewed_anchors, component_evidence, compress_section,
    crop_transform, halo_polygons, halo_to_native_baseline, rasterize, section_particles, split_reviewed_contact, transform_xy,
)


def test_halo_native_scale_crop_and_hole(tmp_path):
    path = tmp_path / "subfield.annotations"
    path.write_text('''<Annotations><Annotation Name="CA2-R"><Regions>
        <Region NegativeROA="0"><V X="30" Y="20"/><V X="70" Y="20"/>
        <V X="70" Y="60"/><V X="30" Y="60"/></Region>
        <Region NegativeROA="1"><V X="42" Y="32"/><V X="58" Y="32"/>
        <V X="58" Y="48"/><V X="42" Y="48"/></Region>
        </Regions></Annotation></Annotations>''')
    polygons = halo_polygons([path])
    xy = polygons["CA2-R"][0][0]
    transform = crop_transform((100, 160), (50, 40), (8, 5))
    local = transform_xy(xy, transform)
    np.testing.assert_allclose(local[0], [2.5, 2.0])
    np.testing.assert_allclose(transform_xy(local, np.linalg.inv(transform)), xy)
    label = rasterize(polygons, (25, 18), transform)["CA2-R"]
    assert label[2, 3] and not label[10, 7] and not label[0, 0]


def test_laterality_from_halo_and_close_fragments_only():
    labels = np.zeros((9, 24), dtype=int)
    for i, sl in enumerate((np.s_[2:6, 1:5], np.s_[2:6, 17:21], np.s_[2:4, 6:7],
                            np.s_[2:4, 10:12], np.s_[7:9, 17:21]), start=1):
        labels[sl] = i
    mask = labels > 0
    mask[2, 1] = False  # filled component labels may include holes in tissue support
    anatomical_r = (labels == 1) | ((labels == 5) & (np.indices(labels.shape)[1] == 17))
    anatomical_l = (labels == 2) | ((labels == 5) & (np.indices(labels.shape)[1] == 20))
    found, records = component_evidence(labels, mask, {"DG-R": anatomical_r, "DG-L": anatomical_l}, 0.01)
    add_nearby_fragments(found, records, (0.1, 0.1))
    assert [records[i]["hemisphere"] for i in range(1, 6)] == ["R", "L", "R", None, None]
    assert records[5]["evidence"] == "conflicting HALO"
    assert records[1]["tissue_mm2"] == pytest.approx(.15)
    np.testing.assert_array_equal(found > 0, mask)


def test_rotated_halo_coordinates_enter_native_crop_without_rotating_image():
    shape = (101, 161)
    halo_frame = halo_to_native_baseline(shape, rotated_180=True)
    native_to_crop = crop_transform(shape, (50, 40), (8, 5))
    original = np.array([[150., 80.], [124., 53.]])
    native = np.array([[10., 20.], [36., 47.]])
    combined = native_to_crop @ halo_frame
    np.testing.assert_allclose(transform_xy(original, combined), transform_xy(native, native_to_crop))
    np.testing.assert_allclose(transform_xy(transform_xy(original, combined), np.linalg.inv(combined)), original)
    assert np.linalg.det(combined[:2, :2]) > 0


def test_reviewed_contact_partition_preserves_tissue_and_detects_bad_anchors():
    mask = np.zeros((14, 22), dtype=bool)
    mask[2:11, 1:9] = mask[2:11, 13:21] = mask[6, 9:13] = True
    anchors = {"R": {"level_pixel_rc": [6, 4]}, "L": {"level_pixel_rc": [6, 16]}}
    split = split_reviewed_contact(mask.astype(int), mask, (.1, .1), anchors)
    labels, records = component_evidence(split, mask, {}, .01)
    add_reviewed_anchors(labels, records, anchors)
    assert records[labels[6, 4]]["hemisphere"] == "R"
    assert records[labels[6, 16]]["hemisphere"] == "L"
    assert 70 <= (labels == 1).sum() <= 76
    np.testing.assert_array_equal(labels > 0, mask)
    with pytest.raises(ValueError):
        add_reviewed_anchors(labels, records, {"L": {"level_pixel_rc": [0, 0]}})


def test_particle_supports_conserve_area_and_exclude_conflicts():
    mask = np.ones((11, 17), bool)
    mask[:3, :4] = False
    white = np.full(mask.shape, .3)
    od = np.indices(mask.shape)[1] % 8
    halo = np.zeros((len(SUBFIELDS), *mask.shape), bool)
    halo[0, :4, :8] = True
    halo[1, 1:7, 6:10] = True
    px = (.09, .07)
    area = np.prod(px)
    dense = section_particles(mask, px, white, od, halo, .25)
    compressed = compress_section(dense, .5)
    for field in ("nu_Tissue", "nu_Sub", "nu_All", "nu_Annot", "annotation_support_mm2",
                  "annotation_union_mm2", "annotation_conflict_mm2"):
        np.testing.assert_allclose(dense[field].sum(axis=0), compressed[field].sum(axis=0), atol=1e-13)
    np.testing.assert_allclose(dense["nu_Sub"].sum(axis=1), dense["nu_Tissue"][:, 0])
    np.testing.assert_allclose(dense["nu_All"].sum(axis=1), dense["nu_Tissue"][:, 0])
    assert dense["nu_Tissue"].sum() == pytest.approx(mask.sum() * area)
    assert dense["annotation_conflict_mm2"].sum() == pytest.approx(6 * area)
    np.testing.assert_allclose(dense["annotation_support_mm2"] + dense["annotation_conflict_mm2"],
                               dense["annotation_union_mm2"])
    # The first occupied block is at rows 0–2 and columns 3–5.
    np.testing.assert_allclose(dense["X"][0], [4 * px[1], px[0], 0.])


def test_atlas_projection_preserves_context_and_leaves_tec_unknown():
    from qnp_mapping.hippocampus_atlas import fixed_projection, qnp_projection
    from section_mapping.atlas import project

    atlas = project(np.eye(4), fixed_projection([60, 62, 220, 749], [60, 62, 63], [749]))
    np.testing.assert_array_equal(atlas, [[1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 1, 0]])
    qnp = project(np.eye(len(SUBFIELDS)), qnp_projection())
    np.testing.assert_array_equal(qnp[-2:], [[0, 1], [0, 0]])
