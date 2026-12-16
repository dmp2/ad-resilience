"""Atlas set-up and the atlas-plane -> xIV input writer for QNP sections.

``atlas_setup`` loads the configured atlas with its label, anatomical-channel and projection
tables; ``write_xiv_inputs`` writes the atlas-plane source particles (``nu_Anat`` one-hot
channels), the QNP target mapped into the plane and ribbon QC points for one placement, with the
anatomical-channel checks of ``_anatomy_checks``.  The stacking hand-off
(:func:`qnp_mapping.stacking_workflow.run_export_stacking`) calls it.

The legacy tilted-plane scan, plane export, post-fit evaluation and atlas-feature figures were
historical stages of ``map_qnp_sections.py``; they are at tag ``qnp_anatomy_preconsolidation_20261216``.
The plane search, scoring, landing and pial-distance computations they used remain in
:mod:`section_mapping`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from config_setup.project_config import resolve_path
from section_mapping.atlas import (FINE_ORDER_TAIL, landing_fractions, load_atlas,
                                   plane_geometry, plane_id, plane_particles)



def atlas_setup(config: dict, scan: dict) -> dict[str, Any]:
    """The job's atlas (``atlas_scan`` block): labels, tables, decoded names, target centroid."""

    return load_atlas(resolve_path(config, scan["annotation_nifti"]), resolve_path(config, scan["terminology_csv"]),
                      white_matter_codes=scan["white_matter_codes"], drop_codes=scan["drop_codes"],
                      fine_regions=scan["fine_regions"],
                      gray_regions=scan.get("anatomical_features", {}).get("gray_regions", ("STG", "MTG", "ITG")),
                      hemisphere=scan.get("hemisphere", "left"))


# --------------------------------------------------------------------------------------
# Stage: scan
# --------------------------------------------------------------------------------------


_WORKER: dict[str, Any] = {}


# --------------------------------------------------------------------------------------
# Stage: summarize
# --------------------------------------------------------------------------------------


# --------------------------------------------------------------------------------------
# Stage: export
# --------------------------------------------------------------------------------------


def write_xiv_inputs(config, scan, atlas, plane, t, target, annotation, paths, record_file: Path, *, plane_status: str,
                     uncertainty: str, record_extra: dict | None = None) -> dict:
    """Write the xIV source (atlas plane), target (section in the plane) and ribbon QC points, plus a record.

    ``plane`` = (pitch, yaw, y0); ``t`` the section -> plane ``Similarity2D`` (x = QNP local mm,
    p = A (x - tau)); ``target`` = (X, nu, metadata, file) of the section in the QNP local frame;
    ``annotation`` = (masses or None, record) in QNP mm^2, or None.  Target positions are
    ``t.section_to_moving(X)`` and every target mass is multiplied by scale^2 (atlas-plane area).
    """

    from preprocess.particle_utils import FeatureDefinition, save_particle_archive
    from preprocess.qnp_particles import ANNOTATION_FEATURE
    from preprocess.xmodmap_compat import entropy_numpy, load_xmodmap, write_vtk_xyz
    from section_mapping.alignment import FootprintScorer
    from section_mapping.atlas import projection_matrix, projection_metadata, project

    pitch, yaw, y0 = plane
    pid = plane_id(pitch, yaw, y0)
    X_q, nu_q, meta_q, target_file = target
    origin, u, v, n = plane_geometry(atlas, pitch, yaw, y0)
    export = scan["export"]
    spacing = float(export["bin_mm"])
    P, nu_coarse = plane_particles(atlas, scan, origin, u, v, spacing, 1, "coarse")
    _, nu_fine = plane_particles(atlas, scan, origin, u, v, spacing, 1, "fine")
    _, nu_anat = plane_particles(atlas, scan, origin, u, v, spacing, 1, "anatomical")
    if len(P) != len(nu_fine) or len(P) != len(nu_anat):
        raise RuntimeError("coarse, fine and anatomical plane particles differ; check the label tables")
    anat_names = list(atlas["anatomical"])
    if not np.array_equal(project(nu_anat, projection_matrix("gmwm", anat_names)[1]), nu_coarse):
        raise RuntimeError("gmwm projection of the anatomical features differs from the gray/white features")
    # Default: keep only atlas particles near the rigidly placed section.  With
    # restrict_source_to_footprint: false the whole in-plane window (half_width_mm) is kept, so
    # neighbouring gyri (STG, insula, FuG, ...) stay in the source; xIV's support censors them.
    restrict = bool(export.get("restrict_source_to_footprint", True))
    if restrict:
        support = FootprintScorer(X_q[:, :2], nu_q, [1.0], footprint_sigma_mm=float(export["support_sigma_mm"]))
        keep = support.footprint(t.moving_to_section(P[:, :2])) > float(export["support_min_weight"])
    else:
        keep = np.ones(len(P), dtype=bool)
    regions = list(scan["fine_regions"]) + list(FINE_ORDER_TAIL)
    features = FeatureDefinition(fine_ids=tuple(range(len(regions))), fine_names=tuple(regions),
                                 coarse_names=("gray_matter", "white_matter"),
                                 fine_to_coarse=tuple(1 if r == "white_matter" else 0 for r in regions))
    plane_meta = {"origin_mm": origin.tolist(), "u_axis": u.tolist(), "v_axis": v.tolist(), "normal": n.tolist(),
                  "pitch_deg": pitch, "yaw_deg": yaw, "y0_mm": y0,
                  "plane_id": pid, "reslice": "nearest-neighbour labels on a regular in-plane grid",
                  "inverse": "world = origin + plane_X[:, 0] * u_axis + plane_X[:, 1] * v_axis",
                  "status": plane_status}
    api = load_xmodmap(config)
    writer = lambda points, arrays, names, filename: write_vtk_xyz(api, points, arrays, names, filename)
    entropy = lambda nu: entropy_numpy(api, nu)
    save_particle_archive(paths["source_npz"], P[keep], nu_coarse[keep], nu_fine[keep], features, {
        "particle_role": "source_atlas_plane", "coordinate_space": "mni_icbm2009b_symmetric_plane",
        "plane": plane_meta, "atlas_annotation": str(resolve_path(config, scan["annotation_nifti"])),
        "label_grouping": {"white_matter_codes": scan["white_matter_codes"], "drop_codes": scan["drop_codes"],
                           "fine_regions": scan["fine_regions"], "gray_matter": "every other non-zero code"},
        "support_restriction": ({"rule": "QNP footprint weight at the rigidly placed position > support_min_weight",
                                 **{k: export[k] for k in ("support_sigma_mm", "support_min_weight")}} if restrict else
                                {"rule": "none: the whole in-plane window (restrict_source_to_footprint false)",
                                 "half_width_mm": scan["half_width_mm"]}),
        "anatomical_features": {"key": "nu_Anat", "names": anat_names,
                                "rule": "one-hot label channels (section_mapping/atlas.py); nu_Sub = gmwm projection",
                                "projections": projection_metadata(anat_names)},
        "mass_units": "mm^2 (in-plane pixel area)"}, vtk_writer=writer, entropy_function=entropy,
        extra_arrays={"nu_Anat": nu_anat[keep].astype(np.float32),
                      "anatomical_feature_names": np.asarray(anat_names, dtype=str)})

    Y = t.section_to_moving(X_q[:, :2])
    target_X = np.column_stack([Y, np.zeros(len(Y))])
    similarity = {**t.as_dict(), "from": "qnp_local_mm", "to": "atlas plane mm", "plane_id": pid,
                  "uncertainty": uncertainty}
    target_meta = {**meta_q, "particle_role": "target_qnp_in_atlas_plane",
                   "coordinate_space": "qnp_local_in_atlas_plane_mm", "source_particles": str(target_file),
                   "similarity_qnp_local_to_plane": similarity, "plane": plane_meta,
                   "mass_units": "mm^2 in atlas-plane units (QNP area * scale^2)"}
    target_extra = None
    if annotation is not None:
        masses, annotation_record = annotation
        target_meta["annotation_supervision"] = {**annotation_record, "key": "nu_Annot",
                                                 "mass_units": "mm^2 in atlas-plane units (annotated area * scale^2)"}
        if masses is not None:
            target_extra = {"nu_Annot": (masses * t.scale ** 2).astype(np.float32),
                            "annotation_feature_names": np.asarray([ANNOTATION_FEATURE], dtype=str)}
    save_particle_archive(paths["target_npz"], target_X, nu_q * t.scale ** 2, nu_q * t.scale ** 2,
                          FeatureDefinition((0, 1), ("gray_matter", "white_matter"), ("gray_matter", "white_matter"), (0, 1)),
                          target_meta, vtk_writer=writer, entropy_function=entropy, extra_arrays=target_extra)
    with np.load(resolve_path(config, scan["ribbon_points"])) as archive:
        ribbon_X, depth = archive["X"][:, :2].astype(np.float64), archive["depth_from_pia_um"]
    ribbon_plane = t.section_to_moving(ribbon_X)
    np.savez_compressed(paths["qc_points_npz"], X=np.column_stack([ribbon_plane, np.zeros(len(ribbon_plane))]).astype(np.float32),
                        depth_from_pia_um=depth, depth_units=np.asarray("um of QNP (unscaled) tissue"),
                        coordinate_space=np.asarray("qnp_local_in_atlas_plane_mm"))
    record = {"plane": plane_meta, "similarity_qnp_local_to_plane": similarity, "source_particles": int(keep.sum()),
              "source_area_mm2": float(nu_coarse[keep].sum()), "target_particles": int(len(Y)),
              "target_area_mm2_plane_units": float((nu_q * t.scale ** 2).sum()),
              "rigid_ribbon_landing": landing_fractions(atlas, t, origin, u, v, ribbon_X, regions),
              "paths": {k: str(p) for k, p in paths.items()}}
    if annotation is not None:
        record["annotation_supervision"] = annotation[1]
    record.update(record_extra or {})
    record_file.parent.mkdir(parents=True, exist_ok=True)
    record_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: record[k] for k in ("source_particles", "source_area_mm2", "target_particles",
                                              "target_area_mm2_plane_units", "rigid_ribbon_landing")}, indent=2))
    print(f"wrote {record_file}")
    return record


# --------------------------------------------------------------------------------------
# Stage: atlas-features (canonical one-hot anatomical channels: checks and figures)
# --------------------------------------------------------------------------------------



def _anatomy_checks(atlas: dict, scan: dict, config: dict) -> dict[str, Any]:
    """Channel voxel counts by table lookup vs an independent np.isin path (and Allen volumes)."""

    from section_mapping.atlas import label_channel_index, projected_tables

    labels, tables = atlas["labels"], atlas["anatomical"]
    index = label_channel_index(tables)[labels]
    wm, drop = np.isin(labels, scan["white_matter_codes"]), np.isin(labels, scan["drop_codes"]) | (labels == 0)
    regions = scan.get("anatomical_features", {}).get("gray_regions", ["STG", "MTG", "ITG"])
    region_codes = {r: scan["fine_regions"][r]["codes"] for r in regions}
    named = np.isin(labels, sum(region_codes.values(), []))
    expected = {f"{r}_gray_matter": np.isin(labels, c) & ~wm & ~drop for r, c in region_codes.items()}
    expected["other_gray_matter"] = ~wm & ~drop & ~named
    expected["white_matter"] = wm
    channels = {}
    for k, name in enumerate(tables):
        got = index == k
        channels[name] = {"voxels": int(got.sum()), "expected_voxels_isin": int(expected[name].sum()),
                          "voxels_differing": int((got != expected[name]).sum())}
    volumes_csv = scan.get("anatomical_features", {}).get("parcellation_volumes_csv")
    if volumes_csv:
        with open(resolve_path(config, scan["terminology_csv"]), newline="", encoding="utf-8") as stream:
            ident = {int(r["annotation_value"]): r["identifier"] for r in csv.DictReader(stream) if r["annotation_value"].strip()}
        with open(resolve_path(config, volumes_csv), newline="", encoding="utf-8") as stream:
            allen = {r["identifier"]: int(r["voxel_count"]) for r in csv.DictReader(stream)}
        for r, codes in region_codes.items():
            channels[f"{r}_gray_matter"]["allen_parcellation_voxels"] = int(sum(allen[ident[c]] for c in codes))
    coarse_index = np.full(len(atlas["coarse"]["gray_matter"]), -1, np.int16)
    for k, table in enumerate(atlas["coarse"].values()):
        coarse_index[table] = k
    gm_from_anat = projected_tables(tables, "gmwm")
    gm_index = np.full(len(coarse_index), -1, np.int16)
    for k, table in enumerate(gm_from_anat.values()):
        gm_index[table] = k
    return {"channels": channels,
            "unassigned_nonzero_voxels": int(((index < 0) & ~drop).sum()),
            "gmwm_projection_voxels_differing": int((gm_index[labels] != coarse_index[labels]).sum())}


# --------------------------------------------------------------------------------------
# Stage: evaluate
# --------------------------------------------------------------------------------------


