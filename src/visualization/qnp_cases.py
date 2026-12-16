"""QNP specimen cases for the anatomical figures, loaded from saved geometry and graph paths only.

Nothing here fits or registers.  A case binds one specimen's native rasters to the explicit saved
transformation-graph path that places them in a reference (see :mod:`visualization.anatomy3d` for
the case contract).  Two references are supported:

* the population atlas (AHRAv2 / symmetric MNI): the checkpoint bundle
  ``results/analysis/qnp_checkpoint_placements`` plus the representative and alternative
  hypotheses listed in :data:`REPRESENTATIVE` / :data:`ALTERNATIVES`;
* a donor-native MRI: a ``map_qnp_region.py --reference donor_flair`` run (``candidates.json``,
  ``transform_graph.json``, ``anchor_mapping.npz``) and its reference directory (transferred labels,
  FLAIR support, ANTs transport).

Region label groups and the illustrative section order come from ``configs/qnp_regions.yaml``.
"""

from __future__ import annotations

import json
from functools import lru_cache, partial
from pathlib import Path

import nibabel as nib
import numpy as np
import yaml
from matplotlib.colors import to_rgb

from section_mapping import transform_graph as tg
from section_mapping.alignment import Similarity2D
from section_mapping.atlas import plane_geometry
from section_mapping.regional_records import alignment_edge_status, regional_run_graph

from . import scene
from .anatomy3d import contour, embed, label_surfaces, square_perimeter, surface
from .figures_mapping import STRUCTURE_COLORS
from .panels import APPEARANCE_COLORS, LAYER_COLORS, MASS_COLORS
from .style import ATLAS_COLORS, ATLAS_REVIEW_LABELS, HALO_COLORS

ATLAS = Path("data/raw/allen/ahrav2/2025")
HIP = Path("data/derivatives/sea-ad/qnp/hippocampus")
DLPFC = Path("results/review/qnp_dlpfc")
DEFAULT_INPUT = Path("results/analysis/qnp_checkpoint_placements")
NATIVE_ROOT = Path("results/analysis/qnp_donor_native")
DONORS = ("H20.33.034", "H20.33.043")
STAGE4_NATIVE = Path("results/qc/qnp/hippocampus/stage4/native")
REGIONS_CONFIG = scene.PROJECT / "configs/qnp_regions.yaml"
TEMPLATE = "mni_icbm2009b_symmetric"
THICKNESS_UM = 5
EXPANSION = 600
ROI_ORDER = ("DLPFC", "MTG", "A12 L", "A12 R")
CORTEX = {
    "MTG": (30, STRUCTURE_COLORS["MTG"]),
    "STG": (29, STRUCTURE_COLORS["STG"]),
    "ITG": (31, STRUCTURE_COLORS["ITG"]),
    "FuG": (2032, STRUCTURE_COLORS["FuG"]),
    "MFG": (5, "#7099b9"),
    "SFG": (4, "#d99b62"),
}
CASE_COLORS = {"MTG": "#1878a4", "DLPFC": "#b46e3d", "A12 L": "#33796c", "A12 R": "#765291"}
HIP_CODES = (60, 62, 63)
FRONTAL_AREAS = {
    "BA8": ((516, 517, 518), "#778448"),
    "BA9": ((520, 521), "#9975aa"),
    "BA9/46": ((523, 524), "#c486a2"),
    "BA46": ((525, 526, 527), "#b57c46"),
}
# Cameras: view direction per ROI (whole brain → complete ROI → cutaway share one direction).
VIEW_EYES = {"MTG": (-1.65, .75, .58), "DLPFC": (-1.3, 1.15, .88), "A12 L": (-1.1, .71, .73),
             "A12 R": (1.1, .71, .73)}
OVERVIEW_EYE = (-1., 1.5, .56)
NATIVE_EYE = (1.55, .7, .55)
LABEL_OFFSETS = {"043 DLPFC": [0, 0, 9]}  # glass-brain label nudged clear of the 034 frontal label
EXEMPLARS = {"H20.33.034_A12_L": "#14687d", "H20.33.034_MTG": "#9e481f", "H20.33.034_DLPFC": "#77488d"}
# Placements beyond the checkpoint bundle's selected blocks (saved hypotheses; none is accepted).
REPRESENTATIVE = (
    ("mtg_stacking", {"family": "admissible"}),
    ("hippocampus_fit", {"stain": "GFAP", "stage": "stage3", "candidate": "matched_rigid_y-014.5"}),
    ("frontal", {"donor": "H20.33.034", "index": 3}),
    ("frontal", {"donor": "H20.33.043", "index": 1}),
)
ALTERNATIVES = (
    ("data_preferred", "mtg_stacking", {"family": "unconstrained"}),
    ("I6_minus12_5", "hippocampus_fit", {"stain": "I6", "stage": "stage2", "candidate": "supervised_full_y-012.5"}),
    *((f"review_candidate_{i}", "frontal", {"donor": donor, "index": i})
      for donor, indices in (("H20.33.034", (1, 2, 5)), ("H20.33.043", (0, 2, 3))) for i in indices),
)
# Donor-MRI display: transferred hippocampal head/body/tail/EC and medial context.
NATIVE_COLORS = ("#ec7936", "#3889ac", "#79a76c", "#bc69b3", "#e7c54f", "#6e9da2")
HIP_COLORS = (*[ATLAS_COLORS[k] for k in HIP_CODES], "#ad779c")
MEDIAL_CONTEXT = (("LGN", (174,), "#c78530"),
                  ("Parahippocampal gyri", (52, 53), "#7d8a78"),
                  ("Ambiens gyrus", (55,), "#a3997b"))
HORN_COLOR = "#61b8c9"


def read(path):
    return json.loads(Path(path).read_text())


@lru_cache(maxsize=1)
def regions_config():
    return yaml.safe_load(REGIONS_CONFIG.read_text())


# The stain order hypothesis (a hypothesis, not an established cutting order) lives in the regional config.
ORDER = tuple(regions_config()["defaults"]["section_order_hypothesis"])


def native_definitions(key):
    """Transferred label groups of a native case key (MTG, DLPFC, A12_R) from the regional config."""
    region = {"MTG": "mtg", "DLPFC": "dlpfc"}.get(key, "hippocampus")
    return {name: tuple(codes) for name, codes in regions_config()["regions"][region]["reference_labels"]["groups"].items()}


def atlas_data(kind):
    path = next(ATLAS.glob(f"ahrav2_{kind}_*500um.nii.gz"))
    image = nib.load(path)
    return np.asanyarray(image.dataobj), image.affine


def graph_map(graph, path, points):
    return tg.compose(graph, path, points, purpose="exploratory")["points"]


def affine_map(matrix, points):
    return tg.edge_map(dict(kind="affine_2d", matrix_3x3=matrix))[0](points)


def slug(case):
    return f"{case['donor']}_{case['roi'].replace(' ', '_')}"


def status(case):
    if case["status"] == "Unresolved":
        return "Unresolved · representative exploratory hypothesis"
    return f"{case['status']} · reviewed common reference"


# --------------------------------------------------------------------------------------
# rasters
# --------------------------------------------------------------------------------------

@lru_cache(maxsize=None)
def mtg_raster(donor, stain):
    job = scene.qnp_job(scene.load_project_config(), f"{donor}_MTG")
    maps = scene.load_qnp_map(job, stain)
    raster, tissue = maps["rgb"], maps["mask"].array.astype(bool)
    r, c = np.nonzero(tissue)
    row = slice(max(0, r.min() - 1), r.max() + 2)
    col = slice(max(0, c.min() - 1), c.max() + 2)
    origin = np.asarray(raster.origin) + np.asarray(raster.px) * [col.start, row.start]
    return raster.array[row, col], tissue[row, col], raster.px[::-1], origin


@lru_cache(maxsize=4)
def hip_job(donor, side):
    from qnp_mapping.hippocampus_job import MappingJob

    job = MappingJob(donor, side, reuse_restricted=True)
    job.model = dict(job.model, device="cpu")
    return job


@lru_cache(maxsize=3)
def hip_raster(donor, side, stain):
    from qnp_mapping.hippocampus_sections import section_inputs

    crop_id = f"{donor}-A12-{stain}_{side}"
    native, crop, rgb, _ = section_inputs(crop_id)
    stride = max(1, max(rgb.shape[:2]) // 750)
    return rgb[::stride, ::stride], native["tissue"][::stride, ::stride], np.asarray(
        crop["pixel_size_mm_rc"]) * stride, np.zeros(2)


def hip_layer(donor, side, stain, inverse, alignment=None):
    effect = inverse if alignment is None else lambda xy: inverse(affine_map(alignment, xy))
    return hip_raster(donor, side, stain), effect


@lru_cache(maxsize=None)
def load_right_inverse(donor, side, directory):
    from qnp_mapping.hippocampus_native_fit import NativeFit

    return NativeFit(hip_job(donor, side)).load_inverse(directory)


@lru_cache(maxsize=None)
def frontal_raster(slide, baseline, mpp_um):
    """The original montage's native RGB, with scanner white keyed out for display."""
    from seaad.qnp.montage import overview

    rgb, _ = overview(slide)
    px = np.asarray(baseline) / rgb.shape[:2] * mpp_um / 1000
    stride = max(1, max(rgb.shape[:2]) // 800)
    rgb = rgb[::stride, ::stride, :3]
    return rgb, rgb.min(axis=-1) < 238, px * stride, np.zeros(2)


# --------------------------------------------------------------------------------------
# atlas cases (saved graph paths into AHRAv2 / MNI)
# --------------------------------------------------------------------------------------

def mtg_map(donor, candidate, atlas, path_record=None):
    job = scene.qnp_job(scene.load_project_config(), f"{donor}_MTG")
    if path_record:
        root = job["_scan_dir"]
        raw = read(root / "transform_graph.json")
        transforms = scene.load_qnp_transforms(job)
        plane = "atlas_plane:p+000_w+000_y-027.5"
        by_pair = {(e["from"], e["to"]): e for e in raw["edges"]}
        placement = dict(by_pair["qnp_local_mm", plane], id="mtg:A:scan_similarity", kind="similarity_2d")
        embedding = dict(by_pair[plane, TEMPLATE], id="mtg:A:embed_coronal")
        nodes = raw["nodes"]
    else:
        root = job["_aligned_dir"]
        saved = read(root / "transforms.json")
        ref = saved["reference_slide"]
        local = "qnp_local_mm"
        transforms = {"NEUN": scene.Affine2D(np.eye(3), f"qnp_slide_mm:{ref}", local)}
        for stain, edge in saved["edges"].items():
            transforms[stain] = scene.Affine2D(np.asarray(edge["slide_mm_to_local_mm"]),
                                              f"qnp_slide_mm:{edge['slide']}", local,
                                              status="conditional" if alignment_edge_status(edge) == "accepted" else "unreliable (not used)")
        pose = candidate["pose"]
        y = candidate["y0_mm"]
        origin, u, v, _ = plane_geometry(atlas, pose["pitch_deg"], pose["yaw_deg"], y)
        plane = f"atlas_plane:MTG:{y:g}"
        placement = {"id": "saved:NEUN:candidate", "from": local, "to": plane, "kind": "similarity_2d",
                     "pose": {**pose, "tau": pose["tau_mm"]}, "status": "competing hypothesis"}
        embedding = {"id": "saved:embed_coronal", "from": plane, "to": TEMPLATE, "kind": "plane_embedding",
                     "origin_mm": origin, "u_axis": u, "v_axis": v}
        nodes = {n: n for n in (local, plane, TEMPLATE)}
    edges = [placement, embedding]
    for stain, t in transforms.items():
        nodes.setdefault(t.source, t.source)
        edges.append({"id": f"mtg:align:{stain}", "from": t.source, "to": t.target, "kind": "affine_2d",
                      "status": t.status, "condition": "saved local alignment for exploratory display",
                      "acceptance": "conditional" if t.status == "conditional" else
                      tg.LEGACY_STATUS.get(t.status, ("computed", "unresolved"))[1],
                      "matrix_3x3": t.matrix.tolist()})
    graph = tg.check(tg.normalize(dict(nodes=nodes, edges=edges)))
    return graph, [e["id"] for e in edges[:2]]


def prior_cases(bundle, spacing_um, mtg_atlas, *, blocks=None):
    """The checkpoint bundle's selected blocks with their saved section paths."""
    metadata = read(bundle / "selected_paths.json")
    with np.load(bundle / "section_geometry.npz") as archive:
        for block in metadata["blocks"] if blocks is None else blocks:
            donor = "H20.33." + block["label"][:3]
            anchor = block["anchor"]
            block.update(donor=donor, layers={}, rings={}, spacing=spacing_um / 1000)
            if "MTG" in block["label"]:
                block.update(roi="MTG", kind="block A7", note="Saved coronal plane A hypothesis")
                graph, _ = mtg_map(donor, None, mtg_atlas, path_record=True)
                for stain, section in block["sections"].items():
                    mapper = partial(graph_map, graph, section["path"]["ids"])
                    block["layers"][stain] = (mtg_raster(donor, stain), lambda xy, m=mapper: m(xy)[:, [0, 2]])
            else:
                side = "L" if "left" in block["label"] else "R"
                block.update(roi=f"A12 {side}", kind=f"{side} crop of shared A12 slide series",
                             note=block["selected"])
                root = Path(block["graph"]).parent
                con = read(root / "consolidation.json")
                inverse = (Similarity2D.from_dict(con["scan_pose"]).section_to_moving if "scan_pose" in con
                           else load_right_inverse(donor, side, Path(con["reference_inverse_model"])))
                for stain, section in block["sections"].items():
                    with np.load(section["source"]) as saved:
                        matrix = saved["crop_to_reference_crop_mm"]
                    block["layers"][stain] = hip_layer(donor, side, stain, inverse, matrix)
                rings = root / "reference_based" / anchor / "mapped_halo.json"
                block["rings"] = read(rings) if rings.exists() else {}
            for stain, record in block["sections"].items():
                label = f'{block["label"]}/{stain}'
                common = archive[f"{label}/mni_common_plane"]
                if stain == anchor:
                    block["anchor_xyz"] = common
                record["depth_mm"] = block["spacing"] * (metadata["order"].index(stain) - metadata["order"].index(anchor))
            yield block


def mtg_stacking(atlas, spacing_um, family, donor="H20.33.043"):
    """A saved MTG stacking hypothesis (``admissible`` or ``unconstrained``) and its graph paths."""
    source = Path(f"results/registrations/qnp_{donor}_MTG_stacking/region_prior__landmark_slab/candidates.json")
    record = read(source)["anchors"]["NEUN"][family]["search_pose"]
    graph, tail = mtg_map(donor, record, atlas)
    case = dict(donor=donor, roi="MTG", kind="block A7", status="Unresolved", anchor="NEUN",
                y=record["y0_mm"], note={"admissible": "Prior-assisted MTG", "unconstrained": "Data-preferred superior temporal"}[family],
                graph=str(source), spacing=spacing_um / 1000, layers={}, sections={}, rings={})
    for stain in ORDER:
        path = [f"mtg:align:{stain}", *tail]
        selected = tg.select_path(graph, path, purpose="exploratory")
        if selected["acceptance"] == "rejected":
            continue
        case["layers"][stain] = (mtg_raster(donor, stain), lambda xy, p=path: graph_map(graph, p, xy)[:, [0, 2]])
        case["sections"][stain] = dict(path={k: selected[k] for k in ("ids", "acceptance", "purpose", "established")})
    return case


def hippocampus_fit(stain, stage, candidate, spacing_um, donor="H20.33.043", side="R"):
    """An independent saved hippocampal fit and its graph path (inverse resolved from the fit)."""
    folder = HIP / stage / f"{donor}_{side}"
    directory = folder / stain / candidate
    fit = read(directory / "fit.json")
    inverse = load_right_inverse(donor, side, directory)
    graph = tg.load(folder / "transform_graph.json")
    inverse_edge = next(e for e in graph["edges"] if e.get("fit") == str(directory / "fit.json"))
    y = fit["y_mm"]
    embedding = next(e for e in graph["edges"] if e["from"] == inverse_edge["to"] and e["to"] == TEMPLATE)
    path = [inverse_edge["id"], embedding["id"]]
    selected = tg.select_path(graph, path, purpose="exploratory")

    def mapped(xy):
        result = tg.compose(graph, path, xy, purpose="exploratory",
                            resolvers={"xiv_plane_flow": lambda _: inverse})
        return result["points"][:, [0, 2]]

    return dict(donor=donor, roi=f"A12 {side}", kind=f"{side} crop of shared A12 slide series", status="Unresolved",
                y=y, anchor=stain, note=f"{stain} independent {stage} map",
                graph=str(folder / "transform_graph.json"), spacing=spacing_um / 1000,
                layers={stain: hip_layer(donor, side, stain, mapped)},
                sections={stain: dict(path={k: selected[k] for k in ("ids", "from", "to", "acceptance",
                                                                    "purpose", "established")},
                                      source=inverse_edge["mapping_samples"])},
                rings=read(directory / "mapped_halo.json"))


def frontal(donor, spacing_um, index):
    """An archived DLPFC review candidate, checked against its saved mapped samples."""
    root = DLPFC / donor
    source = root / "anatomical_review/candidate_mappings.json"
    row = read(source)[index]
    stain, y = row["stain"], row["y_mm"]
    graph = tg.check(tg.normalize(regional_run_graph(root)))
    pose = Similarity2D.from_row(row)
    matching = next(e for e in graph["edges"] if e["kind"] == "similarity_2d"
                    and graph["nodes"][e["to"]]["kind"] == "atlas_plane_2d"
                    and np.allclose(Similarity2D.from_dict(e["pose"]).matrix, pose.matrix)
                    and np.allclose(e["pose"]["tau"], pose.tau)
                    and any(embed_.get("from") == e["to"] and embed_["origin_mm"][1] == y
                            for embed_ in graph["edges"] if embed_["kind"] == "plane_embedding"))
    tail = [matching["id"], f'embed:{matching["to"]}']
    saved = next(source.parent.glob(f"*{row['label'].lower().split(' · ')[-1].replace(' ', '_')}*_{stain}_{y:+.1f}.npz"))
    with np.load(saved) as archive:
        anchor_xyz = archive["mapped_mni_xyz_mm"]
        path = [f"align:{stain}", *tail]
        np.testing.assert_allclose(graph_map(graph, path, archive["source_qnp_xy_mm"]), anchor_xyz, atol=1e-7)
        masses = archive["source_mass_mm2"]
    layers, sections = {}, {stain: dict(path={"ids": path, "acceptance": "unresolved", "purpose": "exploratory",
                                           "established": False}, source=str(saved))}
    # The 034 source SVSs are still local. The 043 archive retains its rendered RGB review
    # and mapped sample arrays, but its source slides and RGB maps were in the removed temp run.
    inventory = read(root / "inventory.json")
    for entry in inventory["slides"]:
        channel = entry["stain"]
        slide = Path("data/raw/sea-ad/qnp/dorsolateral-prefrontal-cortex") / donor / Path(entry["file"]).name
        if not slide.is_file():
            continue
        native_path = [f"align:{channel}", *tail]
        selected = tg.select_path(graph, native_path, purpose="exploratory")
        layers[channel] = (frontal_raster(slide, tuple(entry["baseline_shape"]), entry["mpp_baseline_um"]),
                           lambda xy, p=native_path: graph_map(graph, p, xy)[:, [0, 2]])
        sections[channel] = dict(source=str(slide), path={k: selected[k] for k in
                                 ("ids", "acceptance", "purpose", "established")})
    return dict(donor=donor, roi="DLPFC", kind="block A02/A2 · left template convention",
                status="Unresolved", y=y, anchor=stain, note=row["label"], graph=str(source),
                spacing=spacing_um / 1000, layers=layers, rings={}, anchor_xyz=anchor_xyz, masses=masses,
                sections=sections)


BUILDERS = {"mtg_stacking": lambda atlas, spacing, **k: mtg_stacking(atlas, spacing, **k),
            "hippocampus_fit": lambda atlas, spacing, **k: hippocampus_fit(spacing_um=spacing, **k),
            "frontal": lambda atlas, spacing, **k: frontal(spacing_um=spacing, **k)}


def atlas_cases(atlas, spacing_um, bundle=DEFAULT_INPUT, *, alternatives=False):
    """Checkpoint blocks + :data:`REPRESENTATIVE` (in that order); optionally the tagged alternatives."""
    cases = list(prior_cases(bundle, spacing_um, atlas))
    cases += [BUILDERS[kind](atlas, spacing_um, **kwargs) for kind, kwargs in REPRESENTATIVE]
    if not alternatives:
        return cases
    alternates = []
    for tag, kind, kwargs in ALTERNATIVES:
        case = BUILDERS[kind](atlas, spacing_um, **kwargs)
        case["tag"] = tag
        alternates.append(case)
    return cases, alternates


def atlas_setup():
    from qnp_mapping.atlas_planes import atlas_setup as setup

    config = scene.load_project_config()
    return setup(config, scene.qnp_job(config)["atlas_scan"])


def saved_cases(manifest, primary, bundle=DEFAULT_INPUT):
    """Atlas cases matching a rendered manifest's representative selection, and the glass brain."""
    from .anatomy3d import brain_envelope

    atlas = atlas_setup()
    cases = atlas_cases(atlas, manifest["center_spacing_um"], bundle)
    selected = {slug(case): (case["anchor"], case["y"], case["status"], case["note"]) for case in primary}
    if {slug(case): (case["anchor"], case["y"], case["status"], case["note"]) for case in cases} != selected:
        raise ValueError("Template previews must match the saved anatomical selection")
    brain = brain_envelope(ATLAS / "ahrav2_brodmann_annotations_500um.nii.gz")
    return atlas, brain, cases


def cortical_meshes(atlas, side_left=True):
    """Ipsilateral (left-template) cortical gyri at 2× subsampling, smoothed as in the slab figures."""
    labels, affine = atlas["labels"], atlas["affine"]
    coarse = labels[::2, ::2, ::2]
    sampled = affine @ np.diag([2, 2, 2, 1])
    left = sampled[0, 3] + sampled[0, 0] * np.arange(coarse.shape[0]) < 0
    return [(name, color, surface((coarse == code) & left[:, None, None], sampled, smooth_iter=30, crop=False))
            for name, (code, color) in CORTEX.items()]


def full_anatomy(cortex, brodmann):
    """Complete ROI territories per case ROI, unclipped (left-template cortex, bilateral hippocampus)."""
    def cortical(names, opacities):
        return [(name, (CORTEX[name][0],), CORTEX[name][1], alpha) for name, alpha in zip(names, opacities)]

    mtg = label_surfaces(*cortex, cortical(("MTG", "STG", "ITG", "FuG"), (.28, .08, .09, .065)), "L")
    frontal_ = label_surfaces(*cortex, cortical(("MFG", "SFG"), (.15, .15)), "L")
    frontal_.update(label_surfaces(*brodmann, [(n, ids, color, .19) for n, (ids, color) in FRONTAL_AREAS.items()], "L"))
    hip_defs = [(ATLAS_REVIEW_LABELS[k], (k,), ATLAS_COLORS[k], .32) for k in HIP_CODES]
    hips = {side: label_surfaces(*brodmann, hip_defs, side) for side in ("L", "R")}
    return {"MTG": mtg, "DLPFC": frontal_, **{f"A12 {side}": meshes for side, meshes in hips.items()}}


# --------------------------------------------------------------------------------------
# native histology windows (shared by every reference)
# --------------------------------------------------------------------------------------

def load_native(case, saved):
    """Native RGB / HALO, sampled measures and the linked detail window of a case's anchor."""
    donor, roi, anchor = case["donor"], case["roi"], case["anchor"]
    annotations, crop_meta, interfaces = {}, None, []
    model_path, feature_labels = None, None
    if roi.startswith("A12"):
        from qnp_mapping.hippocampus_sections import section_inputs

        path = Path(saved["sections"][anchor]["source"])
        with np.load(path) as a:
            if "source_qnp_xy_mm" in a:
                native, mass, mapped = a["source_qnp_xy_mm"], a["source_mass_mm2"], a["mapped_mni_xyz_mm"]
            else:
                native, mass, mapped = a["target_X_qnp"], a["target_nu"], a["target_inverse_MNI"]
        _, cx, _, historic = section_inputs(f"{donor}-A12-{anchor}_{roi[-1]}")
        crop_meta = cx
        px = np.asarray(cx["pixel_size_mm_rc"])
        names = np.asarray(historic["annotation_names"]).astype(str)
        annotations = {key: (contour(mask, px, np.zeros(2)), HALO_COLORS[key.rsplit("-", 1)[0]])
                       for key, mask in zip(names, historic["annotation_masks"])}
        cue = next((key for key in annotations if key.startswith("DG-") and annotations[key][0]), None)
        colors = APPEARANCE_COLORS
        feature, feature_labels = "Fitted OD area", ("OD 1", "OD 2", "OD 3", "OD 4")
        if "fixed_scan" in saved["note"]:
            job = hip_job(donor, roi[-1])
            feature_xy, feature_mass, _ = job.target_scan(anchor, .5)
            names = ("Formation", "EC")
            feature_labels = names[:feature_mass.shape[1]]
            colors = np.array([to_rgb("#27788f"), to_rgb("#ab548b")])[:len(feature_labels)]
            feature = "Fixed-scan HALO area"
            model_path = job.particles / "sections" / job.crop_id(anchor) / "halo" / "joint_0.5mm.npz"
    elif roi == "MTG":
        from qnp_mapping.particles import LAYER_ORDER
        from skimage.measure import find_contours

        config = scene.load_project_config()
        job = scene.qnp_job(config, f"{donor}_MTG")
        path = job["_particle_dir"] / f"{job['_slides'][anchor].stem}_tissue_classes_500um.npz"
        with np.load(path) as a:
            native, mass = a["X"][:, :2], a["nu_Sub"]
        mapped = embed(case["layers"][anchor][1](native), case["y"])
        maps = scene.load_qnp_map(job, anchor)
        p_wm = maps["p_wm"]
        masked = np.where(maps["mask"].array, p_wm.array, np.nan)
        interfaces = [ring[:, ::-1] * p_wm.px + p_wm.origin
                      for ring in find_contours(masked, .5) if len(ring) >= 20]
        raster = maps.get("layers")
        if raster is not None:
            annotations = {key: (contour(raster.array == i, raster.px[::-1], raster.origin),
                                 LAYER_COLORS[key]) for i, key in enumerate(LAYER_ORDER, 1)}
        cue = "L1" if "L1" in annotations and annotations["L1"][0] else None
        colors, feature = MASS_COLORS, "NeuN gray–white area"
        if donor.endswith("034"):
            model_path = job["_aligned_dir"] / "consensus_NEUN_LFB_AT_tissue_classes_500um.npz"
            with np.load(model_path) as a:
                feature_xy, feature_mass = a["X"][:, :2], a["nu_Sub"]
            feature = "Consensus gray–white area"
    else:
        path = next((DLPFC / donor / "anatomical_review").glob(
            "lfb_·_frontal_support_LFB_+20.5.npz" if donor.endswith("034") else
            "lfb_·_best_tested_plane_LFB_+25.5.npz"))
        with np.load(path) as a:
            native, mass, mapped = a["source_qnp_xy_mm"], a["source_mass_mm2"], a["mapped_mni_xyz_mm"]
            matrix = a["slide_xy1_to_mni_xyz1_mm"]
        cue = None
        colors, feature = MASS_COLORS, "LFB gray–white area"

    if case["layers"]:
        raster, to_plane = case["layers"][anchor]
        rgb, mask, px, origin = raster
        tissue = contour(mask, np.asarray(px), origin)
    else:
        rgb, px, origin, tissue = None, None, None, []

        def to_plane(points):
            return (np.column_stack([points, np.ones(len(points))]) @ matrix.T)[:, [0, 2]]

    # A stable anatomical cue within one observed section. Use the aggregate tissue samples
    # if the selected anchor has no HALO annotation.
    if roi == "DLPFC":
        white = mass[:, 1] / np.maximum(mass.sum(1), 1e-12)
        mixed = native[(white > .30) & (white < .70)]
        src = mixed if len(mixed) else native
        cue = "Gray–white transition" if len(mixed) else None
    else:
        src = np.vstack(annotations[cue][0]) if cue else native
    center = np.percentile(src, 50, axis=0)
    center = src[np.argmin(np.linalg.norm(src - center, axis=1))]
    if roi == "DLPFC" and cue:
        center = src[np.argmin(np.linalg.norm(src - np.median(native, axis=0), axis=1))]
    half = np.clip(np.ptp(native, axis=0).max() * .18, 2.5, 4.5)
    window = np.vstack([center - half, center + half])
    border = square_perimeter(window, 35)
    mapped_border = embed(to_plane(border), case["y"])
    return dict(rgb=rgb, px=px, origin=origin, tissue=tissue, annotations=annotations,
                native=native, mass=mass, mapped=mapped, to_plane=to_plane, window=window,
                border=border, mapped_border=mapped_border, colors=colors, feature=feature,
                cue=cue or "sampled tissue", source=str(path), crop_meta=crop_meta,
                feature_xy=feature_xy if model_path is not None else native,
                feature_mass=feature_mass if model_path is not None else mass,
                feature_labels=feature_labels or ("Gray", "White"), model_source=str(model_path or path),
                interfaces=interfaces)


# --------------------------------------------------------------------------------------
# donor-native cases
# --------------------------------------------------------------------------------------

def mesh(mask, affine, limit=85_000):
    return surface(mask, affine, max_cells=limit)


def donor_surface(folder):
    """FLAIR-derived hemisphere envelope trimmed to the neighbourhood of the warped cerebrum."""
    from nibabel.processing import resample_from_to
    from scipy import ndimage as ndi

    image = nib.load(folder / "mri_support.nii.gz")
    support = np.asarray(image.dataobj, dtype=bool)
    warped = folder / "native_gyral.nii.gz"
    if warped.is_file():
        guide = np.asarray(resample_from_to(nib.load(warped), image, order=0).dataobj) > 0
        support &= ndi.distance_transform_edt(~guide) <= 5
    return mesh(support, image.affine)


def roi_meshes(folder, key):
    """Complete transferred ROI surfaces in scanner RAS (atlas-transferred proposals)."""
    image = nib.load(folder / ("native_brodmann.nii.gz" if key == "A12_R" else "native_gyral.nii.gz"))
    labels = np.asarray(image.dataobj, dtype=np.int16)
    result = []
    colors = HIP_COLORS if key == "A12_R" else NATIVE_COLORS
    for (name, codes), color in zip(native_definitions(key).items(), colors):
        m = mesh(np.isin(labels, codes), image.affine)
        if m is not None:
            result.append((name, color, m))
    extra = []
    if key == "A12_R":
        extra = [("native_gyral.nii.gz", MEDIAL_CONTEXT)]
    if key == "DLPFC":
        extra = [("native_brodmann.nii.gz", [(n, codes, color) for n, (codes, color) in FRONTAL_AREAS.items()])]
    for filename, definitions in extra:
        volume = nib.load(folder / filename)
        ids = np.asarray(volume.dataobj, dtype=np.int16)
        for name, codes, color in definitions:
            m = mesh(np.isin(ids, codes), volume.affine)
            if m is not None:
                result.append((name, color, m))
    return result


def source_sections(cases, donor, key):
    roi = key.replace("_", " ")
    return next(case for case in cases if case["donor"] == donor and case["roi"] == roi)


def native_case(run, old):
    """A donor-native case from a mapping run, reusing the atlas case's native rasters."""
    record = read(run / "anchor_mapping.json")
    graph = read(run / "transform_graph.json")
    data = np.load(run / "anchor_mapping.npz")
    anchor = record["anchor"]
    layers = {}
    for stain in ORDER:
        path = graph["selected_native_paths"].get(stain)
        if path is None or record["aligned_stains"].get(stain) == "rejected":
            continue

        def apply(points, path=path[:-1]):
            return tg.compose(graph, path, points, purpose="exploratory")["points"][:, [0, 2]]

        if stain in old["layers"]:
            layers[stain] = (old["layers"][stain][0], apply)
        elif old["roi"] == "A12 R" and (run / "specimen_sections" / f"{stain}.npz").is_file():
            layers[stain] = (hip_raster(old["donor"], "R", stain), apply)
    masses = data["source_mass_mm2"]
    if masses.shape[1] == 1:
        masses = np.column_stack([masses[:, 0], np.zeros(len(masses))])
    case = {**old, "anchor": anchor, "anchor_xyz": data["native_ras_mm"], "masses": masses,
            "layers": layers, "spacing": .005, "y": record["pose"]["y_mm"]}
    return case, data


def specimen_stack(case, run):
    """The case re-expressed in its specimen frame (y = 0) for an exploded, true-order stack."""
    graph = read(run / "transform_graph.json")
    layers = {}
    for stain, (raster, _) in case["layers"].items():
        def in_specimen(points, path=graph["selected_native_paths"][stain][:2]):
            return tg.compose(graph, path, points, purpose="exploratory")["points"][:, :2]

        layers[stain] = (raster, in_specimen)
    return {**case, "layers": layers, "y": 0.}


def same_at_observations(run, saved):
    """The identical AT observations through the direct atlas path and the MRI path."""
    previous = Path(saved["sections"]["AT"]["source"])
    current = run / "specimen_sections/AT.npz"
    with np.load(previous) as direct, np.load(current) as via:
        np.testing.assert_array_equal(direct["source_qnp_xy_mm"], via["section_xy_mm"])
        np.testing.assert_array_equal(direct["source_mass_mm2"], via["source_mass_mm2"])
        xyz = [direct["mapped_mni_xyz_mm"], via["mni_ras_mm"]]
        area = via["source_mass_mm2"].sum(axis=1)
    return xyz, area, previous, current
