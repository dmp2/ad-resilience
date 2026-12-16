"""Render the eight investigated QNP placements using the saved checkpoint geometry."""

import argparse
import json
import os
from functools import lru_cache, partial
from pathlib import Path

os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import nibabel as nib
import numpy as np
import pyvista as pv

from map_qnp_hippocampus import MappingJob
from qnp_atlas_planes import atlas_setup
from qnp_hippocampus_stage1_qc import section_inputs
from qnp_hippocampus_stage3_style import ATLAS_COLORS, ATLAS_REVIEW_LABELS
from qnp_hippocampus_xiv_stage2 import NativeFit
from render_mtg_multimodal_3d import _fit_biological_camera
from render_qnp_hippocampus_stage3 import (
    medial_temporal_surfaces, render_pixels, scale_note, textured_section,
)
from review_qnp_hippocampus_stage3 import ReviewAtlas, transport_rings
from seaad.qnp.montage import overview
from skimage.measure import find_contours
from section_mapping import transform_graph as tg
from section_mapping.alignment import Similarity2D
from section_mapping.atlas import plane_geometry
from section_mapping.regional_records import alignment_edge_status, regional_run_graph
from visualization import figures_mapping as fm, scene

ATLAS = Path("data/raw/allen/ahrav2/2025")
HIP = Path("data/derivatives/sea-ad/qnp/hippocampus")
DLPFC = Path("results/review/qnp_dlpfc")
TEMPLATE = "mni_icbm2009b_symmetric"
INK = "#182b3c"
BG = "#fafbfc"
THICKNESS_UM = 5
EXPANSION = 600
ORDER = ("LFB", "NEUN", "AT", "I6", "ASYN", "GFAP")
CORTEX = {
    "MTG": (30, fm.STRUCTURE_COLORS["MTG"]),
    "STG": (29, fm.STRUCTURE_COLORS["STG"]),
    "ITG": (31, fm.STRUCTURE_COLORS["ITG"]),
    "FuG": (2032, fm.STRUCTURE_COLORS["FuG"]),
    "MFG": (5, "#7099b9"),
    "SFG": (4, "#d99b62"),
}
CASE_COLORS = {"MTG": "#1878a4", "DLPFC": "#b46e3d", "A12 L": "#33796c", "A12 R": "#765291"}
DEFAULT_INPUT = Path("results/analysis/qnp_checkpoint_placements")


def read(path):
    return json.loads(Path(path).read_text())


def atlas_data(kind):
    path = next(ATLAS.glob(f"ahrav2_{kind}_*500um.nii.gz"))
    image = nib.load(path)
    return np.asanyarray(image.dataobj), image.affine


def affine_map(matrix, points):
    return tg.edge_map(dict(kind="affine_2d", matrix_3x3=matrix))[0](points)


def graph_map(graph, path, points):
    return tg.compose(graph, path, points, purpose="exploratory")["points"]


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


@lru_cache(maxsize=4)
def hip_job(donor, side):
    job = MappingJob(donor, side, reuse_restricted=True)
    job.model = dict(job.model, device="cpu")
    return job


@lru_cache(maxsize=3)
def hip_raster(donor, side, stain):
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
    return NativeFit(hip_job(donor, side)).load_inverse(directory)


def prior_cases(bundle, spacing_um, mtg_atlas, *, blocks=None):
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


def mtg_043(atlas, spacing_um, family):
    donor = "H20.33.043"
    source = Path("results/registrations/qnp_H20.33.043_MTG_stacking/region_prior__landmark_slab/candidates.json")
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


def hip_043_right(stain, stage, candidate, spacing_um):
    donor, side = "H20.33.043", "R"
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

    return dict(donor=donor, roi="A12 R", kind="R crop of shared A12 slide series", status="Unresolved",
                y=y, anchor=stain, note=f"{stain} independent {stage} map",
                graph=str(folder / "transform_graph.json"), spacing=spacing_um / 1000,
                layers={stain: hip_layer(donor, side, stain, mapped)},
                sections={stain: dict(path={k: selected[k] for k in ("ids", "from", "to", "acceptance",
                                                                    "purpose", "established")},
                                      source=inverse_edge["mapping_samples"])},
                rings=read(directory / "mapped_halo.json"))


def frontal(donor, spacing_um, index):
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
                    and any(embed.get("from") == e["to"] and embed["origin_mm"][1] == y
                            for embed in graph["edges"] if embed["kind"] == "plane_embedding"))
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



@lru_cache(maxsize=None)
def frontal_raster(slide, baseline, mpp_um):
    """The original montage's native RGB, with scanner white keyed out for display."""
    rgb, _ = overview(slide)
    px = np.asarray(baseline) / rgb.shape[:2] * mpp_um / 1000
    stride = max(1, max(rgb.shape[:2]) // 800)
    rgb = rgb[::stride, ::stride, :3]
    return rgb, rgb.min(axis=-1) < 238, px * stride, np.zeros(2)

def camera_axes(plot):
    axes = pv.AxesAssemblySymmetric(x_label=("R", "L"), y_label=("A", "P"), z_label=("S", "I"),
                                    label_size=18, label_color=INK, label_position=1.12)
    plot.add_orientation_widget(axes, interactive=False, viewport=(0., 0., .16, .19))


def paint(plot, case, stain, depth, *, name):
    raster, apply_map = case["layers"][stain]
    rgb, tissue, px, origin = raster
    world_map = case.get("world_maps", {}).get(stain)
    return textured_section(plot, rgb, tissue, px, lambda xy: apply_map(xy + origin),
                            case["y"] - depth, border=False, name=name,
                            world_map=None if world_map is None else lambda xy: world_map(xy + origin))


def section_depth(case, stain):
    return (ORDER.index(stain) - ORDER.index(case["anchor"])) * case["spacing"]


def screenshot(cases, brain=None, meshes=(), *, eye=(-1., 1.5, .56), expand=1, front=False,
               camera_points=None, return_camera=False, orient=False, window_size=(1120, 840)):
    plot = pv.Plotter(off_screen=True, window_size=window_size)
    plot.set_background(BG)
    depth_peeling = brain is not None or bool(meshes)
    if depth_peeling:
        plot.enable_depth_peeling(number_of_peels=12)
    if brain is not None:
        plot.add_mesh(brain, color="#a8a7a2", opacity=.12, smooth_shading=True)
    if brain is not None or orient:
        camera_axes(plot)
    for color, mesh, *opacity in meshes:
        alpha = opacity[0] if opacity else (.22 if brain is None else .16)
        plot.add_mesh(mesh, color=color, opacity=alpha, smooth_shading=True)
    bounds, anchors, labels = [], [], []
    for case in cases:
        if case["layers"]:
            stains = [case["anchor"]] if front else case["layers"]
            for stain in stains:
                depth = section_depth(case, stain) * expand
                bounds.append(paint(plot, case, stain, depth, name=f"{case['donor']} {case['roi']} {stain}"))
                if stain == case["anchor"]:
                    anchors.append(case.get("anchor_xyz", bounds[-1]).mean(0))
        else:
            xyz = case["anchor_xyz"]
            bounds.append(xyz)
            anchors.append(xyz.mean(0))
            # These are the archived area samples. A separate archive panel preserves its RGB rendering.
            mass = case["masses"].sum(axis=1)
            wm = case["masses"][:, 1] / np.maximum(mass, 1e-12)
            rgb = np.column_stack((.74 + .16 * wm, .50 + .34 * wm, .58 + .27 * wm))
            particles = pv.PolyData(xyz)
            particles["RGB"] = rgb
            particles["radius"] = np.sqrt(mass / np.pi)
            discs = particles.glyph(orient=False, scale="radius",
                                    geom=pv.Disc(inner=0, outer=1, normal=(0, 1, 0), c_res=12))
            plot.add_mesh(discs, scalars="RGB", rgb=True, lighting=False)
        labels.append(f'{case["donor"][-3:]} {case["roi"]}')
    if brain is not None:
        centers = np.asarray(anchors)
        annotation = centers.copy()
        if len(cases) > 4:
            # Keep adjacent frontal labels readable without moving either section.
            i = labels.index("043 DLPFC")
            annotation[i] += [0, 0, 9]
            plot.add_lines(np.vstack((centers[i], annotation[i])), color=INK, width=1)
        plot.add_point_labels(annotation, labels, text_color=INK, font_size=12, shape_color=BG,
                              shape_opacity=.82, margin=4, show_points=False, always_visible=True)
    focus = np.vstack(bounds) if brain is None else np.asarray(brain.points)
    if camera_points is not None:
        focus = camera_points
    camera = _fit_biological_camera(plot, focus, eye, margin=1.18 if brain is None else 1.09)
    span = 2 * plot.camera.parallel_scale
    image = render_pixels(plot)
    return (image, span, camera) if return_camera else (image, span)


def save_overviews(cases, brain, meshes, output, spacing):
    for slug, donor in (("combined", None), ("H20.33.034", "H20.33.034"), ("H20.33.043", "H20.33.043")):
        subset = [c for c in cases if donor is None or c["donor"] == donor]
        image, span = screenshot(subset, brain, meshes)
        fig, ax = plt.subplots(figsize=(11, 8.5), facecolor=BG)
        fig.subplots_adjust(top=.87, bottom=.16, left=.04, right=.96)
        fig.suptitle(f"QNP in template space  |  {donor or 'Both donors'}", fontsize=22, weight="bold", color=INK)
        ax.set_title(f"AHRAv2 / MNI ICBM 2009b symmetric · {spacing:g} µm center spacing · true scale", fontsize=11, color=INK)
        ax.imshow(image)
        ax.axis("off")
        scale_note(ax, image, 20, span)
        handles = [Line2D([], [], marker="o", linestyle="", color=CASE_COLORS[c["roi"]],
                          label=f'{c["donor"][-3:]} {c["roi"]} · y {c["y"]:+g} mm · {c["status"].lower()}')
                   for c in subset]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .065), ncol=2, frameon=False)
        fig.text(.5, .034, "Representative hypotheses shown here · alternatives in the cut-face and review panels",
                 ha="center", color=INK, fontsize=10)
        fig.savefig(output / f"glass_brain_{slug}.png", dpi=165)
        plt.close(fig)


def cortical_face(ax, case, atlas, t1, limits):
    labels, affine = atlas
    tvol, taffine = t1
    cx, cz = (np.mean(limits[:2]), np.mean(limits[2:]))
    half = max(limits[1] - limits[0], limits[3] - limits[2]) / 2
    origin, u, v = [cx, case["y"], cz], [1, 0, 0], [0, 0, 1]
    grid, axis = fm._reslice(labels, affine, origin, u, v, half)
    t, _ = fm._reslice(tvol, taffine, origin, u, v, half)
    names = ("MFG", "SFG") if case["roi"] == "DLPFC" else ("MTG", "STG", "ITG", "FuG")
    structures = {n: np.arange(int(labels.max()) + 1) == CORTEX[n][0] for n in names}
    extent = (cx + axis[0] - .25, cx + axis[-1] + .25, cz + axis[0] - .25, cz + axis[-1] + .25)
    fm._overlay(ax, grid, t, extent, structures, colors={n: CORTEX[n][1] for n in names})
    ix, iz = np.asarray(limits[:2]), np.asarray(limits[2:])
    ax.set(xlim=ix, ylim=iz, xlabel="MNI x (mm)", ylabel="MNI z (mm)")
    return [Patch(facecolor=CORTEX[n][1], label=n) for n in names]


def local_panel(case, output, cortex, t1, cortical_meshes):
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 5.0), layout="constrained", facecolor=BG)
    fig.suptitle(f'{case["donor"]} · {case["roi"]} · {case["kind"]}\n'
                 f'{case["status"]} · {case["note"]} · anchor at MNI y {case["y"]:+g} mm',
                 weight="bold", color=INK, fontsize=13)
    hip = case["roi"].startswith("A12")
    if hip:
        side = case["roi"][-1]
        atlas = ReviewAtlas(hip_job(case["donor"], side), depth=case["y"])
        nearby = [(ATLAS_COLORS[k], mesh) for k, mesh in medial_temporal_surfaces(atlas)]
        cut = axes[1]
        atlas.anatomy(cut, case["y"], True)
        if case["rings"]:
            transport_rings(cut, case["rings"], light_halo=True)
        key = [Patch(color=ATLAS_COLORS[k], label=ATLAS_REVIEW_LABELS[k]) for k in atlas.present_codes(case["y"])
               if k in (60, 62, 63, 756, 758, 638, 641)]
    else:
        nearby = [(color, mesh) for name, color, mesh in cortical_meshes
                  if (name in ("MFG", "SFG")) == (case["roi"] == "DLPFC")]
        if "anchor_xyz" in case:
            xyz = case["anchor_xyz"]
        else:
            (rgb, tissue, px, origin), map_xy = case["layers"][case["anchor"]]
            r, c = np.where(tissue)
            points = map_xy(np.column_stack([c[::25] * px[1], r[::25] * px[0]]) + origin)
            xyz = np.column_stack([points[:, 0], np.full(len(points), case["y"]), points[:, 1]])
        lo, hi = xyz.min(0) - 9, xyz.max(0) + 9
        cut = axes[1]
        key = cortical_face(cut, case, cortex, t1, (lo[0], hi[0], lo[2], hi[2]))
        if not case["layers"]:
            cut.scatter(xyz[:, 0], xyz[:, 2], s=2, c="#773b61", alpha=.42, linewidths=0)
    sign = 1 if case["roi"] == "A12 R" else -1
    eye = (sign * .65, 1.6, .55)
    # Open the atlas at the reviewed plane and look toward the posterior cut surface.
    nearby = [(color, mesh.clip(normal=(0, 1, 0), origin=(0, case["y"], 0), invert=True))
              for color, mesh in nearby]
    image, span = screenshot([case], meshes=[(c, m) for c, m in nearby if m.n_points],
                             eye=eye, front=True)
    axes[0].imshow(image)
    axes[0].set_title("Mapped RGB and atlas surfaces" if case["layers"] else "Archived mapped tissue area")
    axes[0].axis("off")
    scale_note(axes[0], image, 10, span)
    if case["layers"] and not hip:
        (_, tissue, px, origin), mapper = case["layers"][case["anchor"]]
        for ring in find_contours(tissue, .5):
            if len(ring) < 20:
                continue
            xy = mapper(ring[:, ::-1] * px[::-1] + origin)
            cut.plot(*xy.T, color="#42243a", linewidth=.9, alpha=.8)
    cut.set_title("Atlas cut face · saved anchor depth")
    if key:
        cut.legend(handles=key, loc="lower left", ncol=2, fontsize=6.5, framealpha=.8)
    ax = axes[2]
    if len(case["layers"]) > 1:
        image, span = screenshot([case], eye=(-1.9, .84, .66), expand=EXPANSION)
        ax.imshow(image)
        ax.set_title(f"Mapped RGB stack · {EXPANSION}× depth")
        scale_note(ax, image, 10, span)
        ax.set_xlabel(" → ".join(s for s in ORDER if s in case["layers"]), color=INK)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_frame_on(False)
    elif case["roi"] == "DLPFC" and "tag" not in case:
        path = DLPFC / case["donor"] / "anatomical_review/multistain_3d.png"
        from PIL import Image
        with Image.open(path) as archived:
            w, h = archived.size
            ax.imshow(archived.crop((int(.50*w), int(.08*h), int(.99*w), int(.48*h))))
        ax.set_title("Archived NeuN RGB / HALO · +25.5 mm")
        ax.axis("off")
    else:
        note = ("Candidate shown from saved tissue samples\nSee the archived RGB review for +25.5 mm"
                if case["roi"] == "DLPFC" else "Independent stain placement\nCommon A12-R map withheld")
        ax.text(.5, .5, note, ha="center", va="center", color=INK)
        ax.axis("off")
    tag = case.get("tag", "representative")
    fig.savefig(output / f'{case["donor"]}_{case["roi"].replace(" ", "_")}_{tag}.png', dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--spacing-um", type=float, default=5., help="assumed center-to-center spacing in µm")
    args = parser.parse_args()
    if not np.isfinite(args.spacing_um) or args.spacing_um <= 0:
        parser.error("--spacing-um must be finite and positive")
    if args.output.resolve() == args.input.resolve():
        parser.error("write the anatomical figures to a separate directory from the saved input bundle")
    metadata = read(args.input / "selected_paths.json")
    if tuple(metadata["order"]) != ORDER:
        parser.error("saved geometry uses a different stain order")
    output = args.output
    local = output / "virtual_sections"
    local.mkdir(parents=True, exist_ok=True)

    config = scene.load_project_config()
    atlas = atlas_setup(config, scene.qnp_job(config)["atlas_scan"])
    cases = list(prior_cases(args.input, args.spacing_um, atlas))
    cases += [mtg_043(atlas, args.spacing_um, "admissible"),
              hip_043_right("GFAP", "stage3", "matched_rigid_y-014.5", args.spacing_um)]
    for donor, index in (("H20.33.034", 3), ("H20.33.043", 1)):
        cases.append(frontal(donor, args.spacing_um, index))
    cases.sort(key=lambda c: (c["donor"], ("DLPFC", "MTG", "A12 L", "A12 R").index(c["roi"])))
    alternate_specs = [
        ("data_preferred", mtg_043(atlas, args.spacing_um, "unconstrained")),
        ("I6_minus12_5", hip_043_right("I6", "stage2", "supervised_full_y-012.5", args.spacing_um)),
    ]
    alternate_specs += [(f"review_candidate_{i}", frontal(donor, args.spacing_um, i))
                        for donor, indices in (("H20.33.034", (1, 2, 5)), ("H20.33.043", (0, 2, 3))) for i in indices]
    for tag, case in alternate_specs:
        case["tag"] = tag

    labels, affine = atlas["labels"], atlas["affine"]
    stride = 2
    coarse = labels[::stride, ::stride, ::stride]
    sampled = affine @ np.diag([stride, stride, stride, 1])
    brain = fm._surface(coarse > 0, sampled, step=1).decimate(.50)
    left = sampled[0, 3] + sampled[0, 0] * np.arange(coarse.shape[0]) < 0
    cortical_meshes = [(name, color, fm._surface((coarse == code) & left[:, None, None], sampled))
                       for name, (code, color) in CORTEX.items()]
    medial, med_affine = atlas_data("brodmann")
    med_sample = medial[::2, ::2, ::2]
    hip_meshes = [(ATLAS_COLORS[code], fm._surface(med_sample == code, med_affine @ np.diag([2, 2, 2, 1])))
                  for code in (60, 62, 63, 756, 758)]
    save_overviews(cases, brain, [(c, m) for _, c, m in cortical_meshes] + hip_meshes, output, args.spacing_um)
    t1 = atlas_data("icbm2009b_symmetric_template")
    both = cases + [c for _, c in alternate_specs]
    for case in both:
        local_panel(case, local, (labels, affine), t1, cortical_meshes)

    entries = [{k: c[k] for k in ("donor", "roi", "kind", "status", "anchor", "y", "note", "graph", "sections")}
               | {"tag": c.get("tag", "representative"), "rgb_stains": list(c["layers"]),
                  "depth_mm": {s: section_depth(c, s) for s in c["sections"]}} for c in both]
    (output / "selected_paths.json").write_text(json.dumps(dict(
        checkpoint=metadata["checkpoint"], frame=TEMPLATE, center_spacing_um=args.spacing_um,
        thickness_um=THICKNESS_UM, order=ORDER, stack_normal_mni=[0, -1, 0],
        cutting_direction="hypothetical", close_up_depth_factor=EXPANSION, placements=entries),
        indent=2) + "\n")


if __name__ == "__main__":
    main()
