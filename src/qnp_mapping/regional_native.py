"""Regional QNP mapping into a donor-native MRI reference (``map_qnp_region.py --reference donor_flair``).

Reference preparation (``--stage reference``) runs once per scan and writes only the reference
directory.  Specimen mapping reuses its transferred labels, support and saved point transport:

``locate``   saved joint-compressed section measures against axis-aligned scan cut faces: a broad
             coarse scan of the usable AP extent, acquisition-constrained candidates where the region
             defines a prior, then fresh full-resolution searches around every candidate depth;
``graph``    the realized graph: saved inter-stain alignments, the illustrative stack embedding,
             every candidate placement edge and the reference registration edge, without transport;
``compose``  the graph plus transport of the anchor and inherited stains to scanner RAS and to the
             atlas frame, label landing (QC only) and independent-anchor agreement.

Region policy comes from ``configs/qnp_regions.yaml`` (``reference_labels``, ``reference_fit``);
nothing here is specific to one donor.  Every native placement is exploratory: acceptance stays
``unresolved`` and the MRI labels are atlas-transferred proposals.
"""

from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

from section_mapping import donor_mri
from section_mapping import transform_graph as tg
from section_mapping.alignment import Similarity2D
from section_mapping.measures import compress
from section_mapping.regional_records import alignment_edge_status, write_json
from section_mapping.stacking import distinct_minima, make_scorer, noise_delta, search_depths, window

FORMATION_HALO = ("CA1", "CA2", "CA3", "CA4", "DG", "SB")


# --------------------------------------------------------------------------------------
# reference
# --------------------------------------------------------------------------------------

def reference_record(mapping: dict, name: str, donor: str) -> dict:
    """The resolved reference block for one donor: paths filled in, per-scan settings merged."""
    reference = dict(mapping["references"][name])
    scans = reference.pop("scans", {})
    if reference.get("kind") == "donor_mri" and donor not in scans:
        raise ValueError(f"Reference {name} has no scan settings for {donor}")
    reference.update(scans.get(donor, {}))
    for key in ("scan", "output", "frame"):
        if key in reference:
            reference[key] = reference[key].format(donor=donor)
    reference["name"] = name
    return reference


def atlas_root(mapping: dict, reference: dict) -> Path:
    return Path(mapping["references"][reference["atlas"]]["root"])


def prepare_reference(config: dict, mapping: dict, reference: dict, donor: str, steps):
    """inspect → support → register → qc → landmarks for one donor scan."""
    if reference.get("kind") != "donor_mri":
        raise ValueError(f"{reference['name']} needs no reference preparation; "
                         "AHRAv2 caches are built by the region adapter's prepare stage")
    scan, folder = Path(reference["scan"]), Path(reference["output"])
    slab = config["qnp_section_defaults"]["atlas_scan"]["stacking"]["landmark_slab"]
    for step in steps:
        if step == "inspect":
            donor_mri.inspect_scan(scan, Path(reference["inspect_output"]), reference["spacing_mm"])
        elif step == "support":
            donor_mri.tissue_envelope(scan, folder, reference["support_bounds_mm"], reference["medial_floor"],
                                      title=donor)
        elif step == "register":
            donor_mri.register_atlas(scan, atlas_root(mapping, reference), folder, reference["initial_pose"],
                                     donor=donor, side=reference["side"])
        elif step == "qc":
            donor_mri.transfer_qc(folder, scan, donor, write_json)
        elif step == "landmarks":
            donor_mri.landmark_qc(folder, scan, donor, slab, write_json)
        else:
            raise ValueError(f"Unknown reference step {step}")


# --------------------------------------------------------------------------------------
# specimen inputs (saved QNP products; nothing is recomputed)
# --------------------------------------------------------------------------------------

def case_key(specimen: dict) -> str:
    """Legacy case name used in folder layout and graph nodes: MTG, DLPFC, A12_R."""
    hemisphere = specimen.get("hemisphere")
    return specimen["roi"] + (f"_{hemisphere}" if hemisphere else "")


def _source(specimen: dict) -> str:
    """Where the saved section measures come from: a reviewed atlas archive, or the adapter's derivatives."""
    return "archive" if "archive" in specimen["reference_fit"] else specimen["adapter"]


def _positive_halo(data, names):
    keep = np.isin([name.rsplit("-", 1)[0] for name in data["feature_names"]], names)
    return data["nu"][:, keep].sum(1)


def _formation_channels(specimen: dict) -> list[tuple[str, ...]]:
    channels = [FORMATION_HALO]
    if specimen.get("fitting_support") == "formation_and_ec":
        channels.append(("EC",))
    return channels


def section(specimen: dict, stain: str, fine: bool):
    """Saved section measure (xy mm, masses, path) of one stain: coarse h1.0 or fine 0.5 mm."""
    donor, adapter = specimen["donor"], _source(specimen)
    fit = specimen["reference_fit"]
    if adapter == "mtg":
        aligned = Path(fit["sections"].format(donor=donor))
        folder = aligned if fine else aligned / "compressed"
        level = "500um" if fine else "h1.0"
        path = next(folder.glob(f"*-{stain}_tissue_classes_{level}_local.npz"))
        with np.load(path) as data:
            return data["X"][:, :2], data["nu_Sub"], path
    if adapter == "archive":
        path = sorted((Path(fit["archive"].format(donor=donor)) / "anatomical_review").glob(f"*_{stain}_*.npz"))[0]
        with np.load(path) as data:
            return data["source_qnp_xy_mm"], data["source_mass_mm2"], path
    crop = f"{specimen['slides'][stain]}_{specimen['hemisphere']}"
    path = Path(fit["sections"]) / crop / "halo"
    path /= "joint_0.5mm.npz" if fine else "joint_1mm.npz"
    with np.load(path) as data:
        channels = _formation_channels(specimen)
        mass = _positive_halo(data, channels[0])[:, None]
        if len(channels) > 1:
            mass = np.column_stack([mass, _positive_halo(data, channels[1])])
        keep = mass.sum(1) > 0
        return data["X"][keep, :2], mass[keep], path


def alignment(specimen: dict, anchor: str):
    """Saved inter-stain alignments to the anchor frame: {stain: (slide stem, 3×3, acceptance)}."""
    donor, adapter = specimen["donor"], _source(specimen)
    if adapter == "hippocampus":
        path = Path(specimen["reference_fit"]["alignment"].format(donor=donor, hemisphere=specimen["hemisphere"]))
        raw = donor_mri.read_json(path)["stain_to_neun_crop_mm"]
        order = specimen["section_order_hypothesis"]
        matrices = {s: (specimen["slides"][s], np.asarray(raw[s]), "conditional") for s in order if s in raw}
        matrices.setdefault("NEUN", (specimen["slides"]["NEUN"], np.eye(3), "accepted"))
    else:
        path = (Path(specimen["reference_fit"]["archive"].format(donor=donor)) if adapter == "archive" else
                Path(specimen["reference_fit"]["sections"].format(donor=donor))) / "transforms.json"
        raw = donor_mri.read_json(path)
        matrices = {s: (e["slide"], np.asarray(e["slide_mm_to_local_mm"]),
                        ("accepted" if alignment_edge_status(e) == "accepted" else "rejected")) for s, e in raw["edges"].items()}
        matrices[raw["reference_stain"]] = (raw["reference_slide"], np.eye(3), "accepted")
    # The saved MTG measures already use the NeuN common frame.
    to_anchor = np.linalg.inv(matrices[anchor][1]) if adapter != "mtg" else np.eye(3)
    anchor_state = matrices[anchor][2]
    result = {}
    for stain, (stem, matrix, state) in matrices.items():
        if stain == anchor:
            state = "accepted"
        elif adapter != "mtg" and anchor_state == "rejected":
            state = "rejected"
        result[stain] = stem, to_anchor @ matrix, state
    return result, path


def anchor_stain(specimen: dict) -> str:
    return specimen["reference_fit"]["anchor"]


# --------------------------------------------------------------------------------------
# locate
# --------------------------------------------------------------------------------------

def mri_representation(reference: dict, specimen: dict, config: dict):
    """Cut-face lattice and the region's MRI feature channels (restricted to the scan support)."""
    labels = specimen["reference_labels"]
    groups = labels["groups"]
    codes = sum((tuple(v) for v in groups.values()), ())
    spacing = reference["spacing_mm"]
    folder = Path(reference["output"])
    flair, gyral, brod, axes, support = donor_mri.cut_face_lattice(folder, Path(reference["scan"]), codes,
                                                                   labels["family"], spacing)
    kind = specimen["reference_fit"]["features"]
    if kind == "formation":
        formation = sum((tuple(groups[k]) for k in ("head", "body", "tail")), ())
        channels = [formation] + ([tuple(groups["EC"])] if len(_formation_channels(specimen)) > 1 else [])
        feature, representation = donor_mri.formation_features(flair, brod, channels, formation)
    elif kind == "gray_white":
        white = config["qnp_section_defaults"]["atlas_scan"]["white_matter_codes"]
        feature, representation = donor_mri.gray_white_features(
            flair, gyral, codes, white, spacing, name=f"{specimen['donor']} {case_key(specimen)}")
    else:
        raise ValueError(f"Unknown reference_fit.features {kind}")
    feature *= support[..., None]
    return flair, gyral, brod, axes, feature, representation


def acquisition_prior(specimen: dict, domains: dict):
    kind = specimen["reference_fit"].get("prior")
    if kind == "lgn_slab":
        return sorted(domains["MTG_lgn_rule"]["search_interval"]["y_mm"])
    if kind == "commissural":
        return [domains["DLPFC_diagnostic_ac_y_mm"][0], domains["DLPFC_anterior_cc_y_mm"][1]]
    return None


def locate(config: dict, reference: dict, specimen: dict, run: Path):
    """Native cut-face candidates for each configured stain → ``candidates.json``, ``cut_faces.npz``."""
    scan_cfg = config["qnp_section_defaults"]["atlas_scan"]
    folder, spacing = Path(reference["output"]), reference["spacing_mm"]
    donor, key = specimen["donor"], case_key(specimen)
    domains = donor_mri.landmark_domains(folder, scan_cfg["stacking"]["landmark_slab"], spacing)
    write_json(run / "acquisition_domains.json", domains)
    flair, gyral, brod, axes, feature, representation = mri_representation(reference, specimen, config)
    available = np.flatnonzero(np.any(feature > 0, axis=(0, 2, 3)))
    if not len(available):
        raise ValueError(f"{donor} {key}: transferred region has no overlap with MRI tissue support")
    prior = acquisition_prior(specimen, domains)
    fit = specimen["reference_fit"]
    # Scan the full usable AP extent at coarse spacing, keeping a separate
    # acquisition-constrained comparison. Run fresh searches at fine depth.
    indices = available[::4]
    model = {**scan_cfg["stacking"]["search"], "steps": 65}
    coarse = donor_mri.face_measures(feature, axes, indices, 2, spacing)
    rows, fine_profiles = {}, {}
    for stain in fit["stains"]:
        x, nu, path = section(specimen, stain, False)
        if fit.get("compress_h_mm"):
            x, nu, compression = compress(x, nu, fit["compress_h_mm"])
            np.savez_compressed(run / "lfb_joint_1mm.npz", X=x, nu_Sub=nu)
            write_json(run / "lfb_joint_1mm.json", compression)
        scorer = make_scorer(x, nu, (2, 1))
        fits = search_depths(scorer, coarse, model, chunk=4)
        profile = [float(r[0][0]) for r in fits]
        depths = axes[1][indices]
        candidate_y = distinct_minima(depths, profile, 2, 6)
        if prior:
            inside = (depths >= prior[0]) & (depths <= prior[1])
            if np.any(inside):
                candidate_y.append(float(depths[np.flatnonzero(inside)[np.argmin(np.asarray(profile)[inside])]]))
        if fit.get("prior") == "commissural":
            for name in ("DLPFC_diagnostic_ac_y_mm", "DLPFC_anterior_cc_y_mm"):
                low, high = domains[name]
                constrained = np.flatnonzero((depths >= low) & (depths <= high))
                if len(constrained):
                    candidate_y.append(float(depths[constrained[np.argmin(np.asarray(profile)[constrained])]]))
        fine_index = available[np.any(np.abs(axes[1][available, None] - candidate_y) <= 3.3, axis=1)]
        x_full, nu_full, source = section(specimen, stain, True)
        score = make_scorer(x_full, nu_full, (2, 1, 0.5))
        fine = search_depths(score, donor_mri.face_measures(feature, axes, fine_index, 1, spacing),
                             scan_cfg["stacking"]["search"], chunk=2)
        records = [{"y_mm": float(axes[1][i]), "score": float(r[0][0]), "pose": r[0][1].as_dict(),
                    "best_by_flip": {str(flip): next((float(s) for s, p in r if p.flip == flip), None)
                                     for flip in (False, True)}}
                   for i, r in zip(fine_index, fine)]
        if not records:
            raise ValueError(f"{donor} {key} {stain}: no valid MRI cut-face candidates")
        rows[stain] = {"coarse_source": str(path), "fine_source": str(source),
                       "coarse_profile": [[float(axes[1][j]), s] for j, s in zip(indices, profile)],
                       "fine_candidates": records, "best": min(records, key=lambda r: r["score"])}
        fine_profiles[stain] = {r["y_mm"]: r["score"] for r in records}
        print(donor, key, stain, rows[stain]["best"], flush=True)
    stains = fit["stains"]
    shared_planes = set.intersection(*(set(profile) for profile in fine_profiles.values()))
    delta = noise_delta(fine_profiles) if len(stains) > 1 and shared_planes else None
    if delta and delta.get("delta") is not None:
        for stain in stains:
            rows[stain]["score_window"] = window(fine_profiles[stain], delta["delta"], spacing)
    write_json(run / "candidates.json", {
        "donor": donor, "region": key, "stains": rows, "prior_y_mm": prior,
        "mri_representation": representation, "noise_delta": delta,
        "acceptance": "unresolved", "cortical_provenance": "conditional on the A7/A02 hemisphere crosswalk",
    })
    np.savez_compressed(run / "cut_faces.npz", flair=flair, gyral=gyral, brodmann=brod,
                        x=axes[0], y=axes[1], z=axes[2], features=feature.astype(np.float32))


# --------------------------------------------------------------------------------------
# graph / compose
# --------------------------------------------------------------------------------------

def placement_edge(identifier, specimen_node, mri, anchor, row, artifact):
    """Section frame → scanner RAS: in-plane similarity at a coronal face, AP stack normal."""
    pose = Similarity2D.from_dict(row["pose"])
    transform = np.eye(4)
    transform[np.ix_([0, 2], [0, 1])] = pose.matrix
    transform[[0, 2], 2] = 0
    transform[1, :3] = [0, 0, -1]
    transform[[0, 2], 3] = -pose.matrix @ pose.tau
    transform[1, 3] = row["y_mm"]
    return {"id": identifier, "from": specimen_node, "to": mri, "kind": "affine_3d",
            "matrix_4x4": transform.tolist(), "provenance": "computed", "acceptance": "unresolved",
            "artifact": str(artifact), "anchor": anchor, "score": row["score"],
            "description": "in-plane similarity at sampled native coronal face and hypothetical AP stack normal"}


def native_graph(reference: dict, specimen: dict, run: Path, anchor: str, row: dict, atlas_frame: str):
    key, donor = case_key(specimen), specimen["donor"]
    folder = Path(reference["output"])
    order = specimen["section_order_hypothesis"]
    spacing_mm = specimen["assumed_section_spacing_um"] / 1000
    matrices, align_path = alignment(specimen, anchor)
    mri = reference["frame"]
    specimen_node, block, nodes = f"specimen:{key}", f"{donor}:{key}", {}
    nodes[mri] = {"kind": "donor_native_3d", "dim": 3, "units": "mm", "orientation": "RAS"}
    nodes[specimen_node] = {"kind": "specimen_3d", "dim": 3, "units": "mm"}
    nodes[atlas_frame] = {"kind": "reference_3d", "dim": 3, "units": "mm", "orientation": "RAS"}
    edges, paths, sections, channels, depths = [], {}, {}, {}, {}
    for s, (stem, matrix, state) in matrices.items():
        slide, frame = f"qnp_slide_mm:{stem}", f"aligned:{s}"
        nodes[slide] = {"kind": "slide_2d", "dim": 2, "units": "mm", "section": stem}
        nodes[frame] = {"kind": "section_common_2d", "dim": 2, "units": "mm"}
        depth = {"status": "assumed", "value": (order.index(s) - order.index(anchor)) * spacing_mm}
        depths[stem] = depth
        sections[stem] = {"space": slide, "block": block,
                          "nominal_thickness_um": {"status": "assumed", "value": specimen["assumed_section_spacing_um"]}}
        channels[s] = {"section": stem, "measure": {"mass": "sampled_section_area_mm2"}}
        edges.append({"id": f"align:{s}", "from": slide, "to": frame, "kind": "affine_2d",
                      "matrix_3x3": matrix.tolist(), "provenance": "inherited", "acceptance": state,
                      "condition": "saved inter-stain alignment and inherited review", "artifact": str(align_path)})
        edges.append({"id": f"stack:{s}", "from": frame, "to": specimen_node, "kind": "stack_embedding",
                      "depth_mm": depth, "provenance": "assumed", "acceptance": "conditional",
                      "condition": "illustrative 5 µm serial geometry in the aligned specimen frame"})
        paths[s] = [f"align:{s}", f"stack:{s}", "fit:section_to_native", "registration:native_to_mni"]
    edges.append(placement_edge("fit:section_to_native", specimen_node, mri, anchor, row, run / "candidates.json"))
    edges.append({"id": "registration:native_to_mni", "from": mri, "to": atlas_frame, "kind": "nonlinear_3d",
                  "provenance": "computed", "acceptance": "unresolved", "runtime": "ANTs LPS point transport",
                  "artifact": str(folder / "registration.json")})
    operations = {
        "reuse_alignments": {"op": "align_sections_2d", "status": "implemented", "observations": list(channels)},
        "embed_sections": {"op": "embed_stack", "status": "implemented", "sections": list(sections),
                           "depends_on": ["reuse_alignments"]},
        "search_native_faces": {"op": "localize_planes", "status": "implemented", "observations": [anchor],
                                "estimates": {"anchor_map": [anchor]}, "from": specimen_node, "to": mri,
                                "depends_on": ["embed_sections"]},
        "inherit_anchor": {"op": "inherit_placement", "status": "implemented", "observations": list(channels),
                           "uses": {"anchor_map": list(channels)}, "depends_on": ["search_native_faces"]},
        "register_mri_reference": {"op": "register_volume", "status": "prospective", "from": mri, "to": atlas_frame,
                                   "external_realization": "ANTs SyN, see saved registration edge"},
    }
    doc = {"nodes": nodes, "edges": edges, "acquisition": {
        "donor": donor, "blocks": {block: {"membership": {"status": "inferred", "value": list(sections)}}},
        "sections": sections, "channels": channels,
        "relative_geometry": {"depth_mm": depths,
                              "spacing_um": {"status": "assumed", "value": specimen["assumed_section_spacing_um"]},
                              "cutting_direction": {"status": "assumed", "value": "caudal"},
                              "order": {"status": "unknown"},
                              "order_hypotheses": [{"status": "hypothesis", "source": "illustrative checkpoint geometry",
                                                    "sections": [matrices[s][0] for s in order if s in matrices]}]},
        "paired_crops": ("A12_L and A12_R share slide identifiers. Relative mounting placement is unverified."
                         if specimen["adapter"] == "hippocampus" else None)},
        "requested": {"topology": "anchor_first", "parameters": {"anchor_map": {"kind": "placement"}},
                      "operations": operations,
                      "mappings": [{"from": f"qnp_slide_mm:{stem}", "to": atlas_frame,
                                    "through": ["reuse_alignments", "embed_sections", "search_native_faces",
                                                "inherit_anchor", "register_mri_reference"]}
                                   for stem in sections]},
        "selected_native_paths": paths,
        "previous_direct_atlas_paths": reference.get("previous_direct_atlas_paths"),
    }
    return tg.check(tg.normalize(doc)), paths, matrices


def write_graph(reference: dict, specimen: dict, run: Path, atlas_frame: str):
    """Graph with the anchor's best candidate selected and every alternative as its own edge."""
    candidates = donor_mri.read_json(run / "candidates.json")
    anchor = anchor_stain(specimen)
    row = candidates["stains"][anchor]["best"]
    doc, paths, matrices = native_graph(reference, specimen, run, anchor, row, atlas_frame)
    chosen = next(edge for edge in doc["edges"] if edge["id"] == "fit:section_to_native")
    for alternative in candidates["stains"][anchor]["fine_candidates"]:
        if alternative["y_mm"] == row["y_mm"]:
            continue
        doc["edges"].append(placement_edge(
            f"candidate:{anchor}:{alternative['y_mm']:+.1f}", chosen["from"], chosen["to"],
            anchor, alternative, run / "candidates.json"))
    doc = tg.check(tg.normalize(doc))
    write_json(run / "transform_graph.json", doc)
    print(f"{len(doc['nodes'])} spaces, {len(doc['edges'])} transforms -> {run / 'transform_graph.json'}")
    return doc, paths, matrices, candidates, anchor, row


def inherited_samples(specimen: dict, stem: str):
    """500 µm appearance / tissue-class samples of an inherited stain, or None."""
    source = _source(specimen)
    if source == "hippocampus":
        path = Path(specimen["reference_fit"]["sections"]) / f"{stem}_{specimen['hemisphere']}/appearance/joint_0.5mm.npz"
        key = "nu"
    elif source == "mtg":
        path = Path(specimen["reference_fit"]["sections"].format(donor=specimen["donor"])).parent / \
            f"{stem}_tissue_classes_500um.npz"
        key = "nu_Sub"
    else:
        return None
    if not path.is_file():
        return None
    with np.load(path) as samples:
        return samples["X"][:, :2], samples[key]


def compose(reference: dict, specimen: dict, run: Path, atlas_frame: str):
    """Graph, anchor and inherited-stain transport to scanner RAS and the atlas frame."""
    folder = Path(reference["output"])
    donor_mri.require_transport(folder)  # the atlas-frame coordinates need the registration backend
    doc, paths, matrices, candidates, anchor, row = write_graph(reference, specimen, run, atlas_frame)
    x, mass, source = section(specimen, anchor, True)
    native = tg.compose(doc, paths[anchor][:-1], x, purpose="exploratory")["points"]
    atlas = donor_mri.transform_points(folder, native)
    np.savez_compressed(run / "anchor_mapping.npz", section_xy_mm=x, source_mass_mm2=mass,
                        native_ras_mm=native, mni_ras_mm=atlas)
    maps = run / "specimen_sections"
    maps.mkdir(exist_ok=True)
    for stain, (stem, _, state) in matrices.items():
        if state == "rejected":
            continue
        samples = inherited_samples(specimen, stem)
        if samples is None:
            continue
        xy, area = samples
        native_ras = tg.compose(doc, paths[stain][:-1], xy, purpose="exploratory")["points"]
        specimen_xyz = tg.compose(doc, paths[stain][:2], xy, purpose="exploratory")["points"]
        np.savez_compressed(maps / f"{stain}.npz", section_xy_mm=xy, source_mass_mm2=area,
                            specimen_xyz_mm=specimen_xyz, native_ras_mm=native_ras,
                            mni_ras_mm=donor_mri.transform_points(folder, native_ras))
    total = mass.sum(1)
    labels = specimen["reference_labels"]
    landing = donor_mri.landing(folder / f"native_{labels['family']}.nii.gz", native, mass, labels["groups"])
    coherence = {}
    for stain, result in candidates["stains"].items():
        if stain == anchor:
            continue
        best = result["best"]
        other_pose = Similarity2D.from_dict(best["pose"])
        reference_points = x
        if specimen["adapter"] == "hippocampus":
            reference_points = nib.affines.apply_affine(np.linalg.inv(matrices[stain][1]), x)
        alternative = other_pose.section_to_moving(reference_points)
        d = np.linalg.norm(alternative - native[:, [0, 2]], axis=1)
        coherence[stain] = {"delta_native_A_mm": best["y_mm"] - row["y_mm"],
                            "median_in_plane_displacement_mm": float(np.median(d))}
    write_json(run / "anchor_mapping.json", {
        "anchor": anchor, "pose": row, "source": str(source), "atlas_frame": atlas_frame,
        "centroid_native_ras_mm": np.average(native, axis=0, weights=total).tolist(),
        "centroid_mni_ras_mm": np.average(atlas, axis=0, weights=total).tolist(),
        "transported_label_landing_fractions": landing,
        "native_status": specimen["reference_fit"]["status"],
        "path": paths[anchor],
        "aligned_stains": {s: status for s, (_, _, status) in matrices.items()},
        "independent_anchor_agreement": coherence,
    })


def run_reference_mapping(config: dict, mapping: dict, reference: dict, specimen: dict, run: Path, stage: str):
    atlas_frame = mapping["references"][reference["atlas"]]["frame"]
    if stage == "locate":
        locate(config, reference, specimen, run)
    elif stage == "graph":
        write_graph(reference, specimen, run, atlas_frame)
    elif stage == "compose":
        compose(reference, specimen, run, atlas_frame)
    else:
        raise ValueError(f"--stage {stage} is not defined for the {reference['name']} reference; "
                         "use reference, locate, graph or compose, and visualization.cli anatomy for figures")
