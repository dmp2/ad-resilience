"""Common metadata for regional QNP runs and their physical transforms."""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from pathlib import Path

import numpy as np

from config_setup.qnp_jobs import deep_merge
from section_mapping.alignment import Similarity2D


def resolve_specimen(config: dict, job_id: str) -> dict:
    """Resolve numerical defaults, region policy and specimen inputs in that order."""
    job = config["jobs"][job_id]
    region_id = job["region"]
    region = config["regions"][region_id]
    if "review" in job or "review" in region or "review" in config.get("defaults", {}):
        raise ValueError("Provide review decisions separately from specimen and regional configuration")
    specimen = {
        **deep_merge(deep_merge(config.get("defaults", {}), region), job),
        "job_id": job_id,
    }
    if specimen.get("adapter") == "mtg":
        specimen.setdefault("legacy_job", job_id)
    return specimen


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as stream:
        stream.write(payload)
    Path(stream.name).replace(path)


def open_run(root: Path, specimen: dict) -> Path:
    """Create or reopen a dedicated run directory with the same resolved input record."""
    root = root.absolute()
    if root.resolve() != root:
        raise ValueError(f"Run directory must not cross a symlink: {root}")
    payload = json.dumps(specimen, allow_nan=False, indent=2, sort_keys=True) + "\n"
    root.mkdir(parents=True, exist_ok=True)
    metadata = root / "resolved_job.json"
    if metadata.is_symlink():
        raise ValueError(f"Run metadata must not be a symlink: {metadata}")
    if metadata.exists():
        if metadata.read_text() != payload:
            raise ValueError(f"Run already belongs to a different resolved job: {root}")
    elif any(root.iterdir()):
        raise ValueError(f"Use a new run directory or one initialized for this job: {root}")
    else:
        with metadata.open("x") as stream:
            stream.write(payload)
    return root


def relative_affine(source_to_common, target_to_common):
    """Return source-to-target using crop-to-common homogeneous matrices."""
    return np.linalg.inv(target_to_common) @ source_to_common


def similarity_candidate(*, stain: str, depth_mm: float, score: float, pose: Similarity2D,
                         source_frame: str, policy: str, evidence: str, target_frame: str | None = None) -> dict:
    """Record a crop-to-atlas candidate independently of any review decision."""
    return {
        "stain": stain,
        "y_mm": float(depth_mm),
        "score": float(score),
        "policy": policy,
        "evidence": evidence,
        "transform": {
            "from": source_frame,
            "to": target_frame or f"mni_coronal_xz_mm:y={depth_mm:g}",
            "units": "mm",
            "pose": pose.as_dict(),
        },
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def alignment_edge_status(edge: dict) -> str:
    """Status of a section-alignment edge in ``transforms.json`` (rule of the former ``qnp_atlas_planes.run_graph``)."""

    reliable = edge["structural"] or "halo_ribbon_dice_vs_reference" in edge["independent_checks"]
    return "accepted" if reliable and edge["score_fine"] < 0.25 else "unreliable (not used)"


REFERENCE_SPACE = "mni_icbm2009b_symmetric"


def regional_run_graph(run: Path, depth_profiles: bool = False) -> dict:
    """Realized transformation graph of a regional run, read from its saved records (nothing is recomputed).

    MTG-adapter runs (and archived runs with the same layout) give: the acquisition model implied by the
    records (one physical section per slide, unknown thickness, spacing, order and depth; the common
    2-D frame as an assumed approximation), the slide -> local alignment edges, each anchor's report
    pose and any reviewed candidate set as competing local -> plane candidates, the plane embeddings,
    and the review decision. Hippocampal runs already write ``transform_graph.json``; it is returned
    as is (normalize it with ``transform_graph.normalize``).
    """

    run = Path(run).absolute()
    job = json.loads((run / "resolved_job.json").read_text())

    def evidence(path):
        path = Path(path)
        return {"path": str(path.relative_to(run)) if path.is_relative_to(run) else str(path),
                "sha256": file_sha256(path) if path.is_file() else None}

    if job.get("adapter") == "hippocampus":
        graph = run / "localization" / f"{job['donor']}_{job['hemisphere']}" / "transform_graph.json"
        if not graph.is_file():
            raise FileNotFoundError(f"{graph} is written by --stage qc after a reference is composed")
        return json.loads(graph.read_text())
    alignment = next(p for p in (run / "alignment" / "transforms.json", run / "transforms.json") if p.is_file())
    within = json.loads(alignment.read_text())
    reference = within["reference_stain"]
    local = f"qnp_local_mm:{within['reference_slide']}"
    slides = {reference: within["reference_slide"], **{s: e["slide"] for s, e in within["edges"].items()}}
    nodes = {local: {"kind": "section_common_2d", "dim": 2, "units": "mm", "description": within["local_frame"]},
             REFERENCE_SPACE: {"kind": "reference_3d", "dim": 3, "units": "mm",
                               "description": "AHRAv2 on MNI ICBM 2009b symmetric, RAS mm"}}
    tokens = {stain: slide.split("-")[-2] for stain, slide in slides.items()}
    blocks = {stain: re.sub(r"(?<=[A-Za-z])0+(?=\d)", "", token) for stain, token in tokens.items()}
    shared = len(set(blocks.values())) == 1
    acquisition = {
        "donor": job["donor"],
        "blocks": {block: {"region": job.get("acquisition_region"), "membership": (
            {"status": "inferred", "value": "one block for all slides",
             "source": f"shared slide identifier tokens {sorted(set(tokens.values()))}; the token does not "
                       "establish the physical cassette, side or slab"} if shared else {"status": "unknown"})}
                   for block in sorted(set(blocks.values()))},
        "sections": {}, "channels": {},
        "relative_geometry": {
            "spacing_um": {"status": "unknown"},
            "order": {"status": "unknown", "source": within.get("z_positions")},
            "depth_mm": {},
            "common_plane": {"status": "assumed", "value": True,
                             "source": "the workflow places every stain in the reference slide's 2-D frame"},
        },
    }
    edges = []
    for stain, slide in slides.items():
        section, space = f"section:{slide}", f"qnp_slide_mm:{slide}"
        nodes[space] = {"kind": "slide_2d", "dim": 2, "units": "mm", "section": section,
                        "description": "slide mm of one QNP slide (x right, y down)"}
        acquisition["sections"][section] = {"block": blocks[stain], "slide": slide, "space": space,
                                            "nominal_thickness_um": {"status": "unknown"}}
        acquisition["channels"][stain] = {"section": section, "stain": stain, "measure": {
            "features": "gray/white area (Otsu split of the stain's optical-density feature)",
            "mass": "sampled_section_area_mm2", "unavailable": "unobserved"}}
        acquisition["relative_geometry"]["depth_mm"][section] = {"status": "unknown"}
        if stain == reference:
            edges.append({"id": f"align:{stain}", "from": space, "to": local, "kind": "identity",
                          "provenance": "assumed", "acceptance": "accepted", "type": "frame definition",
                          "note": "the local frame is this slide's mm frame; choosing its origin does not "
                                  "establish the physical stain order"})
            continue
        edge = within["edges"][stain]
        edges.append({"id": f"align:{stain}", "from": space, "to": local, "kind": "affine_2d", "units": ["mm", "mm"],
                      "matrix_3x3": edge["slide_mm_to_local_mm"], "type": "2-D rigid (+ reflection), scale 1",
                      "provenance": "computed", "acceptance": "conditional",
                      "condition": "inter-stain alignment used by the workflow; QC recorded, no recorded acceptance",
                      "qc": {"score_fine": edge["score_fine"], "checks": edge["independent_checks"],
                             "consensus_status": alignment_edge_status(edge)},
                      "evidence": evidence(alignment),
                      "meaning": "physical section alignment, not same-cell correspondence"})

    localization = run / "localization"
    report_path = localization / "report.json"
    report = json.loads(report_path.read_text()) if report_path.is_file() else {"sections": {}}
    roles = {s: {"role": e.get("role"), "window_y_mm": e.get("window_y_mm"), "flags": e.get("flags")}
             for s, e in report["sections"].items()}
    passengers = localization / "passengers.json"
    if passengers.is_file():
        record = json.loads(passengers.read_text())
        for stain in record.get("passengers", {}):
            roles.setdefault(stain, {})["host"] = record["host_anchor"]
    embeddings = {}
    by_pose = {}

    def plane_node(y, embedding):
        origin = [float(v) for v in embedding["origin_mm"]]
        name = f"mni_plane_local_uv_mm:y={y:g}"
        while name in embeddings and not np.allclose(embeddings[name], origin):
            name += "'"
        if name not in embeddings:
            embeddings[name] = origin
            nodes[name] = {"kind": "atlas_plane_2d", "dim": 2, "units": "mm",
                           "description": f"in-plane mm of the coronal AHRAv2 plane at MNI y={y:g}; world = origin + a u + b v"}
            edges.append({"id": f"embed:{name}", "from": name, "to": REFERENCE_SPACE, "kind": "plane_embedding",
                          "origin_mm": origin, "u_axis": list(embedding["u_axis"]), "v_axis": list(embedding["v_axis"]),
                          "provenance": "computed", "acceptance": "accepted", "type": "plane embedding (exact by definition)",
                          "assumptions": ["coronal plane (tilt not freed)"], "invertible": False})
        return name

    def candidate(stain, y, pose, family, label, score, embedding, evidence, status=None):
        plane = plane_node(y, embedding)
        key = (plane, tuple(np.round(Similarity2D.from_dict(pose).matrix, 6).ravel()), tuple(np.round(pose["tau"], 6)))
        if key in by_pose:
            by_pose[key].setdefault("also", []).append({"family": family, "candidate": label, "observation": stain})
            return by_pose[key]
        role = roles.get(stain, {}).get("role")
        if role == "passenger":
            acceptance, condition = "rejected", "passenger: never placed on its own evidence"
        elif status:
            acceptance, condition = "conditional", f"{family}: {status}"
        else:
            acceptance, condition = "unresolved", None
        name, n = f"candidate:{family}:{stain}:{y:+.1f}", 2
        while any(e["id"] == name for e in edges):
            name, n = f"candidate:{family}:{stain}:{y:+.1f}#{n}", n + 1
        edge = {"id": name, "from": local, "to": plane, "kind": "similarity_2d", "pose": pose,
                "type": "2-D similarity (atlas-plane search)", "provenance": "computed", "acceptance": acceptance,
                "family": family, "candidate": label, "observation": stain, "qc": {"score": score},
                "optimization": {"template": plane, "target": local,
                                 "note": "the atlas plane is moved (template); the section is fixed (target)"},
                "transport": "section -> plane: moving = A (section - tau)", "evidence": evidence}
        if condition:
            edge["condition"] = condition
        edges.append(edge)
        by_pose[key] = edge
        return edge

    known_embeddings = []
    reviewed = run / "anatomical_review" / "candidate_mappings.json"
    rows = json.loads(reviewed.read_text()) if reviewed.is_file() else []
    for path in [*sorted(localization.glob("routine_candidates.json")), *sorted(localization.glob("*/routine_candidates.json"))]:
        known_embeddings += [r["plane_embedding"] for r in json.loads(path.read_text())]
    known_embeddings += [r["plane_embedding"] for r in rows]
    if report["sections"] and known_embeddings:
        level = report.get("final_level")
        for stain, entry in report["sections"].items():
            if entry.get("role") != "anchor" or "transform" not in entry:
                continue
            y = float(entry["stacking_coordinate_y_mm"])
            embedding = {**known_embeddings[0], "origin_mm": [known_embeddings[0]["origin_mm"][0], y,
                                                              known_embeddings[0]["origin_mm"][2]]}
            candidate(stain, y, Similarity2D.from_row(entry["transform"]).as_dict(), "report",
                      f"{stain} · report best ({level})", entry.get("score"), embedding,
                      evidence(report_path))
    for row in rows:
        candidate(row["stain"], float(row["y_mm"]), Similarity2D.from_row(row).as_dict(), row.get("branch") or "localization",
                  row["label"], row.get("score"), row["plane_embedding"],
                  {**evidence(reviewed), "profile_sha256": row.get("profile_sha256")})
    if depth_profiles:
        for path in [*sorted(localization.glob("routine_candidates.json")), *sorted(localization.glob("*/routine_candidates.json"))]:
            for record in json.loads(path.read_text()):
                candidate(record["stain"], record["y_mm"], record["transform"]["pose"], record["policy"],
                          f"{record['stain']} · {record['policy']} y={record['y_mm']:g}", record["score"],
                          record["plane_embedding"], evidence(path),
                          status=record.get("anatomical_status"))

    decisions = []
    consolidation = run / "reference_based" / "consolidation.json"
    if consolidation.is_file():
        record = json.loads(consolidation.read_text())
        decision = {"decision": record["review"].get("decision"), "status": record["status"],
                    "reason": record["review"].get("reason"),
                    "record": evidence(consolidation)}
        if record["status"] == "reference_based":
            handoff = record["registration_handoff"]
            pose = handoff["similarity_qnp_local_to_plane"]
            plane = plane_node(float(handoff["stacking_handoff"]["stacking_coordinate_y_mm"]), handoff["plane"])
            chosen = {"id": f"reference:{record['reference']}", "from": local, "to": plane, "kind": "similarity_2d",
                      "pose": pose, "type": "reviewed reference placement", "provenance": "computed",
                      "acceptance": "accepted", "accepted_by": f"review decision {decision['decision']}",
                      "observation": record["reference"], "candidate": handoff["stacking_handoff"].get("selection"),
                      "optimization": {"template": plane, "target": local}, "evidence": decision["record"]}
            through = [chosen["id"]]
            if decision["decision"] == "fitted":
                placed = f"qnp_in_plane_mm:{record['reference']}:y={handoff['stacking_handoff']['stacking_coordinate_y_mm']:g}"
                nodes[placed] = {"kind": "atlas_plane_2d", "dim": 2, "units": "mm",
                                 "description": "section placed in the plane by the reviewed similarity (xIV target frame)"}
                chosen["to"] = placed
                edges.append({"id": f"xiv:{record['reference']}", "from": placed, "to": plane, "kind": "xiv_plane_flow",
                              "provenance": "computed", "acceptance": "accepted", "accepted_by": chosen["accepted_by"],
                              "artifact": {"path": record["fit_directory"]}, "runtime": "qnp_mapping.regional_cortex.native_inverse",
                              "support": "section tissue support (density-censored)",
                              "optimization": {"template": plane, "target": placed}})
                through.append(f"xiv:{record['reference']}")
            edges.append(chosen)
            through.append(f"embed:{plane}")
            for stain, summary in record["stains"].items():
                artifact = Path(summary["path"])
                own = stain == record["reference"]
                state = {"acceptance": "accepted", "accepted_by": chosen["accepted_by"]} if own else {
                    "acceptance": "conditional", "condition": f"inherited from {record['reference']} through align:{stain}"}
                edges.append({"id": f"mapped:{stain}", "from": f"qnp_slide_mm:{slides[stain]}", "to": REFERENCE_SPACE,
                              "kind": "composite_record", "type": "reviewed multistain transport",
                              "provenance": "computed" if own else "inherited", **state,
                              "through": [f"align:{stain}", *through],
                              "artifact": evidence(artifact)})
        decisions.append(decision)
    return {"description": f"Realized transformation graph of {job.get('job_id')}; record paths are relative to run_dir",
            "run_dir": str(run),
            "acquisition": acquisition, "nodes": nodes, "edges": edges, "roles": roles, "decisions": decisions}
