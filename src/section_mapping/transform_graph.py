"""Declarative transformation graph: physical acquisition, requested computation, realized transforms.

One JSON document extends the repository's existing ``transform_graph.json`` (``{"nodes", "edges"}``,
written by the former ``qnp_atlas_planes.run_graph`` and the hippocampal stages) with two optional layers:

``acquisition``  physical model: donor, blocks, physical sections, measurement channels, relative
                 geometry (thickness, spacing, order, depths) as known / inferred / assumed /
                 bounded / unknown, and measure semantics.
``requested``    computation: operations on coordinate spaces, their dependencies (acyclic), shared
                 parameters and desired mappings; topology ``independent``, ``anchor_first`` or
                 ``joint_specimen``.
``nodes/edges``  realized graph: coordinate spaces and calculated transforms. Several candidate
                 edges may join the same spaces; each carries ``provenance`` (computed / assumed /
                 inherited) and ``acceptance`` (accepted / conditional / unresolved / rejected).

The joint composition F_i = Phi o E_zi o g_i is expressed, not solved: g_i is a 2-D section
alignment (``affine_2d``), E_zi a 2-D -> 3-D embedding at relative depth z_i (``stack_embedding``; the
common-plane approximation is the existing QNP local frame) and Phi the shared specimen-to-reference
map. Anchor-first and joint localization share this topology; they differ in which observations
estimate Phi. No path is chosen automatically: composition follows an explicit list of edge ids,
and a path whose edges are not all accepted is exploratory, never an established correspondence.
Coordinate correspondence does not establish common acquisition identity or same-cell correspondence.
"""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

FORMAT = "ad-resilience.transform_graph/1"

# Coordinate-space kinds and their dimension.
SPACE_KINDS = {
    "slide_2d": 2,            # native frame of one physical section's measurement (slide px/mm, crop mm)
    "section_common_2d": 2,   # common 2-D frame of approximately coplanar sections (QNP local frame)
    "specimen_3d": 3,         # reconstructed specimen (block) frame with relative section depths
    "atlas_plane_2d": 2,      # in-plane coordinates of a resliced reference plane
    "donor_native_3d": 3,     # donor ex vivo or antemortem MRI
    "reference_3d": 3,        # population reference (AHRAv2 on MNI ICBM 2009b symmetric, RAS mm)
    "photo_2d": 2,            # slab or block photograph
}
UNITS = ("mm", "um", "px")
KNOWLEDGE = ("known", "inferred", "assumed", "bounded", "unknown")
PROVENANCE = ("computed", "assumed", "inherited")
ACCEPTANCE = ("accepted", "conditional", "unresolved", "rejected")
MASS = ("sampled_section_area_mm2", "physical_volume_mm3", "volume_quadrature_mm3")
TOPOLOGIES = ("independent", "anchor_first", "joint_specimen")

# kind: (source dim, target dim, invertible as a global map, composable here)
EDGE_KINDS = {
    "identity": (None, None, True, True),
    "affine_2d": (2, 2, True, True),
    "similarity_2d": (2, 2, True, True),
    "plane_embedding": (2, 3, False, True),     # plane -> reference; its "inverse" is reslicing, not a map
    "stack_embedding": (2, 3, False, True),     # section -> specimen at a prescribed relative depth
    "affine_3d": (3, 3, True, True),
    "xiv_plane_flow": (2, 2, False, False),     # saved xIV Hamiltonian; needs the native runtime
    "nonlinear_3d": (3, 3, False, False),       # prospective volumetric deformation
    "composite_record": (None, None, False, False),  # a stored composition: read its record
}

# Requested operations: implemented ones reuse an existing workflow stage of map_qnp_region.py.
OPERATIONS = {
    "prepare": ("implemented", "prepare"),
    "particles": ("implemented", "particles"),
    "align_sections_2d": ("implemented", "align"),        # g_i: section -> common 2-D frame
    "localize_planes": ("implemented", "locate"),         # per-observation coronal-plane candidates
    "fit_plane_deformation": ("implemented", "fit"),      # reviewed xIV in-plane refinement
    "compose_reference": ("implemented", "compose"),      # reviewed reference placement of one section
    "inherit_placement": ("implemented", "compose"),      # other sections carried through the reference
    "qc": ("implemented", "qc"),
    "embed_plane": ("implemented", None),                 # plane -> reference (atlas geometry, exact)
    "embed_common_plane": ("implemented", None),          # E: approximate coplanarity (the local frame)
    "embed_stack": ("implemented_if_prescribed", None),   # E_zi at prescribed relative depths
    "reconstruct_specimen": ("prospective", None),
    "register_specimen": ("prospective", None),           # joint Phi from several observations
    "register_volume": ("prospective", None),             # donor MRI <-> reference, antemortem <-> ex vivo
    "register_photo": ("prospective", None),
    "register_section_to_volume": ("prospective", None),  # e.g. MERFISH/Xenium section -> donor MRI
}

# Existing free-text statuses (qnp_atlas_planes.run_graph, hippocampal graphs) -> (provenance, acceptance).
LEGACY_STATUS = {
    "verified": ("computed", "accepted"),
    "accepted": ("computed", "accepted"),
    "reference": ("assumed", "accepted"),
    "exact given the hypothesis": ("computed", "accepted"),
    "unreliable (not used)": ("computed", "rejected"),
    "competing hypothesis": ("computed", "unresolved"),
    "diagnostic_candidate": ("computed", "unresolved"),
    "independent candidate": ("computed", "unresolved"),
    "provisional_baseline": ("computed", "conditional"),
    "provisional reference based": ("computed", "conditional"),
}

# Existing node-name prefixes -> (kind, units).
NODE_PREFIXES = (
    ("qnp_wsi_px:", "slide_2d", "px"), ("qnp_halo_px:", "slide_2d", "px"),
    ("qnp_slide_mm:", "slide_2d", "mm"), ("qnp_crop_mm:", "slide_2d", "mm"),
    ("qnp_local_mm", "section_common_2d", "mm"),
    ("qnp_in_plane_mm:", "atlas_plane_2d", "mm"),
    ("atlas_plane:", "atlas_plane_2d", "mm"), ("brodmann_coronal_mni_y:", "atlas_plane_2d", "mm"),
    ("mni_plane_local_uv_mm:", "atlas_plane_2d", "mm"),
    ("mni_icbm2009b_symmetric", "reference_3d", "mm"),
)


# --------------------------------------------------------------------------------------
# Loading and normalization of existing graphs
# --------------------------------------------------------------------------------------

def load(path: str | Path) -> dict:
    """Read a graph; an ``acquisition`` given as a path is read relative to the graph file."""

    path = Path(path)
    doc = json.loads(path.read_text())
    if isinstance(doc.get("acquisition"), str):
        doc["acquisition"] = json.loads((path.parent / doc["acquisition"]).read_text())
    return normalize(doc)


def _node_defaults(name: str) -> dict:
    for prefix, kind, units in NODE_PREFIXES:
        if name.startswith(prefix):
            return {"kind": kind, "dim": SPACE_KINDS[kind], "units": units}
    return {}


def _edge_kind(edge: Mapping) -> str:
    text = str(edge.get("type", ""))
    if "kind" in edge:
        return edge["kind"]
    if "xIV" in text:
        return "xiv_plane_flow"
    if "matrix_to_reference_crop_mm" in edge or ("record" in edge and "matrix_3x3" not in edge):
        return "composite_record"
    if "matrix_3x3" in edge:
        return "affine_2d"
    if "similarity" in edge or "pose" in edge:
        return "similarity_2d"
    if "origin_mm" in edge:
        return "plane_embedding"
    if text == "identity":
        return "identity"
    raise ValueError(f"cannot infer the transform kind of edge {edge.get('from')} -> {edge.get('to')}: {text!r}")


def normalize(doc: Mapping) -> dict:
    """Return a copy with node records, edge ids, kinds, provenance and acceptance filled in.

    Existing ``transform_graph.json`` files keep their text ``type`` and ``status``; the normalized
    fields are derived from them (``LEGACY_STATUS``). An unknown status is ``unresolved``.
    """

    doc = copy.deepcopy(dict(doc))
    doc.setdefault("format", FORMAT)
    nodes = {}
    for name, value in (doc.get("nodes") or {}).items():
        record = {"description": value} if isinstance(value, str) else dict(value)
        for key, default in _node_defaults(name).items():
            record.setdefault(key, default)
        if "kind" in record:
            record.setdefault("dim", SPACE_KINDS.get(record["kind"]))
        record.setdefault("units", "mm")
        nodes[name] = record
    doc["nodes"] = nodes
    seen: dict[str, int] = {}
    edges = []
    for edge in doc.get("edges") or []:
        edge = dict(edge)
        edge["kind"] = _edge_kind(edge)
        if "acceptance" not in edge or "provenance" not in edge:
            status = edge.get("status")
            if status is None and edge["kind"] in ("plane_embedding", "stack_embedding", "identity"):
                provenance, acceptance = "computed", "accepted"
            else:
                provenance, acceptance = LEGACY_STATUS.get(status, ("computed", "unresolved"))
            if edge["kind"] == "composite_record" and edge.get("reference") \
                    and not re.search(rf"[-:]{re.escape(edge['reference'])}(_|$)", edge["from"]):
                provenance = "inherited"  # carried through the reviewed reference section
            edge.setdefault("provenance", provenance)
            edge.setdefault("acceptance", acceptance)
        if "id" not in edge:
            base = f"{edge['kind']}:{edge['from']}->{edge['to']}"
            seen[base] = seen.get(base, 0) + 1
            edge["id"] = base if seen[base] == 1 else f"{base}#{seen[base]}"
        edges.append(edge)
    doc["edges"] = edges
    return doc


# --------------------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------------------

def _knowledge(value: Any, where: str, errors: list[str]) -> None:
    if not isinstance(value, Mapping) or value.get("status") not in KNOWLEDGE:
        errors.append(f"{where}: give status as one of {KNOWLEDGE}")
        return
    status = value["status"]
    if status in ("known", "inferred", "assumed") and "value" not in value:
        errors.append(f"{where}: a {status} quantity needs a value")
    if status == "bounded":
        bounds = value.get("bounds")
        if not (isinstance(bounds, Sequence) and len(bounds) == 2 and bounds[0] <= bounds[1]) or "value" in value:
            errors.append(f"{where}: a bounded quantity needs bounds [low, high] and no value")
    if status == "unknown" and ("value" in value or "bounds" in value):
        errors.append(f"{where}: an unknown quantity has no value or bounds")


def physical_sections(acquisition: Mapping, channels: Iterable[str]) -> list[str]:
    """The distinct physical sections measured by ``channels`` (duplex channels share one section)."""

    out: list[str] = []
    for channel in channels:
        section = acquisition["channels"][channel]["section"]
        if section not in out:
            out.append(section)
    return out


def _section_block(acquisition: Mapping, section: str) -> tuple[str | None, str]:
    block = acquisition["sections"][section].get("block")
    if block is None:
        return None, "unknown"
    return block, acquisition.get("blocks", {}).get(block, {}).get("membership", {}).get("status", "unknown")


def validate_acquisition(acq: Mapping, nodes: Mapping, errors: list[str]) -> None:
    sections, channels = acq.get("sections", {}), acq.get("channels", {})
    for block, record in acq.get("blocks", {}).items():
        _knowledge(record.get("membership"), f"acquisition.blocks.{block}.membership", errors)
    spaces = {}
    for section, record in sections.items():
        if record.get("block") is not None and record["block"] not in acq.get("blocks", {}):
            errors.append(f"acquisition.sections.{section}: unknown block {record['block']!r}")
        if "nominal_thickness_um" in record:
            _knowledge(record["nominal_thickness_um"], f"acquisition.sections.{section}.nominal_thickness_um", errors)
        space = record.get("space")
        if space is not None:
            if space not in nodes:
                errors.append(f"acquisition.sections.{section}: space {space!r} is not a node")
            elif nodes[space].get("kind") != "slide_2d":
                errors.append(f"acquisition.sections.{section}: a section's own space must be slide_2d")
            if space in spaces:
                errors.append(f"acquisition: sections {spaces[space]} and {section} share the space {space}")
            spaces[space] = section
    for channel, record in channels.items():
        if record.get("section") not in sections:
            errors.append(f"acquisition.channels.{channel}: unknown physical section {record.get('section')!r}")
        measure = record.get("measure")
        if measure is not None:
            if measure.get("mass") not in MASS:
                errors.append(f"acquisition.channels.{channel}.measure.mass: one of {MASS}")
            if measure.get("unavailable", "unobserved") != "unobserved":
                errors.append(f"acquisition.channels.{channel}.measure: unavailable features are unobserved, "
                              "not measured zeros")
    geometry = acq.get("relative_geometry", {})
    for key in ("spacing_um", "order", "common_plane"):
        if key in geometry:
            _knowledge(geometry[key], f"acquisition.relative_geometry.{key}", errors)
    order = geometry.get("order", {}).get("value")
    if order is not None and (sorted(order) != sorted(set(order)) or not set(order) <= set(sections)):
        errors.append("acquisition.relative_geometry.order: list each physical section (not channel) once")
    for hypothesis in geometry.get("order_hypotheses", []):
        if hypothesis.get("status") != "hypothesis" or not hypothesis.get("source"):
            errors.append("acquisition.relative_geometry.order_hypotheses: status 'hypothesis' with a source")
    for section, value in geometry.get("depth_mm", {}).items():
        if section in channels and section not in sections:
            errors.append(f"acquisition.relative_geometry.depth_mm: {section} is a measurement channel of "
                          f"{channels[section]['section']}; depths belong to physical sections")
        elif section not in sections:
            errors.append(f"acquisition.relative_geometry.depth_mm: unknown section {section!r}")
        _knowledge(value, f"acquisition.relative_geometry.depth_mm.{section}", errors)
    for name, combined in acq.get("combined_measures", {}).items():
        missing = [c for c in combined.get("channels", []) if c not in channels]
        if missing:
            errors.append(f"acquisition.combined_measures.{name}: unknown channels {missing}")
            continue
        members = physical_sections(acq, combined["channels"])
        if combined.get("mass_from") not in members:
            errors.append(f"acquisition.combined_measures.{name}: mass_from must name one of the physical "
                          f"sections {members}; areas are not summed over stains")
        if combined.get("unavailable", "unobserved") != "unobserved":
            errors.append(f"acquisition.combined_measures.{name}: unavailable features are unobserved")


def _bindings(op: Mapping, key: str) -> dict[str, list[str]]:
    """``estimates``/``uses`` as parameter -> observations (a list binds every observation of the op)."""

    value = op.get(key) or {}
    if isinstance(value, Mapping):
        return {name: list(channels) for name, channels in value.items()}
    return {name: list(op.get("observations", [])) for name in value}


def _parameter_users(requested: Mapping) -> tuple[dict, dict]:
    """parameter -> [(operation, observations)] for estimation and for use."""

    estimators, users = {}, {}
    for name, op in requested.get("operations", {}).items():
        for parameter, channels in _bindings(op, "estimates").items():
            estimators.setdefault(parameter, []).append((name, channels))
        for parameter, channels in _bindings(op, "uses").items():
            users.setdefault(parameter, []).append((name, channels))
    return estimators, users


def _closure(operations: Mapping, name: str) -> set[str]:
    seen, stack = set(), [name]
    while stack:
        for dep in operations.get(stack.pop(), {}).get("depends_on", []):
            if dep not in seen:
                seen.add(dep)
                stack.append(dep)
    return seen


def topological_order(operations: Mapping) -> list[str]:
    """Execution order (declaration order among ready operations); raises on a cycle."""

    remaining = {name: set(op.get("depends_on", [])) for name, op in operations.items()}
    order: list[str] = []
    while remaining:
        ready = [name for name in operations if name in remaining and not remaining[name]]
        if not ready:
            raise ValueError(f"requested operations have a dependency cycle among {sorted(remaining)}")
        for name in ready:
            order.append(name)
            del remaining[name]
        for deps in remaining.values():
            deps.difference_update(ready)
    return order


def validate_requested(doc: Mapping, errors: list[str]) -> None:
    requested, nodes = doc["requested"], doc["nodes"]
    acq = doc.get("acquisition") or {}
    operations = requested.get("operations", {})
    if requested.get("topology") not in TOPOLOGIES:
        errors.append(f"requested.topology: one of {TOPOLOGIES}")
    parameters = requested.get("parameters", {})
    for name, op in operations.items():
        where = f"requested.operations.{name}"
        if op.get("op") not in OPERATIONS:
            errors.append(f"{where}: unknown op {op.get('op')!r}")
            continue
        available, stage = OPERATIONS[op["op"]]
        status = op.get("status")
        if status not in ("implemented", "prospective"):
            errors.append(f"{where}: status implemented or prospective")
        if available == "prospective" and status == "implemented":
            errors.append(f"{where}: {op['op']} is not implemented in this repository; mark it prospective")
        if available == "implemented_if_prescribed" and status == "implemented":
            depths = acq.get("relative_geometry", {}).get("depth_mm", {})
            open_depths = [s for s in op.get("sections", []) if depths.get(s, {}).get("status") in (None, "bounded", "unknown")]
            if open_depths:
                errors.append(f"{where}: depths of {open_depths} are bounded or unknown; the embedding is "
                              "not composable until they are prescribed (mark it prospective)")
        for dep in op.get("depends_on", []) + op.get("initialized_from", []):
            if dep not in operations:
                errors.append(f"{where}: unknown operation {dep!r}")
        for key in ("from", "to"):
            for node in np.atleast_1d(op.get(key, [])):
                if node not in nodes:
                    errors.append(f"{where}.{key}: {node!r} is not a node")
        optimization = op.get("optimization")
        if optimization and not {"template", "target"} <= set(optimization):
            errors.append(f"{where}.optimization: name the template (moved) and target (fixed) spaces")
        for key in ("estimates", "uses"):
            for parameter, bound in _bindings(op, key).items():
                if parameter not in parameters:
                    errors.append(f"{where}: unknown parameter {parameter!r}")
                if not set(bound) <= set(op.get("observations", [])):
                    errors.append(f"{where}.{key}.{parameter}: bind only this operation's observations")
        channels = op.get("observations", [])
        unknown = [c for c in channels if c not in acq.get("channels", {})]
        if acq and unknown:
            errors.append(f"{where}: observations {unknown} are not acquisition channels")
        if acq and not unknown and op["op"] == "align_sections_2d":
            blocks = {_section_block(acq, s) for s in physical_sections(acq, channels)}
            if len({b for b, _ in blocks}) > 1 or any(b is None or s == "unknown" for b, s in blocks):
                errors.append(f"{where}: aligning sections as one specimen needs a common block whose "
                              "membership is not unknown; a shared donor or reference is not enough")
        if op["op"] == "embed_stack":
            depths = set(acq.get("relative_geometry", {}).get("depth_mm", {}))
            for section in op.get("sections", []):
                if acq and section not in acq.get("sections", {}):
                    errors.append(f"{where}: {section!r} is not a physical section (one plane per section, "
                                  "never per measurement channel)")
                elif acq and section not in depths:
                    errors.append(f"{where}: give relative_geometry.depth_mm.{section} (unknown is allowed)")
    try:
        topological_order(operations)
    except ValueError as error:
        errors.append(str(error))
    estimators, users = _parameter_users(requested)
    shared = []
    for name, record in parameters.items():
        if len(estimators.get(name, [])) > 1:
            errors.append(f"requested.parameters.{name}: estimated by several operations "
                          f"{[op for op, _ in estimators[name]]}")
        estimated_from = {c for _, channels in estimators.get(name, []) for c in channels}
        used_by = {c for _, channels in users.get(name, []) for c in channels} - estimated_from
        if used_by and not estimators.get(name):
            errors.append(f"requested.parameters.{name}: used but never estimated")
        if record.get("kind") == "depth" and (used_by or len(estimated_from) > 1):
            errors.append(f"requested.parameters.{name}: sharing an AP depth alone does not establish common "
                          "anatomical correspondence; share the section-to-reference map with in-plane alignment")
        if used_by or len(estimated_from) > 1:
            shared.append((name, estimated_from, used_by))
    for index, mapping in enumerate(requested.get("mappings", [])):
        for key in ("from", "to"):
            if mapping.get(key) not in nodes:
                errors.append(f"requested.mappings[{index}].{key}: {mapping.get(key)!r} is not a node")
        unknown = [op for op in mapping.get("through", []) if op not in operations]
        if unknown:
            errors.append(f"requested.mappings[{index}]: unknown operations {unknown}")
    topology = requested.get("topology")
    if topology == "independent" and shared:
        errors.append(f"requested: an independent topology shares no placement parameter ({[s[0] for s in shared]})")
    if topology == "anchor_first" and not any(len(f) == 1 and u for _, f, u in shared):
        errors.append("requested: anchor-first needs one placement estimated from a single anchor observation "
                      "and used by the other observations")
    if topology == "joint_specimen":
        joint = [n for n, f, _ in shared if len(f) > 1]
        if not joint:
            errors.append("requested: joint-specimen needs a shared placement estimated from several observations")
        for name in joint:
            ops = [op for op, _ in estimators[name]]
            closure = set().union(*(_closure(operations, op) for op in ops))
            kinds = {operations[op].get("op") for op in closure if op in operations}
            if not kinds & {"embed_common_plane", "embed_stack"} or "align_sections_2d" not in kinds:
                errors.append(f"requested.parameters.{name}: a joint specimen placement depends on the in-plane "
                              "section alignment and an embedding, not on a shared depth alone")


def validate(doc: Mapping) -> list[str]:
    """All violations of the representation rules (empty list: valid)."""

    errors: list[str] = []
    nodes = doc.get("nodes", {})
    for name, node in nodes.items():
        kind = node.get("kind")
        if kind not in SPACE_KINDS:
            errors.append(f"nodes.{name}: kind must be one of {sorted(SPACE_KINDS)}")
        elif node.get("dim") != SPACE_KINDS[kind]:
            errors.append(f"nodes.{name}: a {kind} space has dimension {SPACE_KINDS[kind]}")
        if node.get("units") not in UNITS:
            errors.append(f"nodes.{name}: units must be one of {UNITS}")
    if doc.get("acquisition"):
        validate_acquisition(doc["acquisition"], nodes, errors)
    if doc.get("requested"):
        validate_requested(doc, errors)
    operations = (doc.get("requested") or {}).get("operations", {})
    ids = set()
    for edge in doc.get("edges", []):
        where = f"edges.{edge.get('id')}"
        if edge["id"] in ids:
            errors.append(f"{where}: duplicate id")
        ids.add(edge["id"])
        kind = edge.get("kind")
        if kind not in EDGE_KINDS:
            errors.append(f"{where}: kind must be one of {sorted(EDGE_KINDS)}")
            continue
        if edge.get("from") not in nodes or edge.get("to") not in nodes:
            errors.append(f"{where}: both ends must be nodes")
            continue
        source_dim, target_dim, invertible, _ = EDGE_KINDS[kind]
        dims = (nodes[edge["from"]].get("dim"), nodes[edge["to"]].get("dim"))
        if source_dim is not None and dims != (source_dim, target_dim):
            errors.append(f"{where}: {kind} maps {source_dim}-D to {target_dim}-D, not {dims[0]}-D to {dims[1]}-D")
        if kind == "identity" and (dims[0] != dims[1] or nodes[edge["from"]]["units"] != nodes[edge["to"]]["units"]):
            errors.append(f"{where}: an identity joins spaces of equal dimension and units")
        if edge.get("invertible") and not invertible:
            errors.append(f"{where}: a {kind} is not globally invertible")
        if edge.get("provenance") not in PROVENANCE:
            errors.append(f"{where}: provenance must be one of {PROVENANCE}")
        if edge.get("acceptance") not in ACCEPTANCE:
            errors.append(f"{where}: acceptance must be one of {ACCEPTANCE}")
        if edge.get("acceptance") == "conditional" and not (edge.get("condition") or edge.get("status")):
            errors.append(f"{where}: a conditional edge states its condition")
        if any(nodes[edge[k]].get("status") == "prospective" for k in ("from", "to")):
            errors.append(f"{where}: a prospective space has no realized transform")
        if edge.get("operation") and operations and edge["operation"] not in operations:
            errors.append(f"{where}: unknown requested operation {edge['operation']!r}")
        units = edge.get("units")
        if units and list(units) != [nodes[edge["from"]]["units"], nodes[edge["to"]]["units"]]:
            errors.append(f"{where}: units {units} disagree with the spaces")
    return errors


def check(doc: Mapping) -> dict:
    errors = validate(doc)
    if errors:
        raise ValueError("invalid transformation graph:\n  - " + "\n  - ".join(errors))
    return dict(doc)


# --------------------------------------------------------------------------------------
# Paths and composition
# --------------------------------------------------------------------------------------

def edge_index(doc: Mapping) -> dict[str, dict]:
    return {edge["id"]: edge for edge in doc["edges"]}


def paths(doc: Mapping, source: str, target: str, limit: int = 200) -> list[list[str]]:
    """Every simple forward path of edge ids from ``source`` to ``target`` (for review, not selection)."""

    out_edges: dict[str, list[dict]] = {}
    for edge in doc["edges"]:
        out_edges.setdefault(edge["from"], []).append(edge)
    found: list[list[str]] = []

    def walk(node, visited, trail):
        if len(found) >= limit:
            return
        if node == target and trail:
            found.append(list(trail))
            return
        for edge in out_edges.get(node, []):
            if edge["to"] not in visited:
                walk(edge["to"], visited | {edge["to"]}, trail + [edge["id"]])

    walk(source, {source}, [])
    return found


def path_acceptance(edges: Sequence[Mapping]) -> str:
    states = {edge["acceptance"] for edge in edges}
    for state in ("rejected", "unresolved", "conditional"):
        if state in states:
            return state
    return "accepted"


def select_path(doc: Mapping, ids: Sequence[str], purpose: str = "correspondence") -> dict:
    """Check an explicitly named path (``~id`` traverses an invertible edge backwards).

    ``purpose="correspondence"`` refuses any edge that is not accepted. ``purpose="exploratory"``
    allows candidates but marks the path ``established: False``.
    """

    if purpose not in ("correspondence", "exploratory"):
        raise ValueError("purpose is correspondence or exploratory")
    if not ids:
        raise ValueError("name the path explicitly; no path is chosen automatically")
    index, steps = edge_index(doc), []
    for name in ids:
        inverse = name.startswith("~")
        edge = index.get(name.lstrip("~"))
        if edge is None:
            raise KeyError(f"unknown edge {name.lstrip('~')!r}")
        if inverse and not EDGE_KINDS[edge["kind"]][2]:
            raise ValueError(f"{edge['id']}: a {edge['kind']} is not globally invertible (an embedding's "
                             "inverse is reslicing or projection, defined only on its image)")
        steps.append((edge, inverse))
    for (a, ia), (b, ib) in zip(steps, steps[1:]):
        end, start = (a["from"] if ia else a["to"]), (b["to"] if ib else b["from"])
        if end != start:
            raise ValueError(f"path breaks between {a['id']} (ends in {end}) and {b['id']} (starts in {start})")
    edges = [edge for edge, _ in steps]
    acceptance = path_acceptance(edges)
    if purpose == "correspondence" and acceptance != "accepted":
        detail = [f"{e['id']}: {e['acceptance']}" for e in edges if e["acceptance"] != "accepted"]
        raise ValueError("not an established correspondence (use purpose exploratory to inspect it):\n  - "
                         + "\n  - ".join(detail))
    first, last = steps[0], steps[-1]
    return {"ids": list(ids), "steps": steps, "purpose": purpose, "acceptance": acceptance,
            "established": acceptance == "accepted",
            "from": first[0]["to"] if first[1] else first[0]["from"],
            "to": last[0]["from"] if last[1] else last[0]["to"]}


def _similarity_matrix(pose: Mapping) -> np.ndarray:
    """Homogeneous section -> moving matrix for the repository's ``Similarity2D`` convention."""

    angle = np.deg2rad(float(pose["theta_deg"]))
    rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    flip = str(pose["flip"]) in ("True", "true", "1")
    A = float(pose["scale"]) * rotation @ (np.diag([1.0, -1.0]) if flip else np.eye(2))
    tau = np.asarray(pose["tau"], float)
    matrix = np.eye(3)
    matrix[:2, :2], matrix[:2, 2] = A, -A @ tau
    return matrix


def edge_map(edge: Mapping, inverse: bool = False,
             resolvers: Mapping[str, Callable[[Mapping], Callable]] | None = None) -> tuple[Callable, float]:
    """(point map, area or volume factor) of one edge."""

    kind = edge["kind"]
    if resolvers and kind in resolvers:
        if inverse:
            raise ValueError(f"{edge['id']}: resolve the inverse as its own edge")
        return resolvers[kind](edge), float("nan")
    if kind == "identity":
        return (lambda X: np.asarray(X, float)), 1.0
    if kind in ("affine_2d", "similarity_2d", "affine_3d"):
        if kind == "similarity_2d":
            matrix = _similarity_matrix(edge.get("pose") or edge["similarity"])
        else:
            matrix = np.asarray(edge["matrix_3x3" if kind == "affine_2d" else "matrix_4x4"], float)
        if inverse:
            matrix = np.linalg.inv(matrix)
        d = matrix.shape[0] - 1
        return (lambda X: np.asarray(X, float)[:, :d] @ matrix[:d, :d].T + matrix[:d, d]), abs(np.linalg.det(matrix[:d, :d]))
    if kind == "plane_embedding":
        origin, u, v = (np.asarray(edge[k], float) for k in ("origin_mm", "u_axis", "v_axis"))
        if not (np.isclose(u @ u, 1) and np.isclose(v @ v, 1) and np.isclose(u @ v, 0)):
            raise ValueError(f"{edge['id']}: plane axes are not orthonormal; areas would change")
        return (lambda X: origin + np.asarray(X, float)[:, :1] * u + np.asarray(X, float)[:, 1:2] * v), 1.0
    if kind == "stack_embedding":
        depth = edge["depth_mm"]
        if depth.get("status") not in ("known", "inferred", "assumed"):
            raise ValueError(f"{edge['id']}: relative depth is {depth.get('status')}; the embedding is not "
                             "composable until a depth is prescribed")
        z = float(depth["value"])
        return (lambda X: np.column_stack([np.asarray(X, float)[:, :2], np.full(len(X), z)])), 1.0
    hint = edge.get("runtime", "a resolver for this kind")
    raise NotImplementedError(f"{edge['id']}: a {kind} is not composed here; use {hint}")


def compose(doc: Mapping, ids: Sequence[str], points: np.ndarray, purpose: str = "correspondence",
            resolvers: Mapping[str, Callable[[Mapping], Callable]] | None = None) -> dict:
    """Transport points along an explicit path. Masses are not changed: ``area_factor`` reports the
    Jacobian of the composed linear parts (mapped area = source area x factor), so a sampled section
    area stays a physical section area."""

    path = select_path(doc, ids, purpose)
    nodes = doc["nodes"]
    X = np.asarray(points, float)
    if X.ndim != 2 or X.shape[1] != nodes[path["from"]]["dim"]:
        raise ValueError(f"points must be N x {nodes[path['from']]['dim']} in {path['from']}")
    factor = 1.0
    for edge, inverse in path["steps"]:
        mapping, jacobian = edge_map(edge, inverse, resolvers)
        X, factor = mapping(X), factor * jacobian
    if X.shape[1] != nodes[path["to"]]["dim"]:
        raise RuntimeError(f"composition produced {X.shape[1]}-D points for a {nodes[path['to']]['dim']}-D space")
    return {**{k: v for k, v in path.items() if k != "steps"}, "points": X, "area_factor": factor,
            "units": nodes[path["to"]]["units"]}


# --------------------------------------------------------------------------------------
# Requested graph: plan or run the existing workflow
# --------------------------------------------------------------------------------------

def plan(doc: Mapping, run_dir: str | Path, python: str = sys.executable) -> list[dict]:
    """Execution steps in dependency order. Implemented operations map to existing
    ``map_qnp_region.py`` stages (identical numerics); imported results and prospective operations
    are listed and not run."""

    requested = doc["requested"]
    workflow = requested.get("workflow", {})
    operations = requested["operations"]
    base = [python, "src/scripts/map_qnp_region.py", "--config", workflow.get("config", "configs/qnp_regions.yaml"),
            "--job", workflow.get("job", "?"), "--run-dir", str(run_dir)]
    steps, last = [], None
    for name in topological_order(operations):
        op = operations[name]
        stage = OPERATIONS[op["op"]][1]
        if op.get("status") == "prospective":
            steps.append({"operation": name, "action": "prospective (not implemented; not run)"})
            continue
        if op.get("import"):  # an existing run or archive: read its records, recompute nothing
            steps.append({"operation": name, "action": "run", "command": [
                python, "-m", "section_mapping.transform_graph", "import-run", op["import"],
                "-o", str(Path(run_dir) / "transform_graph.json")]})
            continue
        if stage is None:
            steps.append({"operation": name, "action": "composition only (no estimation)"})
            continue
        command = base + ["--stage", stage]
        if op.get("review"):
            command += ["--review", op["review"]]
        if command == last:
            steps.append({"operation": name, "action": "covered by the previous command"})
            continue
        steps.append({"operation": name, "action": "run", "command": command})
        last = command
    if last is not None:
        steps.append({"operation": "(realized graph)", "action": "run", "command": base + ["--stage", "graph"]})
    return steps


# --------------------------------------------------------------------------------------
# Visualization (Graphviz DOT)
# --------------------------------------------------------------------------------------

KIND_COLOURS = {"slide_2d": "#dbe9f6", "section_common_2d": "#c6dbef", "specimen_3d": "#fde0c5",
                "atlas_plane_2d": "#e5f5e0", "donor_native_3d": "#f2e2f7", "reference_3d": "#c7e9c0",
                "photo_2d": "#eeeeee"}
EDGE_STYLES = {"accepted": 'color="#222222", style=solid', "conditional": 'color="#2166ac", style=dashed',
               "unresolved": 'color="#d6604d", style=dashed', "rejected": 'color="#b2182b", style=dotted'}


LINE = "\\n"  # DOT line break inside a label


def _quote(text: str) -> str:
    """DOT string; ``\\n`` in labels is a DOT line break and is kept."""
    return '"' + str(text).replace('"', '\\"') + '"'


def to_dot(doc: Mapping, title: str | None = None) -> str:
    """Spaces as rounded nodes, realized transforms as edges styled by acceptance, requested operations
    as boxes joined to the spaces they read and write (dashed: prospective)."""

    lines = ["digraph G {", '  graph [rankdir=LR, fontname="Helvetica", fontsize=11, labelloc=t, nodesep=0.25];',
             '  node [fontname="Helvetica", fontsize=9, shape=box, style="rounded,filled"];',
             '  edge [fontname="Helvetica", fontsize=7];']
    caption = [title] if title else []
    if doc.get("requested"):
        caption.append(f"requested topology: {doc['requested'].get('topology')} (boxes: operations; dashed: prospective)")
    caption += [f"decision: {d.get('decision')} ({d.get('status')})" for d in doc.get("decisions", [])]
    if caption:
        lines.append(f"  label={_quote(LINE.join(caption))};")
    for name, node in doc["nodes"].items():
        label = f"{name}{LINE}{node.get('kind', '?')} · {node.get('dim', '?')}-D · {node.get('units', '?')}"
        style = '"rounded,filled,dashed"' if node.get("status") == "prospective" else '"rounded,filled"'
        lines.append(f"  {_quote(name)} [label={_quote(label)}, fillcolor={_quote(KIND_COLOURS.get(node.get('kind'), '#ffffff'))}, style={style}];")
    for edge in doc.get("edges", []):
        name = edge.get("candidate") or edge["id"].split(":")[0]
        label = f"{name}{LINE}{edge['kind']} · {edge['provenance']} · {edge['acceptance']}"
        arrow = ", arrowhead=empty" if edge["provenance"] == "inherited" else ""
        lines.append(f"  {_quote(edge['from'])} -> {_quote(edge['to'])} [label={_quote(label)}, "
                     f"{EDGE_STYLES[edge['acceptance']]}{arrow}];")
    requested = doc.get("requested")
    if requested:
        flow = 'color="#6baed6", arrowsize=0.6'
        for name, op in requested.get("operations", {}).items():
            prospective = op.get("status") == "prospective"
            extra = [f"estimates {', '.join(_bindings(op, 'estimates'))}"] if op.get("estimates") else []
            extra += [f"uses {', '.join(_bindings(op, 'uses'))}"] if op.get("uses") else []
            label = LINE.join([f"{name}: {op['op']}", *extra])
            fill, style = ("#ffffff", '"filled,dashed"') if prospective else ("#fff7bc", "filled")
            lines.append(f"  {_quote('op:' + name)} [label={_quote(label)}, shape=box, fillcolor={_quote(fill)}, style={style}];")
            for node in np.atleast_1d(op.get("from", [])):
                lines.append(f"  {_quote(node)} -> {_quote('op:' + name)} [{flow}];")
            for node in np.atleast_1d(op.get("to", [])):
                lines.append(f"  {_quote('op:' + name)} -> {_quote(node)} [{flow}];")
            for dep in op.get("depends_on", []):
                lines.append(f"  {_quote('op:' + dep)} -> {_quote('op:' + name)} [color=\"#999999\", style=dashed, arrowsize=0.5];")
            for dep in op.get("initialized_from", []):
                lines.append(f"  {_quote('op:' + dep)} -> {_quote('op:' + name)} [color=\"#999999\", style=dotted, "
                             "label=\"initializes\", constraint=false];")
    states = sorted({edge["acceptance"] for edge in doc.get("edges", [])}, key=ACCEPTANCE.index)
    if states:
        lines.append('  subgraph cluster_legend { label="acceptance"; fontsize=9; color="#bbbbbb";')
        for state in states:
            lines.append(f'    "legend_{state}_a" [label="", shape=point, width=0.05]; "legend_{state}_b" [label="{state}", shape=plaintext, style=""];')
            lines.append(f'    "legend_{state}_a" -> "legend_{state}_b" [{EDGE_STYLES[state]}];')
        lines.append("  }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def render(doc: Mapping, output: str | Path, title: str | None = None) -> Path:
    """Write ``.dot``; ``.svg``/``.png`` also need Graphviz ``dot`` on PATH."""

    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    text = to_dot(doc, title)
    if output.suffix == ".dot":
        output.write_text(text)
        return output
    if shutil.which("dot") is None:
        raise RuntimeError("Graphviz 'dot' is not on PATH; write a .dot file instead")
    subprocess.run(["dot", f"-T{output.suffix.lstrip('.')}", "-o", str(output)], input=text, text=True, check=True)
    return output


# --------------------------------------------------------------------------------------
# Command line
# --------------------------------------------------------------------------------------

def _summary(doc: Mapping) -> dict:
    counts: dict[str, int] = {}
    for edge in doc.get("edges", []):
        key = f"{edge['provenance']}/{edge['acceptance']}"
        counts[key] = counts.get(key, 0) + 1
    return {"nodes": len(doc.get("nodes", {})), "edges": len(doc.get("edges", [])), "edge_states": counts,
            "topology": (doc.get("requested") or {}).get("topology")}


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m section_mapping.transform_graph", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("validate", help="check one or more graphs")
    p.add_argument("graphs", nargs="+", type=Path)
    p = sub.add_parser("import-run", help="realized graph of a regional run or archived run directory (no recomputation)")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--depth-profiles", action="store_true", help="also import every depth-profile candidate")
    p.add_argument("-o", "--output", type=Path, required=True)
    p = sub.add_parser("paths", help="list every forward path between two spaces with its acceptance")
    p.add_argument("graph", type=Path)
    p.add_argument("--from", dest="source", required=True)
    p.add_argument("--to", dest="target", required=True)
    p = sub.add_parser("compose", help="transport points along an explicit path")
    p.add_argument("graph", type=Path)
    p.add_argument("--path", nargs="+", required=True, help="edge ids in order (~id for an inverse)")
    p.add_argument("--points", type=Path, required=True, help="npz file; key given by --key")
    p.add_argument("--key", default="source_qnp_xy_mm")
    p.add_argument("--purpose", choices=("correspondence", "exploratory"), default="correspondence")
    p.add_argument("-o", "--output", type=Path, required=True)
    p = sub.add_parser("plan", help="dependency-ordered workflow commands of a requested graph")
    p.add_argument("graph", type=Path)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--execute", action="store_true", help="run the implemented stages (no new numerics)")
    p = sub.add_parser("render", help="Graphviz rendering (.dot, .svg or .png)")
    p.add_argument("graph", type=Path)
    p.add_argument("-o", "--output", type=Path, required=True)
    p.add_argument("--title")
    args = parser.parse_args(argv)
    if args.command == "validate":
        failed = False
        for path in args.graphs:
            doc = load(path)
            errors = validate(doc)
            failed |= bool(errors)
            print(json.dumps({"graph": str(path), "valid": not errors, "errors": errors, **_summary(doc)}, indent=2))
        raise SystemExit(1 if failed else 0)
    if args.command == "import-run":
        from section_mapping.regional_records import regional_run_graph, write_json

        doc = check(normalize(regional_run_graph(args.run_dir, depth_profiles=args.depth_profiles)))
        write_json(args.output, doc)
        print(json.dumps({"output": str(args.output), **_summary(doc)}, indent=2))
        return
    doc = check(load(args.graph))
    if args.command == "paths":
        index = edge_index(doc)
        for ids in paths(doc, args.source, args.target):
            print(json.dumps({"acceptance": path_acceptance([index[i] for i in ids]), "path": ids}))
    elif args.command == "compose":
        with np.load(args.points) as data:
            points = data[args.key]
        result = compose(doc, args.path, points, args.purpose)
        np.savez_compressed(args.output, points=result["points"], path=np.array(result["ids"]),
                            source_space=result["from"], target_space=result["to"], units=result["units"],
                            acceptance=result["acceptance"], established=result["established"],
                            area_factor=result["area_factor"])
        print(json.dumps({k: v for k, v in result.items() if k != "points"}, indent=2, default=str))
    elif args.command == "plan":
        steps = plan(doc, args.run_dir)
        print(json.dumps(steps, indent=2))
        if args.execute:
            for step in steps:
                if step["action"] == "run":
                    subprocess.run(step["command"], check=True)
    elif args.command == "render":
        print(render(doc, args.output, args.title))


if __name__ == "__main__":
    main()
